"""Offline ingestion: fetch a reviewer's GitHub PR comments and distill into per-repo findings files.

Usage:
    ingest <github-username> [--repos owner/repo ...] [--since 2024-01-01] [--model claude-4.6-sonnet]
"""

import argparse
import asyncio
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from review_loop import CursorAgentError, run_cursor_agent


class RepoAccessError(Exception):
    """Raised when one or more repositories are not accessible."""

FINDINGS_DIR = Path(__file__).parent / "prompts" / "findings"
DEFAULT_MODEL = "claude-4.6-sonnet-medium"
MAX_COMMENTS_PER_DISTILLATION = 300
# Rough limit: keep distillation input under ~80k tokens by capping character count.
MAX_CHARS_PER_BATCH = 200_000

DISTILLATION_PROMPT = """\
You are a senior engineering lead. Below are code review comments left by a single highly skilled reviewer \
on the repository {owner}/{repo}. Your job is to extract the distinct, recurring anti-patterns and quality \
expectations this reviewer enforces.

Instructions:
1. For each distinct pattern, write one imperative-sentence rule.
2. Under each rule, give one concrete example: the file path (if available) and what was wrong.
3. Tag each rule with the file types or areas it applies to (e.g., "*.py", "API handlers", "Terraform").
4. Deduplicate: if multiple comments express the same underlying concern, merge into a single rule.
5. Omit one-off nitpicks that reflect personal style rather than correctness, security, or reliability.
6. Group rules under the category headings below. Omit empty categories.

Categories: Security, Correctness, Performance, Observability, Design, Complexity, Readability, \
Patterns, Tests, Documentation, Accessibility, CI/CD

--- REVIEW COMMENTS ---
{comments}
"""


def _run_gh(args: list[str]) -> str:
    """Run a gh CLI command and return stdout, raising on failure."""
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _check_repo_access(repos: list[str]) -> None:
    """Verify the authenticated user can access each repository. Raises RepoAccessError on failure."""
    failures: list[str] = []
    for repo in repos:
        try:
            _run_gh(["api", f"repos/{repo}", "--method", "GET"])
        except RuntimeError as e:
            err = str(e)
            if "SAML" in err:
                failures.append(f"  {repo}: organization requires SAML SSO authorization for your token "
                                f"(run 'gh auth refresh' and authorize the org at github.com)")
            elif "404" in err:
                failures.append(f"  {repo}: not found (check the name or your token's access permissions)")
            else:
                failures.append(f"  {repo}: {err}")
    if failures:
        raise RepoAccessError("Cannot access the following repositories:\n" + "\n".join(failures))


def fetch_review_comments(username: str, repos: list[str] | None = None, since: str | None = None) -> dict[str, list[dict]]:
    """Fetch PR review comments by username, grouped by 'owner/repo'.

    Uses `gh api` with pagination. Returns {repo_slug: [comment_dicts]}.
    """
    comments_by_repo: dict[str, list[dict]] = {}

    if repos:
        target_repos = repos
    else:
        # Discover repos the user has commented on via GitHub search.
        target_repos = _discover_repos(username, since)

    for repo in target_repos:
        comments = _fetch_repo_comments(repo, username, since)
        if comments:
            comments_by_repo[repo] = comments

    return comments_by_repo


def _discover_repos(username: str, since: str | None) -> list[str]:
    """Use gh search to find repos where the user has left review comments."""
    query = f"commenter:{username} is:pr"
    if since:
        query += f" updated:>={since}"
    repos: set[str] = set()
    page = 1
    while True:
        try:
            raw = _run_gh([
                "api", "search/issues",
                "--method", "GET",
                "-f", f"q={query}",
                "-f", f"per_page=100",
                "-f", f"page={str(page)}",
            ])
        except RuntimeError:
            break
        data = json.loads(raw)
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            url = item.get("repository_url", "")
            # Extract owner/repo from https://api.github.com/repos/owner/repo
            parts = url.rstrip("/").split("/")
            if len(parts) >= 2:
                repos.add(f"{parts[-2]}/{parts[-1]}")
        if len(items) < 100:
            break
        page += 1
    return sorted(repos)


def _fetch_repo_comments(repo: str, username: str, since: str | None) -> list[dict]:
    """Fetch all PR review comments for a specific user in a repo."""
    # Match both "username" and "username[bot]" so callers don't need to know the suffix.
    match_logins = {username}
    if not username.endswith("[bot]"):
        match_logins.add(f"{username}[bot]")
    comments: list[dict] = []
    page = 1
    while True:
        args = [
            "api", f"repos/{repo}/pulls/comments",
            "--method", "GET",
            "-f", "per_page=100",
            "-f", f"page={str(page)}",
            "-f", "sort=created",
            "-f", "direction=desc",
        ]
        if since:
            args.extend(["-f", f"since={since}"])
        try:
            raw = _run_gh(args)
        except RuntimeError:
            break
        batch = json.loads(raw)
        if not batch:
            break
        for comment in batch:
            if comment.get("user", {}).get("login") in match_logins:
                comments.append({
                    "path": comment.get("path", ""),
                    "body": comment.get("body", ""),
                    "diff_hunk": comment.get("diff_hunk", ""),
                    "created_at": comment.get("created_at", ""),
                    "pull_request_url": comment.get("pull_request_url", ""),
                })
        if len(batch) < 100:
            break
        page += 1
    return comments


def _format_comments_for_distillation(comments: list[dict]) -> str:
    """Format comments into a text block for the distillation prompt."""
    lines: list[str] = []
    for i, c in enumerate(comments[:MAX_COMMENTS_PER_DISTILLATION], 1):
        pr_url = c.get("pull_request_url", "")
        pr_ref = pr_url.split("/")[-1] if pr_url else "?"
        lines.append(f"### Comment {i} (PR #{pr_ref}, file: {c['path']})")
        if c.get("diff_hunk"):
            # Include only the last few lines of context from the diff hunk.
            hunk_lines = c["diff_hunk"].splitlines()[-6:]
            lines.append("```")
            lines.extend(hunk_lines)
            lines.append("```")
        lines.append(c["body"])
        lines.append("")
    result = "\n".join(lines)
    if len(result) > MAX_CHARS_PER_BATCH:
        result = result[:MAX_CHARS_PER_BATCH] + "\n\n[... truncated for length ...]"
    return result


async def _distill_comments_async(owner: str, repo: str, comments: list[dict], model: str = DEFAULT_MODEL, workdir: str = ".") -> str:
    """Call cursor-agent to distill comments into concise anti-pattern rules."""
    formatted = _format_comments_for_distillation(comments)
    prompt = DISTILLATION_PROMPT.format(owner=owner, repo=repo, comments=formatted)
    return await run_cursor_agent(prompt, model=model, workdir=workdir, read_only=True)


def distill_comments(owner: str, repo: str, comments: list[dict], model: str = DEFAULT_MODEL, workdir: str = ".") -> str:
    """Synchronous wrapper around cursor-agent distillation."""
    return asyncio.run(_distill_comments_async(owner, repo, comments, model=model, workdir=workdir))


def write_findings_file(owner: str, repo: str, content: str) -> Path:
    """Write distilled findings to the per-repo findings file."""
    FINDINGS_DIR.mkdir(parents=True, exist_ok=True)
    slug = f"{owner}_{repo}"
    filepath = FINDINGS_DIR / f"{slug}.md"
    frontmatter = f"""---
name: {owner}/{repo} reviewer findings
description: Distilled anti-patterns from past code reviews on {owner}/{repo}
type: reference
generated: {datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
---

"""
    filepath.write_text(frontmatter + content)
    return filepath


def run_ingestion(username: str, repos: list[str] | None = None, since: str | None = None, model: str = DEFAULT_MODEL) -> None:
    """Main ingestion pipeline: fetch, distill, write."""
    if repos:
        print(f"Verifying access to {len(repos)} repository(ies) ...", flush=True)
        _check_repo_access(repos)
    print(f"Fetching review comments by {username} ...", flush=True)
    comments_by_repo = fetch_review_comments(username, repos=repos, since=since)

    if not comments_by_repo:
        print("No review comments found.", file=sys.stderr)
        return

    for repo_slug, comments in comments_by_repo.items():
        owner, repo = repo_slug.split("/", 1)
        print(f"  {repo_slug}: {len(comments)} comments found", flush=True)
        print(f"  Distilling {repo_slug} ...", flush=True)
        distilled = distill_comments(owner, repo, comments, model=model)
        filepath = write_findings_file(owner, repo, distilled)
        print(f"  Wrote {filepath}", flush=True)

    print("Ingestion complete.", flush=True)


def main():
    parser = argparse.ArgumentParser(prog="ingest", description="Fetch and distill a reviewer's GitHub PR comments into per-repo findings.")
    parser.add_argument("username", help="GitHub username of the reviewer")
    parser.add_argument("--repos", nargs="+", metavar="OWNER/REPO", help="Limit to specific repositories (default: auto-discover)")
    parser.add_argument("--since", help="Only include comments after this date (ISO 8601, e.g. 2024-01-01)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"cursor-agent model for distillation (default: {DEFAULT_MODEL})")
    args = parser.parse_args()

    if args.repos:
        for r in args.repos:
            if "/" not in r:
                parser.error(f"Repository must be in owner/repo format: {r}")

    try:
        run_ingestion(args.username, repos=args.repos, since=args.since, model=args.model)
    except (RuntimeError, CursorAgentError, RepoAccessError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
