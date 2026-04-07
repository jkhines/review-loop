"""Offline ingestion: fetch GitHub PR review comments and distill into per-repo findings files.

Usage:
    ingest <github-username> [<github-username> ...] [--repos owner/repo ...] [--since 2024-01-01] [--model claude-4.6-sonnet]
"""

import argparse
import asyncio
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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
You are a senior engineering lead. Below are code review comments left by one or more reviewers \
on the repository {owner}/{repo}. Your job is to extract the distinct, recurring anti-patterns and quality \
expectations these reviewers enforce.

Instructions:
1. For each distinct pattern, write one imperative-sentence rule.
2. Under each rule, give one concrete example: the file path (if available) and what was wrong.
3. Tag each rule with the file types or areas it applies to (e.g., "*.py", "API handlers", "Terraform").
4. Deduplicate: if multiple comments express the same underlying concern, merge into a single rule.
5. Omit one-off nitpicks that reflect personal style rather than correctness, security, or reliability.
6. Group rules under the category headings below. Omit empty categories.
7. Output ONLY the rules. Do not include any preamble, summary, meta-commentary, or explanation \
about the rules (e.g., do not say "no changes are needed" or "these rules already exist"). \
Your entire response must consist of category headings and rules, nothing else.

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


def fetch_review_comments(usernames: list[str], repos: list[str] | None = None, since: str | None = None) -> dict[str, list[dict]]:
    """Fetch PR review comments by one or more usernames, grouped by 'owner/repo'.

    Uses `gh api` with pagination. Returns {repo_slug: [comment_dicts]}.
    """
    comments_by_repo: dict[str, list[dict]] = {}

    if repos:
        target_repos = repos
    else:
        # Discover repos any of the users have commented on via GitHub search.
        target_repos_set: set[str] = set()
        for username in usernames:
            target_repos_set.update(_discover_repos(username, since))
        target_repos = sorted(target_repos_set)

    with ThreadPoolExecutor() as pool:
        results = pool.map(lambda repo: (repo, _fetch_repo_comments(repo, usernames, since)), target_repos)
    for repo, comments in results:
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


def _fetch_repo_comments(repo: str, usernames: list[str], since: str | None) -> list[dict]:
    """Fetch all PR review comments for one or more users in a repo."""
    # Match both "username" and "username[bot]" so callers don't need to know the suffix.
    match_logins: set[str] = set()
    for username in usernames:
        match_logins.add(username)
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
    """Synchronous wrapper around _distill_comments_async."""
    return asyncio.run(_distill_comments_async(owner, repo, comments, model=model, workdir=workdir))


_GENERATED_RE = re.compile(r"^generated:\s*(.+)$", re.MULTILINE)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)


def _read_findings_generated_date(owner: str, repo: str) -> str | None:
    """Read the 'generated' timestamp from an existing findings file, or return None."""
    slug = f"{owner}_{repo}"
    filepath = FINDINGS_DIR / f"{slug}.md"
    if not filepath.exists():
        return None
    content = filepath.read_text()
    match = _GENERATED_RE.search(content)
    if not match:
        return None
    return match.group(1).strip()


def _read_existing_findings(owner: str, repo: str) -> str:
    """Read the body (sans frontmatter) of an existing findings file, or return empty string."""
    slug = f"{owner}_{repo}"
    filepath = FINDINGS_DIR / f"{slug}.md"
    if not filepath.exists():
        return ""
    content = filepath.read_text().strip()
    return _FRONTMATTER_RE.sub("", content).strip()


CONSOLIDATION_PROMPT = """\
You are a senior engineering lead maintaining a repository's review rules for {owner}/{repo}. \
You have two sets of findings: EXISTING rules from prior ingestion runs, and NEW rules just distilled \
from recent review comments. Your job is to produce a single, consolidated set of rules.

Instructions:
1. Merge NEW rules into EXISTING, deduplicating where both describe the same underlying concern.
2. When a NEW rule overlaps with an EXISTING rule, keep the more specific or better-evidenced version. \
   If the NEW rule adds a distinct example, append it to the existing rule's examples.
3. Preserve the category groupings: Security, Correctness, Performance, Observability, Design, \
   Complexity, Readability, Patterns, Tests, Documentation, Accessibility, CI/CD. Omit empty categories.
4. Number rules sequentially within the entire document (not per category).
5. Omit one-off nitpicks that reflect personal style rather than correctness, security, or reliability.
6. Output ONLY the consolidated rules. No preamble, no summary, no explanation.

--- EXISTING RULES ---
{existing}

--- NEW RULES ---
{new}
"""


async def _consolidate_findings_async(
    owner: str, repo: str, existing: str, new: str, model: str = DEFAULT_MODEL, workdir: str = ".",
) -> str:
    """Merge new distilled findings with existing findings via an LLM consolidation pass."""
    prompt = CONSOLIDATION_PROMPT.format(owner=owner, repo=repo, existing=existing, new=new)
    return await run_cursor_agent(prompt, model=model, workdir=workdir, read_only=True)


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


async def _run_ingestion_async(
    usernames: list[str],
    repos: list[str] | None = None,
    since: str | None = None,
    model: str = DEFAULT_MODEL,
    incremental: bool = False,
) -> None:
    """Main ingestion pipeline: fetch in parallel, distill concurrently, write.

    When *incremental* is True, each repo's existing findings file is checked for a
    ``generated`` timestamp. That timestamp is used as the ``--since`` cutoff so only
    newer comments are fetched. After distillation, new findings are consolidated
    with the existing ones rather than overwriting them.
    """
    if repos:
        print(f"Verifying access to {len(repos)} repository(ies) ...", flush=True)
        _check_repo_access(repos)

    # In incremental mode with explicit repos, resolve per-repo since dates.
    per_repo_since: dict[str, str | None] = {}
    if incremental and repos:
        for repo_slug in repos:
            owner, repo = repo_slug.split("/", 1)
            existing_date = _read_findings_generated_date(owner, repo)
            per_repo_since[repo_slug] = existing_date or since
            if existing_date:
                print(f"  {repo_slug}: incremental since {existing_date}", flush=True)

    # Fetch comments -- in incremental mode with per-repo dates, fetch each repo individually.
    if incremental and per_repo_since:
        comments_by_repo: dict[str, list[dict]] = {}
        for repo_slug, repo_since in per_repo_since.items():
            batch = fetch_review_comments(usernames, repos=[repo_slug], since=repo_since)
            comments_by_repo.update(batch)
    else:
        print(f"Fetching review comments by {', '.join(usernames)} ...", flush=True)
        comments_by_repo = fetch_review_comments(usernames, repos=repos, since=since)

    if not comments_by_repo:
        print("No review comments found.", file=sys.stderr)
        return

    for repo_slug, comments in comments_by_repo.items():
        print(f"  {repo_slug}: {len(comments)} comments found", flush=True)

    print(f"Distilling {len(comments_by_repo)} repo(s) concurrently ...", flush=True)
    tasks = []
    repo_slugs = []
    for repo_slug, comments in comments_by_repo.items():
        owner, repo = repo_slug.split("/", 1)
        tasks.append(_distill_comments_async(owner, repo, comments, model=model))
        repo_slugs.append(repo_slug)

    results = await asyncio.gather(*tasks)

    for repo_slug, distilled in zip(repo_slugs, results):
        owner, repo = repo_slug.split("/", 1)

        if incremental:
            existing = _read_existing_findings(owner, repo)
            if existing:
                print(f"  {repo_slug}: consolidating with existing findings ...", flush=True)
                distilled = await _consolidate_findings_async(owner, repo, existing, distilled, model=model)

        filepath = write_findings_file(owner, repo, distilled)
        print(f"  Wrote {filepath}", flush=True)

    print("Ingestion complete.", flush=True)


def run_ingestion(
    usernames: list[str],
    repos: list[str] | None = None,
    since: str | None = None,
    model: str = DEFAULT_MODEL,
    incremental: bool = False,
) -> None:
    """Synchronous entry point for the ingestion pipeline."""
    asyncio.run(_run_ingestion_async(usernames, repos=repos, since=since, model=model, incremental=incremental))


def main():
    parser = argparse.ArgumentParser(prog="ingest", description="Fetch and distill GitHub PR review comments into per-repo findings.")
    parser.add_argument("usernames", nargs="+", help="GitHub username(s) of the reviewer(s)")
    parser.add_argument("--repos", nargs="+", metavar="OWNER/REPO", help="Limit to specific repositories (default: auto-discover)")
    parser.add_argument("--since", help="Only include comments after this date (ISO 8601, e.g. 2024-01-01)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"cursor-agent model for distillation (default: {DEFAULT_MODEL})")
    parser.add_argument("--incremental", action="store_true",
                        help="Fetch only comments newer than the last ingestion and merge with existing findings")
    args = parser.parse_args()

    if args.repos:
        for r in args.repos:
            if "/" not in r:
                parser.error(f"Repository must be in owner/repo format: {r}")

    try:
        run_ingestion(args.usernames, repos=args.repos, since=args.since, model=args.model, incremental=args.incremental)
    except (RuntimeError, CursorAgentError, RepoAccessError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
