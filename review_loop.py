"""LangGraph-based iterative code review loop using cursor-agent CLI.

Fans out three concurrent reviewers (GPT 5.6 Sol, Gemini 3.1 Pro, Claude
Sonnet 5), judges and validates findings with Claude Opus 5, then
applies fixes with GPT 5.3 Codex High.  Loops until no Critical or Major
issues remain or MAX_ITERATIONS implementer passes are exhausted, then
runs a final validation review pass.
"""

import argparse
import asyncio
import hashlib
import operator
import os
import re
import shutil
import subprocess
import sys
import uuid
from enum import Enum
from pathlib import Path
from typing import Annotated, TypedDict

import requests
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END


# --- Constants ---

MAX_ITERATIONS = 8
REVIEW_DIR_NAME = ".code-review"
FINAL_VALIDATION_PREFIX = "final_validation"
BUNDLED_REVIEW_PROMPT = Path(__file__).parent / "prompts" / "code-review.md"
FINDINGS_DIR = Path(__file__).parent / "prompts" / "findings"
CODE_REVIEW_RULE = Path.home() / ".cursor/commands/code-review.md"
AGENT_TIMEOUT = 1800
CURSOR_AGENT_MAX_RETRIES = 3
UNBLOCKED_API_BASE = "https://getunblocked.com/api/v1"
UNBLOCKED_POLL_TIMEOUT = 600
UNBLOCKED_POLL_INITIAL = 1
UNBLOCKED_POLL_MAX_INTERVAL = 30

REVIEWER_MODELS = [
    ("gpt-5.6-sol-xhigh", "review_gpt5_codex.md"),
    ("gemini-3.1-pro", "review_gemini.md"),
    ("claude-sonnet-5-thinking-high", "review_claude_sonnet.md"),
]
JUDGE_MODEL = "claude-opus-5-thinking-high"
IMPLEMENTER_MODEL = "gpt-5.3-codex-high"


# --- Types ---


class CursorAgentError(RuntimeError):
    """Raised when cursor-agent fails (not found, timeout, non-zero exit)."""


class DiffScope(str, Enum):
    UNSTAGED = "unstaged"
    STAGED = "staged"
    BRANCH = "branch"
    FULL = "full"


class ReviewState(TypedDict):
    iteration: int
    review_passes_completed: int
    review_files: Annotated[list[str], operator.add]
    resolved_issues: Annotated[list[str], operator.add]
    combined_report: str
    has_critical_or_major: bool
    ran_final_validation: bool
    workdir: str
    diff_scope: DiffScope
    branch: str
    base_branch: str
    skip_unblocked: bool
    unblocked_context: str


# --- Helpers ---


def _clean_llm_scratch_files(workdir: str) -> None:
    """Remove scratch files that cursor-agent may create in the working directory root."""
    workdir_path = Path(workdir)
    for pattern in ("review*.md", "code_review*.md"):
        for f in workdir_path.glob(pattern):
            if f.is_file():
                f.unlink()


def load_code_review_rule() -> str:
    if BUNDLED_REVIEW_PROMPT.exists():
        return BUNDLED_REVIEW_PROMPT.read_text().strip()
    if CODE_REVIEW_RULE.exists():
        return CODE_REVIEW_RULE.read_text().strip()
    return ""


_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", re.DOTALL)


def _repo_slug_from_remote(workdir: str) -> str:
    """Extract 'owner_repo' slug from the git origin remote URL, or return '' on failure."""
    result = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=workdir, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return ""
    url = result.stdout.strip()
    # SSH: git@github.com:owner/repo.git  HTTPS: https://github.com/owner/repo.git
    url = url.removesuffix(".git")
    if ":" in url and "@" in url:
        path = url.rsplit(":", 1)[-1]
    else:
        path = "/".join(url.split("/")[-2:])
    parts = path.split("/")
    if len(parts) < 2:
        return ""
    return f"{parts[-2]}/{parts[-1]}"


def load_findings_for_repo(workdir: str) -> str:
    """Load the distilled findings file for the current repository, if one exists."""
    slug = _repo_slug_from_remote(workdir)
    if not slug:
        return ""
    findings_file = FINDINGS_DIR / f"{slug.replace('/', '_')}.md"
    if not findings_file.exists():
        return ""
    content = findings_file.read_text().strip()
    # Strip YAML frontmatter if present.
    content = _FRONTMATTER_RE.sub("", content).strip()
    return content


async def fetch_unblocked_context(repo_slug: str, changed_files: list[str], branch: str = "") -> str:
    """Ask the Unblocked Answers API for organizational context relevant to a code review.

    Returns the answer text (Markdown) on success, or an empty string if the token is
    not configured, the API is unreachable, or the answer does not complete in time.
    """
    token = os.environ.get("UNBLOCKED_API_TOKEN", "")
    if not token:
        print("WARNING: UNBLOCKED_API_TOKEN is not set, skipping Unblocked context enrichment.", file=sys.stderr)
        return ""

    question_id = str(uuid.uuid4())
    file_list = "\n".join(changed_files[:50])
    branch_section = ""
    if branch:
        branch_section = (
            f"\nThe current branch is `{branch}`. Use this to identify any related "
            "Jira tickets, Confluence documents, or design discussions.\n\n"
        )
    question = (
        f"For the repository {repo_slug} and the following changed files:\n"
        f"{file_list}\n"
        f"{branch_section}\n"
        "Surface context that a diff-based code review would miss:\n"
        "- Team standards or conventions documented in Confluence or wikis\n"
        "- Relevant past PR discussions, reviewer feedback, or decisions\n"
        "- Related Slack or Teams threads about these modules or patterns\n"
        "- Known issues, tickets, or constraints from Jira or Linear\n"
        "- Architectural decisions or design rationale from any source\n\n"
        "Focus on what reviewers need to know that is NOT visible in the diff itself."
    )

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    url = f"{UNBLOCKED_API_BASE}/answers/{question_id}"

    try:
        resp = await asyncio.to_thread(requests.put, url, json={"question": question}, headers=headers, timeout=15)
        if resp.status_code != 204:
            print(f"WARNING: Unblocked API PUT returned {resp.status_code}, skipping context enrichment.", file=sys.stderr)
            return ""
    except Exception as exc:
        print(f"WARNING: Unblocked API request failed ({exc}), skipping context enrichment.", file=sys.stderr)
        return ""

    print(f"Polling Unblocked API for organizational context (timeout {UNBLOCKED_POLL_TIMEOUT}s) ...", file=sys.stderr)
    elapsed = 0.0
    delay = UNBLOCKED_POLL_INITIAL
    while elapsed < UNBLOCKED_POLL_TIMEOUT:
        await asyncio.sleep(delay)
        elapsed += delay
        try:
            resp = await asyncio.to_thread(requests.get, url, headers=headers, timeout=15)
            if resp.status_code != 200:
                delay = min(delay * 2, UNBLOCKED_POLL_MAX_INTERVAL)
                continue
            data = resp.json()
            if data.get("state") == "complete":
                answer = data.get("answer", "")
                refs = data.get("references", [])
                ref_lines = "\n".join(f"- {r['htmlUrl']}" for r in refs if r.get("htmlUrl"))
                if ref_lines:
                    answer += f"\n\nReferences:\n{ref_lines}"
                return answer
        except Exception:
            pass
        delay = min(delay * 2, UNBLOCKED_POLL_MAX_INTERVAL)

    print("WARNING: Unblocked API answer did not complete in time, skipping context enrichment.", file=sys.stderr)
    return ""


def _resolve_branch_ref(name: str, workdir: str, head_branch: str = "") -> str:
    """Resolve a branch name to a git ref, preferring local when HEAD is on it."""
    remote_ref = f"origin/{name}"
    local_exists = subprocess.run(
        ["git", "rev-parse", "--verify", name],
        cwd=workdir, capture_output=True,
    ).returncode == 0
    remote_exists = subprocess.run(
        ["git", "rev-parse", "--verify", remote_ref],
        cwd=workdir, capture_output=True,
    ).returncode == 0
    # Prefer local ref when HEAD is on this branch so unpushed commits are included.
    if head_branch == name and local_exists:
        return name
    if remote_exists:
        return remote_ref
    if local_exists:
        return name
    raise RuntimeError(f"Neither '{remote_ref}' nor '{name}' exists as a valid git ref")


_empty_tree_cache: dict[str, str] = {}


def _get_empty_tree_sha(workdir: str) -> str:
    """Compute the empty tree hash for the repo. Works with both SHA-1 and SHA-256 object formats."""
    resolved = str(Path(workdir).resolve())
    if resolved in _empty_tree_cache:
        return _empty_tree_cache[resolved]
    result = subprocess.run(
        ["git", "hash-object", "-t", "tree", "--stdin"],
        cwd=workdir, capture_output=True, text=True, input="",
    )
    if result.returncode != 0:
        raise RuntimeError(f"git hash-object failed (exit {result.returncode}): {result.stderr.strip()}")
    sha = result.stdout.strip()
    _empty_tree_cache[resolved] = sha
    return sha


def get_diff(workdir: str, scope: DiffScope, branch: str = "", base_branch: str = "main", iteration: int = 0) -> str:
    match scope:
        case DiffScope.UNSTAGED:
            cmd = ["git", "diff"]
        case DiffScope.STAGED:
            has_head = subprocess.run(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=workdir, capture_output=True,
            ).returncode == 0
            if iteration > 0 and has_head:
                # Single well-formed diff covering both staged and unstaged changes.
                cmd = ["git", "diff", "HEAD"]
            elif iteration > 0 and not has_head:
                # No commits yet but implementer may have made unstaged fixes.
                # Diff the empty tree against the working tree so everything is visible.
                cmd = ["git", "diff", _get_empty_tree_sha(workdir)]
            else:
                # First iteration: diff index against empty tree.
                cmd = ["git", "diff", "--cached"]
        case DiffScope.BRANCH:
            if not branch:
                raise ValueError("branch must not be empty when scope is 'branch'")
            # Fetch latest refs so local branch pointers are not stale.
            fetch_result = subprocess.run(
                ["git", "fetch", "origin"],
                cwd=workdir, capture_output=True, text=True,
            )
            if fetch_result.returncode != 0:
                print(
                    f"WARNING: git fetch origin failed (exit {fetch_result.returncode}): "
                    f"{fetch_result.stderr.strip()}. Proceeding with local refs.",
                    file=sys.stderr,
                )
            # Warn when HEAD is on a different branch than the one being reviewed.
            head_ref = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=workdir, capture_output=True, text=True,
            )
            if head_ref.returncode == 0 and head_ref.stdout.strip() != branch:
                raise RuntimeError(
                    f"HEAD is on '{head_ref.stdout.strip()}', not '{branch}'. "
                    f"Checkout '{branch}' before running with scope=branch, "
                    f"otherwise the implementer cannot apply fixes to the correct branch."
                )
            head_branch_name = head_ref.stdout.strip() if head_ref.returncode == 0 else ""
            resolved_base = _resolve_branch_ref(base_branch, workdir, head_branch=head_branch_name)
            resolved_branch = _resolve_branch_ref(branch, workdir, head_branch=head_branch_name)
            merge_base_result = subprocess.run(
                ["git", "merge-base", resolved_base, resolved_branch],
                cwd=workdir, capture_output=True, text=True,
            )
            if merge_base_result.returncode != 0:
                raise RuntimeError(
                    f"git merge-base failed (exit {merge_base_result.returncode}): "
                    f"{merge_base_result.stderr.strip()}"
                )
            merge_base = merge_base_result.stdout.strip()
            if iteration > 0:
                # Diff merge-base against working tree so all implementer fixes are visible,
                # including fixes to files outside the original branch diff.
                cmd = ["git", "diff", merge_base]
            else:
                cmd = ["git", "diff", merge_base, resolved_branch]
        case DiffScope.FULL:
            # Diff empty tree against working tree to review everything (committed + staged + unstaged).
            cmd = ["git", "diff", _get_empty_tree_sha(workdir)]

    # Record intent-to-add for untracked files so they appear in git diff, then reset afterward.
    # For unstaged scope this runs on all iterations (including 0) so untracked files are reviewed.
    # For other scopes this only runs on iteration > 0 (to capture implementer-created files).
    intent_to_add_files: list[str] = []
    if scope == DiffScope.UNSTAGED or iteration > 0:
        ls_new = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"],
            cwd=workdir, capture_output=True, text=True,
        )
        intent_to_add_files = [f for f in ls_new.stdout.split("\0") if f and not f.endswith("/")]
        for f in intent_to_add_files:
            add_result = subprocess.run(["git", "add", "-N", "--", f], cwd=workdir, capture_output=True, text=True)
            if add_result.returncode != 0:
                raise RuntimeError(
                    f"git add -N failed for '{f}' (exit {add_result.returncode}): {add_result.stderr.strip()}"
                )

    # Bypass external diff drivers (e.g. difftastic) to ensure standard unified diff format.
    cmd.insert(2, "--no-ext-diff")

    try:
        result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"git diff failed (exit {result.returncode}): {result.stderr.strip()}")
        diff = result.stdout.strip()
    finally:
        for f in intent_to_add_files:
            reset_result = subprocess.run(["git", "reset", "--", f], cwd=workdir, capture_output=True, text=True)
            if reset_result.returncode != 0:
                print(
                    f"WARNING: git reset failed for '{f}' (exit {reset_result.returncode}): "
                    f"{reset_result.stderr.strip()}. Index may contain stale intent-to-add entries.",
                    file=sys.stderr,
                )

    if not diff:
        # On later iterations an empty diff means the implementer resolved everything.
        if iteration > 0:
            return ""
        match scope:
            case DiffScope.UNSTAGED:
                hint = "No unstaged changes found. Stage files with `git add` and use `review-loop . staged`, or commit them first."
            case DiffScope.STAGED:
                hint = "No staged changes found. Stage files with `git add` first."
            case DiffScope.BRANCH:
                hint = f"No diff between {base_branch} and {branch}. Verify both branches exist and have diverged."
            case DiffScope.FULL:
                hint = "No committed files found. Commit files first, or use `staged` scope."
        raise ValueError(hint)

    return diff


async def run_cursor_agent(prompt: str, model: str, workdir: str, read_only: bool = False) -> str:
    args = ["cursor-agent", "--print", "--output-format", "text", "--model", model]
    if read_only:
        args.extend(["--mode", "ask"])
    else:
        args.append("--force")
    for attempt in range(1, CURSOR_AGENT_MAX_RETRIES + 1):
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=workdir,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError:
            raise CursorAgentError("cursor-agent not found on PATH -- install the Cursor CLI")
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input=prompt.encode()), timeout=AGENT_TIMEOUT
            )
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise CursorAgentError("cursor-agent timed out")
        except asyncio.CancelledError:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            raise
        if proc.returncode != 0:
            err_detail = stderr.decode().strip() if stderr else "no stderr output"
            is_cli_config_rename_error = (
                "ENOENT" in err_detail
                and "cli-config.json.tmp" in err_detail
                and "cli-config.json" in err_detail
            )
            if is_cli_config_rename_error and attempt < CURSOR_AGENT_MAX_RETRIES:
                # Cursor CLI config writes can race across concurrent processes.
                await asyncio.sleep(0.2 * attempt)
                continue
            raise CursorAgentError(f"cursor-agent exited with code {proc.returncode}: {err_detail}")
        output = stdout.decode().strip()
        if not output:
            err_detail = stderr.decode().strip() if stderr else "no stderr output"
            raise CursorAgentError(f"cursor-agent produced empty output (exit 0): {err_detail}")
        return output

    raise CursorAgentError("cursor-agent failed after retry attempts")


_NONE_RE = re.compile(r"^(?:none\.?|n/a)$", re.IGNORECASE)
_HLINE_RE = re.compile(r"^-{2,}$")
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)]) ")
# Fallback patterns for when the LLM ignores #### header instructions.
# Pattern A: "3 Major issues", "**1 Critical issue found:**", "2 validated Major issues".
_ISSUE_COUNT_RE = re.compile(
    r"(?:^|\*\*)\s*(\d+)\s+(?:\w+\s+)?(?:critical|major)\b", re.IGNORECASE | re.MULTILINE
)
# Pattern B: "Major (2 validated):", "**Critical (1 found):**".
_KEYWORD_COUNT_RE = re.compile(
    r"(?:critical|major)\s*\(\s*(\d+)\s+", re.IGNORECASE
)


def _parse_critical_major_lines(report_text: str) -> tuple[bool, list[str]]:
    """Parse Critical/Major issue lines from a combined report, with fallback for non-standard formats.

    Returns (found_issues, issue_lines) where found_issues is True when real issues exist
    and issue_lines contains the raw text of each issue line.
    """
    # Primary: split on #### headers and collect Critical/Major body lines.
    sections = re.split(r"^####\s+", report_text, flags=re.MULTILINE)
    found_header = False
    issue_lines: list[str] = []
    for section in sections:
        lines = section.strip().splitlines()
        if not lines:
            continue
        header = re.sub(r"\s*\(validated\)\s*$", "", lines[0].strip(), flags=re.IGNORECASE)
        header = re.sub(r"[*_`]", "", header).lower()
        if header not in ("critical", "major"):
            continue
        found_header = True
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped:
                continue
            # Only list items count as issues in Critical/Major sections. Prose rationale is ignored.
            if not _LIST_PREFIX_RE.match(stripped):
                continue
            stripped_clean = _LIST_PREFIX_RE.sub("", stripped).strip()
            stripped_clean = re.sub(r"[*_`]", "", stripped_clean).strip()
            if stripped_clean and not _NONE_RE.match(stripped_clean) and not _HLINE_RE.match(stripped_clean):
                issue_lines.append(stripped)

    if found_header:
        return bool(issue_lines), issue_lines

    # Fallback: if the LLM did not use #### headers, scan for count patterns in any format.
    for pattern in (_ISSUE_COUNT_RE, _KEYWORD_COUNT_RE):
        for match in pattern.finditer(report_text):
            count = int(match.group(1))
            if count > 0:
                # Cannot reliably extract individual lines from non-standard format;
                # return the full report as context so the judge has something to reference.
                return True, [report_text.strip()]

    return False, []


def has_critical_or_major_issues(report_text: str) -> bool:
    found, _ = _parse_critical_major_lines(report_text)
    return found


def _extract_resolved_summary(report_text: str, iteration: int) -> str:
    """Extract Critical/Major issue text from a combined report for the resolved_issues log."""
    found, issue_lines = _parse_critical_major_lines(report_text)
    if not found or not issue_lines:
        return ""
    return f"Iteration {iteration} resolved:\n" + "\n".join(issue_lines)


# --- Nodes ---


async def _fan_out_reviewers(
    diff: str,
    rule_content: str,
    workdir: str,
    review_dir: Path,
    file_prefix: str,
    context_label: str,
    findings_content: str = "",
    unblocked_context: str = "",
) -> list[str]:
    """Fan out review prompts to all REVIEWER_MODELS and return paths of successful reviews."""

    findings_section = ""
    if findings_content:
        findings_section = f"""
--- KNOWN ANTI-PATTERNS (from past reviews) ---
These are recurring issues from past reviews of this repository. Treat them as your highest-priority checklist -- check every applicable pattern BEFORE evaluating the generic criteria. Flag any match in the Security, Correctness, or Performance categories as at least Major severity. Flag matches in all other categories as at least Minor severity. Escalate further if the impact warrants it.

{findings_content}
--- END KNOWN ANTI-PATTERNS ---

"""

    unblocked_section = ""
    if unblocked_context:
        unblocked_section = f"""
--- ORGANIZATIONAL CONTEXT (via Unblocked) ---
Treat this as authoritative team-specific guidance across all review criteria.
Flag deviations from documented team standards or conventions as at least Minor severity.

{unblocked_context}
--- END ORGANIZATIONAL CONTEXT ---

"""

    # Save injected context sections as a debug artifact.
    if findings_section or unblocked_section:
        context_path = review_dir / f"{file_prefix}context.md"
        context_path.write_text(f"{findings_section}{unblocked_section}".strip() + "\n")

    async def review_with_model(model: str, filename: str) -> str | None:
        prompt = f"""{rule_content}

You are performing a {context_label} code review. Review the following working tree diff.
Respond with Markdown containing exactly these four sections (do not create any files):

#### Critical

#### Major

#### Minor

#### Enhancement

If a section has no items, write "None" under it. Be specific and actionable.
{findings_section}{unblocked_section}
--- DIFF ---
{diff}"""
        output_path = review_dir / f"{file_prefix}{filename}"
        try:
            result = await run_cursor_agent(prompt, model=model, workdir=workdir, read_only=True)
        except CursorAgentError as exc:
            print(f"WARNING: Reviewer {model} failed ({context_label}): {exc}", file=sys.stderr)
            return None
        output_path.write_text(result)
        return str(output_path)

    tasks = [asyncio.create_task(review_with_model(model, filename)) for model, filename in REVIEWER_MODELS]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


async def _judge_reviews(
    review_paths: list[str],
    workdir: str,
    review_dir: Path,
    output_filename: str,
    context_label: str,
    diff: str = "",
    review_passes_completed: int = 0,
    resolved_issues: list[str] | None = None,
) -> dict:
    """Read review files, call the judge model, and return state updates."""
    review_texts = []
    for p in (Path(s) for s in review_paths):
        if not p.exists():
            raise RuntimeError(f"Review file missing on disk: {p}")
        content = p.read_text()
        if not content.strip():
            raise RuntimeError(f"Review file is empty: {p}")
        review_texts.append(f"### Review from {p.name}\n{content}")

    combined_input = "\n\n---\n\n".join(review_texts)

    resolved_section = ""
    if resolved_issues:
        resolved_text = "\n\n".join(resolved_issues)
        resolved_section = f"""
7. The following issues were raised and fixed in prior iterations. Do NOT re-raise them or suggest
   reverting the fix unless the fix itself introduced a new, distinct bug. If a reviewer raises an
   issue that was already resolved, dismiss it with a reference to the prior resolution.

--- PREVIOUSLY RESOLVED ISSUES ---
{resolved_text}
"""

    diff_section = ""
    if diff:
        diff_section = f"""
--- DIFF UNDER REVIEW ---
{diff}
--- END DIFF ---

"""

    prompt = f"""You are a senior engineer acting as the JUDGE for three independent code reviews{' (' + context_label + ')' if context_label else ''}.

IMPORTANT: You MUST NOT create, edit, or delete any files. You MUST NOT run shell commands that modify the
repository. You have full access to tools for READING files and SEARCHING the web -- use them to verify claims.

Your tasks:

1. Identify the core purpose of the branch from the diff -- the primary resource, feature, or integration the
   branch exists to introduce. State it in one sentence at the top of your report as "**Branch intent:**".
2. For each Critical and Major issue raised by any reviewer, VERIFY the factual claims before accepting them:
   a. If a finding asserts behavior of an external system (Terraform provider, AWS API, library, framework),
      use web search to confirm the claim against official documentation. Do not accept provider/API behavior
      claims at face value.
   b. If a finding references specific code (e.g., "line 42 does X"), read the actual file to confirm.
   c. If a finding's premise is factually incorrect, dismiss it with the evidence you found.
3. Flag single-source findings: if a Critical or Major issue was raised by only one of the three reviewers,
   state which reviewer raised it and provide explicit justification for why you believe it is valid despite
   the other reviewers not flagging it. A single-source finding requires stronger evidence than a consensus finding.
4. Apply the Advisory gate: if a finding's only recommended fix is to remove or replace the component that is the
   branch's core purpose (identified in step 1), reclassify it as an Advisory item under Enhancement. A finding
   qualifies as Critical or Major only if it is actionable within the current approach -- i.e., the fix improves
   or hardens the existing implementation rather than abandoning it.
5. Before finalizing, verify that your Dismissed section does not contradict your Validated section. If you dismiss
   a finding because premise X is true, confirm that no validated finding depends on premise X being false.
6. Produce a single consolidated Markdown report using EXACTLY these section headers (do not rephrase or reformat them):

#### Critical (validated)

#### Major (validated)

#### Minor (consolidated)

#### Enhancement (consolidated)

#### Dismissed (issues you rejected and why)

7. Under Critical and Major, only include issues you have validated as real AND actionable within the branch's
   current approach. Each issue MUST be a bulleted list item starting with "- ".
   If there are no validated issues for a section, write ONLY the word "None" on the line immediately after the
   header. Do NOT add explanations, rationale, or reclassification notes under Critical or Major -- put those
   under Dismissed instead.
8. Do NOT use any other heading format. Every section MUST start with #### followed by the exact text shown above.
{resolved_section}
{diff_section}--- REVIEWS ---
{combined_input}"""

    result = await run_cursor_agent(prompt, model=JUDGE_MODEL, workdir=workdir, read_only=False)

    # Reformat if the judge ignored the #### header instructions.
    if not re.search(r"^####\s+", result, flags=re.MULTILINE):
        reformat_prompt = f"""Reformat the code review report below into the EXACT Markdown structure shown.
Do NOT summarize, explain, or describe what you are doing.
Do NOT write to any file.
Your entire response must be ONLY the reformatted Markdown text, starting with #### Critical (validated).

#### Critical (validated)

#### Major (validated)

#### Minor (consolidated)

#### Enhancement (consolidated)

#### Dismissed (issues you rejected and why)

If a section has no items, write "None" on the line after the header.
Preserve all content, judgments, and details from the original report.

--- RAW REPORT ---
{result}"""
        result = await run_cursor_agent(reformat_prompt, model=JUDGE_MODEL, workdir=workdir, read_only=True)

    if not re.search(r"^####\s+", result, flags=re.MULTILINE):
        print(
            "WARNING: Judge report still lacks #### headers after reformatting. "
            "Severity detection may be unreliable for this iteration.",
            file=sys.stderr,
        )

    output_path = review_dir / output_filename
    output_path.write_text(result)

    return {
        "combined_report": result,
        "has_critical_or_major": has_critical_or_major_issues(result),
        "review_passes_completed": review_passes_completed + 1,
    }


async def fetch_context(state: ReviewState) -> dict:
    """Fetch Unblocked organizational context once, before the review loop begins."""
    if state.get("skip_unblocked"):
        return {"unblocked_context": ""}
    workdir = state["workdir"]
    diff = get_diff(
        workdir=workdir,
        scope=DiffScope(state["diff_scope"]),
        branch=state.get("branch", ""),
        base_branch=state.get("base_branch", "main"),
        iteration=0,
    )
    if not diff:
        return {"unblocked_context": ""}
    repo_slug = _repo_slug_from_remote(workdir)
    changed_files = re.findall(r"^diff --git a/(.+?) b/", diff, re.MULTILINE)
    branch = state.get("branch", "")
    context = await fetch_unblocked_context(repo_slug, changed_files, branch=branch)
    return {"unblocked_context": context}


async def run_reviewers(state: ReviewState) -> dict:
    iteration = state["iteration"]
    workdir = state["workdir"]
    rule_content = load_code_review_rule()
    findings_content = load_findings_for_repo(workdir)

    print(f"[iteration {iteration}] Running reviewers ...", flush=True)

    diff = get_diff(
        workdir=workdir,
        scope=DiffScope(state["diff_scope"]),
        branch=state.get("branch", ""),
        base_branch=state.get("base_branch", "main"),
        iteration=iteration,
    )

    review_dir = Path(workdir) / REVIEW_DIR_NAME
    review_dir.mkdir(exist_ok=True)

    # Empty diff on iteration > 0 means all changes were resolved.
    if not diff:
        clean_report = "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"
        paths: list[str] = []
        for _, filename in REVIEWER_MODELS:
            output_path = review_dir / f"iter{iteration}_{filename}"
            output_path.write_text(clean_report)
            paths.append(str(output_path))
        return {"review_files": paths}

    paths = await _fan_out_reviewers(
        diff=diff,
        rule_content=rule_content,
        workdir=workdir,
        review_dir=review_dir,
        file_prefix=f"iter{iteration}_",
        context_label=f"iteration {iteration}",
        findings_content=findings_content,
        unblocked_context=state.get("unblocked_context", ""),
    )

    if not paths:
        raise RuntimeError(f"All reviewers failed at iteration {iteration}. Cannot proceed.")

    return {"review_files": paths}


async def run_judge(state: ReviewState) -> dict:
    iteration = state["iteration"]
    workdir = state["workdir"]
    review_dir = Path(workdir) / REVIEW_DIR_NAME

    # Read all review files from this iteration only.
    iter_prefix = f"iter{iteration}_"
    current_iter_files = [str(p) for p in (Path(s) for s in state["review_files"]) if p.name.startswith(iter_prefix)]
    if not current_iter_files:
        raise RuntimeError(f"No review files found for iteration {iteration} (prefix '{iter_prefix}')")

    print(f"[iteration {iteration}] Judging reviews ...", flush=True)

    diff = get_diff(
        workdir=workdir,
        scope=DiffScope(state["diff_scope"]),
        branch=state.get("branch", ""),
        base_branch=state.get("base_branch", "main"),
        iteration=iteration,
    )

    result = await _judge_reviews(
        review_paths=current_iter_files,
        workdir=workdir,
        review_dir=review_dir,
        output_filename=f"iter{iteration}_combined.md",
        context_label=f"iteration {iteration}",
        diff=diff,
        review_passes_completed=state["review_passes_completed"],
        resolved_issues=state.get("resolved_issues", []),
    )

    _, issue_lines = _parse_critical_major_lines(result["combined_report"])
    if issue_lines:
        print(f"[iteration {iteration}] Issues to fix:", flush=True)
        for line in issue_lines:
            # Strip leading list markers for a clean single-line summary.
            clean = _LIST_PREFIX_RE.sub("", line.strip()).strip()
            if clean:
                print(f"  {clean}", flush=True)
    else:
        print(f"[iteration {iteration}] No Critical or Major issues found.", flush=True)

    return result


async def run_implementer(state: ReviewState) -> dict:
    workdir = state["workdir"]
    iteration = state["iteration"]
    report = state["combined_report"]

    print(f"[iteration {iteration}] Applying fixes ...", flush=True)

    try:
        diff = get_diff(
            workdir=workdir,
            scope=DiffScope(state["diff_scope"]),
            branch=state.get("branch", ""),
            base_branch=state.get("base_branch", "main"),
            iteration=iteration,
        )
    except (ValueError, RuntimeError) as exc:
        raise RuntimeError(f"Implementer failed to obtain diff at iteration {iteration}: {exc}") from exc

    if not diff:
        return {"iteration": iteration + 1}

    prompt = f"""You are implementing fixes recommended by a code review.

Apply ALL Critical and Major fixes from the report below to the codebase.
Do not modify files unrelated to the listed issues.
Do not commit or stage changes -- leave them as unstaged working tree modifications.

HARD CONSTRAINT: Do NOT remove, replace, or fundamentally alter resources or components that constitute the
primary purpose of the branch's changes. If the diff introduces a new resource, integration, or feature,
that component must remain after your fixes. Your fixes must improve or harden the existing implementation,
not abandon it. If a finding cannot be resolved without removing the core component, leave it unresolved.

--- CURRENT DIFF ---
{diff}

--- CONSOLIDATED REVIEW (iteration {iteration}) ---
{report}"""

    await run_cursor_agent(prompt, model=IMPLEMENTER_MODEL, workdir=workdir)

    # Record what was fixed so the judge can avoid re-raising resolved issues.
    summary = _extract_resolved_summary(report, iteration)
    resolved = [summary] if summary else []

    # Increment iteration counter for the next loop.
    return {"iteration": iteration + 1, "resolved_issues": resolved}


async def run_final_validation(state: ReviewState) -> dict:
    """Final validation pass: reviewers + judge with final_validation_ prefix."""
    print("[final validation] Running final validation pass ...", flush=True)
    iteration = state["iteration"]
    workdir = state["workdir"]
    rule_content = load_code_review_rule()
    findings_content = load_findings_for_repo(workdir)
    review_dir = Path(workdir) / REVIEW_DIR_NAME
    review_dir.mkdir(exist_ok=True)

    diff = get_diff(
        workdir=workdir,
        scope=DiffScope(state["diff_scope"]),
        branch=state.get("branch", ""),
        base_branch=state.get("base_branch", "main"),
        iteration=iteration,
    )

    prefix = FINAL_VALIDATION_PREFIX

    if not diff:
        clean_report = "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"
        for _, filename in REVIEWER_MODELS:
            (review_dir / f"{prefix}_{filename}").write_text(clean_report)
        combined_path = review_dir / f"{prefix}_combined.md"
        combined_path.write_text(clean_report)
        return {
            "combined_report": clean_report,
            "has_critical_or_major": False,
            "ran_final_validation": True,
            "review_passes_completed": state["review_passes_completed"] + 1,
        }

    paths = await _fan_out_reviewers(
        diff=diff,
        rule_content=rule_content,
        workdir=workdir,
        review_dir=review_dir,
        file_prefix=f"{prefix}_",
        context_label="final validation",
        findings_content=findings_content,
        unblocked_context=state.get("unblocked_context", ""),
    )

    if not paths:
        raise RuntimeError("All reviewers failed during final validation. Cannot produce validation report.")

    result = await _judge_reviews(
        review_paths=paths,
        workdir=workdir,
        review_dir=review_dir,
        output_filename=f"{prefix}_combined.md",
        context_label="final validation",
        diff=diff,
        review_passes_completed=state["review_passes_completed"],
        resolved_issues=state.get("resolved_issues", []),
    )
    result["ran_final_validation"] = True
    return result


async def finalize_early(state: ReviewState) -> dict:
    """Rename current iteration's review files to final_validation_* instead of running a new pass."""
    iteration = state["iteration"]
    workdir = state["workdir"]
    review_dir = Path(workdir) / REVIEW_DIR_NAME
    prefix = FINAL_VALIDATION_PREFIX
    iter_prefix = f"iter{iteration}_"

    for _, filename in REVIEWER_MODELS:
        src = review_dir / f"{iter_prefix}{filename}"
        dst = review_dir / f"{prefix}_{filename}"
        if src.exists():
            src.rename(dst)

    combined_src = review_dir / f"{iter_prefix}combined.md"
    combined_dst = review_dir / f"{prefix}_combined.md"
    if combined_src.exists():
        combined_src.rename(combined_dst)

    return {"review_passes_completed": state["review_passes_completed"], "ran_final_validation": False}


def should_implement(state: ReviewState) -> str:
    if not state["has_critical_or_major"]:
        if state["iteration"] < MAX_ITERATIONS:
            return "finalize_early"
        return "final_validation"
    return "implement"


def after_implementer(state: ReviewState) -> str:
    if state["iteration"] < MAX_ITERATIONS:
        return "loop"
    return "final_validation"


def should_continue(state: ReviewState) -> str:
    if state["iteration"] < MAX_ITERATIONS:
        return "loop"
    return "done"


# --- Graph ---


def build_graph() -> StateGraph:
    builder = StateGraph(ReviewState)

    builder.add_node("fetch_context", fetch_context)
    builder.add_node("reviewers", run_reviewers)
    builder.add_node("judge", run_judge)
    builder.add_node("implementer", run_implementer)
    builder.add_node("finalize_early", finalize_early)
    builder.add_node("final_validation", run_final_validation)

    builder.add_edge(START, "fetch_context")
    builder.add_edge("fetch_context", "reviewers")
    builder.add_edge("reviewers", "judge")
    builder.add_conditional_edges(
        "judge",
        should_implement,
        {
            "implement": "implementer",
            "finalize_early": "finalize_early",
            "final_validation": "final_validation",
        }
    )
    builder.add_conditional_edges(
        "implementer",
        after_implementer,
        {
            "loop": "reviewers",
            "final_validation": "final_validation",
        }
    )
    builder.add_edge("finalize_early", END)
    builder.add_edge("final_validation", END)

    return builder.compile(checkpointer=MemorySaver())


# --- Entry point ---


async def run_review_loop(
    workdir: str = ".",
    diff_scope: str = "unstaged",
    branch: str = "",
    base_branch: str = "main",
    clean: bool = True,
    skip_unblocked: bool = False,
) -> None:
    graph = build_graph()
    resolved = str(Path(workdir).resolve())
    path_hash = hashlib.sha256(resolved.encode()).hexdigest()[:12]
    config = {"configurable": {"thread_id": f"review-{path_hash}"}}

    review_dir = Path(resolved) / REVIEW_DIR_NAME
    if clean:
        if review_dir.is_dir():
            shutil.rmtree(review_dir)
        elif review_dir.exists():
            review_dir.unlink()
        _clean_llm_scratch_files(resolved)
    review_dir.mkdir(exist_ok=True)

    final_state = await graph.ainvoke(
        {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": [],
            "resolved_issues": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(Path(workdir).resolve()),
            "diff_scope": diff_scope,
            "branch": branch,
            "base_branch": base_branch,
            "skip_unblocked": skip_unblocked,
            "unblocked_context": "",
        },
        config=config,
    )

    passes = final_state["review_passes_completed"]
    still_open = final_state["has_critical_or_major"]
    workdir_path = Path(final_state["workdir"])
    review_dir = workdir_path / REVIEW_DIR_NAME

    _clean_llm_scratch_files(final_state["workdir"])

    print(f"\nReview loop complete. Review passes completed: {passes}")
    validation_report = review_dir / f"{FINAL_VALIDATION_PREFIX}_combined.md"
    did_validate = final_state.get("ran_final_validation", False)
    if still_open:
        print("WARNING: Critical/Major issues found during final validation.")
        print(f"See: {validation_report}")
    elif did_validate:
        print("No Critical or Major issues remain after final validation.")
        print(f"See: {validation_report}")
    else:
        print("No Critical or Major issues found. Last clean review promoted as final result (no separate validation pass).")
        print(f"See: {validation_report}")
    print(f"Review artifacts: {review_dir}/")
    scope = final_state.get("diff_scope", "unstaged")
    if scope in ("unstaged", "branch"):
        print("Run `git diff HEAD` to inspect all changes.")
    elif scope == "staged":
        print("Run `git diff` to inspect unstaged implementer changes, or `git diff HEAD` if HEAD exists.")
    elif scope == "full":
        print("Run `git diff` to inspect implementer changes.")


def main():
    valid_scopes = [s.value for s in DiffScope]
    parser = argparse.ArgumentParser(prog="review-loop", description="Automated multi-LLM iterative code review.")
    parser.add_argument("workdir", nargs="?", default=".", help="Path to the git repository (default: .)")
    parser.add_argument("scope", nargs="?", default="unstaged", choices=valid_scopes, help="Diff scope (default: unstaged)")
    parser.add_argument("branch", nargs="?", default="", help="Branch name (required when scope=branch)")
    parser.add_argument("base_branch", nargs="?", default="main", help="Base branch for comparison (default: main)")
    parser.add_argument("--no-clean", action="store_true", help="Preserve .code-review/ artifacts from previous runs")
    parser.add_argument("--no-unblocked", action="store_true", help="Skip Unblocked API context enrichment")
    args = parser.parse_args()

    if args.scope == DiffScope.BRANCH and not args.branch:
        parser.error("branch name is required when scope is 'branch'")

    try:
        asyncio.run(run_review_loop(args.workdir, args.scope, args.branch, args.base_branch, clean=not args.no_clean, skip_unblocked=args.no_unblocked))
    except (ValueError, RuntimeError, CursorAgentError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
