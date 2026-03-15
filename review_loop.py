"""LangGraph-based iterative code review loop using cursor-agent CLI.

Fans out three concurrent reviewers (GPT 5.3 Codex, Gemini 3.1 Pro, Claude
Sonnet 4.6), combines and validates findings with Claude Opus 4.6, then
applies fixes with Claude Opus 4.6.  Loops until no Critical or Major
issues remain or MAX_ITERATIONS implementer passes are exhausted, then
runs a final validation review pass.
"""

import argparse
import asyncio
import hashlib
import operator
import re
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import Annotated, TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END


# --- Constants ---

MAX_ITERATIONS = 15
REVIEW_DIR_NAME = ".code-review"
FINAL_VALIDATION_PREFIX = "final_validation"
CODE_REVIEW_RULE = Path.home() / ".cursor/commands/code-review.md"
AGENT_TIMEOUT = 3600

REVIEWER_MODELS = [
    ("gpt-5.3-codex", "review_gpt5_codex.md"),
    ("gemini-3.1-pro", "review_gemini.md"),
    ("sonnet-4.6", "review_claude_sonnet.md"),
]
COMBINER_MODEL = "opus-4.6"
IMPLEMENTER_MODEL = "opus-4.6"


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
    combined_report: str
    has_critical_or_major: bool
    workdir: str
    diff_scope: DiffScope
    branch: str
    base_branch: str


# --- Helpers ---


def load_code_review_rule() -> str:
    if CODE_REVIEW_RULE.exists():
        return CODE_REVIEW_RULE.read_text().strip()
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


def get_diff(workdir: str, scope: DiffScope, branch: str = "", base_branch: str = "main", iteration: int = 0) -> str:
    match scope:
        case DiffScope.UNSTAGED:
            # Warn when untracked files exist, since git diff excludes them.
            ls_result = subprocess.run(
                ["git", "ls-files", "-z", "--others", "--exclude-standard"],
                cwd=workdir, capture_output=True, text=True,
            )
            untracked = [f for f in ls_result.stdout.split("\0") if f]
            if untracked:
                print(
                    f"WARNING: {len(untracked)} untracked file(s) will NOT be included in the review "
                    f"(stage them with `git add` first): {', '.join(untracked)}",
                    file=sys.stderr,
                )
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
                empty_tree = subprocess.run(
                    ["git", "hash-object", "-t", "tree", "/dev/null"],
                    cwd=workdir, capture_output=True, text=True,
                ).stdout.strip()
                cmd = ["git", "diff", empty_tree]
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
                if iteration > 0:
                    # Working-tree diff would include changes from the wrong branch.
                    raise RuntimeError(
                        f"HEAD is on '{head_ref.stdout.strip()}', not '{branch}'. "
                        f"Cannot diff the working tree for a branch that is not checked out."
                    )
                print(
                    f"WARNING: HEAD is on '{head_ref.stdout.strip()}', not '{branch}'. "
                    f"The diff is based on local refs which may be stale -- consider running `git fetch`.",
                    file=sys.stderr,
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
                # Diff merge-base against working tree so unstaged implementer fixes are visible.
                cmd = ["git", "diff", merge_base]
            else:
                cmd = ["git", "diff", merge_base, resolved_branch]
        case DiffScope.FULL:
            # Diff empty tree against working tree to review everything (committed + staged + unstaged).
            empty_tree = subprocess.run(
                ["git", "hash-object", "-t", "tree", "/dev/null"],
                cwd=workdir, capture_output=True, text=True,
            ).stdout.strip()
            cmd = ["git", "diff", empty_tree]

    # Record intent-to-add for untracked files so they appear in git diff, then reset afterward.
    intent_to_add_files: list[str] = []
    if iteration > 0:
        ls_new = subprocess.run(
            ["git", "ls-files", "-z", "--others", "--exclude-standard"],
            cwd=workdir, capture_output=True, text=True,
        )
        intent_to_add_files = [f for f in ls_new.stdout.split("\0") if f]
        for f in intent_to_add_files:
            subprocess.run(["git", "add", "-N", "--", f], cwd=workdir, capture_output=True)

    try:
        result = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"git diff failed (exit {result.returncode}): {result.stderr.strip()}")
        diff = result.stdout.strip()
    finally:
        for f in intent_to_add_files:
            subprocess.run(["git", "reset", "--", f], cwd=workdir, capture_output=True)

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


async def run_cursor_agent(prompt: str, model: str, workdir: str) -> str:
    try:
        proc = await asyncio.create_subprocess_exec(
            "cursor-agent", "--print", "--force",
            "--output-format", "text",
            "--model", model,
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
        raise CursorAgentError(f"cursor-agent exited with code {proc.returncode}: {err_detail}")
    return stdout.decode().strip()


_NONE_RE = re.compile(r"^(?:none\.?|n/a)$", re.IGNORECASE)
_LIST_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)]) ")
# Fallback: matches lines like "3 Major issues", "**1 Critical issue found:**", "2 major issues validated".
_ISSUE_COUNT_RE = re.compile(
    r"(?:^|\*\*)\s*(\d+)\s+(?:critical|major)\s+issue", re.IGNORECASE | re.MULTILINE
)


def has_critical_or_major_issues(report_text: str) -> bool:
    # Primary detection: split on #### headers and check Critical/Major sections.
    sections = re.split(r"^####\s+", report_text, flags=re.MULTILINE)
    found_header = False
    for section in sections:
        lines = section.strip().splitlines()
        if not lines:
            continue
        header = re.sub(r"\s*\(validated\)\s*$", "", lines[0].strip(), flags=re.IGNORECASE)
        header = re.sub(r"[*_`]", "", header).lower()
        if header not in ("critical", "major"):
            continue
        found_header = True
        # Check each non-blank body line individually so that mixed content is handled correctly.
        for line in lines[1:]:
            stripped = line.strip()
            if not stripped:
                continue
            stripped = _LIST_PREFIX_RE.sub("", stripped).strip()
            stripped = re.sub(r"[*_`]", "", stripped).strip()
            if stripped and not _NONE_RE.match(stripped):
                return True

    # Fallback: if the LLM did not use #### headers, scan for "N Critical/Major issue" patterns.
    if not found_header:
        for match in _ISSUE_COUNT_RE.finditer(report_text):
            count = int(match.group(1))
            if count > 0:
                return True

    return False


# --- Nodes ---


async def _fan_out_reviewers(
    diff: str,
    rule_content: str,
    workdir: str,
    review_dir: Path,
    file_prefix: str,
    context_label: str,
) -> list[str]:
    """Fan out review prompts to all REVIEWER_MODELS and return paths of successful reviews."""

    async def review_with_model(model: str, filename: str) -> str | None:
        prompt = f"""{rule_content}

You are performing a {context_label} code review. Review the following working tree diff.
Output a Markdown file with exactly these four sections:

#### Critical

#### Major

#### Minor

#### Enhancement

If a section has no items, write "None" under it. Be specific and actionable.

--- DIFF ---
{diff}"""
        output_path = review_dir / f"{file_prefix}{filename}"
        try:
            result = await run_cursor_agent(prompt, model=model, workdir=workdir)
        except CursorAgentError as exc:
            print(f"WARNING: Reviewer {model} failed ({context_label}): {exc}", file=sys.stderr)
            return None
        output_path.write_text(result)
        return str(output_path)

    tasks = [asyncio.create_task(review_with_model(model, filename)) for model, filename in REVIEWER_MODELS]
    results = await asyncio.gather(*tasks)
    return [r for r in results if r is not None]


async def _combine_reviews(
    review_paths: list[str],
    workdir: str,
    review_dir: Path,
    output_filename: str,
    context_label: str,
    review_passes_completed: int,
) -> dict:
    """Read review files, call the combiner model, and return state updates."""
    review_texts = []
    for p in (Path(s) for s in review_paths):
        if not p.exists():
            raise RuntimeError(f"Review file missing on disk: {p}")
        content = p.read_text()
        if not content.strip():
            raise RuntimeError(f"Review file is empty: {p}")
        review_texts.append(f"### Review from {p.name}\n{content}")

    combined_input = "\n\n---\n\n".join(review_texts)

    prompt = f"""You are a senior engineer consolidating three independent code reviews{' for a ' + context_label + ' pass' if context_label else ''}.

Your tasks:

1. For each Critical and Major issue raised by any reviewer, judge whether it is valid, a false positive, or a duplicate.
2. Produce a single consolidated Markdown report using EXACTLY these section headers (do not rephrase or reformat them):

#### Critical (validated)

#### Major (validated)

#### Minor (consolidated)

#### Enhancement (consolidated)

#### Dismissed (issues you rejected and why)

3. Under Critical and Major, only include issues you have validated as real.
   If there are none, write "None" on the line immediately after the header.
4. Do NOT use any other heading format. Every section MUST start with #### followed by the exact text shown above.

--- REVIEWS ---
{combined_input}"""

    result = await run_cursor_agent(prompt, model=COMBINER_MODEL, workdir=workdir)
    output_path = review_dir / output_filename
    output_path.write_text(result)

    return {
        "combined_report": result,
        "has_critical_or_major": has_critical_or_major_issues(result),
        "review_passes_completed": review_passes_completed + 1,
    }


async def run_reviewers(state: ReviewState) -> dict:
    iteration = state["iteration"]
    workdir = state["workdir"]
    rule_content = load_code_review_rule()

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
    )

    if not paths:
        raise RuntimeError(f"All reviewers failed at iteration {iteration}. Cannot proceed.")

    return {"review_files": paths}


async def run_combiner(state: ReviewState) -> dict:
    iteration = state["iteration"]
    workdir = state["workdir"]
    review_dir = Path(workdir) / REVIEW_DIR_NAME

    # Read all review files from this iteration only.
    iter_prefix = f"iter{iteration}_"
    current_iter_files = [str(p) for p in (Path(s) for s in state["review_files"]) if p.name.startswith(iter_prefix)]
    if not current_iter_files:
        raise RuntimeError(f"No review files found for iteration {iteration} (prefix '{iter_prefix}')")

    return await _combine_reviews(
        review_paths=current_iter_files,
        workdir=workdir,
        review_dir=review_dir,
        output_filename=f"iter{iteration}_combined.md",
        context_label=f"iteration {iteration}",
        review_passes_completed=state["review_passes_completed"],
    )


async def run_implementer(state: ReviewState) -> dict:
    workdir = state["workdir"]
    iteration = state["iteration"]
    report = state["combined_report"]

    diff = get_diff(
        workdir=workdir,
        scope=DiffScope(state["diff_scope"]),
        branch=state.get("branch", ""),
        base_branch=state.get("base_branch", "main"),
        iteration=iteration,
    )

    prompt = f"""You are implementing fixes recommended by a code review.

Apply ALL Critical and Major fixes from the report below to the codebase.
Do not modify files unrelated to the listed issues.
Do not commit or stage changes -- leave them as unstaged working tree modifications.

--- CURRENT DIFF ---
{diff}

--- CONSOLIDATED REVIEW (iteration {iteration}) ---
{report}"""

    await run_cursor_agent(prompt, model=IMPLEMENTER_MODEL, workdir=workdir)

    # Increment iteration counter for the next loop.
    return {"iteration": iteration + 1}


async def run_final_validation(state: ReviewState) -> dict:
    """Final validation pass: reviewers + combiner with final_validation_ prefix."""
    iteration = state["iteration"]
    workdir = state["workdir"]
    rule_content = load_code_review_rule()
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
            "review_passes_completed": state["review_passes_completed"] + 1,
        }

    paths = await _fan_out_reviewers(
        diff=diff,
        rule_content=rule_content,
        workdir=workdir,
        review_dir=review_dir,
        file_prefix=f"{prefix}_",
        context_label="final validation",
    )

    if not paths:
        raise RuntimeError("All reviewers failed during final validation. Cannot produce validation report.")

    return await _combine_reviews(
        review_paths=paths,
        workdir=workdir,
        review_dir=review_dir,
        output_filename=f"{prefix}_combined.md",
        context_label="final validation",
        review_passes_completed=state["review_passes_completed"],
    )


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

    return {"review_passes_completed": state["review_passes_completed"]}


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

    builder.add_node("reviewers", run_reviewers)
    builder.add_node("combiner", run_combiner)
    builder.add_node("implementer", run_implementer)
    builder.add_node("finalize_early", finalize_early)
    builder.add_node("final_validation", run_final_validation)

    builder.add_edge(START, "reviewers")
    builder.add_edge("reviewers", "combiner")
    builder.add_conditional_edges(
        "combiner",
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
    review_dir.mkdir(exist_ok=True)

    final_state = await graph.ainvoke(
        {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "workdir": str(Path(workdir).resolve()),
            "diff_scope": diff_scope,
            "branch": branch,
            "base_branch": base_branch,
        },
        config=config,
    )

    passes = final_state["review_passes_completed"]
    still_open = final_state["has_critical_or_major"]
    workdir_path = Path(final_state["workdir"])
    review_dir = workdir_path / REVIEW_DIR_NAME

    print(f"\nReview loop complete. Review passes completed: {passes}")
    validation_report = review_dir / f"{FINAL_VALIDATION_PREFIX}_combined.md"
    if still_open:
        print(f"WARNING: Critical/Major issues found during final validation.")
        print(f"See: {validation_report}")
    else:
        print("No Critical or Major issues remain after final validation.")
        print(f"See: {validation_report}")
    print(f"Review artifacts: {review_dir}/")
    print("Run `git diff HEAD` to inspect all changes.")


def main():
    valid_scopes = [s.value for s in DiffScope]
    parser = argparse.ArgumentParser(prog="review-loop", description="Automated multi-LLM iterative code review.")
    parser.add_argument("workdir", nargs="?", default=".", help="Path to the git repository (default: .)")
    parser.add_argument("scope", nargs="?", default="unstaged", choices=valid_scopes, help="Diff scope (default: unstaged)")
    parser.add_argument("branch", nargs="?", default="", help="Branch name (required when scope=branch)")
    parser.add_argument("base_branch", nargs="?", default="main", help="Base branch for comparison (default: main)")
    parser.add_argument("--no-clean", action="store_true", help="Preserve .code-review/ artifacts from previous runs")
    args = parser.parse_args()

    if args.scope == DiffScope.BRANCH and not args.branch:
        parser.error("branch name is required when scope is 'branch'")

    try:
        asyncio.run(run_review_loop(args.workdir, args.scope, args.branch, args.base_branch, clean=not args.no_clean))
    except (ValueError, RuntimeError, CursorAgentError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
