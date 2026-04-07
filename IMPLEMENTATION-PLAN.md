# Code Review Learning Implementation Plan

## Objective

Reduce the number of issues still found at PR time by making `review-loop`
better at three things:

1. Reviewing the right risk surface.
2. Learning the recurring standards for each repository.
3. Aligning the prompt contract with the actual runtime behavior.

## Evidence Snapshot

These observations come directly from the current codebase:

- The active reviewers are GPT, Gemini, and Claude, not Cursor Bugbot.
  Evidence: `README.md`, `review_loop.py`.
- Unblocked is used here to fetch organizational context, not to perform code
  review itself.
  Evidence: `review_loop.py`.
- The bundled review prompt asks for a summary and highlights, but the runtime
  overrides that and requires exactly four severity sections.
  Evidence: `prompts/code-review.md`, `review_loop.py`.
- Repo-specific learning only happens when a matching file exists under
  `prompts/findings/`.
  Evidence: `review_loop.py`.
- The implementer only applies `Critical` and `Major` fixes, so issues that are
  classified as `Minor` can still survive until PR review.
  Evidence: `review_loop.py`.

## Problem Statement

`review-loop` is currently a strong generic diff reviewer with optional
repo-specific context. It is not yet a closed learning loop from the exact
review systems that still catch issues later. As a result, Bugbot and Unblocked
can still surface:

- Issues their own engines are better tuned to detect.
- Repo-specific conventions that were never distilled into
  `prompts/findings/<repo>.md`.
- Gaps created by prompt/runtime mismatch and by only auto-fixing
  `Critical` and `Major` findings.

## Scope

This plan focuses on improving the current architecture rather than replacing
it. The goal is to make `review-loop` learn from downstream review findings and
review more consistently before a PR is opened.

## Phase 1: Align Prompt and Runtime

### Goal

Make `prompts/code-review.md` describe the behavior the runtime actually wants.

### Changes

- Rewrite `prompts/code-review.md` so it matches the runtime contract:
  `Critical`, `Major`, `Minor`, and `Enhancement`.
- Remove or relocate dead instructions for summary and highlights unless the
  runtime is updated to preserve them.
- Add explicit reviewer expectations:
  - Inspect changed hunks and surrounding logic.
  - Check callers, downstream consumers, and error paths.
  - Look for regressions outside the modified lines.
  - Prefer evidence-backed findings over speculative advice.
  - Mark "approach replacement" suggestions as `Enhancement`.
- Add stronger guidance for severity calibration so correctness, security, and
  regression risks are less likely to be downgraded incorrectly.

### Acceptance Criteria

- The bundled prompt and the runtime no longer contradict each other.
- Reviewer output format is fully consistent across prompt, tests, and combiner.
- Prompt language is optimized for finding actionable pre-PR issues rather than
  producing a generic review summary.

## Phase 2: Improve Review Coverage in the Runtime

### Goal

Reduce misses caused by narrow diff reading and inconsistent reviewer behavior.

### Changes

- Strengthen the reviewer wrapper prompt in `review_loop.py` so every reviewer
  is told to inspect:
  - The changed code.
  - Relevant surrounding context.
  - Related tests.
  - Configuration and documentation changes when applicable.
- Add a required "what could break" review lens for:
  - Input validation.
  - Edge cases.
  - Authorization and secrets handling.
  - Observability and logging.
  - Migration, deployment, or rollback safety.
- Consider preserving a short validated summary section in the combined report
  if it improves implementer accuracy, but only if it does not weaken the strict
  section structure.

### Acceptance Criteria

- Reviewer prompts consistently direct models to inspect more than the literal
  diff hunk.
- Combined reports more often contain concrete, actionable defects instead of
  style commentary.

## Phase 3: Make Learning from PR Reviews First-Class

### Goal

Teach `review-loop` from the same issues that Bugbot, Unblocked, and human
reviewers actually raise later.

### Changes

- Operationalize `ingest.py` as a standard maintenance step for each target
  repository.
- Build or document a repeatable workflow to distill recent PR review comments
  into `prompts/findings/<repo>.md`.
- Ensure the source review comments include all relevant reviewer types where
  available:
  - Human reviewers.
  - Cursor Bugbot comments.
  - Unblocked review comments, if those comments are accessible through the same
    PR comment surfaces being ingested.
- Add guidance for keeping findings high-signal:
  - Deduplicate similar comments.
  - Prefer correctness, security, reliability, and testing patterns.
  - Omit one-off style nits.

### Acceptance Criteria

- Each actively used repository has a maintained findings file.
- Findings files reflect recurring real review feedback, not hypothetical best
  practices.
- Reviewer prompts for that repo visibly include the distilled findings.

## Phase 4: Close the Classification Gap

### Goal

Prevent important issues from surviving just because they were labeled `Minor`.

### Changes

- Audit recent PR review comments and compare them with prior
  `review-loop` output to identify systematic misclassification patterns.
- Tighten severity guidance so issues with clear user impact, reliability risk,
  or likely regressions are elevated when appropriate.
- Consider one of these follow-up options:
  - Option A: Continue auto-fixing only `Critical` and `Major`, but improve
    classification rules.
  - Option B: Allow selected `Minor` issues to be auto-fixed when they are
    deterministic and low-risk.

### Recommendation

Start with Option A first. It is lower risk and directly addresses the current
classification problem without broadening the implementer's write surface too
early.

### Acceptance Criteria

- Fewer downstream PR findings are explainable as "known issue, but labeled too
  low to fix."

## Phase 5: Measure Whether the Changes Work

### Goal

Validate that updates actually reduce PR-time findings.

### Changes

- Define a simple before-and-after measurement period for a small set of
  repositories.
- Track:
  - Number of Bugbot findings after `review-loop` runs.
  - Number of Unblocked review findings after `review-loop` runs.
  - Number of human PR comments that identify defects missed by the tool.
  - Number of findings that map to missing repo-specific rules.
  - Number of findings that map to severity misclassification.
- Review the misses weekly and feed confirmed recurring patterns back into
  `prompts/findings/<repo>.md`.

### Acceptance Criteria

- There is a visible reduction in repeated PR-time findings over a defined
  sample window.
- New findings are being fed back into the learning loop instead of remaining
  one-off surprises.

## Recommended Implementation Order

1. Update `prompts/code-review.md` to match runtime reality.
2. Tighten the reviewer wrapper prompt in `review_loop.py`.
3. Establish repo-specific findings files for the main target repositories.
4. Review severity calibration using real missed issues from PRs.
5. Add lightweight measurement so improvements can be verified.

## Minimal Deliverable

If this should be done incrementally, the smallest useful first release is:

1. Rewrite `prompts/code-review.md`.
2. Update `review_loop.py` reviewer prompt text to reinforce surrounding-context
   analysis and evidence-backed findings.
3. Produce one real `prompts/findings/<repo>.md` file from recent PR comments
   for the primary target repository.

That would address the clearest current gap: the system is generic, partially
misaligned internally, and not yet learning enough from the exact review
feedback that still appears later.
