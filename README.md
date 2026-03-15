# review-loop

Automated, multi-LLM code review with iterative fix-up. Three AI reviewers
independently examine your code changes, a combiner validates and
consolidates the findings, and an implementer applies fixes -- repeating
until the code is clean or a hard cap is reached.

Built on [LangGraph](https://github.com/langchain-ai/langgraph) for
orchestration and the [Cursor CLI](https://cursor.com/docs/cli/headless)
(`cursor-agent`) for headless LLM execution.


## How it works

```
START
  |
  v
[reviewers]       3 concurrent cursor-agent calls
  |               (GPT 5.3 Codex, Gemini 3.1 Pro, Claude Sonnet 4.6)
  |               each writes .code-review/iterN_review_*.md
  v
[combiner]        Claude Opus 4.6 validates Critical/Major issues,
  |               dismisses false positives, writes iterN_combined.md
  |
  |-- clean, iter < 15 -----------> [finalize_early]
  |                                  renames iterN files to
  |                                  final_validation_* (no new review)
  |                                         |
  |                                         v
  |                                        END
  |
  |-- clean, iter == 15 ---------> [final_validation]
  |                                         |
  |-- Critical/Major found --> [implementer]|
  |                                |        |
  |                  Claude Opus 4.6 applies fixes
  |                  as unstaged working tree changes
  |                                |
  |                  iteration < 15 --> back to [reviewers]
  |                  iteration == 15 ------> [final_validation]
  |                                                 |
  |                                    3 reviewers + combiner
  |                                    writes final_validation_*.md
  |                                    and final_validation_combined.md
  |                                                 |
  |                                                 v
  |                                                END
```

The loop runs up to 15 review-implement cycles (MAX_ITERATIONS). If a
review pass finds no Critical/Major issues before the cap is reached,
the clean review is promoted as the final result (renamed to
`final_validation_combined.md`) without running a separate validation
pass. If the cap is reached with issues still open, a dedicated final
validation review is run (three fresh reviewers + combiner). In both
cases the final assessment is written to `final_validation_combined.md`.
Each cycle produces a full set of review artifacts in `.code-review/`
so you can trace what happened at every step.


## Prerequisites

- Python 3.12+
- [Cursor CLI](https://cursor.com/docs/cli/headless) (`cursor-agent`)
  installed and authenticated
- A Cursor subscription with access to the models used (GPT 5.3 Codex,
  Gemini 3.1 Pro, Claude Sonnet 4.6, Claude Opus 4.6)
- A `/code-review` Cursor command at `~/.cursor/commands/code-review.md`
  (the tool prepends its content to every reviewer prompt)


## Installation

```bash
git clone https://github.com/jkhines/review-loop.git
cd review-loop
uv tool install -e .
```

This installs `review-loop` as a globally available command. To update
after pulling changes:

```bash
uv tool install -e . --force
```


## Usage

Run from the root of any git repository with changes you want reviewed.

**Review unstaged changes (default):**

```bash
review-loop .
```

**Review staged changes:**

```bash
review-loop . staged
```

**Review the entire committed codebase:**

```bash
review-loop . full
```

**Review a feature branch against main:**

```bash
review-loop . branch feature/auth main
```

**Review a branch against a different base:**

```bash
review-loop . branch feature/auth develop
```

### Arguments

| Position | Name        | Default      | Description                              |
|----------|-------------|--------------|------------------------------------------|
| 1        | workdir     | `.`          | Path to the git repository               |
| 2        | scope       | `unstaged`   | `unstaged`, `staged`, `full`, or `branch` |
| 3        | branch      | (empty)      | Branch name (required when scope=branch) |
| 4        | base_branch | `main`       | Base branch for comparison               |


## Output

All artifacts are written to `.code-review/` in the working directory:

```
.code-review/
  iter0_review_gpt5_codex.md           # GPT 5.3 Codex review
  iter0_review_gemini.md               # Gemini 3.1 Pro review
  iter0_review_claude_sonnet.md        # Claude Sonnet 4.6 review
  iter0_combined.md                    # Consolidated + validated report
  iter1_review_gpt5_codex.md           # Second-pass reviews (if needed)
  iter1_review_gemini.md
  iter1_review_claude_sonnet.md
  iter1_combined.md
  ...
  final_validation_review_gpt5_codex.md    # Final validation reviews
  final_validation_review_gemini.md
  final_validation_review_claude_sonnet.md
  final_validation_combined.md             # Final consolidated assessment
```

After the loop finishes, run `git diff HEAD` to see all changes the
implementer made.


## Configuration

Constants at the top of `review_loop.py`:

| Constant           | Default                                      | Purpose                                    |
|--------------------|----------------------------------------------|--------------------------------------------|
| `MAX_ITERATIONS`   | `15`                                         | Number of implementer passes before final validation |
| `AGENT_TIMEOUT`    | `3600`                                       | Seconds before killing a cursor-agent call |
| `REVIEWER_MODELS`  | GPT 5.3 Codex, Gemini 3.1 Pro, Claude Sonnet 4.6 | Models used for concurrent review    |
| `COMBINER_MODEL`   | `opus-4.6`                                   | Model that validates and consolidates      |
| `IMPLEMENTER_MODEL`| `opus-4.6`                                   | Model that applies fixes                   |
| `CODE_REVIEW_RULE` | `~/.cursor/commands/code-review.md`          | Path to your Cursor review command         |

To change the reviewer models or add more, edit the `REVIEWER_MODELS` list.
Each entry is a `(model_string, output_filename)` tuple. Run
`cursor-agent --list-models` to see available models.


## Known issues

- **cursor-agent can hang in `--print` mode.** The 3600-second timeout
  handles this by killing the process. If you see frequent timeouts,
  check your network connectivity and Cursor CLI version.
- **Rules from `~/.cursor/commands/` may not load automatically** in
  headless mode on older CLI versions. The tool works around this by
  reading the rule file and prepending its content to the prompt directly.
- **Branch and staged scope diffs include the full change surface on
  every iteration.** When using `branch` scope, the diff is always
  computed against the base branch, so reviewers see both the original
  branch changes and the implementer's working-tree fixes. When using
  `staged` scope on iterations after the first, the diff combines the
  original staged changes with the implementer's unstaged fixes.


## Development

```bash
git clone https://github.com/jkhines/review-loop.git
cd review-loop
uv sync --python 3.12
uv pip install pytest
```

Run tests:

```bash
uv run pytest tests/ -v
```

Tests cover the pure logic (diff capture, severity detection, prompt
construction, graph structure) using mocks. Integration testing requires
a live Cursor subscription.


## License

MIT
