# review-loop

Automated, multi-LLM code review with iterative fix-up. Three AI reviewers
independently examine your code changes, a judge validates and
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
[judge]           Claude Opus 4.6 validates Critical/Major issues,
  |               verifies factual claims via file reading and web search,
  |               dismisses false positives, writes iterN_combined.md
  |
  |-- no issues, iter < 8 -------> [finalize_early]
  |                                  renames iterN files to
  |                                  final_validation_* (no new review)
  |                                         |
  |                                         v
  |                                        END
  |
  |-- no issues, iter == 8 ------> [final_validation]
  |                                         |
  |-- Critical/Major found --> [implementer]|
  |                                |        |
  |                  GPT 5.3 Codex applies fixes
  |                  as unstaged working tree changes
  |                                |
  |                  iteration < 8 --> back to [reviewers]
  |                  iteration == 8 ------> [final_validation]
  |                                                 |
  |                                    3 reviewers + judge
  |                                    writes final_validation_*.md
  |                                    and final_validation_combined.md
  |                                                 |
  |                                                 v
  |                                                END
```

The loop runs up to 8 review-implement cycles (MAX_ITERATIONS). If a
review pass finds no Critical/Major issues before the cap is reached,
the clean review is promoted as the final result (renamed to
`final_validation_combined.md`) without running a separate validation
pass. If the cap is reached with issues still open, a dedicated final
validation review is run (three fresh reviewers + judge). In both
cases the final assessment is written to `final_validation_combined.md`.
Each cycle produces a full set of review artifacts in `.code-review/`
so you can trace what happened at every step.


## Prerequisites

- Python 3.12+
- [Cursor CLI](https://cursor.com/docs/cli/headless) (`cursor-agent`)
  installed and authenticated
- A Cursor subscription with access to the models used (GPT 5.3 Codex,
  Gemini 3.1 Pro, Claude Sonnet 4.6, Claude Opus 4.6)

### Optional

- **`UNBLOCKED_API_TOKEN`** -- When set, the tool queries the
  [Unblocked](https://getunblocked.com) Answers API before each review
  pass to surface organizational context (team standards from Confluence,
  past PR discussions, Slack threads, Jira constraints, etc.) that is
  invisible in the diff. The context is injected into reviewer prompts
  alongside the anti-pattern findings. If the token is not set or the
  API is unreachable, the review proceeds without it. Pass
  `--no-unblocked` to skip for private repos.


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

| Flag             | Description                                  |
|------------------|----------------------------------------------|
| `--no-clean`     | Preserve `.code-review/` artifacts from previous runs |
| `--no-unblocked` | Skip Unblocked API context enrichment        |


## Output

All artifacts are written to `.code-review/` in the working directory:

```
.code-review/
  iter0_context.md                     # Injected context (findings + Unblocked)
  iter0_review_gpt5_codex.md           # GPT 5.3 Codex review
  iter0_review_gemini.md               # Gemini 3.1 Pro review
  iter0_review_claude_sonnet.md        # Claude Sonnet 4.6 review
  iter0_combined.md                    # Consolidated + validated report
  iter1_context.md                     # Context for second pass
  iter1_review_gpt5_codex.md           # Second-pass reviews (if needed)
  iter1_review_gemini.md
  iter1_review_claude_sonnet.md
  iter1_combined.md
  ...
  final_validation_context.md              # Context for final validation
  final_validation_review_gpt5_codex.md    # Final validation reviews
  final_validation_review_gemini.md
  final_validation_review_claude_sonnet.md
  final_validation_combined.md             # Final consolidated assessment
```

The `*_context.md` files capture the anti-pattern findings and Unblocked
organizational context that were injected into reviewer prompts for that
pass. These files are only written when at least one context source
produced content.

After the loop finishes, run `git diff HEAD` to see all changes the
implementer made.


## Configuration

Constants at the top of `review_loop.py`:

| Constant           | Default                                      | Purpose                                    |
|--------------------|----------------------------------------------|--------------------------------------------|
| `MAX_ITERATIONS`   | `8`                                          | Number of implementer passes before final validation |
| `AGENT_TIMEOUT`    | `1800`                                       | Seconds before killing a cursor-agent call |
| `REVIEWER_MODELS`  | GPT 5.3 Codex, Gemini 3.1 Pro, Claude Sonnet 4.6 | Models used for concurrent review    |
| `JUDGE_MODEL`      | `claude-4.6-opus-high`                       | Model that validates and consolidates      |
| `IMPLEMENTER_MODEL`| `gpt-5.3-codex`                              | Model that applies fixes                   |
| `CODE_REVIEW_RULE` | `~/.cursor/commands/code-review.md`          | Fallback path for review command (bundled prompt preferred) |
| `UNBLOCKED_API_BASE` | `https://api.getunblocked.com/api/v1`      | Unblocked Answers API base URL             |

To change the reviewer models or add more, edit the `REVIEWER_MODELS` list.
Each entry is a `(model_string, output_filename)` tuple. Run
`cursor-agent --list-models` to see available models.


## Known issues

- **cursor-agent can hang in `--print` mode.** The 1800-second timeout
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
