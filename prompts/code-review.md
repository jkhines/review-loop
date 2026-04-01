Review code changes between two user-specified branches. The user provides both branch names (e.g., `feature/auth` and `main`).

## Process

### 1. Fetch and Scope the Diff
```bash
git fetch origin
git diff --name-only origin/<base>...origin/<feature>
```
For each file, verify actual changes exist with `git diff --quiet`. Skip files with no diff hunks.

**Critical**: Use Git commands to read branch contents, not filesystem tools. The working directory may be a different branch.
- Check file existence: `git ls-tree -r --name-only origin/<branch> -- <path>`
- Read file contents: `git show origin/<branch>:<path>`

### 2. Evaluate Each Change
For each changed hunk, understand how the modified code interacts with surrounding logic: how inputs are derived, how outputs are consumed, and whether the change introduces side effects.

Assess against these criteria (mark N/A if not applicable to this change):

| Category | Check |
|----------|-------|
| Design | Fits architectural patterns, avoids coupling, clear separation of concerns |
| Complexity | Flat control flow, low cyclomatic complexity, DRY, no dead code |
| Correctness | Handles valid/invalid inputs, edge cases, error paths, idempotency |
| Readability | Clear naming, comments explain why not what, logical ordering |
| Patterns | Language idioms, SOLID principles, resource cleanup, logging |
| Tests | Unit + integration coverage, meaningful assertions, descriptive names |
| Style | Conforms to style guide, no new linter warnings |
| Documentation | Public APIs documented, README/CHANGELOG updated if needed |
| Security | Input validation, output encoding, secrets management, authZ/authN |
| Performance | No N+1 queries, efficient I/O, appropriate caching/batching |
| Observability | Metrics/tracing for key events, appropriate log levels, no sensitive data logged |
| Accessibility | Semantic HTML, ARIA attributes, keyboard nav, i18n strings externalized |
| CI/CD | Pipeline integrity, dependency declarations, deployment strategy |
| Code Quality | Consistent style, no hidden dependencies, tests and docs included |

If an **ORGANIZATIONAL CONTEXT** section is provided, treat it as authoritative team-specific guidance. Prefer organizational conventions over generic best practices when they conflict. Flag deviations from documented team standards as at least Minor.

### 3. Preserve Branch Intent
Identify the core purpose of the branch from the diff (e.g., adding a new resource, introducing an integration, implementing a feature). Issues that recommend **replacing or removing** the fundamental approach -- rather than improving it -- must be labeled **Advisory** and placed under Enhancement, not Critical or Major. A finding is Advisory when the only fix is to abandon the approach the branch exists to implement.

Critical and Major findings must be **actionable within the current approach**. For example, if the branch introduces an externally-imported certificate, "add lifecycle protections" is actionable; "import the certificate outside Terraform instead" is Advisory because it negates the branch's purpose.

### 4. Format Issues
For each issue:
```
- File: `<path>:<line-range>`
  - Issue: [One-line root problem]
  - Fix: [Suggested change or code snippet]
```

## Output Format

### High-Level Summary
2-3 sentences covering:
- **Product impact**: What this delivers for users/customers
- **Engineering approach**: Key patterns or frameworks used

### Prioritized Issues
Group all issues by severity. Include all four sections even if empty.

#### Critical
- ...

#### Major
- ...

#### Minor
- ...

#### Enhancement
- ...

### Highlights
Bulleted list of positive findings or well-implemented patterns.
