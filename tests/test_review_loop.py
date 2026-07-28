"""Unit tests for review_loop pure logic."""

import subprocess
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from review_loop import (
    CursorAgentError,
    DiffScope,
    ReviewState,
    build_graph,
    fetch_context,
    fetch_unblocked_context,
    get_diff,
    has_critical_or_major_issues,
    load_code_review_rule,
    load_findings_for_repo,
    run_judge,
    run_cursor_agent,
    run_implementer,
    run_reviewers,
    run_final_validation,
    finalize_early,
    should_implement,
    should_continue,
    after_implementer,
    _extract_resolved_summary,
    _get_empty_tree_sha,
    _clean_llm_scratch_files,
    BUNDLED_REVIEW_PROMPT,
    JUDGE_MODEL,
    FINDINGS_DIR,
    IMPLEMENTER_MODEL,
    MAX_ITERATIONS,
    REVIEWER_MODELS,
    REVIEW_DIR_NAME,
    FINAL_VALIDATION_PREFIX,
    UNBLOCKED_API_BASE,
)


# --- Model names ---


class TestModelNames:
    """Guard against model-name drift when the Cursor CLI updates its roster."""

    VALID_MODELS = {
        "gpt-5.3-codex", "gpt-5.3-codex-fast", "gpt-5.3-codex-low", "gpt-5.3-codex-low-fast",
        "gpt-5.3-codex-high", "gpt-5.3-codex-high-fast", "gpt-5.3-codex-xhigh", "gpt-5.3-codex-xhigh-fast",
        "gpt-5.3-codex-spark-preview-low", "gpt-5.3-codex-spark-preview",
        "gpt-5.3-codex-spark-preview-high", "gpt-5.3-codex-spark-preview-xhigh",
        "gpt-5.2-codex-low", "gpt-5.2-codex-low-fast", "gpt-5.2-codex", "gpt-5.2-codex-fast",
        "gpt-5.2-codex-high", "gpt-5.2-codex-high-fast", "gpt-5.2-codex-xhigh", "gpt-5.2-codex-xhigh-fast",
        "gpt-5.1-codex-max-low", "gpt-5.1-codex-max-low-fast", "gpt-5.1-codex-max-medium",
        "gpt-5.1-codex-max-medium-fast", "gpt-5.1-codex-max-high", "gpt-5.1-codex-max-high-fast",
        "gpt-5.1-codex-max-xhigh", "gpt-5.1-codex-max-xhigh-fast",
        "gpt-5.1-codex-mini-low", "gpt-5.1-codex-mini", "gpt-5.1-codex-mini-high",
        "gpt-5.4-low", "gpt-5.4-medium", "gpt-5.4-medium-fast", "gpt-5.4-high", "gpt-5.4-high-fast",
        "gpt-5.4-xhigh", "gpt-5.4-xhigh-fast",
        "gpt-5.4-mini-none", "gpt-5.4-mini-low", "gpt-5.4-mini-medium", "gpt-5.4-mini-high", "gpt-5.4-mini-xhigh",
        "gpt-5.4-nano-none", "gpt-5.4-nano-low", "gpt-5.4-nano-medium", "gpt-5.4-nano-high", "gpt-5.4-nano-xhigh",
        "gpt-5.2", "gpt-5.2-low", "gpt-5.2-low-fast", "gpt-5.2-fast",
        "gpt-5.2-high", "gpt-5.2-high-fast", "gpt-5.2-xhigh", "gpt-5.2-xhigh-fast",
        "gpt-5.1-low", "gpt-5.1", "gpt-5.1-high", "gpt-5-mini",
        "gpt-5.6-sol-high", "gpt-5.6-sol-xhigh", "gpt-5.6-sol-max",
        "claude-sonnet-5-high", "claude-sonnet-5-thinking-high",
        "claude-opus-5-high", "claude-opus-5-thinking-high", "claude-opus-5-thinking-max",
        "claude-4.6-sonnet-medium", "claude-4.6-sonnet-medium-thinking",
        "claude-4.6-opus-high", "claude-4.6-opus-high-thinking",
        "claude-4.6-opus-max", "claude-4.6-opus-max-thinking",
        "claude-4.5-opus-high", "claude-4.5-opus-high-thinking",
        "claude-4.5-sonnet", "claude-4.5-sonnet-thinking",
        "claude-4-sonnet", "claude-4-sonnet-1m", "claude-4-sonnet-thinking", "claude-4-sonnet-1m-thinking",
        "gemini-3.1-pro", "gemini-3-pro", "gemini-3-flash",
        "grok-4-20", "grok-4-20-thinking", "kimi-k2.5",
        "auto", "composer-2-fast", "composer-2", "composer-1.5",
    }

    def test_reviewer_models_are_valid(self):
        for model, _ in REVIEWER_MODELS:
            assert model in self.VALID_MODELS, f"Reviewer model '{model}' not in known Cursor CLI model list"

    def test_judge_model_is_valid(self):
        assert JUDGE_MODEL in self.VALID_MODELS, f"Judge model '{JUDGE_MODEL}' not in known Cursor CLI model list"

    def test_implementer_model_is_valid(self):
        assert IMPLEMENTER_MODEL in self.VALID_MODELS, f"Implementer model '{IMPLEMENTER_MODEL}' not in known Cursor CLI model list"

    def test_reviewer_filenames_are_unique(self):
        filenames = [f for _, f in REVIEWER_MODELS]
        assert len(filenames) == len(set(filenames)), "Reviewer output filenames must be unique"

    def test_reviewer_models_are_unique(self):
        models = [m for m, _ in REVIEWER_MODELS]
        assert len(models) == len(set(models)), "Reviewer models must be unique"


# --- DiffScope ---


class TestDiffScope:
    def test_enum_values(self):
        assert DiffScope.UNSTAGED == "unstaged"
        assert DiffScope.STAGED == "staged"
        assert DiffScope.FULL == "full"
        assert DiffScope.BRANCH == "branch"


# --- get_diff ---


class TestGetDiff:
    def test_unstaged_runs_git_diff(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+new line\n"
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED)
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff"],
                cwd="/tmp/repo",
                capture_output=True,
                text=True,
            )
            assert result == "diff --git a/foo.py\n+new line"

    def test_staged_runs_git_diff_cached(self):
        head_check = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/bar.py\n+staged line\n"
        with patch("subprocess.run", side_effect=[head_check, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.STAGED)
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "--cached"],
                cwd="/tmp/repo",
                capture_output=True,
                text=True,
            )
            assert result == "diff --git a/bar.py\n+staged line"

    def test_branch_runs_merge_base_diff(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        # _resolve_branch_ref("main", head_branch="feature"): always 2 calls (local, remote).
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("feature", head_branch="feature"): always 2 calls (local, remote).
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="abc123\n", stderr="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/baz.py\n+branch line\n"
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main")
            mock_run.assert_any_call(
                ["git", "fetch", "origin"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            # HEAD is on "feature", so local ref is preferred for the branch.
            mock_run.assert_any_call(
                ["git", "merge-base", "origin/main", "feature"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "abc123", "feature"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/baz.py\n+branch line"

    def test_branch_merge_base_failure_raises(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="nonexistent\n")
        # _resolve_branch_ref("main", head_branch="nonexistent"): always 2 calls.
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("nonexistent", head_branch="nonexistent"): always 2 calls.
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=1, stdout="", stderr="fatal: Not a valid object name\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result]):
            with pytest.raises(RuntimeError, match="git merge-base failed"):
                get_diff("/tmp/repo", DiffScope.BRANCH, branch="nonexistent", base_branch="main")

    def test_branch_empty_string_raises_value_error(self):
        with pytest.raises(ValueError, match="branch.*must not be empty"):
            get_diff("/tmp/repo", DiffScope.BRANCH, branch="", base_branch="main")

    def test_unstaged_includes_untracked_files_via_intent_to_add(self):
        ls_new_result = MagicMock(returncode=0, stdout="new_file.py\0another.py\0")
        add_n_result1 = MagicMock(returncode=0)
        add_n_result2 = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0, stdout="diff --git a/foo.py\n+changed\n")
        reset_result1 = MagicMock(returncode=0)
        reset_result2 = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[ls_new_result, add_n_result1, add_n_result2, diff_result, reset_result1, reset_result2]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED)
            assert result == "diff --git a/foo.py\n+changed"
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "another.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_unstaged_no_intent_to_add_when_no_untracked(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0, stdout="diff --git a/foo.py\n+changed\n")
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]) as mock_run:
            get_diff("/tmp/repo", DiffScope.UNSTAGED)
            for call in mock_run.call_args_list:
                assert call[0][0][:3] != ["git", "add", "-N"]

    def test_branch_raises_when_head_differs_at_iteration_zero(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result]):
            with pytest.raises(RuntimeError, match="HEAD is on 'feature', not 'other-branch'"):
                get_diff("/tmp/repo", DiffScope.BRANCH, branch="other-branch", base_branch="main")

    def test_branch_no_warning_when_head_matches(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="other-branch\n")
        # _resolve_branch_ref("main", head_branch="other-branch"): always 2 calls.
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("other-branch", head_branch="other-branch"): always 2 calls.
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="abc123\n", stderr="")
        diff_result = MagicMock(returncode=0, stdout="diff --git a/baz.py\n+line\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, diff_result]), \
             patch("review_loop.print") as mock_print:
            get_diff("/tmp/repo", DiffScope.BRANCH, branch="other-branch", base_branch="main")
            mock_print.assert_not_called()

    def test_nonzero_returncode_raises_runtime_error(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=128, stderr="fatal: not a git repository", stdout="")
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]):
            with pytest.raises(RuntimeError, match="git diff failed"):
                get_diff("/tmp/repo", DiffScope.UNSTAGED)

    def test_empty_diff_raises_with_hint(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0, stdout="")
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]):
            with pytest.raises(ValueError, match="No unstaged changes found"):
                get_diff("/tmp/repo", DiffScope.UNSTAGED)

    def test_empty_staged_diff_raises_with_hint(self):
        mock_result = MagicMock(returncode=0)
        mock_result.stdout = ""
        with patch("subprocess.run", return_value=mock_result):
            with pytest.raises(ValueError, match="No staged changes found"):
                get_diff("/tmp/repo", DiffScope.STAGED)

    def test_empty_branch_diff_raises_with_hint(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="foo\n")
        # _resolve_branch_ref("main", head_branch="foo"): local, then remote.
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("foo", head_branch="foo"): always 2 calls (local, remote).
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="abc123\n", stderr="")
        diff_result = MagicMock(returncode=0, stdout="")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, diff_result]):
            with pytest.raises(ValueError, match="No diff between main and foo"):
                get_diff("/tmp/repo", DiffScope.BRANCH, branch="foo", base_branch="main")

    def test_staged_uses_head_on_later_iterations(self):
        head_check = MagicMock(returncode=0)
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/bar.py\n+staged and unstaged changes\n"
        with patch("subprocess.run", side_effect=[head_check, ls_new_result, diff_result]):
            result = get_diff("/tmp/repo", DiffScope.STAGED, iteration=1)
            assert result == "diff --git a/bar.py\n+staged and unstaged changes"

    def test_staged_diffs_empty_tree_against_working_tree_when_no_head_later_iteration(self):
        head_check = MagicMock(returncode=128)
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/bar.py\n+initial staged and fixes\n"
        empty_tree = "abc123emptytree"
        with patch("review_loop._get_empty_tree_sha", return_value=empty_tree), \
             patch("subprocess.run", side_effect=[head_check, ls_new_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.STAGED, iteration=1)
            assert result == "diff --git a/bar.py\n+initial staged and fixes"
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", empty_tree],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_branch_diffs_working_tree_on_later_iterations(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="def456\n", stderr="")
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/baz.py\n+branch line and fix\n"
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, ls_new_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main", iteration=2)
            assert result == "diff --git a/baz.py\n+branch line and fix"
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "def456"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_unstaged_runs_git_add_intent_to_add_on_later_iterations(self):
        ls_new_result = MagicMock(returncode=0, stdout="new_file.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+new line\n"
        reset_result = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[ls_new_result, add_n_result, diff_result, reset_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED, iteration=1)
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "reset", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/foo.py\n+new line"

    def test_unstaged_runs_git_add_intent_to_add_on_iteration_zero(self):
        ls_new_result = MagicMock(returncode=0, stdout="new_file.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+new line\n"
        reset_result = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[ls_new_result, add_n_result, diff_result, reset_result]) as mock_run:
            get_diff("/tmp/repo", DiffScope.UNSTAGED, iteration=0)
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_staged_runs_git_add_intent_to_add_on_later_iterations(self):
        head_check = MagicMock(returncode=0)
        ls_new_result = MagicMock(returncode=0, stdout="new_file.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/bar.py\n+staged and unstaged changes\n"
        reset_result = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[head_check, ls_new_result, add_n_result, diff_result, reset_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.STAGED, iteration=1)
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "reset", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/bar.py\n+staged and unstaged changes"

    def test_branch_runs_git_add_intent_to_add_on_later_iterations(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="def456\n", stderr="")
        ls_new_result = MagicMock(returncode=0, stdout="new_file.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/baz.py\n+branch line and fix\n"
        reset_result = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, ls_new_result, add_n_result, diff_result, reset_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main", iteration=2)
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "reset", "--", "new_file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/baz.py\n+branch line and fix"

    def test_unstaged_includes_untracked_files_with_spaces_via_intent_to_add(self):
        ls_new_result = MagicMock(returncode=0, stdout="file with spaces.py\0another file.py\0")
        add_n_result1 = MagicMock(returncode=0)
        add_n_result2 = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0, stdout="diff --git a/foo.py\n+changed\n")
        reset_result1 = MagicMock(returncode=0)
        reset_result2 = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[ls_new_result, add_n_result1, add_n_result2, diff_result, reset_result1, reset_result2]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED)
            assert result == "diff --git a/foo.py\n+changed"
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "file with spaces.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "another file.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_intent_to_add_handles_filenames_with_spaces(self):
        ls_new_result = MagicMock(returncode=0, stdout="file with spaces.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+new line\n"
        reset_result = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[ls_new_result, add_n_result, diff_result, reset_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED, iteration=1)
            mock_run.assert_any_call(
                ["git", "add", "-N", "--", "file with spaces.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            mock_run.assert_any_call(
                ["git", "reset", "--", "file with spaces.py"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/foo.py\n+new line"

    def test_empty_diff_returns_empty_string_on_later_iterations(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0, stdout="")
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]):
            result = get_diff("/tmp/repo", DiffScope.UNSTAGED, iteration=1)
            assert result == ""

    def test_empty_diff_still_raises_on_iteration_zero(self):
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0, stdout="")
        with patch("subprocess.run", side_effect=[ls_new_result, diff_result]):
            with pytest.raises(ValueError, match="No unstaged changes found"):
                get_diff("/tmp/repo", DiffScope.UNSTAGED, iteration=0)

    def test_branch_errors_when_head_differs_on_later_iterations(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="main\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result]):
            with pytest.raises(RuntimeError, match="HEAD is on 'main', not 'feature'"):
                get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main", iteration=1)

    def test_branch_includes_implementer_fixes_outside_original_diff(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="def456\n", stderr="")
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        # The implementer fixed s3.tf which was not in the original branch diff.
        diff_result.stdout = "diff --git a/src/app.py\n+fix\ndiff --git a/s3.tf\n+bucket policy fix\n"
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, ls_new_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main", iteration=1)
            assert "s3.tf" in result
            assert "bucket policy fix" in result
            # Verify the diff command covers the full working tree, not restricted to original branch files.
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "def456"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_branch_includes_untracked_implementer_files_on_later_iterations(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="def456\n", stderr="")
        # Intent-to-add ls-files call returns the untracked file.
        ls_new_result = MagicMock(returncode=0, stdout="src/helper.py\0")
        add_n_result = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/src/app.py\n+fix\ndiff --git a/src/helper.py\n+new helper\n"
        reset_result = MagicMock(returncode=0)
        side_effects = [
            fetch_result, rev_parse_result,
            resolve_base_local, resolve_base_remote,
            resolve_branch_local, resolve_branch_remote,
            merge_base_result,
            ls_new_result, add_n_result,
            diff_result,
            reset_result,
        ]
        with patch("subprocess.run", side_effect=side_effects) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main", iteration=1)
            assert "src/helper.py" in result
            # The diff command covers the full working tree (untracked files made visible via intent-to-add).
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "def456"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_staged_uses_cached_on_iteration_zero(self):
        head_check = MagicMock(returncode=0)
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/bar.py\n+staged line\n"
        with patch("subprocess.run", side_effect=[head_check, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.STAGED, iteration=0)
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", "--cached"],
                cwd="/tmp/repo",
                capture_output=True,
                text=True,
            )
            assert result == "diff --git a/bar.py\n+staged line"

    def test_full_diffs_empty_tree_against_working_tree(self):
        empty_tree = "abc123emptytree"
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+entire file\n"
        with patch("review_loop._get_empty_tree_sha", return_value=empty_tree), \
             patch("subprocess.run", side_effect=[diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.FULL)
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", empty_tree],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/foo.py\n+entire file"

    def test_full_on_later_iterations_still_diffs_working_tree(self):
        empty_tree = "abc123emptytree"
        ls_new_result = MagicMock(returncode=0, stdout="")
        diff_result = MagicMock(returncode=0)
        diff_result.stdout = "diff --git a/foo.py\n+entire file with fixes\n"
        with patch("review_loop._get_empty_tree_sha", return_value=empty_tree), \
             patch("subprocess.run", side_effect=[ls_new_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.FULL, iteration=1)
            mock_run.assert_any_call(
                ["git", "diff", "--no-ext-diff", empty_tree],
                cwd="/tmp/repo", capture_output=True, text=True,
            )
            assert result == "diff --git a/foo.py\n+entire file with fixes"

    def test_full_empty_repo_raises(self):
        empty_tree = "abc123emptytree"
        diff_result = MagicMock(returncode=0, stdout="")
        with patch("review_loop._get_empty_tree_sha", return_value=empty_tree), \
             patch("subprocess.run", side_effect=[diff_result]):
            with pytest.raises(ValueError, match="No committed files found"):
                get_diff("/tmp/repo", DiffScope.FULL)


# --- has_critical_or_major_issues ---


class TestHasCriticalOrMajorIssues:
    def test_critical_section_with_content(self):
        report = "## Summary\nLooks fine.\n\n#### Critical\n- SQL injection in auth.py:42\n\n#### Major\nNone\n"
        assert has_critical_or_major_issues(report) is True

    def test_major_section_with_content(self):
        report = "#### Critical\nNone\n\n#### Major\n- Missing null check in handler.py:10\n"
        assert has_critical_or_major_issues(report) is True

    def test_both_none(self):
        report = "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\n- Typo in docs\n"
        assert has_critical_or_major_issues(report) is False

    def test_empty_sections(self):
        report = "#### Critical\n\n#### Major\n\n#### Minor\n- Something\n"
        assert has_critical_or_major_issues(report) is False

    def test_none_dot(self):
        report = "#### Critical\nNone.\n\n#### Major\nNone.\n"
        assert has_critical_or_major_issues(report) is False

    def test_n_a(self):
        report = "#### Critical\nN/A\n\n#### Major\nN/A\n"
        assert has_critical_or_major_issues(report) is False

    def test_case_insensitive(self):
        report = "#### critical\n- Real issue\n\n#### major\nNone\n"
        assert has_critical_or_major_issues(report) is True

    def test_dash_none_treated_as_empty(self):
        report = "#### Critical\n- None\n\n#### Major\n- None\n"
        assert has_critical_or_major_issues(report) is False

    def test_star_na_treated_as_empty(self):
        report = "#### Critical\n* N/A\n\n#### Major\n* N/A\n"
        assert has_critical_or_major_issues(report) is False

    def test_numbered_none_treated_as_empty(self):
        report = "#### Critical\n1. None\n\n#### Major\n1) None.\n"
        assert has_critical_or_major_issues(report) is False

    def test_plus_none_treated_as_empty(self):
        report = "#### Critical\n+ None\n\n#### Major\n+ none.\n"
        assert has_critical_or_major_issues(report) is False

    def test_dash_real_issue_still_detected(self):
        report = "#### Critical\n- SQL injection in auth.py\n\n#### Major\n- None\n"
        assert has_critical_or_major_issues(report) is True

    def test_bold_none_treated_as_empty(self):
        report = "#### Critical\n**None**\n\n#### Major\n- **None.**\n"
        assert has_critical_or_major_issues(report) is False

    def test_italic_none_treated_as_empty(self):
        report = "#### Critical\n_None_\n\n#### Major\n*N/A*\n"
        assert has_critical_or_major_issues(report) is False

    def test_backtick_none_treated_as_empty(self):
        report = "#### Critical\n`None`\n\n#### Major\n`N/A`\n"
        assert has_critical_or_major_issues(report) is False

    def test_bold_header_detected(self):
        report = "#### **Critical**\n- SQL injection in auth.py\n\n#### **Major**\nNone\n"
        assert has_critical_or_major_issues(report) is True

    def test_bold_header_none_treated_as_empty(self):
        report = "#### **Critical**\nNone\n\n#### **Major**\nNone\n"
        assert has_critical_or_major_issues(report) is False

    def test_blank_line_then_dash_none_treated_as_empty(self):
        report = "#### Critical\n\n- None\n\n#### Major\n\n- None\n"
        assert has_critical_or_major_issues(report) is False

    def test_multiline_with_real_issue_after_none(self):
        report = "#### Critical\n- None\n- SQL injection in auth.py\n\n#### Major\nNone\n"
        assert has_critical_or_major_issues(report) is True

    def test_multiline_all_none_lines(self):
        report = "#### Critical\n- None\n- None\n\n#### Major\n- N/A\n- None.\n"
        assert has_critical_or_major_issues(report) is False

    def test_fallback_detects_bold_major_count(self):
        report = "**3 Major issues validated as real:**\n1. Something bad\n2. Another thing\n3. Third thing\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_detects_bold_critical_count(self):
        report = "**1 Critical issue found:**\n- SQL injection\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_ignores_zero_major(self):
        report = "**0 Major issues found.**\n**0 Critical issues found.**\n"
        assert has_critical_or_major_issues(report) is False

    def test_fallback_detects_n_major_issues(self):
        report = "2 Major issues:\n1. Bug A\n2. Bug B\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_no_headers_no_keywords_is_false(self):
        report = "Everything looks good. No problems found.\n"
        assert has_critical_or_major_issues(report) is False

    def test_fallback_detects_major_parens_count(self):
        report = "**Major (2 validated):**\n1. Bug A\n2. Bug B\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_detects_critical_parens_count(self):
        report = "**Critical (1 validated):**\n- SQL injection\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_ignores_zero_in_parens(self):
        report = "**Major (0 validated):**\nNone\n**Critical (0 validated):**\nNone\n"
        assert has_critical_or_major_issues(report) is False

    def test_fallback_detects_count_without_issue_word(self):
        report = "**2 Major validated:**\n1. Bug A\n2. Bug B\n"
        assert has_critical_or_major_issues(report) is True

    def test_fallback_detects_count_with_adjective_before_keyword(self):
        report = "**2 validated Major issues:**\n1. Bug A\n2. Bug B\n"
        assert has_critical_or_major_issues(report) is True

    def test_prose_rationale_ignored_in_sections(self):
        report = (
            "#### Critical (validated)\n\n"
            "None -- the single Major raised by GPT-5 Codex is valid as a defect but is more "
            "accurately a Minor. Reclassified below.\n\n"
            "#### Major (validated)\n\n"
            "GPT-5 Codex raised two items at Major:\n"
            "**Environment gate** -- Valid defect, but not Major. Reclassified to Minor.\n"
            "**Paired-input guard** -- Valid defect, already reclassified to Minor in iter2.\n\n"
            "#### Minor (consolidated)\n- Paired-input guard\n"
        )
        assert has_critical_or_major_issues(report) is False

    def test_horizontal_rules_ignored_in_sections(self):
        report = "#### Critical (validated)\n\nNone\n\n---\n\n#### Major (validated)\n\nNone\n\n---\n"
        assert has_critical_or_major_issues(report) is False

    def test_horizontal_rules_do_not_mask_real_issues(self):
        report = "#### Critical (validated)\n\n---\n\n- SQL injection in auth.py\n\n#### Major (validated)\n\nNone\n"
        assert has_critical_or_major_issues(report) is True


# --- _extract_resolved_summary ---


class TestExtractResolvedSummary:
    def test_extracts_critical_and_major_sections(self):
        report = (
            "#### Critical (validated)\n- SQL injection in auth.py:42\n\n"
            "#### Major (validated)\n- Missing null check\n\n"
            "#### Minor (consolidated)\n- Typo\n"
        )
        summary = _extract_resolved_summary(report, 0)
        assert "Iteration 0" in summary
        assert "SQL injection" in summary
        assert "Missing null check" in summary
        assert "Typo" not in summary

    def test_returns_empty_when_no_issues(self):
        report = "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"
        summary = _extract_resolved_summary(report, 1)
        assert summary == ""

    def test_handles_missing_headers(self):
        report = "Everything looks fine.\n"
        summary = _extract_resolved_summary(report, 0)
        assert summary == ""

    def test_extracts_from_nonstandard_format(self):
        report = "**Major (2 validated):**\n1. Bug A\n2. Bug B\n"
        summary = _extract_resolved_summary(report, 3)
        assert "Iteration 3" in summary
        assert "Bug A" in summary


# --- should_implement / should_continue ---


class TestShouldImplement:
    def test_implement_when_issues(self):
        state = {"has_critical_or_major": True, "ran_final_validation": False, "iteration": 0}
        assert should_implement(state) == "implement"

    def test_finalize_early_when_no_issues_before_max(self):
        state = {"has_critical_or_major": False, "ran_final_validation": False, "iteration": 0}
        assert should_implement(state) == "finalize_early"

    def test_final_validation_when_no_issues_at_max(self):
        state = {"has_critical_or_major": False, "ran_final_validation": False, "iteration": MAX_ITERATIONS}
        assert should_implement(state) == "final_validation"

    def test_implement_at_last_iteration(self):
        state = {"has_critical_or_major": True, "ran_final_validation": False, "iteration": MAX_ITERATIONS - 1}
        assert should_implement(state) == "implement"

    def test_done_when_issues_at_max_iterations(self):
        state = {"has_critical_or_major": True, "ran_final_validation": False, "iteration": MAX_ITERATIONS}
        assert should_implement(state) == "implement"


class TestAfterImplementer:
    def test_loops_when_under_max(self):
        state = {"iteration": 1}
        assert after_implementer(state) == "loop"

    def test_validates_when_at_max_iterations(self):
        state = {"iteration": MAX_ITERATIONS}
        assert after_implementer(state) == "final_validation"

    def test_validates_when_over_max_iterations(self):
        state = {"iteration": MAX_ITERATIONS + 1}
        assert after_implementer(state) == "final_validation"


class TestShouldContinue:
    """should_continue is no longer used but kept for backwards compat."""
    def test_loops_when_under_max(self):
        state = {"iteration": 1}
        assert should_continue(state) == "loop"

    def test_done_when_at_max_iterations(self):
        state = {"iteration": MAX_ITERATIONS}
        assert should_continue(state) == "done"

    def test_done_when_over_max_iterations(self):
        state = {"iteration": MAX_ITERATIONS + 1}
        assert should_continue(state) == "done"


# --- load_code_review_rule ---


class TestBundledPromptExists:
    def test_bundled_prompt_file_exists(self):
        assert BUNDLED_REVIEW_PROMPT.exists(), f"Bundled prompt not found at {BUNDLED_REVIEW_PROMPT}"

    def test_bundled_prompt_is_not_empty(self):
        content = BUNDLED_REVIEW_PROMPT.read_text().strip()
        assert len(content) > 100, "Bundled prompt appears too short"

    def test_bundled_prompt_contains_required_sections(self):
        content = BUNDLED_REVIEW_PROMPT.read_text()
        assert "#### Critical" in content
        assert "#### Major" in content
        assert "#### Minor" in content
        assert "#### Enhancement" in content


class TestLoadCodeReviewRule:
    def test_prefers_bundled_prompt(self, tmp_path):
        bundled = tmp_path / "bundled.md"
        bundled.write_text("Bundled review prompt.\n")
        cursor_rule = tmp_path / "cursor-rule.md"
        cursor_rule.write_text("Cursor command rule.\n")
        with patch("review_loop.BUNDLED_REVIEW_PROMPT", bundled), \
             patch("review_loop.CODE_REVIEW_RULE", cursor_rule):
            result = load_code_review_rule()
            assert "Bundled review prompt" in result

    def test_falls_back_to_cursor_rule(self, tmp_path):
        missing_bundled = tmp_path / "nonexistent_bundled.md"
        cursor_rule = tmp_path / "code-review.md"
        cursor_rule.write_text("---\ncommand: /code-review\n---\nReview the code.\n")
        with patch("review_loop.BUNDLED_REVIEW_PROMPT", missing_bundled), \
             patch("review_loop.CODE_REVIEW_RULE", cursor_rule):
            result = load_code_review_rule()
            assert "Review the code." in result

    def test_returns_empty_when_both_missing(self, tmp_path):
        missing_bundled = tmp_path / "nonexistent_bundled.md"
        missing_rule = tmp_path / "nonexistent.md"
        with patch("review_loop.BUNDLED_REVIEW_PROMPT", missing_bundled), \
             patch("review_loop.CODE_REVIEW_RULE", missing_rule):
            result = load_code_review_rule()
            assert result == ""


# --- Graph structure ---


class TestGraphStructure:
    def test_graph_builds_without_error(self):
        graph = build_graph()
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        graph = build_graph()
        node_names = set(graph.get_graph().nodes.keys())
        assert "reviewers" in node_names
        assert "judge" in node_names
        assert "implementer" in node_names
        assert "finalize_early" in node_names
        assert "final_validation" in node_names

    def test_reviewer_models_configured(self):
        assert len(REVIEWER_MODELS) == 3
        for model, filename in REVIEWER_MODELS:
            assert isinstance(model, str)
            assert filename.endswith(".md")


# --- Constants ---


class TestConstants:
    def test_max_iterations(self):
        assert MAX_ITERATIONS == 8

    def test_review_dir_name(self):
        assert REVIEW_DIR_NAME == ".code-review"

    def test_final_validation_prefix(self):
        assert FINAL_VALIDATION_PREFIX == "final_validation"


# --- run_judge validation ---


class TestJudgeValidation:
    @pytest.mark.asyncio
    async def test_raises_when_no_review_files_for_iteration(self, tmp_path):
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        # Create a file for a different iteration prefix.
        (review_dir / "iter1_review_gpt5_codex.md").write_text("review content")
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": [str(review_dir / "iter1_review_gpt5_codex.md")],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        with pytest.raises(RuntimeError, match="No review files found for iteration 0"):
            await run_judge(state)

    @pytest.mark.asyncio
    async def test_raises_when_review_file_is_empty(self, tmp_path):
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        with patch("review_loop.get_diff", return_value="fake diff"):
            with pytest.raises(RuntimeError, match="Review file is empty"):
                await run_judge(state)

    @pytest.mark.asyncio
    async def test_raises_when_review_file_missing_on_disk(self, tmp_path):
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            files.append(str(review_dir / f"iter0_{filename}"))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        with patch("review_loop.get_diff", return_value="fake diff"):
            with pytest.raises(RuntimeError, match="Review file missing on disk"):
                await run_judge(state)


# --- judge resolved issues ---


class TestJudgeResolvedIssues:
    @pytest.mark.asyncio
    async def test_judge_prompt_includes_resolved_issues(self, tmp_path):
        """When resolved_issues is non-empty, the judge prompt should include them."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter1_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\nNone\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 1,
            "review_passes_completed": 1,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": ["Iteration 0 resolved: SQL injection in auth.py:42"],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        captured_prompt = None

        call_count = 0

        async def mock_agent(prompt, model, workdir, read_only=False):
            nonlocal captured_prompt, call_count
            call_count += 1
            if call_count == 1:
                captured_prompt = prompt
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            await run_judge(state)
            assert captured_prompt is not None
            assert "PREVIOUSLY RESOLVED" in captured_prompt
            assert "SQL injection in auth.py:42" in captured_prompt

    @pytest.mark.asyncio
    async def test_judge_prompt_omits_resolved_when_empty(self, tmp_path):
        """When resolved_issues is empty, the judge prompt should not include the section."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\nNone\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        captured_prompt = None
        call_count = 0

        async def mock_agent(prompt, model, workdir, read_only=False):
            nonlocal captured_prompt, call_count
            call_count += 1
            if call_count == 1:
                captured_prompt = prompt
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            await run_judge(state)
            assert captured_prompt is not None
            assert "PREVIOUSLY RESOLVED" not in captured_prompt

    @pytest.mark.asyncio
    async def test_reformatter_normalizes_nonstandard_output(self, tmp_path):
        """The reformatter should be called after the judge to normalize headers."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\n- Bug\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        calls = []

        async def mock_agent(prompt, model, workdir, read_only=False):
            calls.append(prompt)
            if len(calls) == 1:
                # Judge returns non-standard format.
                return "**1 Major validated:**\n1. Bug\n"
            # Reformatter returns normalized format.
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\n- Bug\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            result = await run_judge(state)
            assert len(calls) == 2
            assert "Reformat" in calls[1]
            assert result["has_critical_or_major"] is True
            # The written file should contain the reformatted output.
            written = (review_dir / "iter0_combined.md").read_text()
            assert "#### Major (validated)" in written

    @pytest.mark.asyncio
    async def test_reformatter_warns_when_output_still_nonstandard(self, tmp_path):
        """When both judge and reformatter produce non-standard output, a warning should be emitted."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\n- Bug\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }

        async def mock_agent(prompt, model, workdir, read_only=False):
            return "**1 Major validated:**\n1. Bug\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent), \
             patch("review_loop.print") as mock_print:
            await run_judge(state)
            warnings = [c[0][0] for c in mock_print.call_args_list if "still lacks #### headers" in str(c)]
            assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_judge_uses_agent_mode_reformatter_uses_read_only(self, tmp_path):
        """The primary judge call should use agent mode (read_only=False); the reformatter fallback should remain read_only=True."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\n- Bug\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        call_kwargs = []

        async def mock_agent(prompt, model, workdir, read_only=False):
            call_kwargs.append({"read_only": read_only})
            if len(call_kwargs) == 1:
                return "**1 Major validated:**\n1. Bug\n"
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\n- Bug\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            await run_judge(state)
            assert len(call_kwargs) == 2
            assert call_kwargs[0]["read_only"] is False, "Primary judge call should use agent mode"
            assert call_kwargs[1]["read_only"] is True, "Reformatter fallback should be read_only"

    @pytest.mark.asyncio
    async def test_reformatter_not_called_when_headers_present(self, tmp_path):
        """When the judge already uses correct #### headers, skip the reformatter."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\nNone\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        call_count = 0

        async def mock_agent(prompt, model, workdir, read_only=False):
            nonlocal call_count
            call_count += 1
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"

        with patch("review_loop.get_diff", return_value="fake diff"), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            await run_judge(state)
            assert call_count == 1

    @pytest.mark.asyncio
    async def test_judge_prompt_includes_diff(self, tmp_path):
        """The judge prompt should include the diff so it can verify factual claims against the code."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("#### Critical\nNone\n\n#### Major\nNone\n")
            files.append(str(p))
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": files,
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "resolved_issues": [],
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        captured_prompt = None

        async def mock_agent(prompt, model, workdir, read_only=False):
            nonlocal captured_prompt
            if captured_prompt is None:
                captured_prompt = prompt
            return "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"

        fake_diff = "diff --git a/waf.tf b/waf.tf\n+Resource = aws_cloudwatch_log_group.waf.arn"
        with patch("review_loop.get_diff", return_value=fake_diff), \
             patch("review_loop.run_cursor_agent", side_effect=mock_agent):
            await run_judge(state)
            assert captured_prompt is not None
            assert "DIFF UNDER REVIEW" in captured_prompt
            assert fake_diff in captured_prompt


# --- run_review_loop ---


class TestRunReviewLoop:
    @pytest.mark.asyncio
    async def test_branch_scope_requires_branch_arg(self):
        from review_loop import run_review_loop
        with pytest.raises(ValueError, match="branch.*must not be empty"):
            await run_review_loop(workdir="/tmp", diff_scope="branch", branch="")


# --- run_implementer diff context ---


class TestImplementerDiffContext:
    @pytest.mark.asyncio
    async def test_implementer_prompt_includes_diff(self, tmp_path):
        """run_implementer should pass the current diff to cursor-agent."""
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 1,
            "review_files": [],
            "combined_report": "#### Critical\n- Fix the bug\n",
            "has_critical_or_major": True,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        fake_diff = "diff --git a/foo.py\n+new line"
        with patch("review_loop.get_diff", return_value=fake_diff) as mock_diff, \
             patch("review_loop.run_cursor_agent", return_value="Applied fixes.") as mock_agent:
            result = await run_implementer(state)
            mock_diff.assert_called_once()
            prompt_arg = mock_agent.call_args[0][0]
            assert "--- CURRENT DIFF ---" in prompt_arg
            assert fake_diff in prompt_arg
            assert "--- CONSOLIDATED REVIEW" in prompt_arg
            assert result["iteration"] == 1
            assert "resolved_issues" in result

    @pytest.mark.asyncio
    async def test_implementer_returns_early_on_empty_diff(self, tmp_path):
        """run_implementer should return early when get_diff returns empty string."""
        state: ReviewState = {
            "iteration": 1,
            "review_passes_completed": 1,
            "review_files": [],
            "combined_report": "#### Critical\n- Fix the bug\n",
            "has_critical_or_major": True,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        with patch("review_loop.get_diff", return_value="") as mock_diff, \
             patch("review_loop.run_cursor_agent") as mock_agent:
            result = await run_implementer(state)
            mock_diff.assert_called_once()
            mock_agent.assert_not_called()
            assert result["iteration"] == 2

    @pytest.mark.asyncio
    async def test_implementer_wraps_get_diff_errors(self, tmp_path):
        """run_implementer should wrap get_diff exceptions with context."""
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 1,
            "review_files": [],
            "combined_report": "#### Critical\n- Fix the bug\n",
            "has_critical_or_major": True,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        with patch("review_loop.get_diff", side_effect=RuntimeError("git diff failed")):
            with pytest.raises(RuntimeError, match="Implementer failed to obtain diff"):
                await run_implementer(state)


# --- run_cursor_agent ---


class TestRunCursorAgent:
    @pytest.mark.asyncio
    async def test_raises_when_cursor_agent_not_found(self):
        with patch("asyncio.create_subprocess_exec", side_effect=FileNotFoundError):
            with pytest.raises(CursorAgentError, match="cursor-agent not found"):
                await run_cursor_agent("prompt", model="claude-4.6-opus-high-thinking", workdir="/tmp")

    @pytest.mark.asyncio
    async def test_raises_when_cursor_agent_returns_empty_stdout(self):
        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (b"", b"some stderr")
        mock_proc.returncode = 0
        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            with pytest.raises(CursorAgentError, match="cursor-agent produced empty output"):
                await run_cursor_agent("prompt", model="claude-4.6-opus-high-thinking", workdir="/tmp")

    @pytest.mark.asyncio
    async def test_raises_when_cursor_agent_returns_whitespace_only_stdout(self):
        mock_proc = AsyncMock()
        mock_proc.communicate.return_value = (b"   \n  ", b"")
        mock_proc.returncode = 0
        with patch("asyncio.create_subprocess_exec", return_value=mock_proc):
            with pytest.raises(CursorAgentError, match="cursor-agent produced empty output"):
                await run_cursor_agent("prompt", model="claude-4.6-opus-high-thinking", workdir="/tmp")

    @pytest.mark.asyncio
    async def test_retries_transient_cli_config_rename_error(self):
        transient_proc = AsyncMock()
        transient_proc.communicate.return_value = (
            b"",
            b"Error: ENOENT: no such file or directory, rename '/home/user/.cursor/cli-config.json.tmp' -> '/home/user/.cursor/cli-config.json'",
        )
        transient_proc.returncode = 1

        success_proc = AsyncMock()
        success_proc.communicate.return_value = (b"#### Critical\nNone\n", b"")
        success_proc.returncode = 0

        with patch("asyncio.create_subprocess_exec", side_effect=[transient_proc, success_proc]) as mock_spawn:
            result = await run_cursor_agent("prompt", model="claude-4.6-opus-high-thinking", workdir="/tmp")
            assert result == "#### Critical\nNone"
            assert mock_spawn.call_count == 2


# --- run_reviewers partial failure ---


class TestRunReviewersPartialFailure:
    @pytest.mark.asyncio
    async def test_succeeds_when_one_reviewer_fails(self, tmp_path):
        """A single reviewer failure should not abort the entire review pass."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
            "skip_unblocked": False,
            "unblocked_context": "",
        }

        async def mock_cursor_agent(prompt, model, workdir, read_only=False):
            if model == "gemini-3.1-pro":
                raise CursorAgentError("cursor-agent timed out")
            return "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"

        fake_diff = "diff --git a/foo.py\n+new line"
        with patch("review_loop.get_diff", return_value=fake_diff), \
             patch("review_loop.run_cursor_agent", side_effect=mock_cursor_agent), \
             patch("review_loop.load_code_review_rule", return_value=""):
            result = await run_reviewers(state)
            assert len(result["review_files"]) == 2

    @pytest.mark.asyncio
    async def test_raises_when_all_reviewers_fail(self, tmp_path):
        """If every reviewer fails, the node should raise."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 0,
            "review_files": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
            "skip_unblocked": False,
            "unblocked_context": "",
        }

        async def mock_cursor_agent(prompt, model, workdir, read_only=False):
            raise CursorAgentError("cursor-agent timed out")

        fake_diff = "diff --git a/foo.py\n+new line"
        with patch("review_loop.get_diff", return_value=fake_diff), \
             patch("review_loop.run_cursor_agent", side_effect=mock_cursor_agent), \
             patch("review_loop.load_code_review_rule", return_value=""):
            with pytest.raises(RuntimeError, match="All reviewers failed"):
                await run_reviewers(state)


# --- git fetch in branch mode ---


class TestFinalizeEarly:
    @pytest.mark.asyncio
    async def test_renames_iter_files_to_final_validation(self, tmp_path):
        """finalize_early should rename iterN files to final_validation files."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        review_files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter1_{filename}"
            p.write_text("review content")
            review_files.append(str(p))
        combined = review_dir / "iter1_combined.md"
        combined.write_text("combined content")
        state: ReviewState = {
            "iteration": 1,
            "review_passes_completed": 2,
            "review_files": review_files,
            "combined_report": "combined content",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        result = await finalize_early(state)
        for _, filename in REVIEWER_MODELS:
            assert not (review_dir / f"iter1_{filename}").exists()
            assert (review_dir / f"final_validation_{filename}").exists()
        assert not (review_dir / "iter1_combined.md").exists()
        assert (review_dir / "final_validation_combined.md").exists()
        assert result["review_passes_completed"] == 2
        assert result["ran_final_validation"] is False

    @pytest.mark.asyncio
    async def test_does_not_increment_review_passes(self, tmp_path):
        """finalize_early should not add a review pass since no new review was run."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        review_files = []
        for _, filename in REVIEWER_MODELS:
            p = review_dir / f"iter0_{filename}"
            p.write_text("review content")
            review_files.append(str(p))
        combined = review_dir / "iter0_combined.md"
        combined.write_text("combined content")
        state: ReviewState = {
            "iteration": 0,
            "review_passes_completed": 1,
            "review_files": review_files,
            "combined_report": "combined content",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
        }
        result = await finalize_early(state)
        assert result["review_passes_completed"] == 1
        assert result["ran_final_validation"] is False


class TestFinalValidation:
    @pytest.mark.asyncio
    async def test_produces_final_validation_files(self, tmp_path):
        """run_final_validation should write final_validation_{model}.md and final_validation_combined.md."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        state: ReviewState = {
            "iteration": 2,
            "review_passes_completed": 2,
            "review_files": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
            "skip_unblocked": False,
            "unblocked_context": "",
        }
        fake_diff = "diff --git a/foo.py\n+new line"
        review_content = "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"
        combined_content = "#### Critical (validated)\nNone\n\n#### Major (validated)\nNone\n"

        call_count = 0

        async def mock_cursor_agent(prompt, model, workdir, read_only=False):
            nonlocal call_count
            call_count += 1
            if model == JUDGE_MODEL:
                return combined_content
            return review_content

        with patch("review_loop.get_diff", return_value=fake_diff), \
             patch("review_loop.run_cursor_agent", side_effect=mock_cursor_agent), \
             patch("review_loop.load_code_review_rule", return_value=""):
            result = await run_final_validation(state)
            assert result["review_passes_completed"] == 3
            assert result["ran_final_validation"] is True
            # Check that final_validation files were created.
            for _, filename in REVIEWER_MODELS:
                assert (review_dir / f"final_validation_{filename}").exists()
            assert (review_dir / "final_validation_combined.md").exists()

    @pytest.mark.asyncio
    async def test_final_validation_clean_diff_writes_clean_reports(self, tmp_path):
        """When diff is empty, final_validation should write clean reports and skip judge."""
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir(exist_ok=True)
        state: ReviewState = {
            "iteration": 1,
            "review_passes_completed": 1,
            "review_files": [],
            "combined_report": "",
            "has_critical_or_major": False,
            "ran_final_validation": False,
            "workdir": str(tmp_path),
            "diff_scope": DiffScope.UNSTAGED,
            "branch": "",
            "base_branch": "main",
            "skip_unblocked": False,
            "unblocked_context": "",
        }
        with patch("review_loop.get_diff", return_value=""), \
             patch("review_loop.load_code_review_rule", return_value=""):
            result = await run_final_validation(state)
            assert result["has_critical_or_major"] is False
            assert result["ran_final_validation"] is True
            assert (review_dir / "final_validation_combined.md").exists()


class TestBranchRefFallback:
    def test_branch_falls_back_to_local_ref_when_remote_missing(self):
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        # _resolve_branch_ref("main", head_branch="feature"): local "main", then remote "origin/main".
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("feature", head_branch="feature"): always 2 calls (local, remote).
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="abc123\n", stderr="")
        diff_result = MagicMock(returncode=0, stdout="diff --git a/baz.py\n+line\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, diff_result]) as mock_run:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main")
            assert result == "diff --git a/baz.py\n+line"
            mock_run.assert_any_call(
                ["git", "merge-base", "origin/main", "feature"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )

    def test_branch_raises_when_neither_remote_nor_local_ref_exists(self):
        # HEAD is on "ghost" so the HEAD check passes, but _resolve_branch_ref fails.
        fetch_result = MagicMock(returncode=0, stderr="")
        rev_parse_result = MagicMock(returncode=0, stdout="ghost\n")
        # _resolve_branch_ref("main", head_branch="ghost"): local exists, remote exists.
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("ghost", head_branch="ghost"): head matches but local missing, remote also missing.
        resolve_branch_local = MagicMock(returncode=1)
        resolve_branch_remote = MagicMock(returncode=1)
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote]):
            with pytest.raises(RuntimeError, match="Neither 'origin/ghost' nor 'ghost' exists"):
                get_diff("/tmp/repo", DiffScope.BRANCH, branch="ghost", base_branch="main")


class TestBranchFetch:
    def test_branch_warns_when_fetch_fails(self):
        fetch_result = MagicMock(returncode=128, stderr="fatal: could not read from remote\n")
        rev_parse_result = MagicMock(returncode=0, stdout="feature\n")
        # _resolve_branch_ref("main", head_branch="feature"): local, then remote.
        resolve_base_local = MagicMock(returncode=0)
        resolve_base_remote = MagicMock(returncode=0)
        # _resolve_branch_ref("feature", head_branch="feature"): always 2 calls (local, remote).
        resolve_branch_local = MagicMock(returncode=0)
        resolve_branch_remote = MagicMock(returncode=0)
        merge_base_result = MagicMock(returncode=0, stdout="abc123\n", stderr="")
        diff_result = MagicMock(returncode=0, stdout="diff --git a/baz.py\n+line\n")
        with patch("subprocess.run", side_effect=[fetch_result, rev_parse_result, resolve_base_local, resolve_base_remote, resolve_branch_local, resolve_branch_remote, merge_base_result, diff_result]) as mock_run, \
             patch("review_loop.print") as mock_print:
            result = get_diff("/tmp/repo", DiffScope.BRANCH, branch="feature", base_branch="main")
            assert result == "diff --git a/baz.py\n+line"
            mock_print.assert_called_once()
            warning = mock_print.call_args[0][0]
            assert "git fetch origin failed" in warning
            mock_run.assert_any_call(
                ["git", "merge-base", "origin/main", "feature"],
                cwd="/tmp/repo", capture_output=True, text=True,
            )


# --- _resolve_branch_ref prefers local when HEAD matches ---


class TestResolveBranchRefPrefersLocal:
    def test_prefers_local_when_head_is_on_branch(self):
        """When HEAD is on the branch, _resolve_branch_ref should return the local ref even if remote exists."""
        from review_loop import _resolve_branch_ref
        local_ok = MagicMock(returncode=0)
        remote_ok = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[local_ok, remote_ok]):
            result = _resolve_branch_ref("feature", "/tmp/repo", head_branch="feature")
            assert result == "feature"

    def test_prefers_remote_when_head_differs(self):
        """When HEAD is NOT on the branch, _resolve_branch_ref should prefer origin/<name>."""
        from review_loop import _resolve_branch_ref
        local_ok = MagicMock(returncode=0)
        remote_ok = MagicMock(returncode=0)
        with patch("subprocess.run", side_effect=[local_ok, remote_ok]):
            result = _resolve_branch_ref("feature", "/tmp/repo", head_branch="main")
            assert result == "origin/feature"


# --- run_review_loop --no-clean ---


class TestCleanLlmScratchFiles:
    def test_removes_review_md_files(self, tmp_path):
        (tmp_path / "review.md").write_text("scratch")
        (tmp_path / "review_report.md").write_text("scratch")
        (tmp_path / "code_review.md").write_text("scratch")
        (tmp_path / "code_review_final.md").write_text("scratch")
        (tmp_path / "unrelated.md").write_text("keep")
        _clean_llm_scratch_files(str(tmp_path))
        assert not (tmp_path / "review.md").exists()
        assert not (tmp_path / "review_report.md").exists()
        assert not (tmp_path / "code_review.md").exists()
        assert not (tmp_path / "code_review_final.md").exists()
        assert (tmp_path / "unrelated.md").exists()

    def test_does_not_remove_directories(self, tmp_path):
        (tmp_path / "review_dir.md").mkdir()
        _clean_llm_scratch_files(str(tmp_path))
        assert (tmp_path / "review_dir.md").exists()

    def test_noop_on_clean_directory(self, tmp_path):
        _clean_llm_scratch_files(str(tmp_path))


class TestRunReviewLoopNoClean:
    @pytest.mark.asyncio
    async def test_no_clean_preserves_existing_artifacts(self, tmp_path):
        """When clean=False, existing .code-review/ contents should not be deleted."""
        from review_loop import run_review_loop
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        sentinel = review_dir / "previous_run.md"
        sentinel.write_text("old artifact")

        with patch("review_loop.build_graph") as mock_graph:
            mock_compiled = AsyncMock()
            mock_compiled.ainvoke.return_value = {
                "review_passes_completed": 1,
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
            }
            mock_graph.return_value = mock_compiled
            await run_review_loop(workdir=str(tmp_path), clean=False)
            assert sentinel.exists(), "Existing artifact should be preserved when clean=False"

    @pytest.mark.asyncio
    async def test_clean_removes_existing_artifacts(self, tmp_path):
        """When clean=True (default), existing .code-review/ contents should be removed."""
        from review_loop import run_review_loop
        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()
        sentinel = review_dir / "previous_run.md"
        sentinel.write_text("old artifact")

        with patch("review_loop.build_graph") as mock_graph:
            mock_compiled = AsyncMock()
            mock_compiled.ainvoke.return_value = {
                "review_passes_completed": 1,
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
            }
            mock_graph.return_value = mock_compiled
            await run_review_loop(workdir=str(tmp_path), clean=True)
            assert not sentinel.exists(), "Existing artifact should be removed when clean=True"


# --- load_findings_for_repo ---


class TestLoadFindingsForRepo:
    """Tests for the runtime findings loader."""

    def _make_repo(self, tmp_path, remote_url):
        """Create a git repo with the given remote URL."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, check=True)
        subprocess.run(["git", "remote", "add", "origin", remote_url], cwd=str(tmp_path), capture_output=True, check=True)
        return str(tmp_path)

    def test_loads_matching_findings_file(self, tmp_path):
        workdir = self._make_repo(tmp_path, "git@github.com:acme/widget.git")
        findings_dir = FINDINGS_DIR
        findings_dir.mkdir(parents=True, exist_ok=True)
        findings_file = findings_dir / "acme_widget.md"
        findings_file.write_text("---\nname: acme widget findings\n---\n\n## Security\n- Validate redirects\n")
        try:
            result = load_findings_for_repo(workdir)
            assert "Validate redirects" in result
        finally:
            findings_file.unlink(missing_ok=True)

    def test_returns_empty_when_no_findings_file(self, tmp_path):
        workdir = self._make_repo(tmp_path, "git@github.com:acme/nonexistent-repo.git")
        result = load_findings_for_repo(workdir)
        assert result == ""

    def test_returns_empty_when_no_remote(self, tmp_path):
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, check=True)
        result = load_findings_for_repo(str(tmp_path))
        assert result == ""

    def test_handles_https_remote(self, tmp_path):
        workdir = self._make_repo(tmp_path, "https://github.com/acme/widget.git")
        findings_dir = FINDINGS_DIR
        findings_dir.mkdir(parents=True, exist_ok=True)
        findings_file = findings_dir / "acme_widget.md"
        findings_file.write_text("## Correctness\n- Check edge cases\n")
        try:
            result = load_findings_for_repo(workdir)
            assert "Check edge cases" in result
        finally:
            findings_file.unlink(missing_ok=True)

    def test_handles_remote_without_dotgit_suffix(self, tmp_path):
        workdir = self._make_repo(tmp_path, "https://github.com/acme/widget")
        findings_dir = FINDINGS_DIR
        findings_dir.mkdir(parents=True, exist_ok=True)
        findings_file = findings_dir / "acme_widget.md"
        findings_file.write_text("## Performance\n- Batch queries\n")
        try:
            result = load_findings_for_repo(workdir)
            assert "Batch queries" in result
        finally:
            findings_file.unlink(missing_ok=True)

    def test_strips_frontmatter(self, tmp_path):
        workdir = self._make_repo(tmp_path, "git@github.com:acme/stripped.git")
        findings_dir = FINDINGS_DIR
        findings_dir.mkdir(parents=True, exist_ok=True)
        findings_file = findings_dir / "acme_stripped.md"
        findings_file.write_text("---\nname: test\ndescription: test findings\ntype: reference\n---\n\n## Security\n- Rule one\n")
        try:
            result = load_findings_for_repo(workdir)
            assert result.startswith("## Security")
            assert "name: test" not in result
        finally:
            findings_file.unlink(missing_ok=True)


class TestFindingsInjectedIntoReviewerPrompt:
    """Verify that findings content is appended to the reviewer prompt."""

    @pytest.mark.asyncio
    async def test_findings_appear_in_reviewer_prompt(self, tmp_path):
        """When a findings file exists, its content should appear in the prompt sent to cursor-agent."""
        # Set up a git repo with a remote matching a findings file.
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, check=True)
        subprocess.run(["git", "remote", "add", "origin", "git@github.com:testorg/testrepo.git"], cwd=str(tmp_path), capture_output=True, check=True)

        findings_dir = FINDINGS_DIR
        findings_dir.mkdir(parents=True, exist_ok=True)
        findings_file = findings_dir / "testorg_testrepo.md"
        findings_file.write_text("## Known Anti-Patterns\n- Never use eval()\n")

        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()

        captured_prompts = []

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            captured_prompts.append(prompt)
            return "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"

        try:
            with patch("review_loop.run_cursor_agent", side_effect=fake_cursor_agent), \
                 patch("review_loop.get_diff", return_value="diff --git a/foo.py\n+print('hello')"):
                state: ReviewState = {
                    "iteration": 0,
                    "review_passes_completed": 0,
                    "review_files": [],
                    "resolved_issues": [],
                    "combined_report": "",
                    "has_critical_or_major": False,
                    "ran_final_validation": False,
                    "workdir": str(tmp_path),
                    "diff_scope": "unstaged",
                    "branch": "",
                    "base_branch": "main",
                    "skip_unblocked": False,
                    "unblocked_context": "",
                }
                await run_reviewers(state)
                assert len(captured_prompts) == len(REVIEWER_MODELS)
                for prompt in captured_prompts:
                    assert "Never use eval()" in prompt
                # Context artifact should be written with findings content.
                context_file = tmp_path / REVIEW_DIR_NAME / "iter0_context.md"
                assert context_file.exists()
                assert "Never use eval()" in context_file.read_text()
        finally:
            findings_file.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_no_findings_still_works(self, tmp_path):
        """When no findings file exists, reviewers should still run normally."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, check=True)
        subprocess.run(["git", "remote", "add", "origin", "git@github.com:testorg/nope.git"], cwd=str(tmp_path), capture_output=True, check=True)

        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"

        with patch("review_loop.run_cursor_agent", side_effect=fake_cursor_agent), \
             patch("review_loop.get_diff", return_value="diff --git a/foo.py\n+print('hello')"):
            state: ReviewState = {
                "iteration": 0,
                "review_passes_completed": 0,
                "review_files": [],
                "resolved_issues": [],
                "combined_report": "",
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
                "branch": "",
                "base_branch": "main",
                "skip_unblocked": False,
                "unblocked_context": "",
            }
            result = await run_reviewers(state)
            assert len(result["review_files"]) == len(REVIEWER_MODELS)


# --- fetch_unblocked_context ---


class TestFetchUnblockedContext:
    @pytest.mark.asyncio
    async def test_returns_empty_when_no_token(self):
        with patch.dict("os.environ", {}, clear=True):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == ""

    @pytest.mark.asyncio
    async def test_returns_answer_on_success(self):
        put_resp = MagicMock(status_code=204)
        get_resp = MagicMock(status_code=200)
        get_resp.json.return_value = {
            "state": "complete",
            "answer": "Use snake_case for all functions.",
            "references": [{"htmlUrl": "https://confluence.example.com/standards"}],
        }

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp) as mock_put, \
             patch("review_loop.requests.get", return_value=get_resp) as mock_get, \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py", "bar.py"])

            assert "Use snake_case for all functions." in result
            assert "https://confluence.example.com/standards" in result
            mock_put.assert_called_once()
            put_call_kwargs = mock_put.call_args
            assert "question" in put_call_kwargs.kwargs.get("json", put_call_kwargs[1].get("json", {}))
            mock_get.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_empty_on_put_failure(self):
        put_resp = MagicMock(status_code=500)

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == ""

    @pytest.mark.asyncio
    async def test_returns_empty_on_timeout(self):
        put_resp = MagicMock(status_code=204)
        get_resp = MagicMock(status_code=200)
        get_resp.json.return_value = {"state": "processing"}

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp), \
             patch("review_loop.requests.get", return_value=get_resp), \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == ""

    @pytest.mark.asyncio
    async def test_returns_empty_on_network_error(self):
        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", side_effect=Exception("Connection refused")):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == ""

    @pytest.mark.asyncio
    async def test_answer_without_references(self):
        put_resp = MagicMock(status_code=204)
        get_resp = MagicMock(status_code=200)
        get_resp.json.return_value = {
            "state": "complete",
            "answer": "No special conventions found.",
            "references": [],
        }

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp), \
             patch("review_loop.requests.get", return_value=get_resp), \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == "No special conventions found."
            assert "References:" not in result

    @pytest.mark.asyncio
    async def test_includes_branch_in_question(self):
        put_resp = MagicMock(status_code=204)
        get_resp = MagicMock(status_code=200)
        get_resp.json.return_value = {
            "state": "complete",
            "answer": "PR context found.",
            "references": [],
        }

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp) as mock_put, \
             patch("review_loop.requests.get", return_value=get_resp), \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"], branch="feat/ASTL-5200-ai-user-server")
            assert result == "PR context found."
            question = mock_put.call_args.kwargs.get("json", mock_put.call_args[1].get("json", {}))["question"]
            assert "feat/ASTL-5200-ai-user-server" in question
            assert "Jira tickets" in question

    @pytest.mark.asyncio
    async def test_omits_branch_section_when_empty(self):
        put_resp = MagicMock(status_code=204)
        get_resp = MagicMock(status_code=200)
        get_resp.json.return_value = {
            "state": "complete",
            "answer": "No branch context.",
            "references": [],
        }

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp) as mock_put, \
             patch("review_loop.requests.get", return_value=get_resp), \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == "No branch context."
            question = mock_put.call_args.kwargs.get("json", mock_put.call_args[1].get("json", {}))["question"]
            assert "Jira tickets" not in question

    @pytest.mark.asyncio
    async def test_polls_until_complete(self):
        put_resp = MagicMock(status_code=204)
        processing_resp = MagicMock(status_code=200)
        processing_resp.json.return_value = {"state": "processing"}
        complete_resp = MagicMock(status_code=200)
        complete_resp.json.return_value = {
            "state": "complete",
            "answer": "Found after polling.",
            "references": [],
        }

        with patch.dict("os.environ", {"UNBLOCKED_API_TOKEN": "test-token"}), \
             patch("review_loop.requests.put", return_value=put_resp), \
             patch("review_loop.requests.get", side_effect=[processing_resp, processing_resp, complete_resp]), \
             patch("review_loop.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_unblocked_context("owner_repo", ["foo.py"])
            assert result == "Found after polling."


# --- Context artifact ---


class TestContextArtifact:
    """Verify that injected context (findings + Unblocked) is saved to a *_context.md file."""

    @pytest.mark.asyncio
    async def test_context_file_contains_both_sources(self, tmp_path):
        from review_loop import _fan_out_reviewers

        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"

        with patch("review_loop.run_cursor_agent", side_effect=fake_cursor_agent):
            await _fan_out_reviewers(
                diff="diff --git a/foo.py\n+print('hello')",
                rule_content="Review this.",
                workdir=str(tmp_path),
                review_dir=review_dir,
                file_prefix="iter0_",
                context_label="iteration 0",
                findings_content="- Never use eval()",
                unblocked_context="Use snake_case per team standard.",
            )

        context_file = review_dir / "iter0_context.md"
        assert context_file.exists()
        content = context_file.read_text()
        assert "KNOWN ANTI-PATTERNS" in content
        assert "Never use eval()" in content
        assert "ORGANIZATIONAL CONTEXT" in content
        assert "Use snake_case per team standard." in content

    @pytest.mark.asyncio
    async def test_no_context_file_when_both_empty(self, tmp_path):
        from review_loop import _fan_out_reviewers

        review_dir = tmp_path / REVIEW_DIR_NAME
        review_dir.mkdir()

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "#### Critical\nNone\n\n#### Major\nNone\n\n#### Minor\nNone\n\n#### Enhancement\nNone\n"

        with patch("review_loop.run_cursor_agent", side_effect=fake_cursor_agent):
            await _fan_out_reviewers(
                diff="diff --git a/foo.py\n+print('hello')",
                rule_content="Review this.",
                workdir=str(tmp_path),
                review_dir=review_dir,
                file_prefix="iter0_",
                context_label="iteration 0",
            )

        context_file = review_dir / "iter0_context.md"
        assert not context_file.exists()


# --- skip_unblocked flag ---


class TestFetchContext:
    @pytest.mark.asyncio
    async def test_skip_unblocked_prevents_api_call(self, tmp_path):
        """When skip_unblocked is True, fetch_context returns empty without calling the API."""
        with patch("review_loop.fetch_unblocked_context") as mock_fetch:
            state: ReviewState = {
                "iteration": 0,
                "review_passes_completed": 0,
                "review_files": [],
                "resolved_issues": [],
                "combined_report": "",
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
                "branch": "",
                "base_branch": "main",
                "skip_unblocked": True,
                "unblocked_context": "",
            }
            result = await fetch_context(state)
            assert result == {"unblocked_context": ""}
            mock_fetch.assert_not_called()

    @pytest.mark.asyncio
    async def test_fetches_context_when_enabled(self, tmp_path):
        """When skip_unblocked is False, fetch_context calls the Unblocked API."""
        subprocess.run(["git", "init"], cwd=str(tmp_path), capture_output=True, check=True)
        subprocess.run(["git", "remote", "add", "origin", "git@github.com:testorg/testrepo.git"], cwd=str(tmp_path), capture_output=True, check=True)

        with patch("review_loop.get_diff", return_value="diff --git a/foo.py b/foo.py\n+print('hello')"), \
             patch("review_loop.fetch_unblocked_context", return_value="Use snake_case per team standard.") as mock_fetch:
            state: ReviewState = {
                "iteration": 0,
                "review_passes_completed": 0,
                "review_files": [],
                "resolved_issues": [],
                "combined_report": "",
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
                "branch": "",
                "base_branch": "main",
                "skip_unblocked": False,
                "unblocked_context": "",
            }
            result = await fetch_context(state)
            assert result == {"unblocked_context": "Use snake_case per team standard."}
            mock_fetch.assert_called_once_with("testorg/testrepo", ["foo.py"], branch="")

    @pytest.mark.asyncio
    async def test_returns_empty_on_empty_diff(self, tmp_path):
        """When the diff is empty, fetch_context returns empty without calling the API."""
        with patch("review_loop.get_diff", return_value=""), \
             patch("review_loop.fetch_unblocked_context") as mock_fetch:
            state: ReviewState = {
                "iteration": 0,
                "review_passes_completed": 0,
                "review_files": [],
                "resolved_issues": [],
                "combined_report": "",
                "has_critical_or_major": False,
                "ran_final_validation": False,
                "workdir": str(tmp_path),
                "diff_scope": "unstaged",
                "branch": "",
                "base_branch": "main",
                "skip_unblocked": False,
                "unblocked_context": "",
            }
            result = await fetch_context(state)
            assert result == {"unblocked_context": ""}
            mock_fetch.assert_not_called()
