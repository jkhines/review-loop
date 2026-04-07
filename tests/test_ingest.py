"""Unit tests for ingest.py offline ingestion and distillation."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingest import (
    FINDINGS_DIR,
    MAX_CHARS_PER_BATCH,
    MAX_COMMENTS_PER_DISTILLATION,
    RepoAccessError,
    _check_repo_access,
    _consolidate_findings_async,
    _discover_repos,
    _distill_comments_async,
    _fetch_repo_comments,
    _format_comments_for_distillation,
    _read_existing_findings,
    _read_findings_generated_date,
    distill_comments,
    fetch_review_comments,
    run_ingestion,
    write_findings_file,
)


# --- _format_comments_for_distillation ---


class TestFormatComments:
    def test_basic_formatting(self):
        comments = [
            {"path": "src/app.py", "body": "Missing null check here", "diff_hunk": "+def foo():\n+  return bar", "pull_request_url": "https://api.github.com/repos/o/r/pulls/42", "created_at": "2024-01-15"},
        ]
        result = _format_comments_for_distillation(comments)
        assert "Comment 1 (PR #42, file: src/app.py)" in result
        assert "Missing null check here" in result
        assert "+def foo():" in result

    def test_truncation_at_max_chars(self):
        comments = [
            {"path": f"file{i}.py", "body": "x" * 1000, "diff_hunk": "", "pull_request_url": "", "created_at": ""}
            for i in range(500)
        ]
        result = _format_comments_for_distillation(comments)
        assert len(result) <= MAX_CHARS_PER_BATCH + 200  # Allow for truncation message.
        assert "[... truncated for length ...]" in result

    def test_respects_max_comments_limit(self):
        comments = [
            {"path": f"file{i}.py", "body": f"comment {i}", "diff_hunk": "", "pull_request_url": "", "created_at": ""}
            for i in range(MAX_COMMENTS_PER_DISTILLATION + 50)
        ]
        result = _format_comments_for_distillation(comments)
        assert f"Comment {MAX_COMMENTS_PER_DISTILLATION}" in result
        assert f"Comment {MAX_COMMENTS_PER_DISTILLATION + 1}" not in result

    def test_diff_hunk_shows_last_six_lines(self):
        hunk = "\n".join(f"line {i}" for i in range(20))
        comments = [{"path": "f.py", "body": "issue", "diff_hunk": hunk, "pull_request_url": "", "created_at": ""}]
        result = _format_comments_for_distillation(comments)
        assert "line 14" in result
        assert "line 0" not in result


# --- _discover_repos ---


class TestDiscoverRepos:
    def test_extracts_repos_from_search_results(self):
        search_response = json.dumps({
            "items": [
                {"repository_url": "https://api.github.com/repos/acme/backend"},
                {"repository_url": "https://api.github.com/repos/acme/frontend"},
                {"repository_url": "https://api.github.com/repos/acme/backend"},
            ]
        })
        with patch("ingest._run_gh", return_value=search_response):
            repos = _discover_repos("reviewer1", since=None)
        assert repos == ["acme/backend", "acme/frontend"]

    def test_handles_empty_results(self):
        with patch("ingest._run_gh", return_value=json.dumps({"items": []})):
            repos = _discover_repos("nobody", since=None)
        assert repos == []

    def test_handles_api_failure(self):
        with patch("ingest._run_gh", side_effect=RuntimeError("rate limit")):
            repos = _discover_repos("reviewer1", since=None)
        assert repos == []

    def test_paginates_across_pages(self):
        page1 = json.dumps({"items": [{"repository_url": "https://api.github.com/repos/a/b"}] * 100})
        page2 = json.dumps({"items": [{"repository_url": "https://api.github.com/repos/c/d"}]})
        with patch("ingest._run_gh", side_effect=[page1, page2]):
            repos = _discover_repos("reviewer1", since=None)
        assert "a/b" in repos
        assert "c/d" in repos


# --- _fetch_repo_comments ---


class TestFetchRepoComments:
    def test_filters_by_username(self):
        api_response = json.dumps([
            {"user": {"login": "target"}, "path": "a.py", "body": "fix this", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
            {"user": {"login": "other"}, "path": "b.py", "body": "looks good", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])
        with patch("ingest._run_gh", return_value=api_response):
            comments = _fetch_repo_comments("acme/repo", ["target"], since=None)
        assert len(comments) == 1
        assert comments[0]["body"] == "fix this"

    def test_paginates_across_pages(self):
        page1 = json.dumps([{"user": {"login": "u"}, "path": "f.py", "body": f"c{i}", "diff_hunk": "", "created_at": "", "pull_request_url": ""} for i in range(100)])
        page2 = json.dumps([{"user": {"login": "u"}, "path": "g.py", "body": "last", "diff_hunk": "", "created_at": "", "pull_request_url": ""}])
        with patch("ingest._run_gh", side_effect=[page1, page2]):
            comments = _fetch_repo_comments("acme/repo", ["u"], since=None)
        assert len(comments) == 101

    def test_handles_empty_response(self):
        with patch("ingest._run_gh", return_value="[]"):
            comments = _fetch_repo_comments("acme/repo", ["user1"], since=None)
        assert comments == []

    def test_matches_bot_suffix(self):
        """Passing 'cursor' should also match 'cursor[bot]'."""
        api_response = json.dumps([
            {"user": {"login": "cursor[bot]"}, "path": "a.py", "body": "issue found", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
            {"user": {"login": "other"}, "path": "b.py", "body": "lgtm", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])
        with patch("ingest._run_gh", return_value=api_response):
            comments = _fetch_repo_comments("acme/repo", ["cursor"], since=None)
        assert len(comments) == 1
        assert comments[0]["body"] == "issue found"

    def test_exact_bot_username_still_works(self):
        """Passing 'cursor[bot]' directly should work without doubling the suffix."""
        api_response = json.dumps([
            {"user": {"login": "cursor[bot]"}, "path": "a.py", "body": "issue found", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])
        with patch("ingest._run_gh", return_value=api_response):
            comments = _fetch_repo_comments("acme/repo", ["cursor[bot]"], since=None)
        assert len(comments) == 1


# --- fetch_review_comments ---


class TestFetchReviewComments:
    def test_uses_explicit_repos(self):
        api_response = json.dumps([
            {"user": {"login": "reviewer"}, "path": "x.py", "body": "issue", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])
        with patch("ingest._run_gh", return_value=api_response):
            result = fetch_review_comments(["reviewer"], repos=["acme/app"])
        assert "acme/app" in result
        assert len(result["acme/app"]) == 1

    def test_auto_discovers_repos(self):
        search_resp = json.dumps({"items": [{"repository_url": "https://api.github.com/repos/org/repo"}]})
        comments_resp = json.dumps([{"user": {"login": "rev"}, "path": "f.py", "body": "b", "diff_hunk": "", "created_at": "", "pull_request_url": ""}])
        with patch("ingest._run_gh", side_effect=[search_resp, comments_resp]):
            result = fetch_review_comments(["rev"])
        assert "org/repo" in result


# --- distill_comments ---


class TestDistillComments:
    @pytest.mark.asyncio
    async def test_calls_cursor_agent(self):
        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            assert "acme/app" in prompt
            assert read_only is True
            return "## Security\n- Validate inputs"

        with patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent):
            result = await _distill_comments_async("acme", "app", [
                {"path": "a.py", "body": "validate inputs", "diff_hunk": "", "pull_request_url": "", "created_at": ""},
            ])
        assert "Validate inputs" in result

    def test_sync_wrapper(self):
        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "## Security\n- Validate inputs"

        with patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent):
            result = distill_comments("acme", "app", [
                {"path": "a.py", "body": "validate inputs", "diff_hunk": "", "pull_request_url": "", "created_at": ""},
            ])
        assert "Validate inputs" in result


# --- write_findings_file ---


class TestWriteFindingsFile:
    def test_writes_file_with_frontmatter(self, tmp_path):
        with patch("ingest.FINDINGS_DIR", tmp_path):
            path = write_findings_file("acme", "widget", "## Security\n- Rule one\n")
        assert path.exists()
        content = path.read_text()
        assert "name: acme/widget reviewer findings" in content
        assert "## Security" in content
        assert "Rule one" in content

    def test_file_naming_convention(self, tmp_path):
        with patch("ingest.FINDINGS_DIR", tmp_path):
            path = write_findings_file("myorg", "myrepo", "content")
        assert path.name == "myorg_myrepo.md"


# --- run_ingestion ---


class TestRunIngestion:
    def test_full_pipeline(self, tmp_path):
        comments_resp = json.dumps([
            {"user": {"login": "rev"}, "path": "app.py", "body": "always validate", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "## Security\n- Always validate user input"

        with patch("ingest._run_gh", return_value=comments_resp), \
             patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent), \
             patch("ingest.FINDINGS_DIR", tmp_path):
            run_ingestion(["rev"], repos=["acme/app"])

        output = tmp_path / "acme_app.md"
        assert output.exists()
        assert "Always validate" in output.read_text()

    def test_no_comments_prints_warning(self, capsys):
        with patch("ingest._check_repo_access"), \
             patch("ingest.fetch_review_comments", return_value={}):
            run_ingestion(["nobody"], repos=["acme/empty"])
        assert "No review comments found" in capsys.readouterr().err


# --- _check_repo_access ---


class TestCheckRepoAccess:
    def test_accessible_repo_passes(self):
        with patch("ingest._run_gh", return_value='{"full_name": "acme/app"}'):
            _check_repo_access(["acme/app"])

    def test_not_found_raises(self):
        with patch("ingest._run_gh", side_effect=RuntimeError("gh api repos/acme/app failed: Not Found (HTTP 404)")):
            with pytest.raises(RepoAccessError, match="acme/app"):
                _check_repo_access(["acme/app"])

    def test_saml_enforcement_raises(self):
        with patch("ingest._run_gh", side_effect=RuntimeError("gh api repos/acme/app failed: Resource protected by organization SAML enforcement")):
            with pytest.raises(RepoAccessError, match="SAML"):
                _check_repo_access(["acme/app"])

    def test_multiple_repos_reports_all_failures(self):
        def side_effect(args):
            repo = args[1]  # "repos/owner/name" -> extract from args
            if "good" in repo:
                return '{"full_name": "acme/good"}'
            raise RuntimeError(f"gh api {repo} failed: Not Found (HTTP 404)")

        with patch("ingest._run_gh", side_effect=side_effect):
            with pytest.raises(RepoAccessError, match="acme/bad"):
                _check_repo_access(["acme/good", "acme/bad"])

    def test_run_ingestion_checks_access(self):
        """run_ingestion should fail fast when repos are inaccessible."""
        with patch("ingest._run_gh", side_effect=RuntimeError("Not Found (HTTP 404)")):
            with pytest.raises(RepoAccessError):
                run_ingestion(["reviewer"], repos=["acme/nope"])


# --- _read_findings_generated_date ---


class TestReadFindingsGeneratedDate:
    def test_reads_date_from_frontmatter(self, tmp_path):
        findings = tmp_path / "acme_app.md"
        findings.write_text("---\nname: acme/app\ngenerated: 2026-03-15T10:00:00Z\n---\n\n## Rules\n")
        with patch("ingest.FINDINGS_DIR", tmp_path):
            result = _read_findings_generated_date("acme", "app")
        assert result == "2026-03-15T10:00:00Z"

    def test_returns_none_when_no_file(self, tmp_path):
        with patch("ingest.FINDINGS_DIR", tmp_path):
            result = _read_findings_generated_date("acme", "missing")
        assert result is None

    def test_returns_none_when_no_generated_field(self, tmp_path):
        findings = tmp_path / "acme_app.md"
        findings.write_text("---\nname: acme/app\n---\n\n## Rules\n")
        with patch("ingest.FINDINGS_DIR", tmp_path):
            result = _read_findings_generated_date("acme", "app")
        assert result is None


# --- _read_existing_findings ---


class TestReadExistingFindings:
    def test_reads_body_without_frontmatter(self, tmp_path):
        findings = tmp_path / "acme_app.md"
        findings.write_text("---\nname: acme/app\ngenerated: 2026-03-15T10:00:00Z\n---\n\n## Security\n- Rule one\n")
        with patch("ingest.FINDINGS_DIR", tmp_path):
            result = _read_existing_findings("acme", "app")
        assert result == "## Security\n- Rule one"

    def test_returns_empty_when_no_file(self, tmp_path):
        with patch("ingest.FINDINGS_DIR", tmp_path):
            result = _read_existing_findings("acme", "missing")
        assert result == ""


# --- _consolidate_findings_async ---


class TestConsolidateFindings:
    @pytest.mark.asyncio
    async def test_calls_cursor_agent_with_both_sets(self):
        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            assert "EXISTING RULES" in prompt
            assert "NEW RULES" in prompt
            assert "Rule one" in prompt
            assert "Rule two" in prompt
            return "## Security\n- Rule one\n- Rule two"

        with patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent):
            result = await _consolidate_findings_async("acme", "app", "Rule one", "Rule two")
        assert "Rule one" in result
        assert "Rule two" in result


# --- incremental ingestion ---


class TestIncrementalIngestion:
    def test_incremental_uses_existing_date(self, tmp_path):
        findings = tmp_path / "acme_app.md"
        findings.write_text("---\nname: acme/app\ngenerated: 2026-03-01T00:00:00Z\n---\n\n## Security\n- Existing rule\n")

        comments_resp = json.dumps([
            {"user": {"login": "rev"}, "path": "app.py", "body": "new issue", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])

        captured_since = {}

        original_fetch = fetch_review_comments.__wrapped__ if hasattr(fetch_review_comments, '__wrapped__') else None

        def capture_fetch(usernames, repos=None, since=None):
            captured_since["value"] = since
            with patch("ingest._run_gh", return_value=comments_resp):
                return fetch_review_comments.__wrapped__(usernames, repos=repos, since=since) if original_fetch else {"acme/app": [json.loads(comments_resp)[0]]}

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "## Security\n- Consolidated rule"

        with patch("ingest.FINDINGS_DIR", tmp_path), \
             patch("ingest._check_repo_access"), \
             patch("ingest.fetch_review_comments", side_effect=capture_fetch), \
             patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent):
            run_ingestion(["rev"], repos=["acme/app"], incremental=True)

        assert captured_since["value"] == "2026-03-01T00:00:00Z"

    def test_incremental_without_existing_file_works(self, tmp_path):
        comments_resp = json.dumps([
            {"user": {"login": "rev"}, "path": "app.py", "body": "issue", "diff_hunk": "", "created_at": "", "pull_request_url": ""},
        ])

        async def fake_cursor_agent(prompt, model, workdir, read_only=False):
            return "## Security\n- New rule"

        with patch("ingest.FINDINGS_DIR", tmp_path), \
             patch("ingest._check_repo_access"), \
             patch("ingest._run_gh", return_value=comments_resp), \
             patch("ingest.run_cursor_agent", side_effect=fake_cursor_agent):
            run_ingestion(["rev"], repos=["acme/app"], incremental=True)

        output = tmp_path / "acme_app.md"
        assert output.exists()
        assert "New rule" in output.read_text()
