"""Unit tests for the custom GitHub MCP Server and least-privilege tool guards."""

import pytest

from mcp_server.github_client import RepoSnapshot, ScopedGitHubTools
from mcp_server.server import create_mcp_server


def test_scoped_github_tools_operations():
    snap = RepoSnapshot(
        repo="amaan/demo",
        files={
            "src/calc.py": "def add(a, b):\n    return a - b\n",
            ".env": "SECRET_KEY=supersecret123456\n",
        },
        logs_by_run={"42": "FAILED tests/test_calc.py\nTOKEN=ghp_1234567890abcdefghijklmnopqrstuvwx"},
        changed_files=["src/calc.py", ".env"],
    )
    tools = ScopedGitHubTools(snapshot=snap)

    # Logs are sanitized
    log_res = tools.get_run_logs("amaan/demo", "42")
    assert "ghp_1234567890" not in log_res["logs"]
    assert log_res["secrets_redacted"] >= 1

    # .env filtered out of changed files and blocked on direct read
    changed = tools.list_changed_files("amaan/demo", "HEAD")["files"]
    assert changed == ["src/calc.py"]

    with pytest.raises(PermissionError):
        tools.read_file("amaan/demo", ".env")

    with pytest.raises(PermissionError):
        tools.read_file("amaan/demo", "../.env")

    # Allowed file read + search
    read_res = tools.read_file("amaan/demo", "src/calc.py")
    assert "return a - b" in read_res["content"]

    search_res = tools.search_code("amaan/demo", "return a - b")
    assert len(search_res["matches"]) == 1
    assert search_res["matches"][0]["path"] == "src/calc.py"

    # HITL enforcement on open_draft_pr
    diff = "--- a/src/calc.py\n+++ b/src/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
    with pytest.raises(PermissionError):
        tools.open_draft_pr("amaan/demo", "fix-branch", "Fix add", "body", diff, human_approved=False)

    pr = tools.open_draft_pr("amaan/demo", "fix-branch", "Fix add", "body", diff, human_approved=True)
    assert pr["draft"] is True
    assert pr["auto_merge"] is False
    assert pr["number"] == 1


def test_mcp_server_instantiates_with_official_sdk():
    server = create_mcp_server()
    assert server is not None
