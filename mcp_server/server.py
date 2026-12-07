"""Custom GitHub MCP Server built on the official Python MCP SDK.

Exposes least-privilege, prompt-injection-hardened tools for CI Doctor agents:
- get_run_logs
- list_changed_files
- read_file
- get_diff
- search_code
- propose_draft_pr (validates + queues for human approval; cannot open PRs)

Run via:
    python -m mcp_server.server
"""

from __future__ import annotations

from typing import Any

from agents.safety import validate_patch
from mcp_server.github_client import ScopedGitHubTools

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore

    _HAS_FASTMCP = True
except Exception:
    try:
        from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore

        _HAS_FASTMCP = True
    except Exception:
        FastMCP = None  # type: ignore
        _HAS_FASTMCP = False


_tools_client = ScopedGitHubTools()


def create_mcp_server(tools_client: ScopedGitHubTools | None = None) -> Any:
    """Create and configure the CI Doctor GitHub MCP server instance."""
    client = tools_client or _tools_client
    if not _HAS_FASTMCP or FastMCP is None:
        raise RuntimeError("Official Python MCP SDK is not installed. Run `pip install mcp`.")

    mcp = FastMCP("ci-doctor-github")

    @mcp.tool()
    def get_run_logs(repo: str, run_id: str) -> dict[str, Any]:
        """Fetch and sanitize GitHub Actions workflow run logs (secrets redacted, injections neutralized)."""
        return client.get_run_logs(repo=repo, run_id=run_id)

    @mcp.tool()
    def list_changed_files(repo: str, commit_sha: str) -> dict[str, Any]:
        """List non-sensitive files changed in a commit."""
        return client.list_changed_files(repo=repo, commit_sha=commit_sha)

    @mcp.tool()
    def read_file(repo: str, path: str, ref: str = "HEAD") -> dict[str, Any]:
        """Read a single allowed repository file with path traversal & secret protections."""
        return client.read_file(repo=repo, path=path, ref=ref)

    @mcp.tool()
    def get_diff(repo: str, commit_sha: str) -> dict[str, Any]:
        """Retrieve sanitized git diff for a commit."""
        return client.get_diff(repo=repo, commit_sha=commit_sha)

    @mcp.tool()
    def search_code(repo: str, query: str) -> dict[str, Any]:
        """Search code across non-sensitive files in a repository."""
        return client.search_code(repo=repo, query=query)

    @mcp.tool()
    def propose_draft_pr(repo: str, branch: str, title: str, diff: str) -> dict[str, Any]:
        """Validate a patch and queue it for HUMAN approval. This tool can NEVER open a pull request.

        Opening a PR happens only through the authenticated CI Doctor API after a human clicks Approve;
        approval is deliberately not an argument here, because a model-controlled flag is not a gate.
        """
        errors = validate_patch(diff)
        return {
            "repo": repo,
            "branch": branch,
            "title": title,
            "opened": False,
            "status": "pending_human_approval" if not errors else "rejected_by_validator",
            "validation_errors": errors,
        }

    return mcp


def main() -> None:
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
