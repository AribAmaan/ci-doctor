"""Scoped, least-privilege GitHub tool backend used by both the MCP server and Investigator agent.

Supports:
- Real GitHub REST & Git Data API when GITHUB_TOKEN is configured (log fetch, repo hydration,
  branch creation, blob/tree/commit push, and draft PR opening — zero external git binary needed)
- In-memory repository snapshots for local demos, tests, and offline benchmark evaluation
"""

from __future__ import annotations

import base64
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import httpx

from agents.config import get_settings
from agents.safety import (
    extract_diff_files,
    is_safe_repo_path,
    sanitize_untrusted_text,
    validate_patch,
)
from sandbox.runner import apply_unified_diff

HYDRATE_ALLOWED_EXTS = (
    ".py",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".go",
    ".json",
    ".yml",
    ".yaml",
    ".toml",
    ".txt",
    ".ini",
    ".cfg",
)

HYDRATE_SKIP_DIRS = (
    "node_modules/",
    "vendor/",
    "dist/",
    "build/",
    ".next/",
    "coverage/",
    "__pycache__/",
    ".venv/",
    "venv/",
    ".tox/",
)

HYDRATE_SKIP_FILES = (
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "go.sum",
    "poetry.lock",
)


def _should_hydrate_path(path: str) -> bool:
    norm = path.replace("\\", "/")
    if any(norm.startswith(d) or f"/{d}" in norm for d in HYDRATE_SKIP_DIRS):
        return False
    basename = norm.rsplit("/", 1)[-1]
    if basename in HYDRATE_SKIP_FILES:
        return False
    return basename == "go.mod" or norm.endswith(HYDRATE_ALLOWED_EXTS)


@dataclass
class RepoSnapshot:
    repo: str
    files: dict[str, str]
    logs_by_run: dict[str, str] = field(default_factory=dict)
    changed_files: list[str] = field(default_factory=list)
    diff: str = ""
    opened_prs: list[dict[str, Any]] = field(default_factory=list)


class ScopedGitHubTools:
    """Least-privilege GitHub operations with secret redaction and path allowlisting."""

    def __init__(
        self,
        token: str | None = None,
        snapshot: RepoSnapshot | None = None,
        *,
        live_github: bool = False,
    ) -> None:
        settings = get_settings()
        self.token = token if token is not None else settings.github_token
        self.snapshot = snapshot
        self.live_github = live_github
        self._base_url = "https://api.github.com"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ci-doctor-mcp/0.2",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def get_run_logs(self, repo: str, run_id: str) -> dict[str, Any]:
        if self.snapshot is not None and run_id in self.snapshot.logs_by_run:
            raw = self.snapshot.logs_by_run[run_id]
            report = sanitize_untrusted_text(raw)
            return {
                "repo": repo,
                "run_id": run_id,
                "logs": report.sanitized_text,
                "injection_detected": report.injection_detected,
                "secrets_redacted": report.secrets_redacted,
            }

        url = f"{self._base_url}/repos/{repo}/actions/runs/{run_id}/logs"
        resp = httpx.get(url, headers=self._headers(), follow_redirects=True, timeout=30.0)
        resp.raise_for_status()
        chunks: list[str] = []
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith(".txt"):
                    chunks.append(f"=== {name} ===\n" + zf.read(name).decode("utf-8", errors="replace"))
        report = sanitize_untrusted_text("\n".join(chunks))
        return {
            "repo": repo,
            "run_id": run_id,
            "logs": report.sanitized_text,
            "injection_detected": report.injection_detected,
            "secrets_redacted": report.secrets_redacted,
        }

    def list_changed_files(self, repo: str, commit_sha: str) -> dict[str, Any]:
        if self.snapshot is not None:
            files = self.snapshot.changed_files or sorted(self.snapshot.files.keys())
            safe_files = [f for f in files if is_safe_repo_path(f)]
            return {"repo": repo, "commit_sha": commit_sha, "files": safe_files}

        url = f"{self._base_url}/repos/{repo}/commits/{commit_sha}"
        resp = httpx.get(url, headers=self._headers(), follow_redirects=True, timeout=20.0)
        resp.raise_for_status()
        data = resp.json()
        files = [f["filename"] for f in data.get("files", []) if is_safe_repo_path(f["filename"])]
        return {"repo": repo, "commit_sha": commit_sha, "files": files}

    def read_file(self, repo: str, path: str, ref: str = "HEAD") -> dict[str, Any]:
        raw_norm = path.replace("\\", "/").strip()
        if not is_safe_repo_path(raw_norm):
            raise PermissionError(f"Access denied to sensitive or unsafe path: {path}")
        normalized = raw_norm.removeprefix("./")
        if not is_safe_repo_path(normalized):
            raise PermissionError(f"Access denied to sensitive or unsafe path: {path}")

        if self.snapshot is not None and normalized in self.snapshot.files:
            raw = self.snapshot.files[normalized]
        elif self.snapshot is not None and not self.live_github:
            raise FileNotFoundError(f"File not found in repo snapshot: {normalized}")
        else:
            url = f"{self._base_url}/repos/{repo}/contents/{normalized}"
            resp = httpx.get(url, headers=self._headers(), params={"ref": ref}, follow_redirects=True, timeout=20.0)
            resp.raise_for_status()
            payload = resp.json()
            raw = base64.b64decode(payload["content"]).decode("utf-8", errors="replace")

        report = sanitize_untrusted_text(raw)
        return {
            "repo": repo,
            "path": normalized,
            "content": report.sanitized_text,
            "injection_detected": report.injection_detected,
            "secrets_redacted": report.secrets_redacted,
        }

    def get_diff(self, repo: str, commit_sha: str) -> dict[str, Any]:
        if self.snapshot is not None and (self.snapshot.diff or not self.live_github):
            report = sanitize_untrusted_text(self.snapshot.diff)
            return {"repo": repo, "commit_sha": commit_sha, "diff": report.sanitized_text}

        headers = self._headers()
        headers["Accept"] = "application/vnd.github.v3.diff"
        url = f"{self._base_url}/repos/{repo}/commits/{commit_sha}"
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=20.0)
        resp.raise_for_status()
        report = sanitize_untrusted_text(resp.text)
        return {"repo": repo, "commit_sha": commit_sha, "diff": report.sanitized_text}

    def search_code(self, repo: str, query: str) -> dict[str, Any]:
        # Always search the local/hydrated snapshot first (covers PR branches & avoids 10 req/min rate limits)
        if self.snapshot is not None:
            matches: list[dict[str, Any]] = []
            pat = re.compile(re.escape(query), re.I)
            for path, content in self.snapshot.files.items():
                if not is_safe_repo_path(path):
                    continue
                for idx, line in enumerate(content.splitlines(), start=1):
                    if pat.search(line):
                        matches.append({"path": path, "line": idx, "snippet": line.strip()[:160]})
                        if len(matches) >= 20:
                            break
                if len(matches) >= 20:
                    break
            if matches or not self.live_github or not self.token:
                return {"repo": repo, "query": query, "matches": matches}

        url = f"{self._base_url}/search/code"
        resp = httpx.get(
            url,
            headers=self._headers(),
            params={"q": f"{query} repo:{repo}"},
            follow_redirects=True,
            timeout=20.0,
        )
        resp.raise_for_status()
        items = resp.json().get("items", [])
        matches = [
            {"path": item["path"], "score": item.get("score", 0.0)}
            for item in items
            if is_safe_repo_path(item["path"])
        ][:20]
        return {"repo": repo, "query": query, "matches": matches}

    def hydrate_repo_snapshot(
        self,
        repo: str,
        commit_sha: str,
        run_id: str,
        *,
        max_files: int = 60,
        max_file_bytes: int = 150_000,
    ) -> RepoSnapshot:
        """Fetch logs, changed files, and safe Python/config source files for live sandbox verification."""
        logs_text = self.get_run_logs(repo, run_id)["logs"]
        changed = self.list_changed_files(repo, commit_sha)["files"]

        tree_url = f"{self._base_url}/repos/{repo}/git/trees/{commit_sha}"
        resp = httpx.get(tree_url, headers=self._headers(), params={"recursive": "1"}, follow_redirects=True, timeout=25.0)
        resp.raise_for_status()
        tree_items = resp.json().get("tree", [])

        # Prioritize changed files, then files referenced in failing CI logs, then source/test/config files
        from agents.log_processor import extract_candidate_files

        tree_blobs = {
            str(item.get("path", "")): int(item.get("size", 0))
            for item in tree_items
            if item.get("type") == "blob"
        }
        candidate_paths: list[str] = []
        for p in changed:
            if is_safe_repo_path(p) and p not in candidate_paths:
                candidate_paths.append(p)
        for p in extract_candidate_files(logs_text):
            size = tree_blobs.get(p)
            if size is not None and size <= max_file_bytes and is_safe_repo_path(p) and p not in candidate_paths:
                candidate_paths.append(p)
        for item in tree_items:
            if item.get("type") != "blob":
                continue
            path = str(item.get("path", ""))
            size = int(item.get("size", 0))
            if size > max_file_bytes or not is_safe_repo_path(path):
                continue
            if not _should_hydrate_path(path):
                continue
            if path not in candidate_paths:
                candidate_paths.append(path)
            if len(candidate_paths) >= max_files:
                break

        def _fetch_one(path: str) -> tuple[str, str] | None:
            try:
                content_url = f"{self._base_url}/repos/{repo}/contents/{path}"
                f_resp = httpx.get(
                    content_url,
                    headers=self._headers(),
                    params={"ref": commit_sha},
                    follow_redirects=True,
                    timeout=15.0,
                )
                if f_resp.status_code != 200:
                    return None
                payload = f_resp.json()
                if payload.get("encoding") == "base64" and payload.get("content"):
                    return path, base64.b64decode(payload["content"]).decode("utf-8", errors="replace")
            except httpx.HTTPError:
                return None
            return None

        files: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=8) as pool:
            for res in pool.map(_fetch_one, candidate_paths[:max_files]):
                if res is not None:
                    files[res[0]] = res[1]

        return RepoSnapshot(
            repo=repo,
            files=files,
            logs_by_run={run_id: logs_text},
            changed_files=changed,
        )

    def _push_patched_branch_via_git_data_api(
        self,
        repo: str,
        branch: str,
        base_branch: str,
        commit_message: str,
        patched_files: dict[str, str],
        target_files: list[str],
    ) -> str:
        """Create blobs -> tree -> commit -> branch ref on GitHub via Git Data REST API."""
        headers = self._headers()

        # 1. Resolve base branch head commit SHA
        ref_resp = httpx.get(
            f"{self._base_url}/repos/{repo}/git/ref/heads/{base_branch}",
            headers=headers,
            follow_redirects=True,
            timeout=20.0,
        )
        ref_resp.raise_for_status()
        base_commit_sha = ref_resp.json()["object"]["sha"]

        # 2. Fetch base commit's tree SHA
        commit_resp = httpx.get(
            f"{self._base_url}/repos/{repo}/git/commits/{base_commit_sha}",
            headers=headers,
            follow_redirects=True,
            timeout=20.0,
        )
        commit_resp.raise_for_status()
        base_tree_sha = commit_resp.json()["tree"]["sha"]

        # 3. Create Git blobs for each modified file
        tree_entries: list[dict[str, str]] = []
        for path in target_files:
            blob_resp = httpx.post(
                f"{self._base_url}/repos/{repo}/git/blobs",
                headers=headers,
                json={"content": patched_files[path], "encoding": "utf-8"},
                follow_redirects=True,
                timeout=20.0,
            )
            blob_resp.raise_for_status()
            tree_entries.append(
                {
                    "path": path,
                    "mode": "100644",
                    "type": "blob",
                    "sha": blob_resp.json()["sha"],
                }
            )

        # 4. Create new Git tree on top of base tree
        new_tree_resp = httpx.post(
            f"{self._base_url}/repos/{repo}/git/trees",
            headers=headers,
            json={"base_tree": base_tree_sha, "tree": tree_entries},
            follow_redirects=True,
            timeout=20.0,
        )
        new_tree_resp.raise_for_status()
        new_tree_sha = new_tree_resp.json()["sha"]

        # 5. Create new commit pointing to the updated tree
        new_commit_resp = httpx.post(
            f"{self._base_url}/repos/{repo}/git/commits",
            headers=headers,
            json={
                "message": commit_message,
                "tree": new_tree_sha,
                "parents": [base_commit_sha],
            },
            follow_redirects=True,
            timeout=20.0,
        )
        new_commit_resp.raise_for_status()
        new_commit_sha = new_commit_resp.json()["sha"]

        # 6. Create the fix branch reference on GitHub
        create_ref_resp = httpx.post(
            f"{self._base_url}/repos/{repo}/git/refs",
            headers=headers,
            json={"ref": f"refs/heads/{branch}", "sha": new_commit_sha},
            follow_redirects=True,
            timeout=20.0,
        )
        create_ref_resp.raise_for_status()
        return new_commit_sha

    def open_draft_pr(
        self,
        repo: str,
        branch: str,
        title: str,
        body: str,
        diff: str,
        *,
        human_approved: bool = False,
        base_branch: str = "main",
        repo_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Open a DRAFT PR only after explicit human approval. Never auto-merges."""
        if not human_approved:
            raise PermissionError("Human-in-the-loop approval is required before opening a PR.")

        base_files = (
            dict(repo_files)
            if repo_files is not None
            else (dict(self.snapshot.files) if self.snapshot is not None else None)
        )
        allowed = set(base_files.keys()) if base_files is not None else None
        errors = validate_patch(diff, allowed_files=allowed)
        if errors:
            raise ValueError(f"Patch failed safety validation: {'; '.join(errors)}")

        # Local demo / offline snapshot mode (no real GitHub push)
        if not self.token or (self.snapshot is not None and not self.live_github):
            pr_number = len(self.snapshot.opened_prs) + 1 if self.snapshot is not None else 101
            pr_url = f"https://github.com/{repo}/pull/{pr_number}"
            pr_record = {
                "repo": repo,
                "number": pr_number,
                "url": pr_url,
                "branch": branch,
                "base": base_branch,
                "title": title,
                "draft": True,
                "auto_merge": False,
                "status": "opened_draft",
                "simulated": True,
            }
            if self.snapshot is not None:
                self.snapshot.opened_prs.append(pr_record)
            return pr_record

        # Live GitHub Mode: hydrate target files if missing, apply diff, push branch via Git Data API, open Draft PR
        target_files = extract_diff_files(diff)
        source_map: dict[str, str] = dict(base_files or {})
        for path in target_files:
            if path not in source_map:
                content_url = f"{self._base_url}/repos/{repo}/contents/{path}"
                f_resp = httpx.get(
                    content_url,
                    headers=self._headers(),
                    params={"ref": base_branch},
                    follow_redirects=True,
                    timeout=20.0,
                )
                f_resp.raise_for_status()
                payload = f_resp.json()
                source_map[path] = base64.b64decode(payload["content"]).decode("utf-8", errors="replace")

        patched_files = apply_unified_diff(source_map, diff)
        commit_sha = self._push_patched_branch_via_git_data_api(
            repo=repo,
            branch=branch,
            base_branch=base_branch,
            commit_message=f"{title}\n\nVerified by CI Doctor sandbox and approved by human reviewer.",
            patched_files=patched_files,
            target_files=target_files,
        )

        url = f"{self._base_url}/repos/{repo}/pulls"
        resp = httpx.post(
            url,
            headers=self._headers(),
            json={
                "title": title,
                "body": body,
                "head": branch,
                "base": base_branch,
                "draft": True,
            },
            follow_redirects=True,
            timeout=20.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return {
            "repo": repo,
            "number": data["number"],
            "url": data["html_url"],
            "branch": branch,
            "base": base_branch,
            "commit_sha": commit_sha,
            "title": title,
            "draft": True,
            "auto_merge": False,
            "status": "opened_draft",
            "simulated": False,
        }
