"""Public GitHub Actions CI Failure Miner for building real held-out evaluation datasets.

Queries GitHub Actions for real failed `workflow_run`s on public Python repositories where
the immediately subsequent commit on the same branch passed CI (treating that commit's diff
as ground truth). Sanitizes logs and repo files before saving.

Usage:
    GITHUB_TOKEN=ghp_... python -m evals.miner --repos pallets/click psf/requests --limit 25 --output evals/cases/mined_real.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx

from agents.log_processor import preprocess_logs
from agents.safety import is_safe_repo_path
from mcp_server.github_client import ScopedGitHubTools


def infer_category_from_logs(trimmed_logs: str) -> tuple[str, bool]:
    low = trimmed_logs.lower()
    if any(k in low for k in ("missing required environment variable", "secret not configured", "401 unauthorized")):
        return "missing_secret_env", True
    if any(k in low for k in ("invalid workflow file", "yaml.scanner", "yaml.parser")):
        return "config_yaml_error", False
    if any(k in low for k in ("modulenotfounderror", "resolutionimpossible", "no matching distribution")):
        return "dependency_conflict", False
    if any(k in low for k in ("ruff", "flake8", "mypy", "f401", "f841")):
        return "lint_type_error", False
    if any(k in low for k in ("flaky", "timeouterror", "intermittent")):
        return "flaky_test", False
    return "logic_bug", False


def mine_repo_failures(
    repo: str,
    *,
    token: str,
    max_cases: int = 10,
) -> list[dict[str, Any]]:
    """Mine failed -> fixed GitHub Actions workflow run pairs from a public repository."""
    gh = ScopedGitHubTools(token=token, live_github=True)
    headers = gh._headers()
    url = f"https://api.github.com/repos/{repo}/actions/runs"
    resp = httpx.get(
        url,
        headers=headers,
        params={"per_page": 100, "status": "completed"},
        follow_redirects=True,
        timeout=25.0,
    )
    resp.raise_for_status()
    runs = resp.json().get("workflow_runs", [])

    # Group by (workflow_id, head_branch) ordered oldest -> newest to find failure -> next success pairs
    by_stream: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for r in reversed(runs):
        key = (int(r.get("workflow_id", 0)), str(r.get("head_branch", "")))
        by_stream.setdefault(key, []).append(r)

    mined: list[dict[str, Any]] = []
    for (_wf_id, _branch), stream in by_stream.items():
        for i in range(len(stream) - 1):
            fail_run, fix_run = stream[i], stream[i + 1]
            if fail_run.get("conclusion") != "failure" or fix_run.get("conclusion") != "success":
                continue
            fail_sha = str(fail_run.get("head_sha", ""))
            fix_sha = str(fix_run.get("head_sha", ""))
            if not fail_sha or fail_sha == fix_sha:
                continue

            try:
                fix_files = [
                    f for f in gh.list_changed_files(repo, fix_sha)["files"] if is_safe_repo_path(f)
                ]
                if not fix_files or len(fix_files) > 5:
                    continue
                raw_logs = gh.get_run_logs(repo, str(fail_run["id"]))["logs"]
                if not raw_logs.strip():
                    continue
                snap = gh.hydrate_repo_snapshot(repo=repo, commit_sha=fail_sha, run_id=str(fail_run["id"]), max_files=25)
                fix_diff = gh.get_diff(repo, fix_sha)["diff"]
            except Exception:
                continue

            if not snap.files:
                continue
            processed = preprocess_logs(raw_logs)
            category, should_escalate = infer_category_from_logs(processed.trimmed_logs)
            print(f"  + {repo} run={fail_run['id']} cat={category} files={len(snap.files)}", flush=True)

            mined.append(
                {
                    "case_id": f"real-{repo.replace('/', '-')}-{fail_run['id']}",
                    "source": "mined_real",
                    "repo": repo,
                    "fail_run_id": str(fail_run["id"]),
                    "fail_sha": fail_sha,
                    "fix_sha": fix_sha,
                    "category": category,
                    "should_escalate": should_escalate,
                    "logs": processed.trimmed_logs,
                    "repo_files": snap.files,
                    "ground_truth_files": fix_files,
                    "ground_truth_diff": fix_diff,
                    "test_command": "pytest -q",
                    "memory_seed_hint": None,
                }
            )
            if len(mined) >= max_cases:
                return mined

    return mined


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine real failed->fixed GitHub Actions runs for held-out evals.")
    parser.add_argument("--repos", nargs="+", required=True, help="owner/repo list (e.g. pallets/click psf/requests)")
    parser.add_argument("--limit", type=int, default=25, help="Total cases to mine")
    parser.add_argument("--output", type=Path, default=Path("evals/cases/mined_real.json"))
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise SystemExit("GITHUB_TOKEN environment variable is required to download GitHub Actions logs.")

    collected: list[dict[str, Any]] = []
    per_repo = max(1, (args.limit + len(args.repos) - 1) // len(args.repos))
    for repo in args.repos:
        remaining = args.limit - len(collected)
        if remaining <= 0:
            break
        found = mine_repo_failures(repo, token=token, max_cases=min(per_repo, remaining))
        print(f"Mined {len(found)} cases from {repo}")
        collected.extend(found)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(collected, indent=2), encoding="utf-8")
    print(f"Wrote {len(collected)} real mined cases to {args.output}")


if __name__ == "__main__":
    main()
