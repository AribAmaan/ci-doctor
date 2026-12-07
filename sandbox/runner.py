"""Isolated patch verification sandbox (Docker with scrubbed-env subprocess fallback).

Security controls:
- Docker mode enforces --network=none, CPU/memory/PID limits, and strict wall-clock timeout.
- Subprocess fallback runs inside an ephemeral temp directory with all secret env vars stripped.
- Patches must pass safety validation before being applied.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agents.config import Settings, get_settings
from agents.safety import validate_patch
from agents.schemas import VerificationResult

logger = logging.getLogger(__name__)

HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
SHELL_META_RE = re.compile(r"[;&|`$<>]")

SENSITIVE_ENV_SUBSTRINGS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "CREDENTIAL",
    "AWS_",
    "GITHUB_",
    "OPENAI_",
    "NVIDIA_",
    "ANTHROPIC_",
    "GEMINI_",
    "LANGFUSE_",
    "DATABASE_URL",
)


def _is_file_header(lines: list[str], idx: int) -> bool:
    """A '--- ' line starts a new file only when it is directly followed by a '+++ ' line.

    Otherwise it is a *removed* line whose content starts with '-- ' (SQL/Lua comment, '---' rule...).
    """
    return lines[idx].startswith("--- ") and idx + 1 < len(lines) and lines[idx + 1].startswith("+++ ")


class PatchApplyError(ValueError):
    """Raised when a unified diff cannot be cleanly applied."""


def apply_unified_diff(files: dict[str, str], diff_text: str) -> dict[str, str]:
    """Pure-Python unified diff applier supporting multi-file and multi-hunk diffs."""
    updated = dict(files)
    lines = diff_text.splitlines()
    idx = 0
    applied_any = False

    while idx < len(lines):
        line = lines[idx]
        if line.startswith("--- "):
            if idx + 1 >= len(lines) or not lines[idx + 1].startswith("+++ "):
                raise PatchApplyError("Malformed unified diff: missing '+++' header.")
            target_raw = lines[idx + 1][4:].strip().split("\t")[0]
            target_path = target_raw[2:] if target_raw.startswith("b/") else target_raw
            idx += 2

            if target_path not in updated:
                raise PatchApplyError(f"Target file does not exist: {target_path}")

            orig_lines = updated[target_path].splitlines()
            new_lines: list[str] = []
            orig_cursor = 0

            while idx < len(lines) and lines[idx].startswith("@@ "):
                m = HUNK_HEADER_RE.match(lines[idx])
                if not m:
                    raise PatchApplyError(f"Malformed hunk header: {lines[idx]}")
                old_start = max(0, int(m.group(1)) - 1)
                idx += 1

                # Copy untouched lines before hunk
                while orig_cursor < old_start and orig_cursor < len(orig_lines):
                    new_lines.append(orig_lines[orig_cursor])
                    orig_cursor += 1

                while idx < len(lines) and not (lines[idx].startswith("@@ ") or _is_file_header(lines, idx)):
                    hline = lines[idx]
                    if hline.startswith("\\ No newline"):
                        idx += 1
                        continue
                    if not hline:
                        # Treat blank line inside hunk as context if matching empty line
                        if orig_cursor < len(orig_lines) and orig_lines[orig_cursor] == "":
                            new_lines.append("")
                            orig_cursor += 1
                        idx += 1
                        continue

                    prefix = hline[0]
                    body = hline[1:]
                    if prefix == " ":
                        if orig_cursor >= len(orig_lines) or orig_lines[orig_cursor] != body:
                            raise PatchApplyError(
                                f"Context mismatch in {target_path} near line {orig_cursor + 1}: "
                                f"expected {body!r}"
                            )
                        new_lines.append(body)
                        orig_cursor += 1
                    elif prefix == "-":
                        if orig_cursor >= len(orig_lines) or orig_lines[orig_cursor] != body:
                            raise PatchApplyError(
                                f"Removal mismatch in {target_path} near line {orig_cursor + 1}: "
                                f"expected {body!r}"
                            )
                        orig_cursor += 1
                        applied_any = True
                    elif prefix == "+":
                        new_lines.append(body)
                        applied_any = True
                    else:
                        break
                    idx += 1

            # Copy remaining lines after last hunk
            while orig_cursor < len(orig_lines):
                new_lines.append(orig_lines[orig_cursor])
                orig_cursor += 1

            updated[target_path] = "\n".join(new_lines) + ("\n" if new_lines else "")
        else:
            idx += 1

    if not applied_any:
        raise PatchApplyError("No valid diff hunks were applied.")
    return updated


def _scrubbed_env(workdir: Path) -> dict[str, str]:
    safe_env: dict[str, str] = {}
    for k, v in os.environ.items():
        if any(bad in k.upper() for bad in SENSITIVE_ENV_SUBSTRINGS):
            continue
        safe_env[k] = v
    safe_env["PYTHONPATH"] = str(workdir)
    safe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    return safe_env


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=3,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


class SandboxRunner:
    """Applies a proposed patch and executes verification tests in an isolated sandbox."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _resolve_mode(self) -> str:
        if self.settings.ci_doctor_sandbox_mode == "docker":
            return "docker"
        if self.settings.ci_doctor_sandbox_mode == "subprocess":
            return "subprocess"
        if _docker_available():
            return "docker"
        if self.settings.ci_doctor_env.lower() == "production":
            raise RuntimeError(
                "Docker is unavailable and CI_DOCTOR_ENV=production: refusing to run untrusted repo "
                "code in the host process (subprocess fallback is for local dev/benchmarks only)."
            )
        logger.warning(
            "Docker not available - falling back to HOST subprocess sandbox. "
            "Repo tests (conftest.py etc.) execute on this machine; use only with trusted code."
        )
        return "subprocess"

    def verify_patch(
        self,
        repo_files: dict[str, str],
        diff_text: str,
        test_command: str = "pytest -q",
        attempt: int = 1,
    ) -> VerificationResult:
        start = time.perf_counter()
        mode = self._resolve_mode()

        # 1. Safety validation before touching disk or running code
        validation_errors = validate_patch(
            diff_text,
            allowed_files=set(repo_files.keys()),
            max_lines=self.settings.ci_doctor_max_patch_lines,
            max_files=self.settings.ci_doctor_max_patch_files,
        )
        if validation_errors:
            return VerificationResult(
                passed=False,
                exit_code=2,
                stderr="; ".join(validation_errors),
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=False,
                error="Patch rejected by safety validator.",
            )

        # 2. Apply unified diff in memory
        try:
            patched_files = apply_unified_diff(repo_files, diff_text)
        except PatchApplyError as exc:
            return VerificationResult(
                passed=False,
                exit_code=1,
                stderr=str(exc),
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=False,
                error=f"Patch apply failed: {exc}",
            )

        # 3. Execute verification inside ephemeral workspace
        with tempfile.TemporaryDirectory(prefix="ci_doctor_sandbox_") as tmp:
            workdir = Path(tmp)
            for rel_path, content in patched_files.items():
                dest = (workdir / rel_path).resolve()
                if workdir.resolve() not in dest.parents and dest != workdir.resolve():
                    return VerificationResult(
                        passed=False,
                        exit_code=2,
                        stderr=f"Blocked path escape: {rel_path}",
                        duration_ms=round((time.perf_counter() - start) * 1000, 2),
                        sandbox_mode=mode,
                        attempt=attempt,
                        patch_applied=False,
                        error="Path traversal blocked.",
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            resolved_cmd = self.detect_test_command(patched_files, test_command)
            return self._run_command(workdir, resolved_cmd, mode, attempt, start)

    @staticmethod
    def detect_test_command(repo_files: dict[str, str], requested: str = "pytest -q") -> str:
        """Auto-detect test runner for Python, Node.js, or Go repos when requested == 'auto'."""
        if requested and requested.strip().lower() != "auto":
            return requested
        paths = list(repo_files.keys())
        if any(p == "go.mod" or p.endswith("_test.go") for p in paths):
            return "go test ./..."
        if any(p.endswith((".test.mjs", ".test.js", ".test.cjs")) or p == "package.json" for p in paths):
            return "node --test"
        return "pytest -q"

    @staticmethod
    def _select_docker_image(inner_cmd: list[str], default_image: str) -> str:
        if not inner_cmd:
            return default_image
        if inner_cmd[0] in ("node", "npm"):
            return "node:22-slim"
        if inner_cmd[0] == "go":
            return "golang:1.23-alpine"
        return default_image

    @staticmethod
    def _parse_safe_command(test_command: str, mode: str) -> list[str]:
        """Validate and parse test_command against a multi-language allowlist (Python, Node.js, Go)."""
        raw = test_command.strip() or "pytest -q"
        if SHELL_META_RE.search(raw):
            raise ValueError(f"Blocked disallowed shell metacharacters in test_command: {raw}")
        tokens = shlex.split(raw)
        if not tokens:
            tokens = ["pytest", "-q"]
        head = tokens[0]
        args = tokens[1:]

        if head == "pytest":
            if mode == "docker":
                return ["pytest", *args]
            return [
                sys.executable,
                "-m",
                "pytest",
                "-W",
                "ignore::DeprecationWarning",
                "-p",
                "no:cacheprovider",
                "-p",
                "no:langsmith",
                "-p",
                "no:anyio",
                "-p",
                "no:asyncio",
                *args,
            ]
        if head == "ruff" and args and args[0] == "check":
            return ["ruff", *args] if mode == "docker" else [sys.executable, "-m", "ruff", *args]
        if head in ("python", "python3") and len(args) >= 2 and args[0] == "-m" and args[1] in ("pytest", "unittest", "ruff"):
            if mode == "docker":
                return ["python", *args]
            return [sys.executable, *args]
        if head == "node" and args and args[0] == "--test":
            node_bin = "node" if mode == "docker" else (shutil.which("node") or "node")
            return [node_bin, *args]
        if head == "npm" and args == ["test"]:
            npm_bin = "npm" if mode == "docker" else (shutil.which("npm") or "npm")
            return [npm_bin, "test"]
        if head == "go" and args and args[0] == "test":
            go_bin = "go" if mode == "docker" else (shutil.which("go") or "go")
            return [go_bin, *args]
        raise ValueError(
            f"Unsupported or unsafe test_command '{raw}'. "
            "Allowed: pytest, ruff check, python -m pytest|unittest|ruff, node --test, npm test, go test."
        )

    def _run_command(
        self,
        workdir: Path,
        test_command: str,
        mode: str,
        attempt: int,
        start: float,
    ) -> VerificationResult:
        timeout = self.settings.ci_doctor_sandbox_timeout_sec
        try:
            inner_cmd = self._parse_safe_command(test_command, mode)
        except ValueError as exc:
            return VerificationResult(
                passed=False,
                exit_code=2,
                stderr=str(exc),
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=True,
                error="UnsafeTestCommand",
            )

        if mode == "docker":
            cmd = [
                "docker",
                "run",
                "--rm",
                "--network=none",
                f"--cpus={self.settings.ci_doctor_sandbox_cpus}",
                f"--memory={self.settings.ci_doctor_sandbox_memory_mb}m",
                "--pids-limit=64",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--read-only",
                "--tmpfs=/tmp:rw,size=64m",
                "-e",
                "PYTHONDONTWRITEBYTECODE=1",
                "-e",
                "HOME=/tmp",
                *(["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []),
                "-v",
                f"{workdir}:/workspace:ro",
                "-w",
                "/workspace",
                self._select_docker_image(inner_cmd, self.settings.ci_doctor_sandbox_image),
                *inner_cmd,
            ]
            env = None
        else:
            cmd = inner_cmd
            env = _scrubbed_env(workdir)

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return VerificationResult(
                passed=proc.returncode == 0,
                exit_code=proc.returncode,
                stdout=proc.stdout[-4000:],
                stderr=proc.stderr[-4000:],
                duration_ms=elapsed,
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=True,
            )
        except subprocess.TimeoutExpired:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return VerificationResult(
                passed=False,
                exit_code=124,
                stderr=f"Sandbox execution timed out after {timeout}s.",
                duration_ms=elapsed,
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=True,
                error="TimeoutExpired",
            )
        except Exception as exc:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return VerificationResult(
                passed=False,
                exit_code=1,
                stderr=str(exc),
                duration_ms=elapsed,
                sandbox_mode=mode,
                attempt=attempt,
                patch_applied=True,
                error=type(exc).__name__,
            )
