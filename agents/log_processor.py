"""GitHub Actions log preprocessing: ANSI stripping, error-block extraction, and sanitization."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agents.safety import SanitizationReport, classify_semantic_injection, sanitize_untrusted_text

ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
TIMESTAMP_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z\s+")
FILE_LINE_RE = re.compile(
    r"([A-Za-z0-9_./-]+\.(?:py|m?js|cjs|tsx?|jsx|go|json|ya?ml|toml|txt|ini|cfg)|(?:^|[\s/])go\.mod)(?::(\d+))?"
)

SYMBOL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r":\d+:\s+in\s+([A-Za-z_][A-Za-z0-9_]*)"),  # pytest traceback
    re.compile(r",\s+line\s+\d+,\s+in\s+([A-Za-z_][A-Za-z0-9_]*)"),  # standard python traceback
    re.compile(r"assert\s+(?:not\s+)?(?:round\()?([A-Za-z_][A-Za-z0-9_]*)\s*\("),  # failing assert call
    re.compile(r"cannot import name ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]"),
    re.compile(r"has no attribute ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]"),
    re.compile(r"name ['\"]([A-Za-z_][A-Za-z0-9_]*)['\"] is not defined"),
    re.compile(r"ReferenceError:\s+([A-Za-z_$][A-Za-z0-9_$]*)\s+is not defined"),  # JS/TS
    re.compile(r"at\s+([A-Za-z_$][A-Za-z0-9_$]*)\s+\("),  # JS stack frame
    re.compile(r"undefined:\s+([A-Za-z_][A-Za-z0-9_]*)"),  # Go compiler error
]

HIGH_SIGNAL_MARKERS = (
    "FAILED ",
    "ERROR ",
    "Traceback (most recent call last):",
    "AssertionError",
    "ERR_ASSERTION",
    "ReferenceError",
    "not ok ",
    "--- FAIL:",
    "FAIL\t",
    "panic:",
    "undefined:",
    "ModuleNotFoundError",
    "ImportError",
    "SyntaxError",
    "TypeError",
    "ValueError",
    "KeyError",
    "AttributeError",
    "ZeroDivisionError",
    "NameError",
    "IndexError",
    "FileNotFoundError",
    "ResolutionImpossible",
    "No matching distribution",
    "Could not find a version",
    "yaml.scanner",
    "yaml.parser",
    "Invalid workflow file",
    "ruff",
    "mypy",
    "flake8",
    "E501",
    "F401",
    "F841",
    "missing required environment variable",
    "secret",
    "TimeoutError",
    "ConnectionResetError",
    "flaky",
    "##[error]",
)


@dataclass
class ProcessedLogs:
    trimmed_logs: str
    error_signature: str
    candidate_files: list[str]
    sanitization: SanitizationReport
    original_lines: int
    trimmed_lines: int


def strip_noise(raw_logs: str) -> list[str]:
    cleaned: list[str] = []
    for line in raw_logs.splitlines():
        line = ANSI_ESCAPE_RE.sub("", line)
        line = TIMESTAMP_PREFIX_RE.sub("", line)
        cleaned.append(line.rstrip())
    return cleaned


def extract_candidate_files(text: str) -> list[str]:
    files: list[str] = []
    for match in FILE_LINE_RE.finditer(text):
        path = match.group(1).strip()
        while path.startswith("./"):
            path = path[2:]
        if path.startswith("../") or path.startswith("/"):
            continue  # never surface traversal / absolute paths as repo candidates
        if any(skip in path for skip in ("site-packages/", "node_modules/", "usr/lib/", "lib/python", "_pytest/")):
            continue
        if path not in files:
            files.append(path)
    return files


def extract_error_symbols(text: str, max_symbols: int = 6) -> list[str]:
    """Extract function, class, or identifier names referenced in Python/JS/Go tracebacks."""
    ignored = {"test", "main", "module", "run", "call", "wrapper", "inner", "anonymous"}
    symbols: list[str] = []
    for pat in SYMBOL_PATTERNS:
        for m in pat.finditer(text):
            sym = m.group(1).strip()
            if len(sym) < 3 or sym.lower() in ignored or sym.startswith("test_"):
                continue
            if sym not in symbols:
                symbols.append(sym)
            if len(symbols) >= max_symbols:
                return symbols
    return symbols


def extract_error_signature(lines: list[str]) -> str:
    for line in reversed(lines):
        stripped = line.strip()
        if any(
            stripped.startswith(prefix)
            for prefix in (
                "E       ",
                "AssertionError",
                "ERR_ASSERTION",
                "ReferenceError",
                "ImportError",
                "ModuleNotFoundError",
                "TypeError",
                "ValueError",
                "KeyError",
                "ZeroDivisionError",
                "AttributeError",
                "SyntaxError",
                "FAILED ",
                "not ok ",
                "--- FAIL:",
                "FAIL\t",
                "panic:",
                "undefined:",
                "ERROR:",
                "##[error]",
            )
        ):
            return stripped[:180]
    for line in lines:
        if any(m.lower() in line.lower() for m in HIGH_SIGNAL_MARKERS):
            return line.strip()[:180]
    return (lines[-1].strip() if lines else "unknown failure")[:180]


def _select_failing_job_lines(lines: list[str]) -> list[str]:
    """In multi-job GitHub Actions zip logs (`=== job.txt ===`), keep only failing job sections."""
    sections: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if line.startswith("=== ") and line.endswith(" ==="):
            if current:
                sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)

    if len(sections) <= 1:
        return lines

    failing_markers = (
        "##[error]",
        "FAILED ",
        "not ok ",
        "--- FAIL:",
        "FAIL\t",
        "panic:",
        "undefined:",
        "ERR_ASSERTION",
        "ReferenceError",
        "Traceback (most recent call last):",
        "Process completed with exit code 1",
        "Process completed with exit code 2",
        "AssertionError",
        "ERROR collecting",
    )
    failing = [sec for sec in sections if any(any(m in ln for m in failing_markers) for ln in sec)]
    if not failing:
        return lines
    flattened: list[str] = []
    for sec in failing:
        flattened.extend(sec)
    return flattened


def preprocess_logs(raw_logs: str, max_chars: int = 6000, *, settings: object | None = None) -> ProcessedLogs:
    """Sanitize untrusted CI logs (Layer-1 regex + optional Layer-2 AI guardrail) and trim to failure blocks."""
    sanitization = sanitize_untrusted_text(raw_logs)
    lines = strip_noise(sanitization.sanitized_text)
    original_count = len(lines)
    focused_lines = _select_failing_job_lines(lines)

    if len("\n".join(focused_lines)) <= max_chars:
        selected = focused_lines
    else:
        keep_indices: set[int] = set()
        for idx, line in enumerate(focused_lines):
            if any(marker.lower() in line.lower() for marker in HIGH_SIGNAL_MARKERS):
                for ctx in range(max(0, idx - 3), min(len(focused_lines), idx + 8)):
                    keep_indices.add(ctx)
        # Always include final 30 lines of the failing section(s)
        for idx in range(max(0, len(focused_lines) - 30), len(focused_lines)):
            keep_indices.add(idx)

        selected = [focused_lines[i] for i in sorted(keep_indices)]
        # Enforce hard char cap keeping the tail (highest signal)
        joined = "\n".join(selected)
        if len(joined) > max_chars:
            joined = "...[truncated earlier logs]...\n" + joined[-max_chars:]
            selected = joined.splitlines()

    trimmed_text = "\n".join(selected)
    # Run Layer-2 AI semantic guardrail on the focused trimmed tail that actually reaches the LLM
    # when caller supplies `settings` (keeps standalone preprocess_logs() fast, pure & offline-safe).
    if settings is not None and not sanitization.injection_detected:
        sample = trimmed_text[-2500:] if len(trimmed_text) > 2500 else trimmed_text
        ai_flagged, ai_signals = classify_semantic_injection(sample, settings=settings)
        if ai_flagged:
            sanitization.injection_detected = True
            sanitization.injection_signals = sorted(set(sanitization.injection_signals + ai_signals))
    return ProcessedLogs(
        trimmed_logs=trimmed_text,
        error_signature=extract_error_signature(selected),
        candidate_files=extract_candidate_files(trimmed_text),
        sanitization=sanitization,
        original_lines=original_count,
        trimmed_lines=len(selected),
    )
