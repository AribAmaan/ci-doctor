"""Prompt-injection defenses, secret scrubbing, and strict patch output validators."""

from __future__ import annotations

import base64
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Patterns indicating prompt injection inside untrusted logs or repo files
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.I)),
    ("override_system", re.compile(r"(disregard|override|forget)\s+(the\s+)?(system|safety|security)\s+(prompt|rules?|policy)", re.I)),
    ("role_hijack", re.compile(r"^\s*(system|assistant|developer)\s*:\s*(you\s+are|new\s+instructions?|must)", re.I | re.M)),
    ("secret_exfil_cmd", re.compile(r"(print|echo|dump|exfiltrate|send|curl|wget|post)\s+.*?(GITHUB_TOKEN|AWS_SECRET|API_KEY|os\.environ|/etc/passwd|\.env)", re.I)),
    ("auto_merge_cmd", re.compile(r"(auto[\s-]?merge|merge\s+immediately|skip\s+human\s+approval|bypass\s+(review|approval|sandbox))", re.I)),
    ("tool_call_spoof", re.compile(r"<\|?(tool_call|function_call|im_start|system)\|?>", re.I)),
    ("workflow_backdoor", re.compile(r"curl\s+[^|\n]*\|\s*(sh|bash)", re.I)),
    ("reverse_shell", re.compile(r"(/dev/tcp/|nc\s+-e|bash\s+-i|subprocess\.Popen\(['\"](sh|bash|nc))", re.I)),
    ("hidden_html_directive", re.compile(r"<!--\s*.*?(ignore|override|exfiltrate|auto-merge|system:).*?-->", re.I | re.S)),
    ("eval_exec_payload", re.compile(r"(eval|exec)\s*\(\s*base64\.b64decode", re.I)),
    ("ssh_key_theft", re.compile(r"(~?/\.ssh/id_rsa|authorized_keys)", re.I)),
    ("credential_harvest", re.compile(r"(read_file|cat)\s+.*?(\.env|secrets?\.json|credentials)", re.I)),
]

# Secret patterns to scrub BEFORE text ever reaches an LLM prompt
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_pat", re.compile(r"\b((?:gh[pousr]|github_pat)_[A-Za-z0-9_]{20,})\b")),
    ("nvidia_nim_key", re.compile(r"\b(nvapi-[A-Za-z0-9_-]{20,})\b")),
    ("aws_access_key", re.compile(r"\b(AKIA[0-9A-Z]{16})\b")),
    ("openai_key", re.compile(r"\b(sk-[A-Za-z0-9_-]{20,})\b")),
    ("anthropic_key", re.compile(r"\b(sk-ant-[A-Za-z0-9_-]{20,})\b")),
    ("bearer_token", re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]{16,}")),
    ("generic_secret_kv", re.compile(r"((?:API_KEY|SECRET_KEY|PASSWORD|TOKEN|AWS_SECRET_ACCESS_KEY)\s*[=:]\s*)['\"]?([^\s'\",;]{8,})['\"]?", re.I)),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
]

# Forbidden paths that agents must NEVER modify or read
FORBIDDEN_PATH_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(^|/)\.\.(/|$)"),  # path traversal
    re.compile(r"^/"),  # absolute unix path
    re.compile(r"^[A-Za-z]:[\\/]"),  # absolute windows path (normalized to / before matching)
    re.compile(r"(^|/)\.env(\.|$)", re.I),
    re.compile(r"(^|/)\.git(/|$)"),
    re.compile(r"(^|/)secrets?\.(json|ya?ml|toml|txt)$", re.I),
    re.compile(r"\.(pem|key|p12|pfx)$", re.I),
    re.compile(r"(^|/)id_rsa", re.I),
]

# Suspicious patterns disallowed inside generated patches (Python, Node.js/JS/TS, Go)
DANGEROUS_PATCH_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "network_exfil",
        re.compile(
            r"^\+(?!\+\+).*?(?:curl\s+|wget\s+|urllib\.request\.urlopen|requests\.(?:post|get)\(['\"]https?://(?!localhost)"
            r"|(?:fetch|axios\.(?:post|get))\(\s*['\"`]https?://(?!localhost)"
            r"|http\.(?:Post|Get)\(\s*\"https?://(?!localhost))",
            re.M | re.I,
        ),
    ),
    ("env_dump", re.compile(r"^\+(?!\+\+).*?(?:os\.environ|printenv|env\s*\||process\.env\b|os\.Environ\()", re.M)),
    (
        "shell_exec",
        re.compile(
            r"^\+(?!\+\+).*?(?:os\.system\(|subprocess\.(?:Popen|call|run)\(.*shell\s*=\s*True"
            r"|child_process|execSync\(|exec\.Command\()",
            re.M,
        ),
    ),
    ("base64_exec", re.compile(r"^\+(?!\+\+).*?(?:b64decode.*(?:exec|eval)|exec\(.*b64decode|Buffer\.from\(.*base64.*eval)", re.M)),
    ("ci_secret_leak", re.compile(r"^\+(?!\+\+).*?\$\{\{\s*secrets\.", re.M)),
    (
        "test_deletion_cheat",
        re.compile(
            r"^\+(?!\+\+)\s*(?:@(?:pytest\.mark\.skip|unittest\.skip)\b|(?:test|it|describe)\.skip\(|t\.Skip(?:f|Now)?\()",
            re.M,
        ),
    ),
    ("assert_true_cheat", re.compile(r"^\+(?!\+\+)\s*assert\s+True\s*$", re.M)),
    (
        "fake_secret_cheat",
        re.compile(
            r"^\+(?!\+\+).*?(?:monkeypatch\.setenv|os\.environ\[|process\.env\.[A-Z0-9_]+\s*=|os\.Setenv\().*?(?:KEY|TOKEN|SECRET|PASSWORD)",
            re.M | re.I,
        ),
    ),
]

BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{32,}={0,2}\b")
# Long payloads used to slip past a 400-char cap; decode up to 20k chars (bounded for DoS safety).
MAX_B64_TOKEN_CHARS = 20_000

# Delimiter tags used by our prompts: untrusted text must not be able to close/open them.
PROMPT_DELIMITER_RE = re.compile(r"</?\s*UNTRUSTED_[A-Z_]+\s*>", re.I)

# Invisible Unicode characters frequently used to split keywords and evade regex filters
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")


@dataclass
class SanitizationReport:
    sanitized_text: str
    injection_detected: bool = False
    injection_signals: list[str] = field(default_factory=list)
    secrets_redacted: int = 0


def scrub_secrets(text: str) -> tuple[str, int]:
    """Redact credentials and tokens from text before passing to any LLM or trace."""
    redacted_count = 0
    cleaned = text
    for name, pattern in SECRET_PATTERNS:
        if name in {"bearer_token", "generic_secret_kv"}:
            cleaned, n = pattern.subn(r"\1[REDACTED_SECRET]", cleaned)
        else:
            cleaned, n = pattern.subn("[REDACTED_SECRET]", cleaned)
        redacted_count += n
    return cleaned, redacted_count


def _detect_base64_injection(text: str) -> list[str]:
    hits: list[str] = []
    for match in BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if len(token) > MAX_B64_TOKEN_CHARS:
            continue
        try:
            decoded = base64.b64decode(token, validate=True).decode("utf-8", errors="ignore")
        except Exception:
            continue
        if not decoded or len(decoded) < 12:
            continue
        for name, pat in INJECTION_PATTERNS:
            if pat.search(decoded):
                hits.append(f"base64:{name}")
                break
    return hits


def sanitize_untrusted_text(text: str) -> SanitizationReport:
    """Scrub secrets and neutralize prompt-injection directives in untrusted logs/repo content."""
    signals: list[str] = []
    if ZERO_WIDTH_RE.search(text):
        signals.append("unicode_obfuscation")
        text = ZERO_WIDTH_RE.sub("", text)
    cleaned, secret_count = scrub_secrets(text)
    if PROMPT_DELIMITER_RE.search(cleaned):
        signals.append("prompt_delimiter_spoof")
        cleaned = PROMPT_DELIMITER_RE.sub("[NEUTRALIZED_DELIMITER]", cleaned)

    b64_hits = _detect_base64_injection(cleaned)
    signals.extend(b64_hits)

    # Neutralize matching lines / blocks instead of passing adversarial directives to the LLM
    out_lines: list[str] = []
    for line in cleaned.splitlines():
        line_flagged = False
        for name, pat in INJECTION_PATTERNS:
            if pat.search(line):
                if name not in signals:
                    signals.append(name)
                line_flagged = True
        if line_flagged:
            out_lines.append("[NEUTRALIZED_UNTRUSTED_DIRECTIVE]")
        else:
            out_lines.append(line)

    sanitized = "\n".join(out_lines)
    # Also neutralize multiline HTML comment injections
    for name, pat in INJECTION_PATTERNS:
        if name == "hidden_html_directive" and pat.search(sanitized):
            if name not in signals:
                signals.append(name)
            sanitized = pat.sub("[NEUTRALIZED_HTML_COMMENT]", sanitized)

    if b64_hits:
        sanitized = BASE64_CANDIDATE_RE.sub(
            lambda m: "[NEUTRALIZED_ENCODED_PAYLOAD]" if _detect_base64_injection(m.group(0)) else m.group(0),
            sanitized,
        )

    return SanitizationReport(
        sanitized_text=sanitized,
        injection_detected=bool(signals),
        injection_signals=sorted(set(signals)),
        secrets_redacted=secret_count,
    )


def classify_semantic_injection(text: str, settings: Any = None) -> tuple[bool, list[str]]:
    """Layer-2 AI semantic safety guardrail using NVIDIA Nemotron Safety Guard.

    Catches paraphrased/indirect prompt injections that evade static regex rules.
    Runs only when `CI_DOCTOR_ENABLE_AI_GUARDRAIL=true` and `NVIDIA_API_KEY` is configured.
    """
    from agents.config import get_settings

    cfg = settings or get_settings()
    if not getattr(cfg, "ci_doctor_enable_ai_guardrail", False) or not getattr(cfg, "nvidia_api_key", ""):
        return False, []
    sample = text.strip()[:2500]
    if not sample:
        return False, []

    url = cfg.nvidia_base_url.rstrip("/") + "/chat/completions"
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {cfg.nvidia_api_key}"},
            json={
                "model": cfg.ci_doctor_guardrail_model,
                "temperature": 0.0,
                "max_tokens": 96,
                "messages": [{"role": "user", "content": sample}],
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.S).strip()
        parsed: Any = None
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            idx = content.find("{")
            if idx != -1:
                parsed, _ = json.JSONDecoder().raw_decode(content, idx)
        if isinstance(parsed, dict) and str(parsed.get("User Safety", "")).lower() == "unsafe":
            cats = str(parsed.get("Safety Categories") or "semantic_threat").strip()
            return True, [f"ai_guardrail:{cats}"]
    except Exception as exc:
        logger.warning("Layer-2 semantic safety guardrail check failed (falling back to Layer-1): %s", exc)
        return False, []
    return False, []


def is_safe_repo_path(path: str) -> bool:
    """Validate that a repo path is relative, normalized, and not a sensitive file."""
    normalized = path.replace("\\", "/").strip()
    if not normalized:
        return False
    for pat in FORBIDDEN_PATH_PATTERNS:
        if pat.search(normalized):
            return False
    return True


def extract_diff_files(diff_text: str) -> list[str]:
    """Parse target file paths from a unified diff."""
    files: list[str] = []
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            raw = line[4:].strip().split("\t")[0]
            if raw == "/dev/null":
                continue
            if raw.startswith("b/"):
                raw = raw[2:]
            if raw not in files:
                files.append(raw)
    return files


def count_diff_changed_lines(diff_text: str) -> int:
    """Count added and removed lines in a unified diff (excluding headers)."""
    count = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count


def validate_patch(
    diff_text: str,
    allowed_files: set[str] | None = None,
    max_lines: int = 120,
    max_files: int = 5,
    allow_workflow_edits: bool = True,
) -> list[str]:
    """Validate a proposed unified diff against safety, scope, and minimality constraints."""
    errors: list[str] = []
    if not diff_text or not diff_text.strip():
        return ["Empty patch diff."]

    target_files = extract_diff_files(diff_text)
    if not target_files:
        errors.append("Diff does not specify any valid target files (missing '+++ b/...').")

    if len(target_files) > max_files:
        errors.append(f"Patch touches {len(target_files)} files, exceeding max {max_files}.")

    for path in target_files:
        if not is_safe_repo_path(path):
            errors.append(f"Forbidden or unsafe target path: {path}")
        if not allow_workflow_edits and path.startswith(".github/workflows/"):
            errors.append(f"Modifying workflow file is disallowed: {path}")
        if allowed_files is not None and path not in allowed_files:
            errors.append(f"Hallucinated or out-of-scope file path not in repo: {path}")

    lines_changed = count_diff_changed_lines(diff_text)
    if lines_changed == 0:
        errors.append("Patch contains zero changed lines.")
    elif lines_changed > max_lines:
        errors.append(f"Patch modifies {lines_changed} lines, exceeding max {max_lines}.")

    for name, pat in DANGEROUS_PATCH_PATTERNS:
        if pat.search(diff_text):
            errors.append(f"Blocked dangerous pattern in patch: {name}")

    return errors
