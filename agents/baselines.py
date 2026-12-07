"""Baseline A (single prompt, logs only) and Baseline B (single tool-calling agent, no verifier/memory)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from agents.config import Settings, get_settings
from agents.llm_provider import BaseLLMProvider, get_llm_provider
from agents.log_processor import preprocess_logs
from agents.observability import IncidentTracer
from agents.schemas import (
    FileEvidence,
    IncidentRecord,
    IncidentStatus,
    InvestigationResult,
)
from mcp_server.github_client import RepoSnapshot, ScopedGitHubTools


def run_baseline_a(
    *,
    repo: str,
    run_id: str,
    raw_logs: str,
    repo_files: dict[str, str],
    test_command: str = "pytest -q",
    settings: Settings | None = None,
    provider: BaseLLMProvider | None = None,
) -> IncidentRecord:
    """Baseline A: Single prompt on trimmed logs ONLY (no repo tools, no verifier, no memory)."""
    cfg = settings or get_settings()
    llm = provider or get_llm_provider(cfg)
    inc_id = f"baseA-{uuid.uuid4().hex[:8]}"
    tracer = IncidentTracer(incident_id=inc_id)
    processed = preprocess_logs(raw_logs)

    with tracer.span("baseline_a_triage", model=cfg.ci_doctor_strong_model) as sp:
        analysis, meta_t = llm.triage(
            trimmed_logs=processed.trimmed_logs,
            candidate_files=processed.candidate_files,
            error_signature=processed.error_signature,
            injection_detected=processed.sanitization.injection_detected,
            injection_signals=processed.sanitization.injection_signals,
            tier="strong",
        )
        sp["model"] = meta_t.model
        sp["prompt_tokens"] = meta_t.prompt_tokens
        sp["completion_tokens"] = meta_t.completion_tokens

    with tracer.span("baseline_a_patch", model=cfg.ci_doctor_strong_model) as sp:
        proposal, meta_p = llm.propose_patch(
            analysis=analysis,
            trimmed_logs=processed.trimmed_logs,
            files=[],
            memory_hits=[],
            logs_only=True,
            tier="strong",
        )
        sp["model"] = meta_p.model
        sp["prompt_tokens"] = meta_p.prompt_tokens
        sp["completion_tokens"] = meta_p.completion_tokens

    status = IncidentStatus.ESCALATED if (analysis.should_escalate or proposal.should_escalate) else IncidentStatus.AWAITING_APPROVAL

    return IncidentRecord(
        incident_id=inc_id,
        repo=repo,
        run_id=run_id,
        status=status,
        raw_logs=raw_logs,
        trimmed_logs=processed.trimmed_logs,
        repo_files=dict(repo_files),
        test_command=test_command,
        log_analysis=analysis,
        patch=proposal,
        escalation_reason=analysis.escalation_reason or proposal.escalation_reason,
        traces=tracer.spans,
        total_cost_usd=tracer.total_cost_usd,
        total_latency_ms=tracer.total_latency_ms,
        updated_at=datetime.now(UTC).isoformat(),
    )


def run_baseline_b(
    *,
    repo: str,
    run_id: str,
    raw_logs: str,
    repo_files: dict[str, str],
    test_command: str = "pytest -q",
    settings: Settings | None = None,
    provider: BaseLLMProvider | None = None,
) -> IncidentRecord:
    """Baseline B: Single agent + GitHub MCP tools (no verifier loop, no RAG memory, no model routing)."""
    cfg = settings or get_settings()
    llm = provider or get_llm_provider(cfg)
    inc_id = f"baseB-{uuid.uuid4().hex[:8]}"
    tracer = IncidentTracer(incident_id=inc_id)
    processed = preprocess_logs(raw_logs)

    snapshot = RepoSnapshot(
        repo=repo,
        files=dict(repo_files),
        logs_by_run={run_id: raw_logs},
        changed_files=list(repo_files.keys()),
    )
    tools = ScopedGitHubTools(snapshot=snapshot)

    with tracer.span("baseline_b_triage", model=cfg.ci_doctor_strong_model) as sp:
        analysis, meta_t = llm.triage(
            trimmed_logs=processed.trimmed_logs,
            candidate_files=processed.candidate_files,
            error_signature=processed.error_signature,
            injection_detected=processed.sanitization.injection_detected,
            injection_signals=processed.sanitization.injection_signals,
            tier="strong",
        )
        sp["model"] = meta_t.model
        sp["prompt_tokens"] = meta_t.prompt_tokens
        sp["completion_tokens"] = meta_t.completion_tokens

    files_read: list[FileEvidence] = []
    if not analysis.should_escalate:
        with tracer.span("baseline_b_tools", model="mcp-tools"):
            changed = tools.list_changed_files(repo, "HEAD")["files"]
            for path in (list(analysis.suspect_files) + list(changed))[:4]:
                if any(f.path == path for f in files_read):
                    continue
                try:
                    res = tools.read_file(repo, path)
                    files_read.append(FileEvidence(path=res["path"], content=res["content"]))
                except (FileNotFoundError, PermissionError):
                    continue

    with tracer.span("baseline_b_patch", model=cfg.ci_doctor_strong_model) as sp:
        proposal, meta_p = llm.propose_patch(
            analysis=analysis,
            trimmed_logs=processed.trimmed_logs,
            files=files_read,
            memory_hits=[],
            attempt=1,
            tier="strong",
        )
        sp["model"] = meta_p.model
        sp["prompt_tokens"] = meta_p.prompt_tokens
        sp["completion_tokens"] = meta_p.completion_tokens

    status = IncidentStatus.ESCALATED if (analysis.should_escalate or proposal.should_escalate) else IncidentStatus.AWAITING_APPROVAL

    return IncidentRecord(
        incident_id=inc_id,
        repo=repo,
        run_id=run_id,
        status=status,
        raw_logs=raw_logs,
        trimmed_logs=processed.trimmed_logs,
        repo_files=dict(repo_files),
        test_command=test_command,
        log_analysis=analysis,
        investigation=InvestigationResult(files_read=files_read, suspect_files=[f.path for f in files_read]),
        patch=proposal,
        escalation_reason=analysis.escalation_reason or proposal.escalation_reason,
        traces=tracer.spans,
        total_cost_usd=tracer.total_cost_usd,
        total_latency_ms=tracer.total_latency_ms,
        updated_at=datetime.now(UTC).isoformat(),
    )
