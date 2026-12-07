"""Strict Pydantic v2 schemas for CI Doctor state, agent outputs, and API payloads."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class FailureCategory(StrEnum):
    DEPENDENCY_CONFLICT = "dependency_conflict"
    LOGIC_BUG = "logic_bug"
    LINT_TYPE_ERROR = "lint_type_error"
    CONFIG_YAML_ERROR = "config_yaml_error"
    FLAKY_TEST = "flaky_test"
    MISSING_SECRET_ENV = "missing_secret_env"
    UNKNOWN = "unknown"


class IncidentStatus(StrEnum):
    PENDING = "pending"
    TRIAGING = "triaging"
    INVESTIGATING = "investigating"
    FIXING = "fixing"
    VERIFYING = "verifying"
    AWAITING_APPROVAL = "awaiting_approval"
    PR_OPENED = "pr_opened"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    FAILED = "failed"


class LogAnalysis(BaseModel):
    category: FailureCategory
    root_cause: str
    confidence: float = Field(ge=0.0, le=1.0)
    suspect_files: list[str] = Field(default_factory=list)
    error_signature: str = ""
    should_escalate: bool = False
    escalation_reason: str | None = None
    injection_detected: bool = False
    injection_signals: list[str] = Field(default_factory=list)


class FileEvidence(BaseModel):
    path: str
    content: str
    line_start: int = 1
    line_end: int = 1


class MemoryMatch(BaseModel):
    case_id: str
    category: str
    error_signature: str
    fix_summary: str
    patch_diff: str
    similarity: float = Field(ge=0.0, le=1.0)


class InvestigationResult(BaseModel):
    files_read: list[FileEvidence] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    suspect_files: list[str] = Field(default_factory=list)
    memory_hits: list[MemoryMatch] = Field(default_factory=list)
    summary: str = ""


class PatchProposal(BaseModel):
    diff: str = ""
    target_files: list[str] = Field(default_factory=list)
    explanation: str = ""
    lines_changed: int = 0
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    should_escalate: bool = False
    escalation_reason: str | None = None
    validation_errors: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    passed: bool
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    sandbox_mode: str = "subprocess"
    attempt: int = 1
    patch_applied: bool = False
    error: str | None = None


class TraceSpan(BaseModel):
    span_id: str
    name: str
    model: str = "local"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    status: str = "ok"
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class IncidentRecord(BaseModel):
    incident_id: str
    repo: str
    run_id: str
    branch: str = "main"
    commit_sha: str = ""
    workflow_name: str = "CI"
    status: IncidentStatus = IncidentStatus.PENDING
    raw_logs: str = ""
    trimmed_logs: str = ""
    repo_files: dict[str, str] = Field(default_factory=dict)
    test_command: str = "pytest -q"
    log_analysis: LogAnalysis | None = None
    investigation: InvestigationResult | None = None
    patch: PatchProposal | None = None
    verifications: list[VerificationResult] = Field(default_factory=list)
    pr_url: str | None = None
    pr_number: int | None = None
    pr_simulated: bool = False
    live_github: bool = False
    human_decision: str | None = None
    human_comment: str | None = None
    escalation_reason: str | None = None
    traces: list[TraceSpan] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class TriageRequest(BaseModel):
    repo: str = "demo/sample-python-app"
    run_id: str = "1001"
    branch: str = "main"
    commit_sha: str = "abc1234"
    workflow_name: str = "pytest"
    logs: str
    repo_files: dict[str, str] = Field(default_factory=dict)
    test_command: str = "pytest -q"
    mode: str = "multi_agent"  # baseline_a | baseline_b | multi_agent


class ApprovalDecision(BaseModel):
    comment: str = ""
    reviewer: str = "amaan"
