"""LangGraph multi-agent orchestration for CI Doctor.

Graph topology:
    log_analyst -> supervisor_check
        ├── (escalate) ──────────────────────────────► escalate -> END
        └── (continue) ─► investigator ─► fixer ─► verifier
                                            ▲          │
                                            └──(retry)─┘
                                                       ├── (passed) ──► hitl_gate -> [INTERRUPT] -> reporter -> END
                                                       └── (failed) ──► escalate -> END

Features:
- Real LangGraph StateGraph + persistent SQLite WAL checkpointing (`SqliteCheckpointSaver`)
- Model routing (fast model for Log Analyst, strong model for Fixer)
- Step & cost budgets
- Conditional retry loop with sandbox feedback
- Ablation switches (`use_verifier`, `use_memory`)
- Human-in-the-loop pause before opening draft PR
"""

from __future__ import annotations

import threading
import uuid
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, StateGraph

from agents.checkpointer import SqliteCheckpointSaver
from agents.config import Settings, get_settings
from agents.llm_provider import BaseLLMProvider, get_llm_provider
from agents.log_processor import extract_error_symbols, preprocess_logs
from agents.observability import IncidentTracer
from agents.safety import scrub_secrets, validate_patch
from agents.schemas import (
    FileEvidence,
    IncidentRecord,
    IncidentStatus,
    InvestigationResult,
    LogAnalysis,
    PatchProposal,
    VerificationResult,
)
from mcp_server.github_client import RepoSnapshot, ScopedGitHubTools
from memory.store import MemoryStore
from sandbox.runner import SandboxRunner


class GraphState(TypedDict, total=False):
    incident_id: str
    repo: str
    run_id: str
    branch: str
    commit_sha: str
    workflow_name: str
    raw_logs: str
    trimmed_logs: str
    error_signature: str
    candidate_files: list[str]
    repo_files: dict[str, str]
    test_command: str
    log_analysis: dict[str, Any] | None
    investigation: dict[str, Any] | None
    patch: dict[str, Any] | None
    verifications: list[dict[str, Any]]
    attempt: int
    max_attempts: int
    steps_taken: int
    max_steps: int
    use_verifier: bool
    use_memory: bool
    previous_feedback: str
    status: str
    escalation_reason: str | None
    human_approved: bool
    human_comment: str
    pr_url: str | None
    pr_number: int | None
    pr_simulated: bool


class CIDoctorOrchestrator:
    """Compiles and executes the LangGraph multi-agent CI Doctor state machine."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        provider: BaseLLMProvider | None = None,
        memory_store: MemoryStore | None = None,
        sandbox: SandboxRunner | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.provider = provider or get_llm_provider(self.settings)
        self.memory = memory_store or MemoryStore(settings=self.settings)
        self.memory.seed_defaults()
        self.sandbox = sandbox or SandboxRunner(self.settings)
        self.checkpointer = checkpointer or SqliteCheckpointSaver(self.settings.ci_doctor_checkpoint_db)
        # Graphs paused at the HITL interrupt, keyed by incident id; if process restarts,
        # SqliteCheckpointSaver restores the persisted LangGraph state seamlessly.
        self._pending: OrderedDict[str, tuple[Any, IncidentTracer]] = OrderedDict()
        self._pending_limit = 200
        self._resolving: set[str] = set()
        self._repo_locks: dict[str, threading.Lock] = {}
        self._lock = threading.Lock()

    def _get_repo_lock(self, repo: str) -> threading.Lock:
        with self._lock:
            lock = self._repo_locks.get(repo)
            if lock is None:
                lock = threading.Lock()
                self._repo_locks[repo] = lock
            return lock

    def _build_graph(
        self,
        tools: ScopedGitHubTools,
        tracer: IncidentTracer,
        *,
        interrupt_for_hitl: bool = True,
    ) -> Any:
        provider = self.provider
        memory = self.memory
        sandbox = self.sandbox
        settings = self.settings

        def log_analyst_node(state: GraphState) -> GraphState:
            processed = preprocess_logs(state["raw_logs"], settings=settings)
            with tracer.span("log_analyst", model=settings.ci_doctor_fast_model) as sp:
                analysis, meta = provider.triage(
                    trimmed_logs=processed.trimmed_logs,
                    candidate_files=processed.candidate_files,
                    error_signature=processed.error_signature,
                    injection_detected=processed.sanitization.injection_detected,
                    injection_signals=processed.sanitization.injection_signals,
                    tier="fast",
                )
                sp["model"] = meta.model
                sp["prompt_tokens"] = meta.prompt_tokens
                sp["completion_tokens"] = meta.completion_tokens
                sp["metadata"] = {
                    "category": analysis.category.value,
                    "injection_detected": analysis.injection_detected,
                    "trimmed_lines": processed.trimmed_lines,
                }

            scrubbed_raw, _ = scrub_secrets(state["raw_logs"])
            return {
                "raw_logs": scrubbed_raw,
                "trimmed_logs": processed.trimmed_logs,
                "error_signature": processed.error_signature,
                "candidate_files": processed.candidate_files,
                "log_analysis": analysis.model_dump(mode="json"),
                "status": IncidentStatus.TRIAGING.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
                "escalation_reason": analysis.escalation_reason if analysis.should_escalate else None,
            }

        def investigator_node(state: GraphState) -> GraphState:
            analysis = LogAnalysis.model_validate(state["log_analysis"])
            with tracer.span("investigator", model="mcp-tools") as sp:
                changed = tools.list_changed_files(state["repo"], state["commit_sha"])["files"]
                # On-demand MCP symbol search: discover cross-file definitions/callers in large repos
                symbols = extract_error_symbols(state.get("trimmed_logs", ""))
                symbol_files: list[str] = []
                for sym in symbols[:4]:
                    try:
                        search_res = tools.search_code(state["repo"], sym)
                        for m in search_res.get("matches", [])[:4]:
                            p = m.get("path")
                            if p and p not in symbol_files:
                                symbol_files.append(p)
                    except Exception:
                        continue

                ordered_paths: list[str] = []
                for p in (
                    list(analysis.suspect_files)
                    + list(state.get("candidate_files", []))
                    + symbol_files
                    + list(changed)
                ):
                    if p not in ordered_paths:
                        ordered_paths.append(p)

                files_read: list[FileEvidence] = []
                for path in ordered_paths[:10]:
                    try:
                        res = tools.read_file(state["repo"], path)
                        lines = res["content"].splitlines()
                        files_read.append(
                            FileEvidence(
                                path=res["path"],
                                content=res["content"],
                                line_start=1,
                                line_end=max(1, len(lines)),
                            )
                        )
                    except (FileNotFoundError, PermissionError):
                        continue

                memory_hits = []
                if state.get("use_memory", True):
                    query = f"{analysis.root_cause} {analysis.error_signature} {state.get('trimmed_logs', '')[:400]}"
                    memory_hits = memory.retrieve_similar(
                        query_text=query,
                        category=analysis.category.value,
                        top_k=3,
                    )

                investigation = InvestigationResult(
                    files_read=files_read,
                    changed_files=changed,
                    suspect_files=[f.path for f in files_read],
                    memory_hits=memory_hits,
                    summary=(
                        f"Inspected {len(files_read)} files via GitHub MCP tools "
                        f"(searched {len(symbols)} symbols); retrieved {len(memory_hits)} RAG hits."
                    ),
                )
                sp["metadata"] = {
                    "files_read": [f.path for f in files_read],
                    "symbols_searched": symbols,
                    "memory_hits": len(memory_hits),
                }

            return {
                "investigation": investigation.model_dump(mode="json"),
                "status": IncidentStatus.INVESTIGATING.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
            }

        def fixer_node(state: GraphState) -> GraphState:
            analysis = LogAnalysis.model_validate(state["log_analysis"])
            investigation = InvestigationResult.model_validate(state["investigation"])
            attempt = state.get("attempt", 0) + 1

            with tracer.span(f"fixer_attempt_{attempt}", model=settings.ci_doctor_strong_model) as sp:
                proposal, meta = provider.propose_patch(
                    analysis=analysis,
                    trimmed_logs=state.get("trimmed_logs", ""),
                    files=investigation.files_read,
                    memory_hits=investigation.memory_hits if state.get("use_memory", True) else [],
                    previous_feedback=state.get("previous_feedback", ""),
                    attempt=attempt,
                    tier="strong",
                )
                sp["model"] = meta.model
                sp["prompt_tokens"] = meta.prompt_tokens
                sp["completion_tokens"] = meta.completion_tokens

                if not proposal.should_escalate and proposal.diff:
                    allowed = set(state.get("repo_files", {}).keys()) or None
                    val_errors = validate_patch(
                        proposal.diff,
                        allowed_files=allowed,
                        max_lines=settings.ci_doctor_max_patch_lines,
                        max_files=settings.ci_doctor_max_patch_files,
                    )
                    proposal.validation_errors = val_errors
                    if val_errors:
                        proposal.should_escalate = True
                        proposal.escalation_reason = f"Safety validator blocked patch: {'; '.join(val_errors)}"

                sp["metadata"] = {
                    "attempt": attempt,
                    "target_files": proposal.target_files,
                    "lines_changed": proposal.lines_changed,
                    "should_escalate": proposal.should_escalate,
                }

            retry_feedback = state.get("previous_feedback", "")
            # If structured edits failed to compile (recoverable), pass error back to fixer on retry
            if not proposal.should_escalate and not proposal.diff and proposal.validation_errors:
                retry_feedback = (
                    f"Attempt {attempt} edit compilation failed (fix old_text/syntax and retry):\n"
                    + "\n".join(proposal.validation_errors)
                )

            return {
                "patch": proposal.model_dump(mode="json"),
                "attempt": attempt,
                "previous_feedback": retry_feedback,
                "status": IncidentStatus.FIXING.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
                "escalation_reason": proposal.escalation_reason if proposal.should_escalate else None,
            }

        def verifier_node(state: GraphState) -> GraphState:
            proposal = PatchProposal.model_validate(state["patch"])
            attempt = state.get("attempt", 1)
            verifications = list(state.get("verifications", []))

            if not state.get("use_verifier", True):
                # Ablation mode: verifier disabled -> accept unverified patch directly to HITL
                return {
                    "status": IncidentStatus.AWAITING_APPROVAL.value,
                    "steps_taken": state.get("steps_taken", 0) + 1,
                }

            with tracer.span(f"verifier_attempt_{attempt}", model="sandbox") as sp:
                result = sandbox.verify_patch(
                    repo_files=state.get("repo_files", {}),
                    diff_text=proposal.diff,
                    test_command=state.get("test_command", "pytest -q"),
                    attempt=attempt,
                )
                sp["metadata"] = {
                    "passed": result.passed,
                    "exit_code": result.exit_code,
                    "sandbox_mode": result.sandbox_mode,
                    "attempt": attempt,
                }

            verifications.append(result.model_dump(mode="json"))
            feedback = ""
            if not result.passed:
                feedback = (
                    f"Attempt {attempt} failed (exit {result.exit_code}).\n"
                    f"Failed diff:\n{proposal.diff[:1200]}\n"
                    f"Stdout:\n{result.stdout}\nStderr:\n{result.stderr}"
                )

            return {
                "verifications": verifications,
                "previous_feedback": feedback,
                "status": IncidentStatus.VERIFYING.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
            }

        def hitl_gate_node(state: GraphState) -> GraphState:
            return {
                "status": IncidentStatus.AWAITING_APPROVAL.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
            }

        def reporter_node(state: GraphState) -> GraphState:
            if not state.get("human_approved", False):
                return {"status": IncidentStatus.REJECTED.value}

            analysis = LogAnalysis.model_validate(state["log_analysis"])
            proposal = PatchProposal.model_validate(state["patch"])
            inc_id = state["incident_id"]
            branch_slug = inc_id.removeprefix("inc-")
            branch_name = f"ci-doctor/fix-{branch_slug}"
            title = f"[CI Doctor] Fix {analysis.category.value}: {analysis.root_cause[:65]}"
            body = (
                f"## CI Doctor Automated Fix (Human Approved)\n\n"
                f"- **Incident:** `{state['incident_id']}`\n"
                f"- **Category:** `{analysis.category.value}`\n"
                f"- **Root Cause:** {analysis.root_cause}\n"
                f"- **Explanation:** {proposal.explanation}\n"
                f"- **Lines Changed:** {proposal.lines_changed}\n"
                f"- **Reviewer Comment:** {state.get('human_comment') or 'Approved'}\n\n"
                f"> Opened as a **draft PR** after explicit human approval. Auto-merge is disabled.\n"
            )

            with tracer.span("reporter_open_pr", model="mcp-tools") as sp:
                pr = tools.open_draft_pr(
                    repo=state["repo"],
                    branch=branch_name,
                    title=title,
                    body=body,
                    diff=proposal.diff,
                    human_approved=True,
                    base_branch=state.get("branch", "main"),
                )
                sp["metadata"] = {"pr_url": pr["url"], "pr_number": pr["number"]}

            # Persist verified resolution back into RAG memory (avoid double "inc-inc-" prefix)
            mem_case_id = inc_id if inc_id.startswith("inc-") else f"inc-{inc_id}"
            memory.add_resolution(
                case_id=mem_case_id,
                category=analysis.category.value,
                error_signature=analysis.error_signature,
                fix_summary=proposal.explanation,
                patch_diff=proposal.diff,
            )

            return {
                "pr_url": pr["url"],
                "pr_number": pr["number"],
                "pr_simulated": bool(pr.get("simulated", False)),
                "status": IncidentStatus.PR_OPENED.value,
                "steps_taken": state.get("steps_taken", 0) + 1,
            }

        def escalate_node(state: GraphState) -> GraphState:
            reason = (
                state.get("escalation_reason")
                or "Patch could not be verified within retry/cost budget. Human intervention required."
            )
            return {
                "status": IncidentStatus.ESCALATED.value,
                "escalation_reason": reason,
                "steps_taken": state.get("steps_taken", 0) + 1,
            }

        # Conditional edges (Supervisor routing)
        def route_after_triage(state: GraphState) -> Literal["investigator", "escalate"]:
            analysis = LogAnalysis.model_validate(state["log_analysis"])
            if analysis.should_escalate:
                return "escalate"
            return "investigator"

        def route_after_fixer(state: GraphState) -> Literal["verifier", "fixer", "escalate"]:
            proposal = PatchProposal.model_validate(state["patch"])
            if proposal.should_escalate:
                return "escalate"
            if not proposal.diff:
                # Allow retry on recoverable edit compilation/syntax errors within budget
                attempt = state.get("attempt", 1)
                max_attempts = state.get("max_attempts", settings.ci_doctor_max_fix_attempts)
                steps = state.get("steps_taken", 0)
                max_steps = state.get("max_steps", settings.ci_doctor_max_steps)
                if (
                    proposal.validation_errors
                    and attempt < max_attempts
                    and steps < max_steps
                    and tracer.total_cost_usd < settings.ci_doctor_cost_budget_usd
                ):
                    return "fixer"
                return "escalate"
            if proposal.validation_errors:
                return "escalate"
            return "verifier"

        def route_after_verifier(state: GraphState) -> Literal["hitl_gate", "fixer", "escalate"]:
            if not state.get("use_verifier", True):
                return "hitl_gate"
            verifications = state.get("verifications", [])
            if verifications and verifications[-1].get("passed"):
                return "hitl_gate"
            attempt = state.get("attempt", 1)
            max_attempts = state.get("max_attempts", settings.ci_doctor_max_fix_attempts)
            steps = state.get("steps_taken", 0)
            max_steps = state.get("max_steps", settings.ci_doctor_max_steps)
            if attempt < max_attempts and steps < max_steps and tracer.total_cost_usd < settings.ci_doctor_cost_budget_usd:
                return "fixer"
            return "escalate"

        builder = StateGraph(GraphState)
        builder.add_node("log_analyst", log_analyst_node)
        builder.add_node("investigator", investigator_node)
        builder.add_node("fixer", fixer_node)
        builder.add_node("verifier", verifier_node)
        builder.add_node("hitl_gate", hitl_gate_node)
        builder.add_node("reporter", reporter_node)
        builder.add_node("escalate", escalate_node)

        builder.set_entry_point("log_analyst")
        builder.add_conditional_edges(
            "log_analyst",
            route_after_triage,
            {"investigator": "investigator", "escalate": "escalate"},
        )
        builder.add_edge("investigator", "fixer")
        builder.add_conditional_edges(
            "fixer",
            route_after_fixer,
            {"verifier": "verifier", "fixer": "fixer", "escalate": "escalate"},
        )
        builder.add_conditional_edges(
            "verifier",
            route_after_verifier,
            {"hitl_gate": "hitl_gate", "fixer": "fixer", "escalate": "escalate"},
        )
        builder.add_edge("hitl_gate", "reporter")
        builder.add_edge("reporter", END)
        builder.add_edge("escalate", END)

        if interrupt_for_hitl:
            return builder.compile(checkpointer=self.checkpointer, interrupt_before=["reporter"])
        return builder.compile(checkpointer=self.checkpointer)

    def run_incident(
        self,
        *,
        repo: str,
        run_id: str,
        raw_logs: str,
        repo_files: dict[str, str],
        branch: str = "main",
        commit_sha: str = "HEAD",
        workflow_name: str = "CI",
        test_command: str = "pytest -q",
        incident_id: str | None = None,
        use_verifier: bool = True,
        use_memory: bool = True,
        max_attempts: int | None = None,
        live_github: bool = False,
    ) -> IncidentRecord:
        inc_id = incident_id or f"inc-{uuid.uuid4().hex[:10]}"
        snapshot = RepoSnapshot(
            repo=repo,
            files=dict(repo_files),
            logs_by_run={run_id: raw_logs},
            changed_files=list(repo_files.keys()),
        )
        tools = ScopedGitHubTools(
            token=self.settings.github_token,
            snapshot=snapshot,
            live_github=live_github,
        )
        tracer = IncidentTracer(incident_id=inc_id)
        graph = self._build_graph(tools, tracer, interrupt_for_hitl=True)

        initial_state: GraphState = {
            "incident_id": inc_id,
            "repo": repo,
            "run_id": run_id,
            "branch": branch,
            "commit_sha": commit_sha,
            "workflow_name": workflow_name,
            "raw_logs": raw_logs,
            "repo_files": dict(repo_files),
            "test_command": test_command,
            "verifications": [],
            "attempt": 0,
            "max_attempts": max_attempts or self.settings.ci_doctor_max_fix_attempts,
            "steps_taken": 0,
            "max_steps": self.settings.ci_doctor_max_steps,
            "use_verifier": use_verifier,
            "use_memory": use_memory,
            "previous_feedback": "",
            "human_approved": False,
            "human_comment": "",
        }

        config = {"configurable": {"thread_id": inc_id}}
        with self._get_repo_lock(repo):
            final_state = graph.invoke(initial_state, config=config)

        if final_state.get("status") == IncidentStatus.AWAITING_APPROVAL.value:
            with self._lock:
                self._pending[inc_id] = (graph, tracer)
                while len(self._pending) > self._pending_limit:
                    old_id, _ = self._pending.popitem(last=False)
                    # Only drop thread on eviction for non-persistent in-memory checkpointers;
                    # SqliteCheckpointSaver keeps durable paused HITL threads on disk.
                    if not isinstance(self.checkpointer, SqliteCheckpointSaver):
                        self._drop_thread(old_id)
        else:
            # Terminal incident (escalated/failed/completed): clean up unused checkpoint rows
            self._drop_thread(inc_id)

        scrubbed_raw_logs, _ = scrub_secrets(raw_logs)
        return IncidentRecord(
            incident_id=inc_id,
            repo=repo,
            run_id=run_id,
            branch=branch,
            commit_sha=commit_sha,
            workflow_name=workflow_name,
            status=IncidentStatus(final_state.get("status", IncidentStatus.FAILED.value)),
            raw_logs=scrubbed_raw_logs,
            trimmed_logs=final_state.get("trimmed_logs", ""),
            repo_files=dict(repo_files),
            test_command=test_command,
            log_analysis=LogAnalysis.model_validate(final_state["log_analysis"])
            if final_state.get("log_analysis")
            else None,
            investigation=InvestigationResult.model_validate(final_state["investigation"])
            if final_state.get("investigation")
            else None,
            patch=PatchProposal.model_validate(final_state["patch"]) if final_state.get("patch") else None,
            verifications=[VerificationResult.model_validate(v) for v in final_state.get("verifications", [])],
            pr_url=final_state.get("pr_url"),
            pr_number=final_state.get("pr_number"),
            live_github=live_github,
            escalation_reason=final_state.get("escalation_reason"),
            traces=tracer.spans,
            total_cost_usd=tracer.total_cost_usd,
            total_latency_ms=tracer.total_latency_ms,
            updated_at=datetime.now(UTC).isoformat(),
        )

    def _drop_thread(self, thread_id: str) -> None:
        delete = getattr(self.checkpointer, "delete_thread", None)
        if delete is not None:
            try:
                delete(thread_id)
            except Exception:  # noqa: BLE001 - checkpoint cleanup is best effort
                pass

    def _resume_paused_graph(
        self,
        incident: IncidentRecord,
        graph: Any,
        tracer: IncidentTracer,
        *,
        approved: bool,
        comment: str,
        preserve_existing_traces: bool = False,
    ) -> IncidentRecord:
        """Resume the real LangGraph run from its HITL interrupt (reporter node opens the PR)."""
        config = {"configurable": {"thread_id": incident.incident_id}}
        graph.update_state(config, {"human_approved": approved, "human_comment": comment})
        final = graph.invoke(None, config=config)
        incident.status = IncidentStatus(final.get("status", IncidentStatus.FAILED.value))
        incident.human_decision = "approved" if approved else "rejected"
        incident.human_comment = comment
        incident.pr_url = final.get("pr_url")
        incident.pr_number = final.get("pr_number")
        incident.pr_simulated = bool(final.get("pr_simulated", False))
        if preserve_existing_traces:
            incident.traces.extend(tracer.spans)
            incident.total_cost_usd = round(incident.total_cost_usd + tracer.total_cost_usd, 6)
            incident.total_latency_ms = round(incident.total_latency_ms + tracer.total_latency_ms, 2)
        else:
            incident.traces = tracer.spans
            incident.total_cost_usd = tracer.total_cost_usd
            incident.total_latency_ms = tracer.total_latency_ms
        incident.updated_at = datetime.now(UTC).isoformat()
        self._drop_thread(incident.incident_id)
        return incident

    def resume_with_human_decision(
        self,
        incident: IncidentRecord,
        *,
        approved: bool,
        comment: str = "",
    ) -> IncidentRecord:
        """Resume an awaiting_approval incident after human Approve or Reject action."""
        if incident.status != IncidentStatus.AWAITING_APPROVAL:
            raise ValueError(f"Incident {incident.incident_id} is in state '{incident.status}', not awaiting_approval.")

        with self._lock:  # prevent double-approve races opening two PRs
            if incident.incident_id in self._resolving:
                raise ValueError(f"Incident {incident.incident_id} is already being resolved.")
            self._resolving.add(incident.incident_id)
            pending = self._pending.pop(incident.incident_id, None)
        try:
            if pending is not None:
                graph, tracer = pending
                return self._resume_paused_graph(incident, graph, tracer, approved=approved, comment=comment)
            # Attempt true LangGraph checkpoint resume across restarts (SqliteCheckpointSaver)
            config = {"configurable": {"thread_id": incident.incident_id}}
            if self.checkpointer.get_tuple(config) is not None:
                snapshot = RepoSnapshot(
                    repo=incident.repo,
                    files=dict(incident.repo_files),
                    logs_by_run={incident.run_id: incident.raw_logs},
                    changed_files=list(incident.repo_files.keys()),
                )
                tools = ScopedGitHubTools(
                    token=self.settings.github_token,
                    snapshot=snapshot,
                    live_github=incident.live_github,
                )
                tracer = IncidentTracer(incident_id=incident.incident_id)
                graph = self._build_graph(tools, tracer, interrupt_for_hitl=True)
                resumed = self._resume_paused_graph(
                    incident,
                    graph,
                    tracer,
                    approved=approved,
                    comment=comment,
                    preserve_existing_traces=True,
                )
                return resumed
            return self._resume_from_record(incident, approved=approved, comment=comment)
        finally:
            with self._lock:
                self._resolving.discard(incident.incident_id)

    def _resume_from_record(self, incident: IncidentRecord, *, approved: bool, comment: str) -> IncidentRecord:
        """Fallback after a process restart (in-memory graph checkpoint is gone): act on the stored record."""

        snapshot = RepoSnapshot(
            repo=incident.repo,
            files=dict(incident.repo_files),
            logs_by_run={incident.run_id: incident.raw_logs},
            changed_files=list(incident.repo_files.keys()),
        )
        tools = ScopedGitHubTools(
            token=self.settings.github_token,
            snapshot=snapshot,
            live_github=incident.live_github,
        )
        tracer = IncidentTracer(incident_id=incident.incident_id)

        if not approved:
            incident.status = IncidentStatus.REJECTED
            incident.human_decision = "rejected"
            incident.human_comment = comment
            incident.updated_at = datetime.now(UTC).isoformat()
            return incident

        if not incident.patch or not incident.log_analysis:
            raise ValueError("Cannot approve incident without a valid patch and log analysis.")

        # Open draft PR via scoped MCP GitHub tool (HITL verified)
        branch_slug = incident.incident_id.removeprefix("inc-")
        branch_name = f"ci-doctor/fix-{branch_slug}"
        title = f"[CI Doctor] Fix {incident.log_analysis.category.value}: {incident.log_analysis.root_cause[:65]}"
        body = (
            f"## CI Doctor Automated Fix (Human Approved)\n\n"
            f"- **Incident:** `{incident.incident_id}`\n"
            f"- **Category:** `{incident.log_analysis.category.value}`\n"
            f"- **Root Cause:** {incident.log_analysis.root_cause}\n"
            f"- **Explanation:** {incident.patch.explanation}\n"
            f"- **Reviewer Comment:** {comment or 'Approved'}\n"
        )
        with tracer.span("human_approved_open_pr", model="mcp-tools") as sp:
            pr = tools.open_draft_pr(
                repo=incident.repo,
                branch=branch_name,
                title=title,
                body=body,
                diff=incident.patch.diff,
                human_approved=True,
                base_branch=incident.branch,
            )
            sp["metadata"] = {"pr_url": pr["url"], "pr_number": pr["number"]}

        mem_case_id = incident.incident_id if incident.incident_id.startswith("inc-") else f"inc-{incident.incident_id}"
        self.memory.add_resolution(
            case_id=mem_case_id,
            category=incident.log_analysis.category.value,
            error_signature=incident.log_analysis.error_signature,
            fix_summary=incident.patch.explanation,
            patch_diff=incident.patch.diff,
        )

        incident.status = IncidentStatus.PR_OPENED
        incident.pr_url = pr["url"]
        incident.pr_number = pr["number"]
        incident.pr_simulated = bool(pr.get("simulated", False))
        incident.human_decision = "approved"
        incident.human_comment = comment
        incident.traces.extend(tracer.spans)
        incident.total_cost_usd = round(incident.total_cost_usd + tracer.total_cost_usd, 6)
        incident.total_latency_ms = round(incident.total_latency_ms + tracer.total_latency_ms, 2)
        incident.updated_at = datetime.now(UTC).isoformat()
        return incident
