"""CI Doctor FastAPI Application.

Endpoints:
- GET  /health
- POST /webhooks/github           (HMAC-SHA256 verified workflow_run failure receiver)
- POST /triage                    (Direct triage & fix endpoint supporting baseline_a / baseline_b / multi_agent)
- GET  /demo/scenarios            (List built-in runnable CI failure scenarios)
- POST /demo/trigger/{scenario_id} (Trigger a live end-to-end multi-agent incident)
- GET  /incidents                 (List incidents + summary KPIs)
- GET  /incidents/{incident_id}   (Full incident trace, diff, sandbox runs, memory hits)
- POST /incidents/{incident_id}/approve (Human-in-the-loop approval -> opens draft PR)
- POST /incidents/{incident_id}/reject  (Human-in-the-loop rejection)
- GET  /events                    (SSE live updates for React dashboard)
- GET  /evals/latest              (Latest measured benchmark, ablation & red-team report)
- GET  /memory                    (Inspect stored RAG resolutions)
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agents.baselines import run_baseline_a, run_baseline_b
from agents.config import Settings, get_settings
from agents.graph import CIDoctorOrchestrator
from agents.schemas import ApprovalDecision, IncidentRecord, IncidentStatus, TriageRequest
from apps.api.demo_scenarios import DEMO_SCENARIOS
from apps.api.store import EventBroker, IncidentStore
from mcp_server.github_client import ScopedGitHubTools
from memory.store import MemoryStore


def verify_github_signature(payload_body: bytes, secret: str, signature_header: str | None) -> bool:
    if not secret:
        return False  # fail closed: an unset secret must never disable signature checks
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), payload_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature_header)


def create_app(
    *,
    settings: Settings | None = None,
    store: IncidentStore | None = None,
    orchestrator: CIDoctorOrchestrator | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    cfg.validate_for_production()
    incident_store = store or IncidentStore(cfg.db_path)
    if orchestrator is not None:
        doctor = orchestrator
    else:
        memory_store = MemoryStore(settings=cfg)
        memory_store.seed_defaults()
        doctor = CIDoctorOrchestrator(settings=cfg, memory_store=memory_store)
    broker = EventBroker()
    seen_deliveries: dict[str, None] = {}  # bounded idempotency cache for GitHub redeliveries

    def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
        if not cfg.ci_doctor_api_key:
            return  # dev mode (production startup refuses an empty key)
        if not x_api_key or not hmac.compare_digest(x_api_key, cfg.ci_doctor_api_key):
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key.")

    protected = [Depends(require_api_key)]

    def _run_webhook_incident(inc_id: str, **kwargs: Any) -> None:
        try:
            record = doctor.run_incident(incident_id=inc_id, **kwargs)
        except Exception as exc:  # noqa: BLE001 - never lose an incident silently
            record = IncidentRecord(
                incident_id=inc_id,
                repo=kwargs["repo"],
                run_id=kwargs["run_id"],
                status=IncidentStatus.FAILED,
                escalation_reason=f"Pipeline error: {type(exc).__name__}: {exc}"[:500],
            )
        incident_store.save(record)

    app = FastAPI(
        title="CI Doctor API",
        version="0.1.0",
        description="Multi-agent CI/CD failure triage, sandbox verification, and HITL PR engine.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "provider": cfg.ci_doctor_llm_provider,
            "fast_model": cfg.ci_doctor_fast_model,
            "strong_model": cfg.ci_doctor_strong_model,
            "embed_provider": cfg.ci_doctor_embed_provider,
            "ai_guardrail": cfg.ci_doctor_enable_ai_guardrail,
            "memory_entries": doctor.memory.count(),
        }

    @app.post("/triage", response_model=IncidentRecord, dependencies=protected)
    async def triage_endpoint(req: TriageRequest) -> IncidentRecord:
        if req.mode == "baseline_a":
            record = await asyncio.to_thread(
                run_baseline_a,
                repo=req.repo,
                run_id=req.run_id,
                raw_logs=req.logs,
                repo_files=req.repo_files,
                test_command=req.test_command,
                settings=cfg,
            )
        elif req.mode == "baseline_b":
            record = await asyncio.to_thread(
                run_baseline_b,
                repo=req.repo,
                run_id=req.run_id,
                raw_logs=req.logs,
                repo_files=req.repo_files,
                test_command=req.test_command,
                settings=cfg,
            )
        else:
            record = await asyncio.to_thread(
                doctor.run_incident,
                repo=req.repo,
                run_id=req.run_id,
                raw_logs=req.logs,
                repo_files=req.repo_files,
                branch=req.branch,
                commit_sha=req.commit_sha,
                workflow_name=req.workflow_name,
                test_command=req.test_command,
            )

        incident_store.save(record)
        await broker.publish("incident_updated", {"incident_id": record.incident_id, "status": record.status.value})
        return record

    @app.post("/webhooks/github", status_code=202)
    async def github_webhook(
        request: Request,
        background: BackgroundTasks,
        x_github_event: str | None = Header(default=None),
        x_hub_signature_256: str | None = Header(default=None),
        x_github_delivery: str | None = Header(default=None),
    ) -> dict[str, Any]:
        body = await request.body()
        if not verify_github_signature(body, cfg.github_webhook_secret, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="Invalid GitHub webhook HMAC-SHA256 signature.")

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Webhook body is not valid JSON.") from exc
        if x_github_event != "workflow_run":
            return {"ignored": True, "reason": f"Unsupported event: {x_github_event}"}

        action = payload.get("action")
        run = payload.get("workflow_run", {})
        conclusion = run.get("conclusion")
        if action != "completed" or conclusion != "failure":
            return {"ignored": True, "reason": f"Skipping action={action}, conclusion={conclusion}"}

        if x_github_delivery:
            if x_github_delivery in seen_deliveries:
                return {"ignored": True, "reason": "Duplicate delivery"}
            seen_deliveries[x_github_delivery] = None
            while len(seen_deliveries) > 1000:
                seen_deliveries.pop(next(iter(seen_deliveries)))

        repo = payload.get("repository", {}).get("full_name", "unknown/repo")
        run_id = str(run.get("id", "0"))
        branch = run.get("head_branch", "main")
        commit_sha = run.get("head_sha", "HEAD")
        workflow_name = run.get("name", "CI")

        # Support inline test logs/files in dev payloads or hydrate live logs + repo files in background
        raw_logs = payload.get("inline_logs")
        repo_files = payload.get("inline_repo_files")
        is_live_webhook = raw_logs is None

        # Acknowledge immediately; log download + repo hydration + LLM calls + sandbox take far longer
        # than GitHub's 10s delivery timeout. Result is published via the incident store + SSE.
        inc_id = f"inc-{uuid.uuid4().hex[:10]}"
        incident_store.save(IncidentRecord(incident_id=inc_id, repo=repo, run_id=run_id, status=IncidentStatus.PENDING))

        def _hydrate_and_run() -> None:
            logs_to_use = raw_logs
            files_to_use = dict(repo_files or {})
            if is_live_webhook:
                try:
                    gh = ScopedGitHubTools(token=cfg.github_token, live_github=True)
                    snap = gh.hydrate_repo_snapshot(repo=repo, commit_sha=commit_sha, run_id=run_id)
                    logs_to_use = snap.logs_by_run.get(run_id, "")
                    files_to_use = snap.files
                except Exception as exc:  # noqa: BLE001 - never leave webhook incident stuck in pending
                    incident_store.save(
                        IncidentRecord(
                            incident_id=inc_id,
                            repo=repo,
                            run_id=run_id,
                            branch=branch,
                            commit_sha=commit_sha,
                            workflow_name=workflow_name,
                            status=IncidentStatus.FAILED,
                            escalation_reason=f"GitHub hydration error: {type(exc).__name__}: {exc}"[:500],
                        )
                    )
                    return
            _run_webhook_incident(
                inc_id,
                repo=repo,
                run_id=run_id,
                raw_logs=logs_to_use or "",
                repo_files=files_to_use,
                branch=branch,
                commit_sha=commit_sha,
                workflow_name=workflow_name,
                test_command=str(payload.get("inline_test_command") or "auto"),
                live_github=is_live_webhook and bool(cfg.github_token),
            )

        async def _job() -> None:
            await asyncio.to_thread(_hydrate_and_run)
            done = incident_store.get(inc_id)
            await broker.publish(
                "incident_updated", {"incident_id": inc_id, "status": done.status.value if done else "unknown"}
            )

        background.add_task(_job)
        return {"accepted": True, "incident_id": inc_id, "status": IncidentStatus.PENDING.value}

    @app.get("/demo/scenarios")
    async def list_demo_scenarios() -> list[dict[str, str]]:
        return [
            {
                "id": s["id"],
                "title": s["title"],
                "repo": s["repo"],
                "workflow_name": s["workflow_name"],
            }
            for s in DEMO_SCENARIOS.values()
        ]

    @app.post("/demo/trigger/{scenario_id}", response_model=IncidentRecord, dependencies=protected)
    async def trigger_demo_scenario(scenario_id: str) -> IncidentRecord:
        scenario = DEMO_SCENARIOS.get(scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {scenario_id}")
        record = await asyncio.to_thread(
            doctor.run_incident,
            repo=scenario["repo"],
            run_id=f"demo-{scenario_id}",
            raw_logs=scenario["logs"],
            repo_files=scenario["repo_files"],
            branch=scenario["branch"],
            commit_sha=scenario["commit_sha"],
            workflow_name=scenario["workflow_name"],
            test_command=scenario["test_command"],
        )
        incident_store.save(record)
        await broker.publish("incident_updated", {"incident_id": record.incident_id, "status": record.status.value})
        return record

    @app.get("/incidents", dependencies=protected)
    async def list_incidents() -> dict[str, Any]:
        items = incident_store.list_all()
        summary = {
            "total": len(items),
            "awaiting_approval": sum(1 for i in items if i.status == IncidentStatus.AWAITING_APPROVAL),
            "pr_opened": sum(1 for i in items if i.status == IncidentStatus.PR_OPENED),
            "escalated": sum(1 for i in items if i.status == IncidentStatus.ESCALATED),
            "rejected": sum(1 for i in items if i.status == IncidentStatus.REJECTED),
            "failed": sum(1 for i in items if i.status == IncidentStatus.FAILED),
            "avg_cost_usd": round(sum(i.total_cost_usd for i in items) / len(items), 6) if items else 0.0,
            "avg_latency_ms": round(sum(i.total_latency_ms for i in items) / len(items), 2) if items else 0.0,
        }
        # Omit large raw_logs & full repo_files blobs from the list payload (available via GET /incidents/{id})
        return {
            "summary": summary,
            "incidents": [i.model_dump(exclude={"raw_logs", "repo_files"}) for i in items],
        }

    @app.get("/incidents/{incident_id}", response_model=IncidentRecord, dependencies=protected)
    async def get_incident(incident_id: str) -> IncidentRecord:
        record = incident_store.get(incident_id)
        if not record:
            raise HTTPException(status_code=404, detail="Incident not found")
        return record

    @app.post("/incidents/{incident_id}/approve", response_model=IncidentRecord, dependencies=protected)
    async def approve_incident(incident_id: str, decision: ApprovalDecision) -> IncidentRecord:
        record = incident_store.get(incident_id)
        if not record:
            raise HTTPException(status_code=404, detail="Incident not found")
        try:
            updated = await asyncio.to_thread(
                doctor.resume_with_human_decision,
                record,
                approved=True,
                comment=decision.comment,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface GitHub/network errors cleanly instead of raw 500
            raise HTTPException(status_code=502, detail=f"Failed to open Draft PR: {type(exc).__name__}: {exc}") from exc
        incident_store.save(updated)
        await broker.publish("incident_updated", {"incident_id": updated.incident_id, "status": updated.status.value})
        return updated

    @app.post("/incidents/{incident_id}/reject", response_model=IncidentRecord, dependencies=protected)
    async def reject_incident(incident_id: str, decision: ApprovalDecision) -> IncidentRecord:
        record = incident_store.get(incident_id)
        if not record:
            raise HTTPException(status_code=404, detail="Incident not found")
        try:
            updated = await asyncio.to_thread(
                doctor.resume_with_human_decision,
                record,
                approved=False,
                comment=decision.comment,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - surface unexpected errors cleanly
            raise HTTPException(status_code=502, detail=f"Failed to reject incident: {type(exc).__name__}: {exc}") from exc
        incident_store.save(updated)
        await broker.publish("incident_updated", {"incident_id": updated.incident_id, "status": updated.status.value})
        return updated

    @app.get("/events")
    async def sse_events(request: Request) -> StreamingResponse:
        queue = broker.subscribe()

        async def event_stream():
            try:
                yield broker.format_sse({"type": "connected", "data": {"status": "streaming"}})
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield broker.format_sse(event)
                    except TimeoutError:
                        yield ": keep-alive\n\n"
            finally:
                broker.unsubscribe(queue)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/evals/latest")
    async def latest_evals() -> dict[str, Any]:
        eval_file = Path("docs/eval_results.json")
        cloud_file = Path("docs/eval_results_nvidia.json")
        real_file = Path("docs/eval_results_mined_real.json")
        redteam_file = Path("docs/redteam_results.json")
        return {
            "benchmark": json.loads(eval_file.read_text(encoding="utf-8")) if eval_file.exists() else None,
            "cloud_benchmark": json.loads(cloud_file.read_text(encoding="utf-8")) if cloud_file.exists() else None,
            "mined_real": json.loads(real_file.read_text(encoding="utf-8")) if real_file.exists() else None,
            "redteam": json.loads(redteam_file.read_text(encoding="utf-8")) if redteam_file.exists() else None,
        }

    @app.get("/memory", dependencies=protected)
    async def list_memory() -> dict[str, Any]:
        entries = doctor.memory.list_all(limit=50)
        return {"count": doctor.memory.count(), "entries": [h.model_dump() for h in entries]}

    return app


app = create_app()
