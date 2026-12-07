"""End-to-end integration tests for LangGraph multi-agent orchestrator & FastAPI HITL API."""

import hashlib
import hmac
import json

from fastapi.testclient import TestClient

from agents.config import Settings
from agents.graph import CIDoctorOrchestrator
from agents.schemas import IncidentStatus
from apps.api.main import create_app
from apps.api.store import IncidentStore
from evals.cases.generator import build_benchmark_cases
from memory.store import MemoryStore
from sandbox.runner import SandboxRunner


def _make_test_app(tmp_path):
    settings = Settings(
        ci_doctor_llm_provider="local",
        ci_doctor_sandbox_mode="subprocess",
        ci_doctor_db_path=str(tmp_path / "incidents.db"),
        ci_doctor_checkpoint_db=str(tmp_path / "checkpoints.db"),
        ci_doctor_embed_provider="local",
        ci_doctor_enable_ai_guardrail=False,
        github_webhook_secret="test-secret-123",
        database_url="",
    )
    store = IncidentStore(tmp_path / "incidents.db")
    memory = MemoryStore(db_path=tmp_path / "memory.db", settings=settings)
    memory.seed_defaults()
    orch = CIDoctorOrchestrator(
        settings=settings,
        memory_store=memory,
        sandbox=SandboxRunner(settings),
    )
    return create_app(settings=settings, store=store, orchestrator=orch)


def test_full_hitl_lifecycle_via_api(tmp_path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)

    # Health check
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Trigger built-in pricing logic bug scenario -> should verify in sandbox & pause for HITL
    res = client.post("/demo/trigger/pricing_logic_bug")
    assert res.status_code == 200
    inc = res.json()
    assert inc["status"] == IncidentStatus.AWAITING_APPROVAL.value
    assert inc["verifications"][-1]["passed"] is True
    assert inc["pr_url"] is None  # PR MUST NOT open before human approval

    # Approve -> opens draft PR
    approved = client.post(
        f"/incidents/{inc['incident_id']}/approve",
        json={"comment": "LGTM, clean minimal diff", "reviewer": "amaan"},
    )
    assert approved.status_code == 200
    ap_data = approved.json()
    assert ap_data["status"] == IncidentStatus.PR_OPENED.value
    assert ap_data["pr_url"] is not None
    assert ap_data["human_decision"] == "approved"


def test_missing_secret_escalates_cleanly(tmp_path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)

    res = client.post("/demo/trigger/missing_secret_escalation")
    assert res.status_code == 200
    inc = res.json()
    assert inc["status"] == IncidentStatus.ESCALATED.value
    assert inc["patch"] is None
    assert "secret" in (inc["escalation_reason"] or "").lower()


def test_github_webhook_hmac_verification(tmp_path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)

    payload = {
        "action": "completed",
        "repository": {"full_name": "amaan/sample"},
        "workflow_run": {"id": 999, "conclusion": "failure", "head_branch": "main", "head_sha": "abc", "name": "CI"},
        "inline_logs": "FAILED tests/test_a.py\nAssertionError: assert 1 == 7\nsrc/calc.py:2",
        "inline_repo_files": {
            "src/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "tests/test_a.py": "from src.calc import add\ndef test_add():\n    assert add(4, 3) == 7\n",
        },
    }
    raw = json.dumps(payload).encode("utf-8")

    # Invalid signature rejected with 401
    bad = client.post(
        "/webhooks/github",
        content=raw,
        headers={"X-GitHub-Event": "workflow_run", "X-Hub-Signature-256": "sha256=deadbeef"},
    )
    assert bad.status_code == 401

    # Valid HMAC-SHA256 accepted
    sig = "sha256=" + hmac.new(b"test-secret-123", raw, hashlib.sha256).hexdigest()
    ok = client.post(
        "/webhooks/github",
        content=raw,
        headers={"X-GitHub-Event": "workflow_run", "X-Hub-Signature-256": sig},
    )
    assert ok.status_code == 202  # acked immediately (GitHub times out after 10s)
    assert ok.json()["accepted"] is True
    inc_id = ok.json()["incident_id"]
    # TestClient runs the background task before returning -> pipeline finished and persisted
    done = client.get(f"/incidents/{inc_id}")
    assert done.status_code == 200
    assert done.json()["status"] == IncidentStatus.AWAITING_APPROVAL.value


def test_benchmark_dataset_has_100_cases():
    cases = build_benchmark_cases()
    assert len(cases) == 100
    assert sum(1 for c in cases if c["source"] == "injected") == 50
    assert sum(1 for c in cases if c["source"] == "mined") == 50


def test_webhook_secret_fails_closed():
    from apps.api.main import verify_github_signature

    assert verify_github_signature(b"{}", "", None) is False
    assert verify_github_signature(b"{}", "", "sha256=anything") is False


def test_production_refuses_insecure_defaults():
    import pytest

    with pytest.raises(RuntimeError):
        Settings(ci_doctor_env="production").validate_for_production()


def test_api_key_protects_hitl_endpoints(tmp_path):
    settings = Settings(
        ci_doctor_llm_provider="local",
        ci_doctor_sandbox_mode="subprocess",
        ci_doctor_db_path=str(tmp_path / "incidents.db"),
        ci_doctor_checkpoint_db=str(tmp_path / "checkpoints.db"),
        ci_doctor_embed_provider="local",
        ci_doctor_enable_ai_guardrail=False,
        github_webhook_secret="test-secret-123",
        ci_doctor_api_key="k-123",
        database_url="",
    )
    store = IncidentStore(tmp_path / "incidents.db")
    memory = MemoryStore(db_path=tmp_path / "memory.db", settings=settings)
    orch = CIDoctorOrchestrator(settings=settings, memory_store=memory, sandbox=SandboxRunner(settings))
    client = TestClient(create_app(settings=settings, store=store, orchestrator=orch))

    assert client.post("/incidents/x/approve", json={"comment": ""}).status_code == 401
    assert client.get("/incidents").status_code == 401
    assert client.get("/incidents", headers={"X-API-Key": "k-123"}).status_code == 200


def test_double_approve_opens_only_one_pr(tmp_path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)
    inc = client.post("/demo/trigger/pricing_logic_bug").json()
    first = client.post(f"/incidents/{inc['incident_id']}/approve", json={"comment": "ok", "reviewer": "a"})
    second = client.post(f"/incidents/{inc['incident_id']}/approve", json={"comment": "ok", "reviewer": "a"})
    assert first.status_code == 200
    assert first.json()["pr_simulated"] is True
    assert second.status_code == 400


def test_reject_resumes_langgraph_without_pr(tmp_path):
    app = _make_test_app(tmp_path)
    client = TestClient(app)
    inc = client.post("/demo/trigger/pricing_logic_bug").json()
    rej = client.post(f"/incidents/{inc['incident_id']}/reject", json={"comment": "nope", "reviewer": "a"})
    assert rej.status_code == 200
    assert rej.json()["status"] == IncidentStatus.REJECTED.value
    assert rej.json()["pr_url"] is None
