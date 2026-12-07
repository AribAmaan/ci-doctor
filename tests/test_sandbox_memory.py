"""Unit tests for isolated sandbox verification and RAG vector memory store."""

import os

from agents.config import Settings
from memory.store import MemoryStore
from sandbox.runner import SandboxRunner, apply_unified_diff


def test_apply_unified_diff_and_sandbox_pytest():
    files = {
        "src/pricing.py": "def apply_discount(price: float, discount: float) -> float:\n    return price + (price * discount)\n",
        "tests/test_pricing.py": "from src.pricing import apply_discount\n\ndef test_ok():\n    assert apply_discount(100.0, 0.2) == 80.0\n",
    }
    diff = (
        "--- a/src/pricing.py\n"
        "+++ b/src/pricing.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def apply_discount(price: float, discount: float) -> float:\n"
        "-    return price + (price * discount)\n"
        "+    return price - (price * discount)\n"
    )
    patched = apply_unified_diff(files, diff)
    assert "price - (price * discount)" in patched["src/pricing.py"]

    runner = SandboxRunner(Settings(ci_doctor_sandbox_mode="subprocess"))
    result = runner.verify_patch(files, diff, test_command="pytest -q")
    assert result.passed is True
    assert result.exit_code == 0
    assert result.patch_applied is True


def test_sandbox_strips_secrets_from_subprocess_env(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret_should_never_leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_super_secret_123")
    assert os.environ.get("GITHUB_TOKEN") == "ghp_super_secret_should_never_leak"

    files = {
        "src/mod.py": "x = 1\n",
        "tests/test_env_isolation.py": (
            "import os\n\n"
            "def test_no_secrets_in_sandbox():\n"
            "    assert 'GITHUB_TOKEN' not in os.environ\n"
            "    assert 'AWS_SECRET_ACCESS_KEY' not in os.environ\n"
        ),
    }
    diff = "--- a/src/mod.py\n+++ b/src/mod.py\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
    runner = SandboxRunner(Settings(ci_doctor_sandbox_mode="subprocess"))
    res = runner.verify_patch(files, diff, test_command="pytest -q")
    assert res.passed is True


def test_memory_store_rag_retrieval(tmp_path):
    store = MemoryStore(
        db_path=tmp_path / "mem.db",
        settings=Settings(database_url="", ci_doctor_embed_provider="local"),
    )
    store.add_resolution(
        case_id="c-1",
        category="logic_bug",
        error_signature="ZeroDivisionError: division by zero in average",
        fix_summary="Guard empty list before sum/len",
        patch_diff="--- a/src/stats.py\n+++ b/src/stats.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
    )
    store.add_resolution(
        case_id="c-2",
        category="config_yaml_error",
        error_signature="Invalid workflow file python-version 3.99",
        fix_summary="Set python-version to 3.12",
        patch_diff="--- a/.github/workflows/ci.yml\n+++ b/.github/workflows/ci.yml\n@@ -1,1 +1,1 @@\n-3.99\n+3.12\n",
    )

    hits = store.retrieve_similar("ZeroDivisionError division by zero average", category="logic_bug", top_k=2)
    assert len(hits) >= 1
    assert hits[0].case_id == "c-1"
    assert hits[0].similarity > 0.5
