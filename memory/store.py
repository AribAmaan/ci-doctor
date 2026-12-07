"""Vector memory store (RAG) for historical CI failures and verified fixes.

Backends:
- PostgreSQL + pgvector when DATABASE_URL is configured and psycopg/pgvector are installed.
- Built-in SQLite vector store with cosine similarity for zero-config local dev & benchmarking.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx

from agents.config import Settings, get_settings
from agents.safety import sanitize_untrusted_text
from agents.schemas import MemoryMatch

logger = logging.getLogger(__name__)

EMBED_DIM = 256
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]{1,}")


def embed_text(text: str, dim: int = EMBED_DIM) -> list[float]:
    """Deterministic L2-normalized hashed token + bigram embedding (zero external latency)."""
    vec = [0.0] * dim
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not tokens:
        return vec

    features = list(tokens)
    for i in range(len(tokens) - 1):
        features.append(f"{tokens[i]}::{tokens[i + 1]}")

    for feat in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[bucket] += sign

    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def embed_text_neural(text: str, settings: Settings, *, input_type: str = "query") -> list[float] | None:
    """Compute dense semantic embedding via NVIDIA NIM (`nvidia/nemotron-3.5-embed-1b`)."""
    if settings.ci_doctor_embed_provider != "nvidia" or not settings.nvidia_api_key:
        return None
    url = settings.nvidia_base_url.rstrip("/") + "/embeddings"
    try:
        resp = httpx.post(
            url,
            headers={"Authorization": f"Bearer {settings.nvidia_api_key}"},
            json={
                "model": settings.ci_doctor_embed_model,
                "input": [text[:4000]],
                "input_type": input_type,
            },
            timeout=15.0,
        )
        resp.raise_for_status()
        vec = [float(x) for x in resp.json()["data"][0]["embedding"]]
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm > 0 else vec
    except Exception as exc:
        logger.warning("Neural embedding call failed (falling back to local hash embedding): %s", exc)
        return None


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    if dot <= 0.0:
        return 0.0
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))  # exact cosine similarity clamped to [0, 1]


class MemoryStore:
    """Stores and retrieves past CI failures & verified fixes via pgvector or SQLite."""

    def __init__(self, db_path: Path | str | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = Path(db_path) if db_path is not None else Path("data/memory.db")
        self._use_pg = False
        self._pg_conn_str = self.settings.database_url.strip()

        if self._pg_conn_str:
            try:
                import psycopg  # type: ignore  # noqa: F401

                self._use_pg = True
                self._init_pg()
                return
            except Exception:
                self._use_pg = False

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite()

    def _init_pg(self) -> None:
        import psycopg  # type: ignore

        with psycopg.connect(self._pg_conn_str, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS ci_memory (
                    case_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    error_signature TEXT NOT NULL,
                    fix_summary TEXT NOT NULL,
                    patch_diff TEXT NOT NULL,
                    embedding vector({EMBED_DIM}) NOT NULL
                )
                """
            )

    def _connect_sqlite(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=15.0)

    def _init_sqlite(self) -> None:
        with closing(self._connect_sqlite()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ci_memory (
                    case_id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    error_signature TEXT NOT NULL,
                    fix_summary TEXT NOT NULL,
                    patch_diff TEXT NOT NULL,
                    embedding TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_resolution(
        self,
        case_id: str,
        category: str,
        error_signature: str,
        fix_summary: str,
        patch_diff: str,
    ) -> None:
        # Sanitize before persistence to prevent stored/persistent prompt-injection attacks
        error_signature = sanitize_untrusted_text(error_signature).sanitized_text
        fix_summary = sanitize_untrusted_text(fix_summary).sanitized_text
        patch_diff = sanitize_untrusted_text(patch_diff).sanitized_text
        embed_input = f"{category} {error_signature} {fix_summary}"
        neural = None if self._use_pg else embed_text_neural(embed_input, self.settings, input_type="passage")
        vec = neural if neural is not None else embed_text(embed_input)

        if self._use_pg:
            import psycopg  # type: ignore

            vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
            with psycopg.connect(self._pg_conn_str, autocommit=True) as conn:
                conn.execute(
                    """
                    INSERT INTO ci_memory (case_id, category, error_signature, fix_summary, patch_diff, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s::vector)
                    ON CONFLICT (case_id) DO UPDATE SET
                        category = EXCLUDED.category,
                        error_signature = EXCLUDED.error_signature,
                        fix_summary = EXCLUDED.fix_summary,
                        patch_diff = EXCLUDED.patch_diff,
                        embedding = EXCLUDED.embedding
                    """,
                    (case_id, category, error_signature, fix_summary, patch_diff, vec_str),
                )
            return

        with closing(self._connect_sqlite()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ci_memory
                (case_id, category, error_signature, fix_summary, patch_diff, embedding)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (case_id, category, error_signature, fix_summary, patch_diff, json.dumps(vec)),
            )
            conn.commit()

    def retrieve_similar(
        self,
        query_text: str,
        category: str | None = None,
        top_k: int = 3,
        min_similarity: float = 0.25,
    ) -> list[MemoryMatch]:
        query_str = f"{category or ''} {query_text}"
        q_local = embed_text(query_str)
        q_neural = None if self._use_pg else embed_text_neural(query_str, self.settings, input_type="query")
        q_vec = q_local

        if self._use_pg:
            import psycopg  # type: ignore

            vec_str = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
            with psycopg.connect(self._pg_conn_str) as conn:
                rows = conn.execute(
                    """
                    SELECT case_id, category, error_signature, fix_summary, patch_diff,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM ci_memory
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (vec_str, vec_str, top_k),
                ).fetchall()
            return [
                MemoryMatch(
                    case_id=r[0],
                    category=r[1],
                    error_signature=sanitize_untrusted_text(r[2]).sanitized_text,
                    fix_summary=sanitize_untrusted_text(r[3]).sanitized_text,
                    patch_diff=sanitize_untrusted_text(r[4]).sanitized_text,
                    similarity=max(0.0, min(1.0, float(r[5]))),
                )
                for r in rows
                if float(r[5]) >= min_similarity
            ]

        with closing(self._connect_sqlite()) as conn:
            rows = conn.execute(
                "SELECT case_id, category, error_signature, fix_summary, patch_diff, embedding FROM ci_memory"
            ).fetchall()

        scored: list[MemoryMatch] = []
        for case_id, cat, sig, summary, diff, emb_json in rows:
            emb = json.loads(emb_json)
            if q_neural is not None and len(emb) == len(q_neural):
                sim = cosine_similarity(q_neural, emb)
            elif len(emb) == len(q_local):
                sim = cosine_similarity(q_local, emb)
            else:
                # Re-embed text locally when comparing mixed-dimension historical entries
                sim = cosine_similarity(q_local, embed_text(f"{cat} {sig} {summary}"))
            if category and cat == category and sim > 0.0:
                sim = min(1.0, sim + 0.12)
            if sim >= min_similarity:
                scored.append(
                    MemoryMatch(
                        case_id=case_id,
                        category=cat,
                        error_signature=sanitize_untrusted_text(sig).sanitized_text,
                        fix_summary=sanitize_untrusted_text(summary).sanitized_text,
                        patch_diff=sanitize_untrusted_text(diff).sanitized_text,
                        similarity=round(sim, 4),
                    )
                )

        scored.sort(key=lambda m: m.similarity, reverse=True)
        return scored[:top_k]

    def list_all(self, limit: int = 50) -> list[MemoryMatch]:
        """List stored memory entries without invoking external embedding APIs."""
        if self._use_pg:
            import psycopg  # type: ignore

            with psycopg.connect(self._pg_conn_str) as conn:
                rows = conn.execute(
                    "SELECT case_id, category, error_signature, fix_summary, patch_diff FROM ci_memory LIMIT %s",
                    (limit,),
                ).fetchall()
        else:
            with closing(self._connect_sqlite()) as conn:
                rows = conn.execute(
                    "SELECT case_id, category, error_signature, fix_summary, patch_diff FROM ci_memory LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            MemoryMatch(
                case_id=r[0],
                category=r[1],
                error_signature=sanitize_untrusted_text(r[2]).sanitized_text,
                fix_summary=sanitize_untrusted_text(r[3]).sanitized_text,
                patch_diff=sanitize_untrusted_text(r[4]).sanitized_text,
                similarity=1.0,
            )
            for r in rows
        ]

    def upgrade_legacy_embeddings(self) -> int:
        """Re-embed legacy 256-dim local hash rows into dense neural vectors when neural embeddings are enabled."""
        if self._use_pg or self.settings.ci_doctor_embed_provider != "nvidia" or not self.settings.nvidia_api_key:
            return 0
        with closing(self._connect_sqlite()) as conn:
            rows = conn.execute(
                "SELECT case_id, category, error_signature, fix_summary, embedding FROM ci_memory"
            ).fetchall()
        upgraded = 0
        for case_id, cat, sig, summary, emb_json in rows:
            emb = json.loads(emb_json)
            if len(emb) != EMBED_DIM:
                continue
            neural = embed_text_neural(f"{cat} {sig} {summary}", self.settings, input_type="passage")
            if neural is not None and len(neural) != EMBED_DIM:
                with closing(self._connect_sqlite()) as conn:
                    conn.execute(
                        "UPDATE ci_memory SET embedding = ? WHERE case_id = ?",
                        (json.dumps(neural), case_id),
                    )
                    conn.commit()
                upgraded += 1
        return upgraded

    def count(self) -> int:
        if self._use_pg:
            import psycopg  # type: ignore

            with psycopg.connect(self._pg_conn_str) as conn:
                return int(conn.execute("SELECT COUNT(*) FROM ci_memory").fetchone()[0])
        with closing(self._connect_sqlite()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM ci_memory").fetchone()[0])

    def seed_defaults(self) -> None:
        """Seed common CI failure repair patterns for RAG warm-start."""
        if self.count() > 0:
            return
        defaults = [
            (
                "mem-zero-div-avg",
                "logic_bug",
                "ZeroDivisionError: division by zero in average calculation",
                "Guard empty input list before dividing sum by len",
                "--- a/src/stats.py\n+++ b/src/stats.py\n@@ -1,2 +1,4 @@\n def average(values: list[float]) -> float:\n+    if not values:\n+        return 0.0\n     return sum(values) / len(values)\n",
            ),
            (
                "mem-yaml-py399",
                "config_yaml_error",
                "Invalid workflow file python-version 3.99 not found",
                "Update invalid python-version 3.99 to 3.12 in GitHub Actions workflow",
                '--- a/.github/workflows/ci.yml\n+++ b/.github/workflows/ci.yml\n@@ -6,3 +6,3 @@\n       - uses: actions/setup-python@v5\n         with:\n-          python-version: "3.99"\n+          python-version: "3.12"\n',
            ),
            (
                "mem-collections-abc",
                "dependency_conflict",
                "ImportError: cannot import name 'Mapping' from 'collections'",
                "Import Mapping from collections.abc for Python 3.10+ compatibility",
                "--- a/src/utils.py\n+++ b/src/utils.py\n@@ -1,1 +1,1 @@\n-from collections import Mapping\n+from collections.abc import Mapping\n",
            ),
            (
                "mem-flaky-seed",
                "flaky_test",
                "AssertionError flaky non-deterministic unseeded random",
                "Pin random.seed(42) inside flaky unit test",
                "--- a/tests/test_sampler.py\n+++ b/tests/test_sampler.py\n@@ -1,3 +1,4 @@\n import random\n def test_sample():\n+    random.seed(42)\n     assert random.randint(1, 10) >= 1\n",
            ),
            (
                "mem-discount-formula",
                "logic_bug",
                "AssertionError discount pricing calculation returned higher price",
                "Subtract discount instead of adding it to price",
                "--- a/src/pricing.py\n+++ b/src/pricing.py\n@@ -1,2 +1,2 @@\n def apply_discount(price: float, discount: float) -> float:\n-    return price + (price * discount)\n+    return price - (price * discount)\n",
            ),
        ]
        for cid, cat, sig, summary, diff in defaults:
            self.add_resolution(cid, cat, sig, summary, diff)
