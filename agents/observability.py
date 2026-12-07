"""Observability & tracing layer: Langfuse integration with local JSONL trace persistence."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from agents.config import get_settings
from agents.schemas import TraceSpan

_TRACE_LOCK = threading.Lock()

# Approximate USD per 1M tokens for cost estimation across routed models
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "local": (0.0, 0.0),
    "mcp-tools": (0.0, 0.0),
    "sandbox": (0.0, 0.0),
    # NVIDIA NIM (Nemotron 3.5 MoE active-parameter tier estimates)
    "nvidia/nemotron-3.5-bolt-e4b": (0.05, 0.20),
    "nvidia/nemotron-3.5-lightning-30b-a3b": (0.15, 0.60),
    "nvidia/nemotron-3.5-super-vl-120b-a12b": (0.60, 2.40),
    "nvidia/nemotron-3-ultra-550b-a55b": (1.50, 6.00),
    "nvidia/llama-3.1-nemotron-safety-guard-8b-v3": (0.05, 0.15),
    "nvidia/nemotron-3.5-embed-1b": (0.02, 0.0),
    # AWS Bedrock (cross-region & foundation model IDs)
    "us.anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
    "us.anthropic.claude-3-7-sonnet-20250219-v1:0": (3.00, 15.00),
    "us.anthropic.claude-sonnet-4-20250514-v1:0": (3.00, 15.00),
    "anthropic.claude-3-5-haiku-20241022-v1:0": (0.80, 4.00),
    "anthropic.claude-3-haiku-20240307-v1:0": (0.25, 1.25),
    "anthropic.claude-3-5-sonnet-20241022-v2:0": (3.00, 15.00),
    # Anthropic direct
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    # OpenAI
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Google Gemini
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    # Unknown model -> assume the most expensive known tier so the cost-budget guard fails safe.
    in_price, out_price = MODEL_PRICING_PER_1M.get(model) or max(MODEL_PRICING_PER_1M.values())
    return round((prompt_tokens * in_price + completion_tokens * out_price) / 1_000_000, 6)


class IncidentTracer:
    """Collects spans for an incident run and optionally forwards them to Langfuse."""

    def __init__(self, incident_id: str, trace_file: Path | None = None) -> None:
        self.incident_id = incident_id
        self.spans: list[TraceSpan] = []
        self.trace_file = trace_file or Path("data/traces.jsonl")
        self._langfuse_trace: Any = None
        self._init_langfuse()

    def _init_langfuse(self) -> None:
        settings = get_settings()
        if not (settings.langfuse_public_key and settings.langfuse_secret_key):
            return
        try:
            from langfuse import Langfuse  # type: ignore

            client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            self._langfuse_trace = client.trace(id=self.incident_id, name="ci-doctor-incident")
        except Exception:
            self._langfuse_trace = None

    @contextmanager
    def span(self, name: str, model: str = "local", metadata: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        start = time.perf_counter()
        ctx: dict[str, Any] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "model": model,
            "status": "ok",
            "metadata": dict(metadata or {}),
        }
        try:
            yield ctx
        except Exception as exc:
            ctx["status"] = f"error:{type(exc).__name__}"
            raise
        finally:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            used_model = str(ctx.get("model", model))
            p_tok = int(ctx.get("prompt_tokens", 0))
            c_tok = int(ctx.get("completion_tokens", 0))
            cost = estimate_cost_usd(used_model, p_tok, c_tok)
            span_obj = TraceSpan(
                span_id=uuid.uuid4().hex[:12],
                name=name,
                model=used_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=cost,
                latency_ms=latency_ms,
                status=str(ctx["status"]),
                metadata=ctx["metadata"],
            )
            self.spans.append(span_obj)
            self._record_external(span_obj)

    def _record_external(self, span: TraceSpan) -> None:
        if self._langfuse_trace is not None:
            try:
                self._langfuse_trace.generation(
                    name=span.name,
                    model=span.model,
                    usage={"input": span.prompt_tokens, "output": span.completion_tokens},
                    metadata=span.metadata,
                )
            except Exception:
                pass
        try:
            with _TRACE_LOCK:
                self.trace_file.parent.mkdir(parents=True, exist_ok=True)
                with self.trace_file.open("a", encoding="utf-8") as fh:
                    payload = {"incident_id": self.incident_id, **span.model_dump()}
                    fh.write(json.dumps(payload) + "\n")
        except Exception:
            pass

    @property
    def total_cost_usd(self) -> float:
        return round(sum(s.cost_usd for s in self.spans), 6)

    @property
    def total_latency_ms(self) -> float:
        return round(sum(s.latency_ms for s in self.spans), 2)
