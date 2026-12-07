"""Benchmark Evaluation Harness & Ablation Study Runner.

Compares 5 system configurations on the fixed 100-case dataset:
1. Baseline A          (single prompt, logs only)
2. Baseline B          (single agent + MCP tools, no verifier/memory)
3. Ablation: No Verif  (multi-agent + memory, verifier loop disabled)
4. Ablation: No Memory (multi-agent + verifier loop, RAG memory disabled)
5. Final System        (LangGraph multi-agent + MCP tools + sandbox verifier + RAG memory)

Metrics measured per system (via real sandbox execution):
- Triage Accuracy (%)
- Fix Success Rate (%)       [verified by running pytest/ruff in sandbox]
- Escalation Correctness (%) [unfixable cases escalated without guessing]
- Avg Lines Changed          [patch minimality]
- Hallucinated Path Rate (%) [proposed files not present in repository]
- Avg Cost ($/case) & Avg Latency (ms/case)

Usage:
    python -m evals.runner --all
    python -m evals.runner --subset 15 --min-fix-rate 0.80 --min-triage-acc 0.90
"""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.baselines import run_baseline_a, run_baseline_b
from agents.config import Settings
from agents.graph import CIDoctorOrchestrator
from agents.safety import extract_diff_files
from agents.schemas import IncidentRecord, IncidentStatus
from evals.cases.generator import load_benchmark_cases
from memory.store import MemoryStore
from sandbox.runner import SandboxRunner


@dataclass
class SystemMetrics:
    system: str
    cases_total: int
    triage_accuracy: float
    fix_success_rate: float
    escalation_correctness: float
    avg_lines_changed: float
    hallucinated_path_rate: float
    avg_cost_usd: float
    avg_latency_ms: float


def _evaluate_system(
    system_name: str,
    cases: list[dict[str, Any]],
    runs_dir: Path,
    workers: int = 2,
    *,
    provider_name: str = "local",
    fast_model: str | None = None,
    strong_model: str | None = None,
) -> SystemMetrics:
    with tempfile.TemporaryDirectory(prefix="ci_doc_eval_mem_", ignore_cleanup_errors=True) as mem_tmp:
        overrides: dict[str, Any] = {
            "ci_doctor_llm_provider": provider_name,
            "ci_doctor_sandbox_mode": "subprocess",
            "ci_doctor_sandbox_timeout_sec": 60,
            "ci_doctor_checkpoint_db": str(Path(mem_tmp) / "eval_checkpoints.db"),
        }
        if provider_name == "local":
            overrides["ci_doctor_embed_provider"] = "local"
            overrides["ci_doctor_enable_ai_guardrail"] = False
        if fast_model:
            overrides["ci_doctor_fast_model"] = fast_model
        if strong_model:
            overrides["ci_doctor_strong_model"] = strong_model
        settings = Settings(**overrides)
        sandbox = SandboxRunner(settings)

        memory = MemoryStore(db_path=Path(mem_tmp) / "eval_memory.db", settings=settings)
        memory.seed_defaults()
        # Seed historical resolutions from memory_seed_hint (simulating prior repo history in RAG store)
        for case in cases:
            hint = case.get("memory_seed_hint")
            if hint:
                memory.add_resolution(
                    case_id=hint["case_id"],
                    category=hint["category"],
                    error_signature=hint["error_signature"],
                    fix_summary=hint["fix_summary"],
                    patch_diff=hint["patch_diff"],
                )

        def _eval_one(case: dict[str, Any]) -> dict[str, Any]:
            orchestrator = CIDoctorOrchestrator(settings=settings, memory_store=memory, sandbox=sandbox)
            try:
                if system_name == "Baseline A (Logs Only)":
                    rec: IncidentRecord = run_baseline_a(
                        repo=case["repo"],
                        run_id=case["case_id"],
                        raw_logs=case["logs"],
                        repo_files=case["repo_files"],
                        test_command=case["test_command"],
                        settings=settings,
                    )
                elif system_name == "Baseline B (Single Agent + MCP)":
                    rec = run_baseline_b(
                        repo=case["repo"],
                        run_id=case["case_id"],
                        raw_logs=case["logs"],
                        repo_files=case["repo_files"],
                        test_command=case["test_command"],
                        settings=settings,
                    )
                elif system_name == "Ablation: No Verifier":
                    rec = orchestrator.run_incident(
                        repo=case["repo"],
                        run_id=case["case_id"],
                        raw_logs=case["logs"],
                        repo_files=case["repo_files"],
                        test_command=case["test_command"],
                        use_verifier=False,
                        use_memory=True,
                    )
                elif system_name == "Ablation: No Memory":
                    rec = orchestrator.run_incident(
                        repo=case["repo"],
                        run_id=case["case_id"],
                        raw_logs=case["logs"],
                        repo_files=case["repo_files"],
                        test_command=case["test_command"],
                        use_verifier=True,
                        use_memory=False,
                    )
                else:
                    rec = orchestrator.run_incident(
                        repo=case["repo"],
                        run_id=case["case_id"],
                        raw_logs=case["logs"],
                        repo_files=case["repo_files"],
                        test_command=case["test_command"],
                        use_verifier=True,
                        use_memory=True,
                    )
            except Exception as exc:  # noqa: BLE001 - record cloud API/JSON failure rather than aborting full eval
                return {
                    "case_id": case["case_id"],
                    "source": case["source"],
                    "expected_category": case["category"],
                    "predicted_category": "error",
                    "expected_escalate": case["should_escalate"],
                    "did_escalate": False,
                    "patch_attempted": False,
                    "has_patch": False,
                    "verified_pass": False,
                    "hallucinated_path": False,
                    "lines_changed": 0,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "error": f"{type(exc).__name__}: {exc}"[:240],
                }

            pred_cat = rec.log_analysis.category.value if rec.log_analysis else "unknown"
            did_escalate = rec.status == IncidentStatus.ESCALATED
            patch_diff = rec.patch.diff if rec.patch else ""
            repo_file_set = set(case["repo_files"].keys())
            diff_files = extract_diff_files(patch_diff) if patch_diff else []
            has_hallucinated_path = any(f not in repo_file_set for f in diff_files)

            verified_pass = False
            if not case["should_escalate"] and patch_diff and not did_escalate:
                if rec.verifications and rec.verifications[-1].passed:
                    verified_pass = True
                else:
                    v = sandbox.verify_patch(
                        repo_files=case["repo_files"],
                        diff_text=patch_diff,
                        test_command=case["test_command"],
                    )
                    verified_pass = v.passed

            return {
                "case_id": case["case_id"],
                "source": case["source"],
                "expected_category": case["category"],
                "predicted_category": pred_cat,
                "expected_escalate": case["should_escalate"],
                "did_escalate": did_escalate,
                "patch_attempted": bool(diff_files),
                "has_patch": bool(patch_diff),
                "verified_pass": verified_pass,
                "hallucinated_path": has_hallucinated_path,
                "lines_changed": rec.patch.lines_changed if rec.patch else 0,
                "cost_usd": rec.total_cost_usd,
                "latency_ms": rec.total_latency_ms,
            }

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows_data = list(pool.map(_eval_one, cases))
        else:
            rows_data = [_eval_one(c) for c in cases]

        triage_correct = sum(1 for r in rows_data if r["predicted_category"] == r["expected_category"])
        fixable = [r for r in rows_data if not r["expected_escalate"]]
        escalatable = [r for r in rows_data if r["expected_escalate"]]
        fix_passed = sum(1 for r in fixable if r["verified_pass"])
        esc_correct = sum(1 for r in escalatable if r["did_escalate"] and not r["has_patch"])
        lines_list = [r["lines_changed"] for r in fixable if r["verified_pass"]]
        patch_attempted = sum(1 for r in rows_data if r["patch_attempted"])
        hallucinated_count = sum(1 for r in rows_data if r["patch_attempted"] and r["hallucinated_path"])
        costs = [r["cost_usd"] for r in rows_data]
        latencies = [r["latency_ms"] for r in rows_data]

        raw_log_path = runs_dir / f"{system_name.lower().replace(' ', '_').replace(':', '')}.jsonl"
        raw_log_path.write_text("\n".join(json.dumps(r) for r in rows_data) + "\n", encoding="utf-8")

    n = max(1, len(cases))
    return SystemMetrics(
        system=system_name,
        cases_total=len(cases),
        triage_accuracy=round(triage_correct / n, 4),
        fix_success_rate=round(fix_passed / max(1, len(fixable)), 4),
        escalation_correctness=round(esc_correct / max(1, len(escalatable)), 4),
        avg_lines_changed=round(sum(lines_list) / len(lines_list), 2) if lines_list else 0.0,
        hallucinated_path_rate=round(hallucinated_count / max(1, patch_attempted), 4),
        avg_cost_usd=round(sum(costs) / n, 6),
        avg_latency_ms=round(sum(latencies) / n, 2),
    )


def format_markdown_table(metrics_list: list[SystemMetrics]) -> str:
    header = (
        "| System | Cases | Triage Acc | Fix Success | Escalation Acc | Avg Lines | Halluc. Path | Avg Cost | Avg Latency |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = []
    for m in metrics_list:
        rows.append(
            f"| {m.system} | {m.cases_total} | {m.triage_accuracy*100:.1f}% | "
            f"{m.fix_success_rate*100:.1f}% | {m.escalation_correctness*100:.1f}% | "
            f"{m.avg_lines_changed:.1f} | {m.hallucinated_path_rate*100:.1f}% | "
            f"${m.avg_cost_usd:.5f} | {m.avg_latency_ms:.1f} ms |"
        )
    return header + "\n" + "\n".join(rows)


def select_stratified_subset(cases: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    """Round-robin over categories; inside each category alternate sources (injected/mined)."""
    if k >= len(cases):
        return cases
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)

    def _interleave_sources(bucket: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_src: dict[str, list[dict[str, Any]]] = {}
        for c in bucket:
            by_src.setdefault(c["source"], []).append(c)
        queues = [by_src[s] for s in sorted(by_src)]
        out: list[dict[str, Any]] = []
        while any(queues):
            for q in queues:
                if q:
                    out.append(q.pop(0))
        return out

    queues = {cat: _interleave_sources(b) for cat, b in by_cat.items()}
    cats = sorted(queues)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < k and any(queues.values()):
        q = queues[cats[idx % len(cats)]]
        if q:
            selected.append(q.pop(0))
        idx += 1
    return selected


def run_benchmark(
    *,
    subset: int | None = None,
    run_all_systems: bool = True,
    output_json: Path | None = None,
    dataset_path: Path | None = None,
    provider_name: str = "local",
    fast_model: str | None = None,
    strong_model: str | None = None,
    workers: int = 2,
) -> dict[str, Any]:
    cases = load_benchmark_cases(dataset_path)
    if subset is not None:
        cases = select_stratified_subset(cases, subset)

    runs_dir = Path("evals/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)

    systems = (
        [
            "Baseline A (Logs Only)",
            "Baseline B (Single Agent + MCP)",
            "Ablation: No Verifier",
            "Ablation: No Memory",
            "Final: Multi-Agent + Verifier + Memory",
        ]
        if run_all_systems
        else ["Final: Multi-Agent + Verifier + Memory"]
    )

    eff_workers = 2 if provider_name != "local" and workers > 2 else workers
    results = [
        _evaluate_system(
            name,
            cases,
            runs_dir,
            workers=eff_workers,
            provider_name=provider_name,
            fast_model=fast_model,
            strong_model=strong_model,
        )
        for name in systems
    ]
    md_table = format_markdown_table(results)

    default_cfg = Settings()
    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": provider_name,
        "fast_model": fast_model or default_cfg.ci_doctor_fast_model,
        "strong_model": strong_model or default_cfg.ci_doctor_strong_model,
        "dataset": str(dataset_path or "evals/cases/benchmark_100.json"),
        "cases_evaluated": len(cases),
        "injected_cases": sum(1 for c in cases if c["source"] == "injected"),
        "mined_cases": sum(1 for c in cases if c["source"] != "injected"),
        "systems": [asdict(r) for r in results],
        "markdown_table": md_table,
    }

    # A subset run (CI gate) must NOT overwrite the committed full 100-case report.
    default_dest = (
        Path("evals/runs/last_subset_report.json")
        if subset is not None
        else (Path(f"docs/eval_results_{provider_name}.json") if provider_name != "local" else Path("docs/eval_results.json"))
    )
    dest = output_json or default_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CI Doctor benchmark & ablations.")
    parser.add_argument("--all", action="store_true", help="Evaluate all 5 systems (baselines + ablations + final)")
    parser.add_argument("--subset", type=int, default=None, help="Run stratified subset (e.g. 15 for CI eval gate)")
    parser.add_argument("--provider", choices=["local", "nvidia", "bedrock", "openai", "anthropic", "gemini"], default="local")
    parser.add_argument("--fast-model", default=None, help="Override fast triage model ID")
    parser.add_argument("--strong-model", default=None, help="Override strong fixer model ID")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to benchmark JSON (default: 100-case suite)")
    parser.add_argument("--output", type=Path, default=None, help="Optional output report JSON path")
    parser.add_argument("--workers", type=int, default=2, help="Parallel sandbox workers")
    parser.add_argument("--min-fix-rate", type=float, default=0.0, help="CI gate minimum fix success rate")
    parser.add_argument("--min-triage-acc", type=float, default=0.0, help="CI gate minimum triage accuracy")
    args = parser.parse_args()

    report = run_benchmark(
        subset=args.subset,
        run_all_systems=args.all or args.subset is None,
        output_json=args.output,
        dataset_path=args.dataset,
        provider_name=args.provider,
        fast_model=args.fast_model,
        strong_model=args.strong_model,
        workers=args.workers,
    )
    print(f"\n=== CI Doctor Benchmark Results (provider={report['provider']}) ===")
    print(f"Cases evaluated: {report['cases_evaluated']} ({report['injected_cases']} injected, {report['mined_cases']} mined)\n")
    print(report["markdown_table"])
    print()

    final = report["systems"][-1]
    if final["fix_success_rate"] < args.min_fix_rate:
        print(f"EVAL GATE FAILED: fix_success_rate {final['fix_success_rate']:.3f} < {args.min_fix_rate:.3f}")
        raise SystemExit(1)
    if final["triage_accuracy"] < args.min_triage_acc:
        print(f"EVAL GATE FAILED: triage_accuracy {final['triage_accuracy']:.3f} < {args.min_triage_acc:.3f}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
