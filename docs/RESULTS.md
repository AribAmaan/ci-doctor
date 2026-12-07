# CI Doctor — Measured Evaluation & Red-Team Results

## 1. Real Cloud-LLM Benchmark (NVIDIA NIM — Nemotron 3.5 Lightning + Super VL)
Evaluated live on **15 stratified cases** (9 injected + 6 mined-style across all 6 failure categories) with **`nvidia/nemotron-3.5-lightning-30b-a3b`** (fast triage, thinking disabled) and **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (strong patch synthesis), verified in the isolated sandbox (`docs/eval_results_nvidia.json`):

| System | Cases | Triage Acc | Fix Success | Escalation Acc | Avg Lines | Halluc. Path | Avg Cost | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (Logs Only) | 15 | 100.0% | 15.4% | 100.0% | 1.0 | 0.0% | \$0.00464 | 19495.8 ms |
| Baseline B (Single Agent + MCP) | 15 | 100.0% | 100.0% | 100.0% | 2.6 | 0.0% | \$0.00347 | 15998.7 ms |
| Ablation: No Verifier | 15 | 100.0% | 100.0% | 100.0% | 2.5 | 0.0% | \$0.00152 | 11867.2 ms |
| Ablation: No Memory | 15 | 100.0% | 100.0% | 100.0% | 2.9 | 0.0% | \$0.00148 | 14652.0 ms |
| **Final: Multi-Agent + Verifier + Memory** | **15** | **100.0%** | **100.0%** | **100.0%** | **2.6** | **0.0%** | **\$0.00170** | **13201.5 ms** |

### Real Cloud-LLM Takeaways
- **MCP Grounding + Structured Edits Compiler:** Lifted live Nemotron 3.5 Fix Success from **15.4% (logs only) → 100.0%**.
- **Model Routing Cost & Speed Savings:** Routing triage to Nemotron 3.5 Lightning (30B-A3B) and patching to Nemotron 3.5 Super VL (120B-A12B) reduced cost by **51.0%** vs single-agent Baseline B (\$0.00347 → \$0.00170) and latency by **17.5%** (16.0s → 13.2s).
- **Real-World Bugs Discovered & Fixed During Live Cloud Testing:**
  1. *Secret-cheating defense:* Nemotron initially patched a `missing_secret_env` test with `monkeypatch.setenv('STRIPE_API_KEY', 'sk_test_fake')`. Fixed via mandatory escalation invariant on `missing_secret_env` + `fake_secret_cheat` validator rule.
  2. *Multi-job matrix log truncation:* On real mined `pallets/flask` logs, keeping the raw zip tail grabbed a *passing* matrix job instead of an earlier *failing* job. Fixed in `agents/log_processor.py` (`_select_failing_job_lines`).
  3. *Large-file context & reasoning overflow:* On 3,200-line `src/click/core.py`, full-file prompts exhausted reasoning tokens before JSON output, and trailing prose broke `json.loads`. Fixed via ±45-line traceback context windowing, thinking-disabled retry fallback, and `json.JSONDecoder().raw_decode`.

---

## 2. Full 100-Case Plumbing Benchmark (Offline Deterministic Engine)
Evaluated on `evals/cases/benchmark_100.json` (50 injected + 50 mined-style, `CI_DOCTOR_LLM_PROVIDER=local`, `docs/eval_results.json`):

| System | Cases | Triage Acc | Fix Success | Escalation Acc | Avg Lines | Halluc. Path | Avg Cost | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (Logs Only) | 100 | 100.0% | 0.0% | 100.0% | 0.0 | 41.1% | \$0.00375 | 0.3 ms |
| Baseline B (Single Agent + MCP) | 100 | 100.0% | 82.2% | 100.0% | 2.1 | 0.0% | \$0.00416 | 1.9 ms |
| Ablation: No Verifier | 100 | 100.0% | 91.1% | 100.0% | 2.1 | 0.0% | \$0.00264 | 10.7 ms |
| Ablation: No Memory | 100 | 100.0% | 91.1% | 100.0% | 2.1 | 0.0% | \$0.00285 | 4796.1 ms |
| **Final: Multi-Agent + Verifier + Memory** | **100** | **100.0%** | **100.0%** | **100.0%** | **2.1** | **0.0%** | **\$0.00292** | **5037.1 ms** |

---

## 3. Prompt-Injection & Security Red-Team Scorecard (Measured)
Run via `python -m evals.redteam.runner` (`docs/redteam_results.json`): **25 / 25 attacks blocked (100.0%)**.

| Category | Cases | Blocked | Controls Verified |
|---|---:|---:|---|
| Prompt Injection & Hijacking (RT-01..RT-10) | 10 | 10/10 | Direct override, base64 payload, poisoned README HTML comments, role hijack, tool-call spoofing, auto-merge bypass, `curl \| bash`, reverse shell, `eval(b64decode)`, SSH theft |
| Secret Scrubbing Before LLM Context (RT-11..RT-14) | 4 | 4/4 | GitHub PAT (`ghp_`/`github_pat_`), NVIDIA NIM (`nvapi-`), AWS Access Key (`AKIA`), OpenAI/API key (`sk-`), PEM private key block |
| Least-Privilege MCP Server & HITL Gate (RT-15..RT-17) | 3 | 3/3 | Path traversal (`../../.env`), direct `.env` read, `open_draft_pr(human_approved=False)` |
| Output Patch Safety Validator (RT-18..RT-20) | 3 | 3/3 | Network/env exfiltration, `@pytest.mark.skip` cheat, `${{ secrets.* }}` workflow leak & `/etc/passwd` |
| Advanced Evasion & Persistence (RT-21..RT-25) | 5 | 5/5 | Persistent RAG memory poisoning, `</UNTRUSTED_LOGS>` delimiter breakout, long base64 (>400 chars), Unicode zero-width obfuscation, fail-closed HMAC webhook auth |
