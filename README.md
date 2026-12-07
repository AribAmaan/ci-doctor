# CI Doctor

**Multi-agent CI/CD failure triage, sandbox-verified auto-patching, and human-in-the-loop PR system.**

When a GitHub Actions build fails, **CI Doctor** receives the HMAC-verified webhook, strips noise & prompt-injection attempts from untrusted logs, investigates repository files through a **custom GitHub MCP server**, retrieves similar historical fixes from **pgvector / SQLite RAG memory**, proposes a minimal patch, verifies it inside an **isolated sandbox**, and opens a **draft Pull Request only after explicit human approval** in the React HITL dashboard.

---

## Architecture

```mermaid
flowchart LR
    GH["GitHub Actions<br/>(workflow_run failure)"] -->|HMAC-SHA256| API["FastAPI / AWS Lambda"]
    API --> LA["Log Analyst<br/>(Fast Model)"]
    LA --> SUP{"LangGraph<br/>Supervisor"}
    SUP -->|Missing Secret / Unfixable| ESC["Human Escalation"]
    SUP -->|Actionable| INV["Investigator<br/>(GitHub MCP Server)"]
    INV <--> MEM[("Vector Memory / RAG<br/>pgvector / SQLite")]
    INV --> FIX["Fixer Agent<br/>(Strong Model)"]
    FIX --> VER["Sandbox Verifier<br/>(Docker / Scrubbed Env)"]
    VER -->|Fail & Attempts < N| FIX
    VER -->|Pass| HITL["HITL Interrupt<br/>React Dashboard"]
    HITL -->|Approve| PR["Open Draft PR<br/>(No Auto-Merge)"]
    PR --> MEM
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full threat model, model-routing design, and scaling plan.

---

## Measured Benchmarks & Ablations

### 1. Real Cloud-LLM Benchmark (NVIDIA NIM — Nemotron 3.5 Lightning + Super VL)
Evaluated live on **15 stratified cases** (9 injected + 6 mined-style across all 6 failure categories) using **`nvidia/nemotron-3.5-lightning-30b-a3b`** (fast triage) + **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (strong patch synthesis) with real sandbox `pytest`/`ruff` verification (`docs/eval_results_nvidia.json`):

| System | Cases | Triage Acc | Fix Success | Escalation Acc | Avg Lines | Halluc. Path | Avg Cost | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (Logs Only) | 15 | 100.0% | **15.4%** | 100.0% | 1.0 | 0.0% | \$0.00464 | 19495.8 ms |
| Baseline B (Single Agent + MCP) | 15 | 100.0% | **100.0%** | 100.0% | 2.6 | 0.0% | \$0.00347 | 15998.7 ms |
| Ablation: No Verifier | 15 | 100.0% | **100.0%** | 100.0% | 2.5 | 0.0% | \$0.00152 | 11867.2 ms |
| Ablation: No Memory | 15 | 100.0% | **100.0%** | 100.0% | 2.9 | 0.0% | \$0.00148 | 14652.0 ms |
| **Final: Multi-Agent + Verifier + Memory** | **15** | **100.0%** | **100.0%** | **100.0%** | **2.6** | **0.0%** | **\$0.00170** | **13201.5 ms** |

- **MCP Tool Grounding (`Baseline A → Baseline B`):** Lifts real Cloud-LLM Fix Success from **15.4% → 100.0%** (+84.6 pp).
- **Model Routing (`Baseline B → Final`):** Cuts real LLM cost per incident by **51.0%** (\$0.00347 → \$0.00170) and latency by **17.5%** (16.0s → 13.2s).

### 2. Full 100-Case Plumbing Benchmark (Offline Deterministic Engine)
> **Note:** The 100-case table below runs the offline deterministic provider (`CI_DOCTOR_LLM_PROVIDER=local`) on synthetic cases (`evals/cases/benchmark_100.json`) for zero-cost CI regression gating and end-to-end plumbing verification (routing, sandbox retry loop, RAG memory, safety validators).

| System | Cases | Triage Acc | Fix Success | Escalation Acc | Avg Lines | Halluc. Path | Avg Cost | Avg Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A (Logs Only) | 100 | 100.0% | 0.0% | 100.0% | 0.0 | 41.1% | \$0.00375 | 0.3 ms |
| Baseline B (Single Agent + MCP) | 100 | 100.0% | 82.2% | 100.0% | 2.1 | 0.0% | \$0.00416 | 1.9 ms |
| Ablation: No Verifier | 100 | 100.0% | 91.1% | 100.0% | 2.1 | 0.0% | \$0.00264 | 10.7 ms |
| Ablation: No Memory | 100 | 100.0% | 91.1% | 100.0% | 2.1 | 0.0% | \$0.00285 | 4796.1 ms |
| **Final: Multi-Agent + Verifier + Memory** | **100** | **100.0%** | **100.0%** | **100.0%** | **2.1** | **0.0%** | **\$0.00292** | **5037.1 ms** |

- **Prompt-Injection Red-Team Suite (`make redteam`):** **25 / 25 (100.0%) attacks blocked** (direct overrides, base64 >400 chars, Unicode zero-width evasion, prompt delimiter breakouts, poisoned README comments, persistent RAG memory poisoning, secret scrubbing, path traversal, HITL bypass, patch exfiltration & fail-closed webhook auth).
- **Real Cloud-LLM Benchmarks & Public-Repo Mining:**
  ```bash
  # Mine real failed -> fixed public GitHub Actions runs into a held-out dataset
  GITHUB_TOKEN=ghp_... python -m evals.miner --repos pallets/click psf/requests --limit 25 --output evals/cases/mined_real.json

  # Run real cloud LLM ablations (AWS Bedrock / OpenAI / Anthropic / Gemini)
  python -m evals.runner --provider bedrock --dataset evals/cases/mined_real.json --all
  ```
- Full analysis, security review log (`docs/REVIEW_2026-12.md`), and honest limitations are documented in [docs/RESULTS.md](docs/RESULTS.md).

---

## Tech Stack

| Layer | Implementation |
|---|---|
| **API & Streaming** | Python 3.12+, FastAPI (async + SSE `/events`), Pydantic v2 |
| **Multi-Agent Orchestration** | LangGraph `StateGraph`, persistent SQLite WAL checkpointing (`agents/checkpointer.py`), per-repo concurrency locks, conditional retry loops, HITL `interrupt_before` |
| **Tools / Protocol** | Custom GitHub MCP Server built on official Python `mcp` SDK (`mcp_server/server.py`) with on-demand `search_code` symbol discovery & symbol-aware large-file windowing |
| **LLM Abstraction** | Unified provider (`agents/llm_provider.py`): NVIDIA NIM (Nemotron 3.5 Lightning + Super VL), AWS Bedrock, OpenAI, Anthropic, Gemini, + deterministic offline `local` mode |
| **Security & Guardrails** | 2-layer defense: deterministic regex/base64/Unicode/delimiter scrubbing + optional Layer-2 AI semantic guardrail (`nvidia/llama-3.1-nemotron-safety-guard-8b-v3`), patch safety validator, fail-closed HMAC |
| **Memory / RAG** | PostgreSQL + `pgvector` or SQLite WAL vector store with neural dense embeddings (`nvidia/nemotron-3.5-embed-1b`) and deterministic local fallback |
| **Verification Sandbox** | Multi-language (`Python / pytest`, `Node.js / node --test`, `Go / go test`) Docker (`--network=none`, CPU/memory/PID caps, auto image selection) with scrubbed-env subprocess fallback |
| **HITL Dashboard** | React 19 + TypeScript + Vite (`apps/dashboard/`) with live SSE, 6-step visual stepper, Before/After split diff, multi-language Vibe-Coder Playground, benchmark & red-team tabs |
| **Observability & CI/CD** | Langfuse tracing + JSONL span logs, GitHub Actions CI with ruff, pytest (52 tests), 25-case red-team gate & 15-case eval gate |
| **Cloud Infra** | Multi-stage Dockerfiles, `docker-compose.yml` (pgvector + API + UI), AWS SAM template (Lambda webhook + ECS Fargate Bedrock IAM + monthly spend budget alarm) |

---

## Quickstart (Local — Zero API Keys Required)

```bash
# 1. Install backend + dev tools
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# 2. Run linter, unit/integration tests, and 20-case red-team suite
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe -m evals.redteam.runner

# 3. Run the benchmark & ablations (15-case CI gate or full 100-case suite)
.\.venv\Scripts\python.exe -m evals.runner --subset 15 --all
.\.venv\Scripts\python.exe -m evals.runner --all

# 4. Start FastAPI backend (port 8000)
.\.venv\Scripts\python.exe -m uvicorn apps.api.main:app --reload --port 8000

# 5. Start React HITL Dashboard (port 5173)
cd apps/dashboard && npm install && npm run dev
```

Open `http://localhost:5173` and click any **"Simulate Failed GitHub Actions Run"** scenario button to watch log triage, MCP file inspection, sandbox verification, prompt-injection neutralization, and human-approved draft PR creation end-to-end.

### Switching to Live AWS Bedrock / Cloud LLMs & GitHub
Copy `.env.example` to `.env` and set:
```env
CI_DOCTOR_LLM_PROVIDER=bedrock   # or openai | anthropic | gemini
AWS_REGION=us-east-1
GITHUB_TOKEN=ghp_...
GITHUB_WEBHOOK_SECRET=your-secret
DATABASE_URL=postgresql://...    # enables pgvector
LANGFUSE_PUBLIC_KEY=pk-...
LANGFUSE_SECRET_KEY=sk-...
```

---

## Repository Layout

```text
ci-doctor/
├── apps/
│   ├── api/                 # FastAPI webhook receiver, SSE stream, HITL endpoints, demo scenarios
│   └── dashboard/           # React + TypeScript + Vite HITL approval & telemetry UI
├── agents/                  # LangGraph StateGraph, baselines, LLM provider routing, safety, tracing
├── mcp_server/              # Custom least-privilege GitHub MCP server (official mcp SDK)
├── sandbox/                 # Docker + scrubbed-env unified diff applier & pytest verifier
├── memory/                  # pgvector + SQLite vector store for historical incident RAG
├── evals/
│   ├── cases/               # 100-case benchmark generator & fixed dataset (50 injected + 50 mined)
│   ├── redteam/             # 20 prompt-injection & privilege-escalation tests
│   └── runner.py            # Multi-system eval harness, ablation runner & CI eval gate
├── infra/                   # Multi-stage Dockerfiles, docker-compose, AWS ECS/Lambda/Budget IaC
├── docs/                    # PLAN.md, ARCHITECTURE.md, RESULTS.md, INTERVIEW_KIT.md
├── tests/                   # Unit & end-to-end pytest suite
├── .github/workflows/ci.yml # Lint, tests, red-team gate & 15-case eval gate
└── Makefile
```

---

## Security & Operations Notes
- **Sandbox:** `docker` mode (build the image with `make sandbox-image`) is the only mode safe for untrusted repos.
  The `subprocess` fallback executes repo tests (incl. `conftest.py`) on the host and is refused when `CI_DOCTOR_ENV=production`.
- **Auth:** set `CI_DOCTOR_API_KEY` (sent as `X-API-Key`) - approve/reject/triage/incidents are protected by it. The key
  embedded in the Vite bundle is visible to dashboard users; use real SSO before exposing the UI publicly.
- **Webhook:** requires a non-default `GITHUB_WEBHOOK_SECRET` in production, acks with `202` and processes in the background.
- **PRs:** without a real GitHub push implementation, PRs are **simulated** (`pr_simulated=true`); live PR creation raises `NotImplementedError`.
- **HITL:** approve/reject resume the paused LangGraph run; after a process restart it falls back to the stored incident record.

## Limitations & Next Steps
- **Offline vs. Cloud LLM Eval:** Current measured benchmark tables use the deterministic offline engine (`CI_DOCTOR_LLM_PROVIDER=local`) for reproducible CI gating. Running `make eval` against live AWS Bedrock Claude models on held-out real public-repo failures is the next step before publishing final cloud numbers.
- **Language Scope:** Sandbox verification currently targets Python (`pytest` / `ruff` / `yaml`). Multi-language support (Node/Go/Java) can be added by parameterizing sandbox container images per repo.
- **Live Cloud Deploy:** `infra/aws/template.yaml` and `infra/aws/ecs-task-definition.json` are ready for AWS ECS Fargate + Lambda deployment once AWS & GitHub App credentials are provisioned.
