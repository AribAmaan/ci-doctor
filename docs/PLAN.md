# CI Doctor — Complete Execution Plan

**Owner:** Amaan  
**Start:** Mon 7 Dec 2026 · **Target Ship:** 31 Jan 2027 (8 weeks)

## 1. Problem Statement
CI/CD builds fail continuously and developers spend hours reading noisy logs. **CI Doctor** automatically triages failed GitHub Actions builds, extracts root causes, investigates repository files via a custom MCP server, proposes minimal patches, verifies fixes inside an isolated sandbox, retrieves past solutions via vector memory (RAG), and opens a draft Pull Request **only after human approval (HITL)**.

## 2. Success Criteria (Definition of Done)
- [x] Full end-to-end architecture: FastAPI webhook + SSE, LangGraph multi-agent graph, custom GitHub MCP server, sandbox verifier, vector memory (pgvector + SQLite fallback), HITL React dashboard
- [x] 100-case benchmark (50 injected + 50 mined) + `make eval` report generator
- [x] Comparison of Baseline A, Baseline B, Final Multi-Agent System, and Ablations (verifier off, memory off)
- [x] 20 prompt-injection red-team test cases & security guardrails
- [x] Docker + docker-compose + AWS ECS Fargate / Lambda IaC + GitHub Actions CI eval gate
- [ ] Live cloud deploy (AWS ECS Fargate + Bedrock credentials) & public demo repo PR run
- [ ] 3-min demo video, blog post, resume & LinkedIn update

## 3. Architecture
1. **Trigger:** GitHub webhook (`workflow_run` completed + failure) received by FastAPI with HMAC-SHA256 verification.
2. **Supervisor (LangGraph):** Stateful orchestration with checkpointing, step/cost budgets, and conditional retries.
3. **Log Analyst Agent:** Trims noisy logs, strips prompt-injection attempts, outputs structured error category & hypothesis.
4. **Investigator Agent:** Queries repo files, diffs, and code search through least-privilege GitHub MCP server tools.
5. **Memory / RAG:** Retrieves similar historical failures and verified fixes via pgvector / SQLite vector store.
6. **Fixer Agent:** Proposes minimal unified diffs within strict file allowlists and patch size bounds.
7. **Verifier (Sandbox):** Applies patch inside an isolated Docker sandbox (`--network=none`, CPU/memory/time caps) and re-runs failing tests. Loops back to Fixer on failure up to `N` attempts.
8. **Human-in-the-Loop (HITL):** Pauses graph via LangGraph interrupt; React dashboard displays diff + trace + root cause; PR is opened only on explicit approval (never auto-merged).
9. **Escalation:** Clearly escalates unfixable failures (e.g., missing secrets/env vars, external infra outage) instead of hallucinating patches.
10. **Observability:** Per-run traces, token usage, cost, and latency via Langfuse (with local JSONL trace fallback).

## 4. Week-by-Week Execution Roadmap
- **Week 0 (3–6 Dec):** Repo setup, Python env, lint, pytest, `docs/PLAN.md`, CI green.
- **Week 1 (7–13 Dec):** FastAPI webhook receiver, log preprocessing, Baseline A structured triage.
- **Week 2 (14–20 Dec):** 50 injected benchmark cases + eval harness + Baseline A metrics.
- **Week 3 (21–27 Dec):** Custom GitHub MCP server + Baseline B single tool-calling agent.
- **Week 4 (28 Dec–3 Jan):** LangGraph multi-agent pipeline (Supervisor, Log Analyst, Investigator, Fixer, Reporter) + model routing + checkpointing.
- **Week 5 (4–10 Jan):** Docker sandbox verifier loop + LangGraph HITL interrupt + React approval dashboard.
- **Week 6 (11–17 Jan):** pgvector RAG memory + prompt-injection defenses + 20 red-team tests + full 100-case benchmark + ablations.
- **Week 7 (18–24 Jan):** Multi-stage Dockerfiles, AWS ECS Fargate + Lambda + Bedrock provider, CI eval gate, Langfuse tracing.
- **Week 8 (25–31 Jan):** Polish README, architecture diagrams, demo video, blog post, resume & interview prep.

## 5. Parallel Tracks
- **DSA:** 2 LeetCode problems/day + 1 timed mock/week (~12–14/week).
- **Applications (from Week 6):** Target AI Engineer / AI-focused SDE roles with live demo & measured benchmark numbers.
