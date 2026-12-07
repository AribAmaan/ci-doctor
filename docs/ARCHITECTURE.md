# CI Doctor — System Architecture & Engineering Design

## 1. High-Level Pipeline

```mermaid
flowchart TD
    GH["GitHub Actions (workflow_run: failure)"] -->|HMAC-SHA256 Webhook| API["FastAPI Receiver / AWS Lambda"]
    API --> LA["Log Analyst Agent (Fast Model)<br/>Sanitize + Scrub Secrets + Structured Triage"]
    LA --> SUP{"Supervisor Router<br/>(LangGraph StateGraph)"}
    SUP -->|"Missing Secret / Unfixable"| ESC["Escalate to Human<br/>(Never Guess)"]
    SUP -->|"Actionable Failure"| INV["Investigator Agent<br/>Custom GitHub MCP Server (Least-Privilege)"]
    INV --> MEM[("Vector Memory / RAG<br/>pgvector / SQLite")]
    MEM --> FIX["Fixer Agent (Strong Model)<br/>Minimal Unified Diff + Output Validator"]
    FIX --> VER["Sandbox Verifier<br/>Docker (--network=none) / Scrubbed Subprocess"]
    VER -->|"Tests Fail & Attempts < N"| FIX
    VER -->|"Budget Exhausted"| ESC
    VER -->|"Tests Pass"| HITL["HITL Gate (LangGraph Interrupt)<br/>React Approval Dashboard"]
    HITL -->|Reject| REJ["Rejected (Audit Logged)"]
    HITL -->|"Approve (Explicit Human Click)"| PR["Reporter Agent -> Open DRAFT PR<br/>(Auto-Merge Disabled)"]
    PR --> MEM
    LA -.-> OBS["Observability (Langfuse + Traces JSONL)"]
    FIX -.-> OBS
    VER -.-> OBS
```

## 2. Safety & Threat Model
Untrusted CI logs and repository files are an indirect prompt-injection surface. CI Doctor enforces defense-in-depth at four boundaries:

1. **Ingress Scrubbing & Sanitization (`agents/safety.py`):**
   - Redacts GitHub PATs (`ghp_...`), AWS keys (`AKIA...`), OpenAI/Anthropic keys (`sk-...`), Bearer tokens, generic `PASSWORD`/`SECRET` KV pairs, and PEM private keys *before* text enters LLM prompts or trace logs.
   - Detects and neutralizes direct instruction overrides, role hijacks, HTML comment payloads, tool-call tag spoofing, base64-encoded injections, and reverse-shell / `curl | bash` directives.
2. **Least-Privilege MCP Tooling (`mcp_server/`):**
   - `read_file` and `list_changed_files` reject path traversal (`..`), absolute paths, `.env`, `.git/`, `secrets.*`, and private key files.
   - `open_draft_pr` enforces `human_approved=True`, validates the patch against safety rules, and always creates a **draft** PR with `auto_merge=False`.
3. **Output Patch Validator (`agents/safety.py`):**
   - Verifies every target file exists in the repository (eliminating hallucinated file paths).
   - Caps patch size (max lines & files) and blocks dangerous additions (`os.environ` dumps, `requests.post`/`curl` exfiltration, `shell=True`, `${{ secrets.* }}`, `@pytest.mark.skip`, `assert True` cheats).
4. **Isolated Verification Sandbox (`sandbox/runner.py`):**
   - Docker mode runs with `--network=none`, `--cpus=1.0`, `--memory=512m`, `--pids-limit=64`, and strict timeouts.
   - Local subprocess fallback executes inside an ephemeral temp directory with all secret environment variables stripped.

## 3. Model Routing & Cost Control
- **Fast Model (e.g., Claude 3 Haiku on AWS Bedrock):** Handles noisy log triage and structured JSON classification.
- **Strong Model (e.g., Claude 3.5 Sonnet on AWS Bedrock):** Reserved for code synthesis and verifier-guided patch refinement.
- **Hard Guardrails:** Step budget (`CI_DOCTOR_MAX_STEPS`), retry cap (`CI_DOCTOR_MAX_FIX_ATTEMPTS`), per-incident cost budget (`CI_DOCTOR_COST_BUDGET_USD`), and AWS monthly billing alarm in `infra/aws/template.yaml`.

## 4. Scaling Notes (Interview Reference)
To scale from single-team deployment to enterprise multi-repo volume:
- Decouple webhook ingestion (AWS Lambda) -> SQS FIFO queue partitioned by `repo` -> ECS Fargate worker autoscaling on queue depth.
- Move LangGraph checkpointing to PostgreSQL (`langgraph-checkpoint-postgres`) alongside `pgvector` RAG memory.
- Enforce per-repo concurrency locks and GitHub App installation tokens with rate-limit backoff.
- Run sandbox containers inside ephemeral Firecracker microVMs or gVisor-isolated Kubernetes Jobs.
