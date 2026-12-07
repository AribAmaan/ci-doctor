const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
// NOTE: a key baked into a Vite bundle is visible to anyone who can load the dashboard.
// Fine for a private/internal deployment; use real user auth (OIDC/SSO) before exposing it publicly.
const API_KEY = import.meta.env.VITE_API_KEY || "";

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return API_KEY ? { ...extra, "X-API-Key": API_KEY } : extra;
}

export interface TraceSpan {
  span_id: string;
  name: string;
  model: string;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  latency_ms: number;
  status: string;
}

export interface VerificationResult {
  passed: boolean;
  exit_code: number;
  stdout: string;
  stderr: string;
  duration_ms: number;
  sandbox_mode: string;
  attempt: number;
  patch_applied: boolean;
}

export interface MemoryMatch {
  case_id: string;
  category: string;
  error_signature: string;
  fix_summary: string;
  similarity: number;
}

export interface Incident {
  incident_id: string;
  repo: string;
  run_id: string;
  branch: string;
  commit_sha: string;
  workflow_name: string;
  status: string;
  test_command?: string;
  trimmed_logs: string;
  log_analysis?: {
    category: string;
    root_cause: string;
    confidence: number;
    suspect_files: string[];
    error_signature: string;
    should_escalate: boolean;
    escalation_reason?: string;
    injection_detected: boolean;
    injection_signals: string[];
  };
  investigation?: {
    suspect_files: string[];
    memory_hits: MemoryMatch[];
    summary: string;
  };
  patch?: {
    diff: string;
    target_files: string[];
    explanation: string;
    lines_changed: number;
    confidence: number;
    validation_errors: string[];
  };
  verifications: VerificationResult[];
  pr_url?: string;
  pr_number?: number;
  pr_simulated?: boolean;
  human_decision?: string;
  human_comment?: string;
  escalation_reason?: string;
  traces: TraceSpan[];
  total_cost_usd: number;
  total_latency_ms: number;
  created_at: string;
}

export interface DemoScenario {
  id: string;
  title: string;
  repo: string;
  workflow_name: string;
}

export interface IncidentsResponse {
  summary: {
    total: number;
    awaiting_approval: number;
    pr_opened: number;
    escalated: number;
    rejected: number;
    failed?: number;
    avg_cost_usd: number;
    avg_latency_ms: number;
  };
  incidents: Incident[];
}

export interface HealthStatus {
  status: string;
  provider: string;
  fast_model: string;
  strong_model: string;
  embed_provider?: string;
  ai_guardrail?: boolean;
  memory_entries: number;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error("Failed to load health status");
  return res.json();
}

export interface CustomTriageInput {
  repo: string;
  logs: string;
  repo_files: Record<string, string>;
  test_command?: string;
  mode?: "multi_agent" | "baseline_a" | "baseline_b";
}

export async function submitCustomTriage(payload: CustomTriageInput): Promise<Incident> {
  const res = await fetch(`${API_BASE}/triage`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      repo: payload.repo || "playground/my-python-app",
      run_id: `custom-${Date.now().toString(36)}`,
      branch: "main",
      commit_sha: "HEAD",
      workflow_name: "playground-pytest",
      logs: payload.logs,
      repo_files: payload.repo_files,
      test_command: payload.test_command || "pytest -q",
      mode: payload.mode || "multi_agent",
    }),
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => "");
    throw new Error(errText || "Failed to run custom triage");
  }
  return res.json();
}

export async function fetchIncidents(): Promise<IncidentsResponse> {
  const res = await fetch(`${API_BASE}/incidents`, { headers: authHeaders() });
  if (!res.ok) throw new Error("Failed to load incidents");
  return res.json();
}

export async function fetchDemoScenarios(): Promise<DemoScenario[]> {
  const res = await fetch(`${API_BASE}/demo/scenarios`);
  if (!res.ok) throw new Error("Failed to load demo scenarios");
  return res.json();
}

export async function triggerDemo(scenarioId: string): Promise<Incident> {
  const res = await fetch(`${API_BASE}/demo/trigger/${scenarioId}`, { method: "POST", headers: authHeaders() });
  if (!res.ok) throw new Error("Failed to trigger demo scenario");
  return res.json();
}

export async function approveIncident(incidentId: string, comment: string): Promise<Incident> {
  const res = await fetch(`${API_BASE}/incidents/${incidentId}/approve`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ comment, reviewer: "amaan" }),
  });
  if (!res.ok) throw new Error("Approval failed");
  return res.json();
}

export async function rejectIncident(incidentId: string, comment: string): Promise<Incident> {
  const res = await fetch(`${API_BASE}/incidents/${incidentId}/reject`, {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ comment, reviewer: "amaan" }),
  });
  if (!res.ok) throw new Error("Rejection failed");
  return res.json();
}

export async function fetchLatestEvals(): Promise<{
  benchmark: any;
  cloud_benchmark?: any;
  mined_real?: any;
  redteam: any;
}> {
  const res = await fetch(`${API_BASE}/evals/latest`);
  if (!res.ok) throw new Error("Failed to load evals");
  return res.json();
}

export function getEventsUrl(): string {
  return `${API_BASE}/events`;
}
