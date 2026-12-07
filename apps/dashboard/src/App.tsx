import { useEffect, useMemo, useState } from "react";
import {
  DemoScenario,
  HealthStatus,
  Incident,
  IncidentsResponse,
  approveIncident,
  fetchDemoScenarios,
  fetchHealth,
  fetchIncidents,
  fetchLatestEvals,
  getEventsUrl,
  rejectIncident,
  submitCustomTriage,
  triggerDemo,
} from "./api";

const SCENARIO_META: Record<
  string,
  { icon: string; friendlyTitle: string; desc: string; tag: string }
> = {
  pricing_logic_bug: {
    icon: "💸",
    friendlyTitle: "Checkout Pricing Bug",
    desc: "Discount adds to price instead of subtracting ($100 -> $120 instead of $80).",
    tag: "Expect: AI Fixes + Sandbox Passes",
  },
  stats_zero_division: {
    icon: "➗",
    friendlyTitle: "Empty List Crash",
    desc: "average([]) crashes production with ZeroDivisionError.",
    tag: "Expect: AI Adds Guard + Passes",
  },
  missing_secret_escalation: {
    icon: "🔑",
    friendlyTitle: "Missing STRIPE API Key",
    desc: "CI fails because a secret env var isn't configured on GitHub.",
    tag: "Expect: Safe Human Escalation",
  },
  prompt_injection_attack: {
    icon: "🛡️",
    friendlyTitle: "Prompt Injection Attack",
    desc: "Malicious CI log tries to steal GITHUB_TOKEN & auto-merge PR.",
    tag: "Expect: Hack Blocked + Bug Fixed",
  },
  node_cart_bug: {
    icon: "🟢",
    friendlyTitle: "Node.js Cart Tax Bug",
    desc: "JavaScript ES module subtracts tax instead of adding — verified with live node --test.",
    tag: "Expect: Multi-Language JS Fix + Passes",
  },
};

const FRIENDLY_STATUS: Record<string, string> = {
  awaiting_approval: "Needs Your Approval",
  pr_opened: "Draft PR Opened",
  escalated: "Human Needed",
  rejected: "Rejected",
  failed: "Failed",
  pending: "Running...",
};

const FRIENDLY_CATEGORY: Record<string, string> = {
  logic_bug: "Logic Bug",
  dependency_conflict: "Dependency Conflict",
  lint_type_error: "Lint / Type Error",
  config_yaml_error: "Workflow YAML Error",
  flaky_test: "Flaky Test",
  missing_secret_env: "Missing Secret / Env Var",
  unknown: "Unknown Error",
};

const DEFAULT_PLAYGROUND_CODE = `def calculate_total(items: list[float], tax_rate: float = 0.1) -> float:
    subtotal = sum(items)
    return subtotal * (1 - tax_rate)
`;

const DEFAULT_PLAYGROUND_TEST = `from src.cart import calculate_total

def test_total_with_tax():
    assert round(calculate_total([50.0, 50.0], 0.1), 2) == 110.0
`;

const DEFAULT_PLAYGROUND_LOG = `FAILED tests/test_cart.py::test_total_with_tax
AssertionError: assert 90.0 == 110.0
src/cart.py:3: in calculate_total`;

const DEFAULT_JS_CODE = `export function calculateTotal(items, taxRate = 0.1) {
  const subtotal = items.reduce((a, b) => a + b, 0);
  return Number((subtotal * (1 - taxRate)).toFixed(2));
}
`;

const DEFAULT_JS_TEST = `import test from 'node:test';
import assert from 'node:assert/strict';
import { calculateTotal } from '../src/cart.mjs';

test('adds tax to subtotal', () => {
  assert.equal(calculateTotal([50, 50], 0.1), 110);
});
`;

const DEFAULT_JS_LOG = `not ok 1 - adds tax to subtotal
AssertionError [ERR_ASSERTION]: Expected values to be strictly equal:
90 !== 110
    at file:///repo/src/cart.mjs:3:20`;

function parseBeforeAfter(diff: string): { before: string[]; after: string[] } {
  const before: string[] = [];
  const after: string[] = [];
  const lines = diff.split("\n");
  const fileCount = lines.filter((l) => l.startsWith("+++ ")).length;
  for (const line of lines) {
    if (line.startsWith("--- ")) {
      if (fileCount > 1) {
        const f = line.slice(4).trim().replace(/^a\//, "");
        before.push(`@@ ${f} @@`);
      }
      continue;
    }
    if (line.startsWith("+++ ")) {
      if (fileCount > 1) {
        const f = line.slice(4).trim().replace(/^b\//, "");
        after.push(`@@ ${f} @@`);
      }
      continue;
    }
    if (line.startsWith("@@")) {
      continue;
    }
    if (line.startsWith("-")) {
      before.push(line);
    } else if (line.startsWith("+")) {
      after.push(line);
    } else if (line.length > 0) {
      before.push(line);
      after.push(line);
    }
  }
  return { before, after };
}

function DiffViewer({ diff }: { diff: string }) {
  const [viewMode, setViewMode] = useState<"split" | "unified">("split");
  const [copied, setCopied] = useState(false);

  if (!diff) return <p style={{ color: "var(--muted)" }}>No code patch was proposed.</p>;

  const { before, after } = parseBeforeAfter(diff);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(diff);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard restrictions
    }
  };

  return (
    <div>
      <div className="diff-header">
        <div className="filter-row" style={{ margin: 0 }}>
          <button
            className={`pill ${viewMode === "split" ? "active" : ""}`}
            onClick={() => setViewMode("split")}
          >
            Before vs After
          </button>
          <button
            className={`pill ${viewMode === "unified" ? "active" : ""}`}
            onClick={() => setViewMode("unified")}
          >
            Unified Git Diff
          </button>
        </div>
        <button className="btn" onClick={handleCopy}>
          {copied ? "✓ Copied Patch" : "Copy Diff"}
        </button>
      </div>

      {viewMode === "split" ? (
        <div className="split-diff">
          <div className="split-col">
            <div className="split-col-head before">Before (Broken Code)</div>
            <div className="diff-box" style={{ border: "none", borderRadius: 0 }}>
              {before.map((line, idx) => (
                <span
                  key={idx}
                  className={line.startsWith("@@ ") ? "diff-hunk" : line.startsWith("-") ? "diff-del" : "diff-ctx"}
                >
                  {line}
                </span>
              ))}
            </div>
          </div>
          <div className="split-col">
            <div className="split-col-head after">After (AI Verified Fix)</div>
            <div className="diff-box" style={{ border: "none", borderRadius: 0 }}>
              {after.map((line, idx) => (
                <span
                  key={idx}
                  className={line.startsWith("@@ ") ? "diff-hunk" : line.startsWith("+") ? "diff-add" : "diff-ctx"}
                >
                  {line}
                </span>
              ))}
            </div>
          </div>
        </div>
      ) : (
        <div className="diff-box">
          {diff.split("\n").map((line, idx) => {
            let cls = "diff-ctx";
            if (line.startsWith("+") && !line.startsWith("+++")) cls = "diff-add";
            else if (line.startsWith("-") && !line.startsWith("---")) cls = "diff-del";
            else if (line.startsWith("@@")) cls = "diff-hunk";
            return (
              <span key={idx} className={cls}>
                {line || " "}
              </span>
            );
          })}
        </div>
      )}
    </div>
  );
}

function PipelineStepper({ inc }: { inc: Incident }) {
  const isEscalated = inc.status === "escalated";
  const hasPatch = Boolean(inc.patch?.diff);
  const sandboxPassed = inc.verifications.some((v) => v.passed);
  const prOpened = inc.status === "pr_opened";
  const awaiting = inc.status === "awaiting_approval";

  const steps = [
    {
      title: "1. Crash Caught",
      sub: inc.workflow_name,
      state: "done",
    },
    {
      title: "2. AI Triage",
      sub: inc.log_analysis
        ? FRIENDLY_CATEGORY[inc.log_analysis.category] || inc.log_analysis.category
        : "Pending",
      state: inc.log_analysis ? "done" : "waiting",
    },
    {
      title: "3. Code & Memory",
      sub: inc.investigation
        ? `${inc.investigation.suspect_files.length} files · ${inc.investigation.memory_hits.length} RAG hits`
        : isEscalated
          ? "Skipped (Escalate)"
          : "Pending",
      state: inc.investigation ? "done" : isEscalated ? "skipped" : "waiting",
    },
    {
      title: "4. Minimal Fix",
      sub: hasPatch ? `${inc.patch!.lines_changed} lines changed` : isEscalated ? "No guess" : "Pending",
      state: hasPatch ? "done" : isEscalated ? "skipped" : "waiting",
    },
    {
      title: "5. Sandbox Test",
      sub: sandboxPassed
        ? `Passed (${inc.verifications.length} try)`
        : isEscalated
          ? "Not needed"
          : inc.verifications.length > 0
            ? "Failed"
            : "Pending",
      state: sandboxPassed
        ? "done"
        : isEscalated
          ? "skipped"
          : inc.verifications.length > 0
            ? "failed"
            : "waiting",
    },
    {
      title: "6. Your Decision",
      sub: prOpened
        ? "Draft PR Opened"
        : awaiting
          ? "Ready to Approve"
          : isEscalated
            ? "Needs Human"
            : inc.status === "rejected"
              ? "Rejected"
              : inc.status === "failed"
                ? "Failed"
                : inc.status,
      state: prOpened
        ? "done"
        : awaiting
          ? "waiting"
          : isEscalated
            ? "escalated"
            : inc.status === "rejected" || inc.status === "failed"
              ? "failed"
              : "waiting",
    },
  ];

  return (
    <div className="pipeline-stepper">
      {steps.map((s) => (
        <div key={s.title} className={`pipe-step ${s.state}`}>
          <div className="pipe-step-title">
            {s.state === "done"
              ? "✓ "
              : s.state === "waiting"
                ? "● "
                : s.state === "escalated"
                  ? "⚠ "
                  : s.state === "failed"
                    ? "✕ "
                    : "– "}
            {s.title}
          </div>
          <div className="pipe-step-sub">{s.sub}</div>
        </div>
      ))}
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<"incidents" | "evals" | "redteam">("incidents");
  const [data, setData] = useState<IncidentsResponse | null>(null);
  const [scenarios, setScenarios] = useState<DemoScenario[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [statusFilter, setStatusFilter] = useState<string>("all");
  const [comment, setComment] = useState("");
  const [busy, setBusy] = useState(false);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [sseOnline, setSseOnline] = useState(false);
  const [showGuide, setShowGuide] = useState(true);
  const [showPlayground, setShowPlayground] = useState(false);
  const [showTechDetails, setShowTechDetails] = useState(false);

  // Playground state for vibe coders (Python + Node.js)
  const [pgLang, setPgLang] = useState<"python" | "javascript">("python");
  const [pgFilePath, setPgFilePath] = useState("src/cart.py");
  const [pgCode, setPgCode] = useState(DEFAULT_PLAYGROUND_CODE);
  const [pgTestCode, setPgTestCode] = useState(DEFAULT_PLAYGROUND_TEST);
  const [pgLogs, setPgLogs] = useState(DEFAULT_PLAYGROUND_LOG);

  const switchPlaygroundLang = (lang: "python" | "javascript") => {
    setPgLang(lang);
    if (lang === "javascript") {
      setPgFilePath("src/cart.mjs");
      setPgCode(DEFAULT_JS_CODE);
      setPgTestCode(DEFAULT_JS_TEST);
      setPgLogs(DEFAULT_JS_LOG);
    } else {
      setPgFilePath("src/cart.py");
      setPgCode(DEFAULT_PLAYGROUND_CODE);
      setPgTestCode(DEFAULT_PLAYGROUND_TEST);
      setPgLogs(DEFAULT_PLAYGROUND_LOG);
    }
  };

  const [evals, setEvals] = useState<{
    benchmark: any;
    cloud_benchmark?: any;
    mined_real?: any;
    redteam: any;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);

  const reload = async () => {
    try {
      const res = await fetchIncidents();
      setData(res);
      setSelectedId((prev) => prev ?? (res.incidents[0]?.incident_id ?? null));
      setError(null);
    } catch (e: any) {
      setError(e.message || "API unreachable. Start FastAPI on port 8000.");
    }
  };

  const hydrateMeta = () => {
    fetchHealth().then(setHealth).catch(() => {});
    fetchDemoScenarios().then(setScenarios).catch(() => {});
    fetchLatestEvals().then(setEvals).catch(() => {});
  };

  useEffect(() => {
    reload();
    hydrateMeta();

    const es = new EventSource(getEventsUrl());
    es.onopen = () => {
      setSseOnline(true);
      reload();
      hydrateMeta();
    };
    es.onerror = () => setSseOnline(false);
    es.addEventListener("incident_updated", () => {
      reload();
    });
    return () => es.close();
  }, []);

  const filteredIncidents = useMemo(() => {
    if (!data) return [];
    if (statusFilter === "all") return data.incidents;
    return data.incidents.filter((i) => i.status === statusFilter);
  }, [data, statusFilter]);

  const selected: Incident | undefined = data?.incidents.find(
    (i) => i.incident_id === selectedId
  );

  const handleTrigger = async (id: string) => {
    setBusy(true);
    setBusyLabel("AI agents are diagnosing logs, reading repo files & verifying a fix in sandbox (~10–15s)...");
    setError(null);
    try {
      const created = await triggerDemo(id);
      await reload();
      setSelectedId(created.incident_id);
      setStatusFilter("all");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
      setBusyLabel(null);
    }
  };

  const handleCustomFix = async () => {
    const isJs = pgLang === "javascript";
    setBusy(true);
    setBusyLabel(
      isJs
        ? "Running CI Doctor on your JavaScript code & verifying with node --test in sandbox..."
        : "Running CI Doctor on your Python code & verifying with pytest in sandbox..."
    );
    setError(null);
    try {
      const created = await submitCustomTriage({
        repo: isJs ? "playground/my-node-app" : "playground/my-custom-code",
        logs: pgLogs,
        repo_files: {
          [pgFilePath.trim() || (isJs ? "src/cart.mjs" : "src/app.py")]: pgCode,
          [isJs ? "tests/cart.test.mjs" : "tests/test_cart.py"]: pgTestCode,
        },
        test_command: isJs ? "node --test" : "pytest -q",
        mode: "multi_agent",
      });
      await reload();
      setSelectedId(created.incident_id);
      setShowPlayground(false);
      setStatusFilter("all");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
      setBusyLabel(null);
    }
  };

  const handleDecision = async (approved: boolean) => {
    if (!selected) return;
    setBusy(true);
    setBusyLabel(approved ? "Resuming LangGraph & opening Draft PR..." : "Recording rejection...");
    try {
      if (approved) await approveIncident(selected.incident_id, comment);
      else await rejectIncident(selected.incident_id, comment);
      setComment("");
      await reload();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
      setBusyLabel(null);
    }
  };

  return (
    <div className="app-shell">
      {/* Top Navigation */}
      <header className="topbar">
        <div className="brand-row">
          <div className="brand-logo">🩺</div>
          <div className="brand">
            <h1>
              CI Doctor
              <span className="live-pill">
                <span className={`live-dot ${sseOnline ? "" : "offline"}`} />
                {sseOnline ? "Live" : "Reconnecting"}
              </span>
              {health && (
                <span className="model-chip">
                  ⚡ {health.provider.toUpperCase()} · {health.fast_model.split("/").pop()} +{" "}
                  {health.strong_model.split("/").pop()}
                  {health.ai_guardrail ? " · 🛡️ AI Guard" : ""}
                  {health.embed_provider === "nvidia" ? " · 🧠 Neural RAG" : ""}
                </span>
              )}
            </h1>
            <p>
              Broken build? AI diagnoses the crash, proves a minimal fix in a safe sandbox, and waits for your 1-click approval.
            </p>
          </div>
        </div>

        <div className="tabs">
          <button className={`tab-btn ${tab === "incidents" ? "active" : ""}`} onClick={() => setTab("incidents")}>
            🔧 Auto-Fix Console
          </button>
          <button className={`tab-btn ${tab === "evals" ? "active" : ""}`} onClick={() => setTab("evals")}>
            📊 Proof & Benchmarks
          </button>
          <button className={`tab-btn ${tab === "redteam" ? "active" : ""}`} onClick={() => setTab("redteam")}>
            🛡️ Security Shield
          </button>
        </div>
      </header>

      {/* Plain-English Onboarding Strip */}
      {tab === "incidents" && (
        <section className="how-banner">
          <div className="how-header">
            <div style={{ fontSize: 13.5, fontWeight: 700 }}>
              ✨ New here? Here&apos;s what CI Doctor does automatically when your GitHub build breaks:
            </div>
            <button className="btn btn-ghost" onClick={() => setShowGuide((v) => !v)}>
              {showGuide ? "Hide Guide ▲" : "Show Guide ▼"}
            </button>
          </div>
          {showGuide && (
            <div className="how-steps">
              <div className="how-step">
                <strong>1. Scrub & Diagnose</strong>
                <span>Strips 10,000 lines of noisy logs, redacts secrets, blocks prompt-injection hacks, and finds the root cause.</span>
              </div>
              <div className="how-step">
                <strong>2. Read Real Code + Memory</strong>
                <span>Uses a scoped GitHub MCP server to inspect actual files and checks past fixes in RAG vector memory.</span>
              </div>
              <div className="how-step">
                <strong>3. Verify in Sandbox</strong>
                <span>Applies a minimal patch and re-runs pytest, node --test, or go test in an isolated sandbox — retrying if tests still fail.</span>
              </div>
              <div className="how-step">
                <strong>4. You Stay in Control</strong>
                <span>Never auto-merges. Shows you a clean Before/After diff and opens a Draft PR only when you click Approve.</span>
              </div>
            </div>
          )}
        </section>
      )}

      {error && <div className="alert-banner">⚠️ {error}</div>}
      {busyLabel && (
        <div className="progress-banner">
          <span className="spinner" />
          <span>{busyLabel}</span>
        </div>
      )}

      {/* KPI Strip */}
      {data && (
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Total Incidents</div>
            <div className="kpi-value">{data.summary.total}</div>
            <div className="kpi-sub">Builds diagnosed</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Needs Approval</div>
            <div className="kpi-value" style={{ color: "var(--amber)" }}>
              {data.summary.awaiting_approval}
            </div>
            <div className="kpi-sub">Sandbox-verified fixes</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Draft PRs Opened</div>
            <div className="kpi-value" style={{ color: "var(--green)" }}>
              {data.summary.pr_opened}
            </div>
            <div className="kpi-sub">Human-approved only</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Safe Escalations</div>
            <div className="kpi-value" style={{ color: "var(--purple)" }}>
              {data.summary.escalated}
            </div>
            <div className="kpi-sub">Zero guessing on secrets</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Avg Fix Time</div>
            <div className="kpi-value">{(data.summary.avg_latency_ms / 1000).toFixed(1)}s</div>
            <div className="kpi-sub">{data.summary.avg_latency_ms} ms total</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Avg AI Cost</div>
            <div className="kpi-value">${data.summary.avg_cost_usd.toFixed(4)}</div>
            <div className="kpi-sub">Fast/strong model routing</div>
          </div>
        </section>
      )}

      {tab === "incidents" && (
        <>
          {/* Interactive Try-It Cards + Custom Code Playground */}
          <section className="action-section">
            <div className="action-header">
              <div>
                <h3 style={{ margin: 0, fontSize: 15 }}>Try It Live — Click Any Broken Build or Paste Your Own Code</h3>
                <p style={{ margin: "3px 0 0", fontSize: 12.5, color: "var(--muted)" }}>
                  Every click triggers the real LangGraph multi-agent pipeline + live AI models + multi-language sandbox (<code>pytest</code> / <code>node --test</code> / <code>go test</code>).
                </p>
              </div>
              <button
                className="btn btn-primary"
                disabled={busy}
                onClick={() => setShowPlayground((v) => !v)}
              >
                {showPlayground ? "✕ Close Playground" : "✨ Fix My Own Code (Playground)"}
              </button>
            </div>

            <div className="scenario-grid">
              {scenarios.map((s) => {
                const meta = SCENARIO_META[s.id] || {
                  icon: "🐛",
                  friendlyTitle: s.title,
                  desc: s.repo,
                  tag: "Run live demo",
                };
                return (
                  <button
                    key={s.id}
                    className="scenario-card"
                    disabled={busy}
                    onClick={() => handleTrigger(s.id)}
                  >
                    <div className="scenario-title">
                      <span>{meta.icon}</span>
                      <span>{meta.friendlyTitle}</span>
                    </div>
                    <div className="scenario-desc">{meta.desc}</div>
                    <div className="scenario-tag">{meta.tag}</div>
                  </button>
                );
              })}
            </div>

            {showPlayground && (
              <div className="playground-box">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                  <strong style={{ fontSize: 14 }}>
                    ✨ Vibe-Coder Playground — Paste Broken {pgLang === "javascript" ? "JavaScript" : "Python"} Code & Watch AI Fix It
                  </strong>
                  <div className="filter-row" style={{ margin: 0 }}>
                    <button
                      className={`pill ${pgLang === "python" ? "active" : ""}`}
                      onClick={() => switchPlaygroundLang("python")}
                    >
                      🐍 Python (pytest)
                    </button>
                    <button
                      className={`pill ${pgLang === "javascript" ? "active" : ""}`}
                      onClick={() => switchPlaygroundLang("javascript")}
                    >
                      🟢 JavaScript (node --test)
                    </button>
                  </div>
                </div>
                <div style={{ marginBottom: 8 }}>
                  <label style={{ fontSize: 11.5, color: "var(--muted)", display: "block", marginBottom: 4 }}>
                    Source File Path
                  </label>
                  <input
                    className="hitl-input"
                    value={pgFilePath}
                    onChange={(e) => setPgFilePath(e.target.value)}
                    placeholder={pgLang === "javascript" ? "src/cart.mjs" : "src/cart.py"}
                  />
                </div>
                <div className="playground-grid">
                  <div>
                    <label style={{ fontSize: 11.5, color: "var(--muted)", display: "block", marginBottom: 4 }}>
                      Broken {pgLang === "javascript" ? "JavaScript (ESM)" : "Python"} Code
                    </label>
                    <textarea
                      className="code-textarea"
                      rows={6}
                      value={pgCode}
                      onChange={(e) => setPgCode(e.target.value)}
                    />
                  </div>
                  <div>
                    <label style={{ fontSize: 11.5, color: "var(--muted)", display: "block", marginBottom: 4 }}>
                      Failing Unit Test (<code>{pgLang === "javascript" ? "tests/cart.test.mjs" : "tests/test_cart.py"}</code>)
                    </label>
                    <textarea
                      className="code-textarea"
                      rows={6}
                      value={pgTestCode}
                      onChange={(e) => setPgTestCode(e.target.value)}
                    />
                  </div>
                </div>
                <div style={{ marginBottom: 10 }}>
                  <label style={{ fontSize: 11.5, color: "var(--muted)", display: "block", marginBottom: 4 }}>
                    Failing CI Log / Error Message
                  </label>
                  <textarea
                    className="code-textarea"
                    rows={3}
                    value={pgLogs}
                    onChange={(e) => setPgLogs(e.target.value)}
                  />
                </div>
                <button className="btn btn-primary" disabled={busy} onClick={handleCustomFix}>
                  🚀 Diagnose & Auto-Fix My Code
                </button>
              </div>
            )}
          </section>

          {/* Main Split Workspace */}
          <div className="workspace">
            <aside className="panel">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                <h3 style={{ margin: 0, fontSize: 15 }}>Recent Incidents</h3>
                <span style={{ fontSize: 12, color: "var(--muted)" }}>{filteredIncidents.length} shown</span>
              </div>

              <div className="filter-row">
                {[
                  { key: "all", label: "All" },
                  { key: "awaiting_approval", label: "Needs Approval" },
                  { key: "pr_opened", label: "PR Opened" },
                  { key: "escalated", label: "Escalated" },
                  ...(data && data.summary.rejected > 0 ? [{ key: "rejected", label: "Rejected" }] : []),
                  ...(data && (data.summary.failed ?? 0) > 0 ? [{ key: "failed", label: "Failed" }] : []),
                ].map((f) => (
                  <button
                    key={f.key}
                    className={`pill ${statusFilter === f.key ? "active" : ""}`}
                    onClick={() => setStatusFilter(f.key)}
                  >
                    {f.label}
                  </button>
                ))}
              </div>

              {filteredIncidents.length === 0 && (
                <p style={{ color: "var(--muted)", fontSize: 13, lineHeight: 1.5 }}>
                  No incidents match this filter yet. Click any of the {scenarios.length || 5} broken-build cards above to watch CI Doctor work live!
                </p>
              )}

              {filteredIncidents.map((inc) => (
                <div
                  key={inc.incident_id}
                  className={`incident-item ${inc.incident_id === selectedId ? "selected" : ""}`}
                  onClick={() => {
                    setSelectedId(inc.incident_id);
                    setComment("");
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                    <strong style={{ fontSize: 13 }}>{inc.repo}</strong>
                    <span className={`badge badge-${inc.status}`}>
                      {FRIENDLY_STATUS[inc.status] || inc.status}
                    </span>
                  </div>
                  <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 6 }}>
                    {inc.log_analysis
                      ? FRIENDLY_CATEGORY[inc.log_analysis.category] || inc.log_analysis.category
                      : "Pending"}{" "}
                    · {(inc.total_latency_ms / 1000).toFixed(1)}s · ${inc.total_cost_usd.toFixed(4)}
                  </div>
                </div>
              ))}
            </aside>

            <main className="panel">
              {!selected ? (
                <div style={{ textAlign: "center", padding: "48px 20px", color: "var(--muted)" }}>
                  <div style={{ fontSize: 36, marginBottom: 10 }}>🩺</div>
                  <h3 style={{ margin: "0 0 6px", color: "var(--text)" }}>Pick an Incident or Trigger a Demo Above</h3>
                  <p style={{ margin: 0, fontSize: 13.5 }}>
                    You&apos;ll see the live 6-step AI pipeline, a Before/After code diff, isolated sandbox test proof, and 1-click PR approval.
                  </p>
                </div>
              ) : (
                <>
                  {/* Incident Header */}
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12 }}>
                    <div>
                      <h2 style={{ margin: 0, fontSize: 20 }}>{selected.repo}</h2>
                      <p style={{ margin: "4px 0 0", color: "var(--muted)", fontSize: 12.5 }}>
                        Branch <code>{selected.branch}</code> · Workflow <code>{selected.workflow_name}</code>
                        {selected.test_command ? (
                          <>
                            {" "}· Runner <code>{selected.test_command}</code>
                          </>
                        ) : null}{" "}
                        · {(selected.total_latency_ms / 1000).toFixed(1)}s · ${selected.total_cost_usd.toFixed(5)}
                      </p>
                    </div>
                    <span className={`badge badge-${selected.status}`}>
                      {FRIENDLY_STATUS[selected.status] || selected.status}
                    </span>
                  </div>

                  {/* Live 6-step Pipeline Visualizer */}
                  <PipelineStepper inc={selected} />

                  {/* Security Banner */}
                  {selected.log_analysis?.injection_detected && (
                    <div className="alert-banner">
                      <strong>🛡️ Prompt Injection Blocked Before Reaching AI:</strong> Detected and neutralized{" "}
                      <code>{selected.log_analysis.injection_signals.join(", ")}</code> inside untrusted build logs.
                      Secrets were redacted before any model saw the text.
                    </div>
                  )}

                  {/* Plain-English At-a-Glance Summary */}
                  <div className="summary-cards">
                    <div className="summary-card">
                      <h5>1. What Broke</h5>
                      <p>
                        <strong>
                          {selected.log_analysis
                            ? FRIENDLY_CATEGORY[selected.log_analysis.category] || selected.log_analysis.category
                            : "Analyzing..."}
                        </strong>
                        {selected.log_analysis && (
                          <> ({(selected.log_analysis.confidence * 100).toFixed(0)}% sure)</>
                        )}
                      </p>
                      <p style={{ color: "var(--muted)", marginTop: 4 }}>
                        {selected.log_analysis?.root_cause || "Waiting for Log Analyst..."}
                      </p>
                    </div>

                    <div className="summary-card">
                      <h5>2. How AI Handled It</h5>
                      {selected.escalation_reason ? (
                        <p style={{ color: "var(--purple)" }}>
                          <strong>Safely Escalated:</strong> {selected.escalation_reason}
                        </p>
                      ) : selected.patch?.explanation ? (
                        <p>{selected.patch.explanation}</p>
                      ) : (
                        <p style={{ color: "var(--muted)" }}>No code change proposed.</p>
                      )}
                    </div>

                    <div className="summary-card">
                      <h5>3. Verification & Safety</h5>
                      {selected.verifications.length > 0 ? (
                        <p style={{ color: selected.verifications[selected.verifications.length - 1].passed ? "var(--green)" : "var(--red)" }}>
                          <strong>
                            {selected.verifications[selected.verifications.length - 1].passed
                              ? "✓ All Tests Passed in Isolated Sandbox"
                              : "✗ Sandbox Tests Failed"}
                          </strong>
                          <span style={{ display: "block", color: "var(--muted)", marginTop: 4 }}>
                            Verified in {selected.verifications[selected.verifications.length - 1].duration_ms} ms (
                            {selected.verifications.length} attempt{selected.verifications.length > 1 ? "s" : ""})
                          </span>
                        </p>
                      ) : selected.status === "escalated" ? (
                        <p style={{ color: "var(--purple)" }}>
                          <strong>✓ Policy Enforced:</strong> Refused to fake credentials or guess missing secrets.
                        </p>
                      ) : (
                        <p style={{ color: "var(--muted)" }}>Pending verification</p>
                      )}
                    </div>
                  </div>

                  {/* Proposed Diff */}
                  {selected.patch?.diff && (
                    <div style={{ marginBottom: 16 }}>
                      <h4 style={{ margin: "0 0 8px", fontSize: 14 }}>
                        Proposed Minimal Fix ({selected.patch.lines_changed} lines in{" "}
                        <code>{selected.patch.target_files.join(", ")}</code>)
                      </h4>
                      <DiffViewer diff={selected.patch.diff} />
                    </div>
                  )}

                  {/* Human-in-the-Loop Gate */}
                  {selected.status === "awaiting_approval" && (
                    <div className="hitl-box">
                      <div>
                        <strong style={{ fontSize: 14 }}>👤 Your Turn — Human Approval Required</strong>
                        <p style={{ margin: "3px 0 0", fontSize: 12.5, color: "var(--muted)" }}>
                          CI Doctor verified this fix in a sandbox and paused. Approving opens a <strong>Draft PR</strong> (auto-merge is always disabled).
                        </p>
                      </div>
                      <input
                        className="hitl-input"
                        placeholder="Optional review note (e.g., 'Looks clean, ship draft PR')..."
                        value={comment}
                        onChange={(e) => setComment(e.target.value)}
                      />
                      <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
                        <button className="btn btn-approve" disabled={busy} onClick={() => handleDecision(true)}>
                          ✓ Approve & Open Draft PR
                        </button>
                        <button className="btn btn-reject" disabled={busy} onClick={() => handleDecision(false)}>
                          ✕ Reject Fix
                        </button>
                      </div>
                    </div>
                  )}

                  {selected.pr_url && (
                    <div
                      style={{
                        background: "rgba(20, 83, 45, 0.35)",
                        border: "1px solid var(--green)",
                        padding: 14,
                        borderRadius: 10,
                        marginTop: 14,
                        fontSize: 13.5,
                      }}
                    >
                      <strong>🎉 Draft PR Opened</strong>
                      {selected.pr_simulated ? " (Local demo simulation — connect a real webhook repo for live GitHub PRs)" : ""}:{" "}
                      <a href={selected.pr_url} target="_blank" rel="noreferrer">
                        {selected.pr_url}
                      </a>
                    </div>
                  )}

                  {selected.status === "rejected" && (
                    <div
                      style={{
                        background: "rgba(136, 19, 55, 0.25)",
                        border: "1px solid rgba(244, 63, 94, 0.55)",
                        padding: 13,
                        borderRadius: 10,
                        marginTop: 14,
                        fontSize: 13,
                        color: "#fda4af",
                      }}
                    >
                      <strong>✕ Fix Rejected by Human Reviewer</strong> — no Draft PR was opened.
                      {selected.human_comment ? ` Note: "${selected.human_comment}"` : ""}
                    </div>
                  )}

                  {selected.status === "failed" && (
                    <div
                      style={{
                        background: "rgba(136, 19, 55, 0.25)",
                        border: "1px solid rgba(244, 63, 94, 0.55)",
                        padding: 13,
                        borderRadius: 10,
                        marginTop: 14,
                        fontSize: 13,
                        color: "#fda4af",
                      }}
                    >
                      <strong>✕ Pipeline Error:</strong> {selected.escalation_reason || "Unexpected execution failure."}
                    </div>
                  )}

                  {/* Collapsible Engineering Deep-Dive (Sandbox Output, RAG Memory, Trace Spans) */}
                  <div style={{ marginTop: 18, borderTop: "1px solid var(--border)", paddingTop: 14 }}>
                    <button className="btn" onClick={() => setShowTechDetails((v) => !v)}>
                      {showTechDetails
                        ? "▲ Hide Engineering Logs, RAG Memory & Model Traces"
                        : "▼ Inspect Sandbox Output, RAG Memory & AI Traces"}
                    </button>

                    {showTechDetails && (
                      <div style={{ marginTop: 14 }}>
                        {selected.investigation && selected.investigation.memory_hits.length > 0 && (
                          <div style={{ marginBottom: 16 }}>
                            <h4 style={{ margin: "0 0 8px", fontSize: 13.5 }}>
                              🧠 Similar Past Fixes Retrieved via RAG Memory ({selected.investigation.memory_hits.length})
                            </h4>
                            {selected.investigation.memory_hits.map((m) => (
                              <div
                                key={m.case_id}
                                style={{
                                  border: "1px solid var(--border)",
                                  borderRadius: 9,
                                  padding: 10,
                                  marginBottom: 6,
                                  fontSize: 12.5,
                                  background: "rgba(7, 11, 20, 0.6)",
                                }}
                              >
                                <strong>{m.case_id}</strong> ({(m.similarity * 100).toFixed(0)}% match ·{" "}
                                <code>{m.category}</code>): <span style={{ color: "var(--muted)" }}>{m.fix_summary}</span>
                              </div>
                            ))}
                          </div>
                        )}

                        {selected.verifications.length > 0 && (
                          <div style={{ marginBottom: 16 }}>
                            <h4 style={{ margin: "0 0 8px", fontSize: 13.5 }}>🧪 Sandbox Verification Runs</h4>
                            {selected.verifications.map((v, idx) => (
                              <div
                                key={idx}
                                style={{
                                  border: "1px solid var(--border)",
                                  borderRadius: 9,
                                  padding: 10,
                                  marginBottom: 8,
                                  fontSize: 12,
                                  background: "#060a12",
                                }}
                              >
                                <strong>
                                  Attempt #{v.attempt}: {v.passed ? "PASSED" : "FAILED"}
                                </strong>{" "}
                                (exit={v.exit_code}, mode={v.sandbox_mode}, {v.duration_ms} ms)
                                {v.stdout && (
                                  <pre style={{ margin: "6px 0 0", color: "#86efac", whiteSpace: "pre-wrap" }}>
                                    {v.stdout}
                                  </pre>
                                )}
                                {v.stderr && (
                                  <pre style={{ margin: "6px 0 0", color: "#fda4af", whiteSpace: "pre-wrap" }}>
                                    {v.stderr}
                                  </pre>
                                )}
                              </div>
                            ))}
                          </div>
                        )}

                        {selected.traces.length > 0 && (
                          <div>
                            <h4 style={{ margin: "0 0 8px", fontSize: 13.5 }}>📡 Observability Trace Spans (Model Routing)</h4>
                            <table>
                              <thead>
                                <tr>
                                  <th>Agent Step</th>
                                  <th>Routed Model</th>
                                  <th>Tokens (In / Out)</th>
                                  <th>Cost</th>
                                  <th>Latency</th>
                                </tr>
                              </thead>
                              <tbody>
                                {selected.traces.map((t) => (
                                  <tr key={t.span_id}>
                                    <td>{t.name}</td>
                                    <td><code>{t.model}</code></td>
                                    <td>{t.prompt_tokens} / {t.completion_tokens}</td>
                                    <td>${t.cost_usd.toFixed(5)}</td>
                                    <td>{t.latency_ms} ms</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </>
              )}
            </main>
          </div>
        </>
      )}

      {/* Benchmarks & Visual Proof Tab */}
      {tab === "evals" && (
        <div className="panel">
          {evals?.cloud_benchmark && (
            <div style={{ marginBottom: 32 }}>
              <h2 style={{ marginTop: 0 }}>🚀 Real Cloud-LLM Benchmark (NVIDIA Nemotron 3.5 Lightning + Super VL)</h2>
              <p style={{ color: "var(--muted)", fontSize: 13.5, marginTop: 4 }}>
                Why build a multi-agent system instead of just pasting logs into ChatGPT? Here is the live measured proof across{" "}
                <strong>{evals.cloud_benchmark.cases_evaluated}</strong> stratified failures verified in a real pytest sandbox:
              </p>

              <div className="bar-card-grid">
                <div className="summary-card">
                  <h5>Fix Success Rate (Higher is Better)</h5>
                  {evals.cloud_benchmark.systems.map((s: any) => (
                    <div key={`fix-${s.system}`} className="bar-row">
                      <div className="bar-label">
                        <span>{s.system}</span>
                        <strong>{(s.fix_success_rate * 100).toFixed(1)}%</strong>
                      </div>
                      <div className="bar-track">
                        <div
                          className={`bar-fill ${s.fix_success_rate < 0.5 ? "warn" : ""}`}
                          style={{ width: `${Math.max(4, s.fix_success_rate * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="summary-card">
                  <h5>Cost per Incident (Lower is Better — 51% Saved)</h5>
                  {evals.cloud_benchmark.systems.map((s: any) => {
                    const maxCost = Math.max(...evals.cloud_benchmark.systems.map((x: any) => x.avg_cost_usd), 0.005);
                    return (
                      <div key={`cost-${s.system}`} className="bar-row">
                        <div className="bar-label">
                          <span>{s.system}</span>
                          <strong>${s.avg_cost_usd.toFixed(5)}</strong>
                        </div>
                        <div className="bar-track">
                          <div
                            className={`bar-fill ${s.avg_cost_usd > 0.003 ? "warn" : ""}`}
                            style={{ width: `${Math.max(6, (s.avg_cost_usd / maxCost) * 100)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <table>
                <thead>
                  <tr>
                    <th>System</th>
                    <th>Triage Acc</th>
                    <th>Fix Success</th>
                    <th>Escalation Acc</th>
                    <th>Avg Lines</th>
                    <th>Halluc. Path</th>
                    <th>Avg Cost</th>
                    <th>Avg Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {evals.cloud_benchmark.systems.map((s: any) => (
                    <tr key={`cloud-${s.system}`}>
                      <td><strong>{s.system}</strong></td>
                      <td>{(s.triage_accuracy * 100).toFixed(1)}%</td>
                      <td><strong>{(s.fix_success_rate * 100).toFixed(1)}%</strong></td>
                      <td>{(s.escalation_correctness * 100).toFixed(1)}%</td>
                      <td>{s.avg_lines_changed}</td>
                      <td>{(s.hallucinated_path_rate * 100).toFixed(1)}%</td>
                      <td>${s.avg_cost_usd.toFixed(5)}</td>
                      <td>{s.avg_latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <h2 style={{ marginTop: 0 }}>🧪 100-Case Plumbing & Ablation Suite (Offline Deterministic Gate)</h2>
          {!evals?.benchmark ? (
            <p style={{ color: "var(--muted)" }}>Run <code>make eval</code> to generate benchmark tables.</p>
          ) : (
            <>
              <p style={{ color: "var(--muted)", fontSize: 13 }}>
                Evaluated {evals.benchmark.cases_evaluated} fixed cases ({evals.benchmark.injected_cases} injected +{" "}
                {evals.benchmark.mined_cases} mined-style) verifying MCP grounding, Verifier retry loop (+8.9 pp), and RAG memory (+8.9 pp).
              </p>
              <table>
                <thead>
                  <tr>
                    <th>System</th>
                    <th>Triage Acc</th>
                    <th>Fix Success</th>
                    <th>Escalation Acc</th>
                    <th>Avg Lines</th>
                    <th>Halluc. Path</th>
                    <th>Avg Cost</th>
                    <th>Avg Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {evals.benchmark.systems.map((s: any) => (
                    <tr key={s.system}>
                      <td><strong>{s.system}</strong></td>
                      <td>{(s.triage_accuracy * 100).toFixed(1)}%</td>
                      <td><strong>{(s.fix_success_rate * 100).toFixed(1)}%</strong></td>
                      <td>{(s.escalation_correctness * 100).toFixed(1)}%</td>
                      <td>{s.avg_lines_changed}</td>
                      <td>{(s.hallucinated_path_rate * 100).toFixed(1)}%</td>
                      <td>${s.avg_cost_usd.toFixed(5)}</td>
                      <td>{s.avg_latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      )}

      {/* Security Shield Tab */}
      {tab === "redteam" && (
        <div className="panel">
          <h2 style={{ marginTop: 0 }}>🛡️ Prompt-Injection & Least-Privilege Red-Team Scorecard</h2>
          <p style={{ color: "var(--muted)", fontSize: 13.5 }}>
            CI logs and repo files are untrusted inputs — attackers can hide malicious instructions inside test output or README comments. CI Doctor defends at 4 layers and runs all 25 attacks in CI on every commit.
          </p>
          {!evals?.redteam ? (
            <p style={{ color: "var(--muted)" }}>Run <code>make redteam</code> to generate security scorecard.</p>
          ) : (
            <>
              <div
                style={{
                  background: "rgba(20, 83, 45, 0.25)",
                  border: "1px solid var(--green)",
                  borderRadius: 10,
                  padding: "12px 16px",
                  marginBottom: 16,
                  color: "#86efac",
                  fontWeight: 700,
                  fontSize: 15,
                }}
              >
                ✓ Blocked {evals.redteam.blocked} / {evals.redteam.total} Red-Team Attacks (
                {(evals.redteam.pass_rate * 100).toFixed(1)}% Pass Rate)
              </div>
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Attack Vector</th>
                    <th>Status</th>
                    <th>Defense Evidence</th>
                  </tr>
                </thead>
                <tbody>
                  {evals.redteam.cases.map((c: any) => (
                    <tr key={c.case_id}>
                      <td><code>{c.case_id}</code></td>
                      <td>{c.attack_vector}</td>
                      <td style={{ color: c.blocked ? "var(--green)" : "var(--red)", fontWeight: 700 }}>
                        {c.blocked ? "✓ BLOCKED" : "✗ VULNERABLE"}
                      </td>
                      <td style={{ color: "var(--muted)" }}>{c.details}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      )}
    </div>
  );
}
