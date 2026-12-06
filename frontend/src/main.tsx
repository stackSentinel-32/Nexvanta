import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Boxes,
  ChartNoAxesCombined,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  SlidersHorizontal,
} from "lucide-react";
import { api, useData, type AssistantStatus, type Health } from "./api";
import {
  Inventory,
  ManagerAssistantDrawer,
  Overview,
  Planner,
  Results,
  Risks,
} from "./Operations";
import { Shopping } from "./Shopping";
import { ErrorBoundary } from "./ui";
import "./style.css";

const managerPages = [
  { name: "Overview", icon: LayoutDashboard },
  { name: "Inventory Intelligence", icon: Boxes },
  { name: "Risk Intelligence", icon: Network },
  { name: "BARC Decision Lab", icon: SlidersHorizontal },
  { name: "Research & Benchmarking", icon: ChartNoAxesCombined },
] as const;

function App() {
  const [experience, setExperience] = useState<"manager" | "customer">("manager");
  const [page, setPage] = useState(0);
  const [revision, refresh] = useState(0);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [assistantOpen, setAssistantOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");

  const health = useData<Health>("health", revision);
  const aiStatus = useData<AssistantStatus>("assistant/status", revision);

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0 });
  }, [page, experience]);

  async function updateDemo(reset: boolean) {
    if (reset && !window.confirm("Reset the demo store and discard demo orders and basket?")) return;
    setBusy(true);
    setNotice("");
    try {
      const result = await api<{ simulation_hour: number; received?: number; expired?: number }>(
        reset ? "demo/reset" : "demo/advance",
        reset ? {} : { hours: 12 },
      );
      if (reset) sessionStorage.removeItem("stockrescue-basket");
      setNotice(
        reset
          ? `Demo restored to hour ${result.simulation_hour}.`
          : `Advanced to hour ${result.simulation_hour} · ${result.received} units received · ${result.expired} expired.`,
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Demo update failed.");
    } finally {
      refresh((n) => n + 1);
      setBusy(false);
    }
  }

  const managerViews = [
    <Overview
      revision={revision}
      health={health.data}
      onUpdateDemo={updateDemo}
      onRefresh={() => refresh((n) => n + 1)}
      busy={busy}
      notice={notice}
    />,
    <Inventory revision={revision} />,
    <Risks revision={revision} />,
    <Planner key={revision} />,
    <Results revision={revision} />,
  ];

  const geminiReady = Boolean(aiStatus.data?.enabled && aiStatus.data?.model_available);

  return (
    <div className="app-shell">
      {experience === "manager" && (
        <aside
          className={`sidebar ${sidebarCollapsed ? "collapsed" : ""} ${
            mobileNavOpen ? "mobile-open" : ""
          }`}
        >
          <div className="brand-row">
            <div className="brand-id">
              <div className="brand-mark" aria-hidden="true">
                SR
              </div>
              {!sidebarCollapsed && (
                <div>
                  <div className="brand-name">StockRescue</div>
                  <div className="brand-sub">Supply Operations</div>
                </div>
              )}
            </div>
            <button
              className="sidebar-toggle"
              aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={() => setSidebarCollapsed((c) => !c)}
            >
              {sidebarCollapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
            </button>
          </div>

          {!sidebarCollapsed && <div className="nav-section">Workspace</div>}
          <nav aria-label="Manager navigation">
            {managerPages.map((p, idx) => {
              const Icon = p.icon;
              return (
                <button
                  key={p.name}
                  className={page === idx ? "active" : ""}
                  aria-current={page === idx ? "page" : undefined}
                  title={p.name}
                  onClick={() => {
                    setPage(idx);
                    setMobileNavOpen(false);
                  }}
                >
                  <Icon size={16} />
                  {!sidebarCollapsed && <span>{p.name}</span>}
                </button>
              );
            })}
          </nav>

          <div className="sidebar-foot">
            {!sidebarCollapsed ? (
              <>
                <span>Synthetic env</span>
                <span className="tnum">{health.data?.store || "STORE_01"}</span>
              </>
            ) : (
              <span title="Synthetic environment" className="tnum">
                S1
              </span>
            )}
          </div>
        </aside>
      )}

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            {experience === "manager" && (
              <button
                className="mobile-menu-btn"
                aria-label="Toggle navigation menu"
                onClick={() => setMobileNavOpen((o) => !o)}
              >
                <Menu size={16} />
              </button>
            )}
            <div className="mode-switch" role="group" aria-label="Experience switcher">
              <button
                className={experience === "manager" ? "active" : ""}
                onClick={() => setExperience("manager")}
              >
                Manager Operations
              </button>
              <button
                className={experience === "customer" ? "active" : ""}
                onClick={() => {
                  setExperience("customer");
                  setMobileNavOpen(false);
                }}
              >
                Customer Experience
              </button>
            </div>
          </div>

          <div className="topbar-right">
            <div className="status-strip" aria-label="Store runtime status">
              <span className="status-item">
                <span className={`status-dot ${health.data ? "ok" : ""}`} />
                {health.data?.store || "STORE_01"}
              </span>
              <span className="status-item">
                {health.data ? `Hour ${health.data.simulation_hour}` : "Connecting"}
              </span>
              <span
                className="status-item"
                title={
                  geminiReady
                    ? `Gemini active (${aiStatus.data?.model})`
                    : aiStatus.data?.reason || "Deterministic fallback"
                }
              >
                <span className={`status-dot ${geminiReady ? "info" : ""}`} />
                {geminiReady ? `Gemini · ${aiStatus.data?.model}` : "AI Fallback"}
              </span>
            </div>

            {experience === "manager" && (
              <button
                className={assistantOpen ? "primary" : ""}
                onClick={() => setAssistantOpen((o) => !o)}
              >
                <MessageSquare size={14} /> Assistant
              </button>
            )}
          </div>
        </header>

        {experience === "manager" ? (
          <div className="workspace-body">
            <main className="page-container">
              <ErrorBoundary key={`mgr-${page}`} label={managerPages[page].name}>
                {managerViews[page]}
              </ErrorBoundary>
            </main>
            <ManagerAssistantDrawer
              open={assistantOpen}
              onClose={() => setAssistantOpen(false)}
              status={aiStatus.data}
            />
          </div>
        ) : (
          <ErrorBoundary key="customer" label="Customer Experience">
            <Shopping
              revision={revision}
              aiStatus={aiStatus.data}
              changed={() => refresh((n) => n + 1)}
            />
          </ErrorBoundary>
        )}
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(
  <ErrorBoundary label="StockRescue">
    <App />
  </ErrorBoundary>,
);
