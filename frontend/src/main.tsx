import { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  Bot,
  Boxes,
  ChartNoAxesCombined,
  FlaskConical,
  LayoutDashboard,
  Network,
  RefreshCw,
  ShoppingBasket,
  SlidersHorizontal,
  Warehouse,
} from "lucide-react";
import { api, useData, type Health } from "./api";
import {
  Overview,
  Inventory,
  Risks,
  Planner,
  Results,
  ManagerAssistant,
} from "./Operations";
import { Shopping } from "./Shopping";
import "./style.css";

const pages = [
  ["Overview", LayoutDashboard, "Store performance and demand"],
  ["Customer Shopping", ShoppingBasket, "Catalog, alternatives and checkout"],
  ["Inventory", Boxes, "Stock availability and demand forecasts"],
  ["Risk Intelligence", Network, "Stockout exposure and redirected demand"],
  [
    "BARC Optimization",
    SlidersHorizontal,
    "Joint allocation and replenishment preview",
  ],
  ["Experimental Results", ChartNoAxesCombined, "Matched policy comparisons"],
  [
    "Manager Assistant",
    Bot,
    "Grounded read-only insights and BARC V1/V2 trade-offs",
  ],
] as const;
function App() {
  const [page, setPage] = useState(0),
    [revision, refresh] = useState(0);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const health = useData<Health>("health", revision);
  async function updateDemo(reset: boolean) {
    if (reset && !window.confirm("Reset the demo and discard demo orders and basket?")) return;
    setBusy(true);
    setNotice("");
    try {
      const result = await api<{simulation_hour: number; received?: number; expired?: number}>(
        reset ? "demo/reset" : "demo/advance", reset ? {} : {hours: 12},
      );
      if (reset) sessionStorage.removeItem("stockrescue-basket");
      setNotice(reset ? "Demo restored to hour " + result.simulation_hour :
        "Hour " + result.simulation_hour + " · " + result.received + " units received · " + result.expired + " expired");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Demo update failed.");
    } finally {
      refresh(n => n + 1);
      setBusy(false);
    }
  }
  const views = [
    <Overview revision={revision} />,
    <Shopping revision={revision} changed={() => refresh((n) => n + 1)} />,
    <Inventory revision={revision} />,
    <Risks revision={revision} />,
    <Planner key={revision} />,
    <Results revision={revision} />,
    <ManagerAssistant revision={revision} />,
  ];
  return (
    <div className="shell">
      <aside>
        <div className="brand">
          <div className="logo">
            <Warehouse size={25} />
          </div>
          StockRescue
        </div>
        <p className="navlabel">Workspace</p>
        <nav>
          {pages.map(([name, Icon], i) => (
            <button
              key={name}
              aria-current={page === i ? "page" : undefined}
              className={page === i ? "active" : ""}
              onClick={() => setPage(i)}
              disabled={busy}
            >
              <Icon size={18} />
              {name}
            </button>
          ))}
        </nav>
        <footer>
          <FlaskConical size={17} /> Synthetic environment
        </footer>
      </aside>
      <main>
        <div className="top">
          <span>
            <Warehouse size={16} /> {health.data ? health.data.store + " · Hour " + health.data.simulation_hour : "Demo store"}
          </span>
          <span className="status">
            <Activity size={14} />
            {health.data
              ? "API online"
              : health.error
                ? "API unavailable"
                : "Connecting"}
          </span>
        </div>
        <div className="content">
          <header className="title">
            <div>
              <small>{pages[page][2]}</small>
              <h1>{pages[page][0]}</h1>
            </div>
            <button
              className="icon"
              title="Refresh view"
              aria-label="Refresh view"
              onClick={() => refresh((n) => n + 1)}
            >
              <RefreshCw size={17} />
            </button>
          </header>
          {page === 0 && <section className="panel">
            <header><h2>Demo controls</h2><small>Process scheduled deliveries and expiry</small></header>
            <button disabled={busy || !health.data} onClick={() => updateDemo(false)}>Advance 12 hours</button>{" "}
            <button disabled={busy} onClick={() => updateDemo(true)}>Reset demo</button>
            {notice && <p className="notice" role="status">{notice}</p>}
          </section>}
          {views[page]}
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
