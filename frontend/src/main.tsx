import { useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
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
import { useData, type Health } from "./api";
import { Overview, Inventory, Risks, Planner, Results } from "./Operations";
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
] as const;
function App() {
  const [page, setPage] = useState(0),
    [revision, refresh] = useState(0);
  const health = useData<Health>("health", revision);
  const views = [
    <Overview revision={revision} />,
    <Shopping revision={revision} changed={() => refresh((n) => n + 1)} />,
    <Inventory revision={revision} />,
    <Risks revision={revision} />,
    <Planner key={revision} />,
    <Results revision={revision} />,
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
            <Warehouse size={16} /> {health.data?.store || "Demo store"}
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
          {views[page]}
        </div>
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
