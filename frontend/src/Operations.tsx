import { useMemo, useState } from "react";
import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  RefreshCw,
  Send,
  X,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  api,
  money,
  moneyPlain,
  pct,
  signedMoney,
  signedPp,
  useData,
  type AssistantStatus,
  type Health,
  type Product,
} from "./api";
import { Badge, Metric, Panel, State, Table, type Tone } from "./ui";

type Props = { revision: number };
type Point = { hour: number; requested: number; served?: number };

type InventoryRow = {
  sku: string;
  name: string;
  available: number;
  on_order: number;
  on_hand: number;
  reorder_point: number;
};

type RiskRow = {
  sku_id: string;
  name: string;
  available_inventory: number;
  risk_driver: string;
  independent_stockout_probability: number;
  cascade_stockout_probability: number;
  incremental_stockout_probability: number;
  independent_expected_unmet: number;
  cascade_expected_unmet: number;
  expected_redirected_demand_in: number;
  expected_redirected_physical_in: number;
  cascade_revenue_at_risk: number;
};

type PropagationPath = {
  source_sku_id: string;
  target_sku_id: string;
  cascade_depth: number;
  avg_redirected_requested_units: number;
  avg_redirected_physical_units: number;
};

type RiskPayload = {
  as_of_hour: number;
  horizon_hours: number;
  summary: {
    primary_risk_skus: number;
    secondary_risk_increase_skus: number;
    cascade_expected_unmet: number;
    independent_expected_unmet: number;
    net_unmet_reduction: number;
  };
  sku_risks: RiskRow[];
  propagation_paths: PropagationPath[];
};

const AXIS_TICK = { fill: "#9299A3", fontSize: 11 };
const GRID_STROKE = "#30353C";

const HEALTH_COLORS: Record<string, string> = {
  Healthy: "#34866B",
  "Low stock": "#C49A49",
  "Out of stock": "#C65D5D",
};

const POLICY_COLORS: Record<string, string> = {
  none: "#6E7681",
  similarity: "#648AB5",
  inventory: "#8592A6",
  greedy: "#C49A49",
  barc: "#34866B",
  "barc-v2": "#9D7AA8",
};

const POLICY_LABELS: Record<string, string> = {
  none: "No substitution",
  similarity: "Similarity",
  inventory: "Inventory-aware",
  greedy: "Greedy",
  barc: "BARC V1",
  "barc-v2": "BARC V2 (Exp)",
};

const SCENARIO_LABELS: Record<string, string> = {
  overall: "Overall",
  normal: "Normal",
  "demand-surge": "Demand surge",
  "supplier-disruption": "Supplier disruption",
  "perishable-inventory": "Perishable",
};

function DarkTooltip({
  active,
  payload,
  label,
  valueFormatter,
}: {
  active?: boolean;
  payload?: { name?: string; value?: number | string; color?: string }[];
  label?: string | number;
  valueFormatter?: (v: number, name?: string) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tooltip">
      {label !== undefined && <div className="chart-tooltip-title">{String(label)}</div>}
      {payload.map((entry, idx) => {
        const raw = Number(entry.value ?? 0);
        const formatted = valueFormatter
          ? valueFormatter(raw, entry.name)
          : Number.isFinite(raw)
            ? raw.toLocaleString("en-US", { maximumFractionDigits: 2 })
            : String(entry.value ?? "");
        return (
          <div key={idx} style={{ display: "flex", justifyContent: "space-between", gap: 14 }}>
            <span style={{ color: "#9299A3" }}>{entry.name || "Value"}</span>
            <span style={{ fontWeight: 600 }}>{formatted}</span>
          </div>
        );
      })}
    </div>
  );
}

function driverTone(driver: string): Tone {
  if (driver === "PRIMARY" || driver === "MIXED") return "critical";
  if (driver === "SECONDARY_CASCADE") return "warn";
  return "neutral";
}

function stockStatus(available: number, reorderPoint: number): { label: string; tone: Tone } {
  if (available <= 0) return { label: "Out of stock", tone: "critical" };
  if (available <= reorderPoint) return { label: "Low stock", tone: "warn" };
  return { label: "Healthy", tone: "brand" };
}

function SignedValue({ val, type }: { val: number; type: "money" | "pp" }) {
  const cls = val > 0.0001 ? "pos-val" : val < -0.0001 ? "neg-val" : undefined;
  return <span className={cls}>{type === "money" ? signedMoney(val) : signedPp(val)}</span>;
}

/* -------------------------------------------------------------------------- */
/* A. Executive Overview                                                      */
/* -------------------------------------------------------------------------- */

export function Overview({
  revision,
  health,
  onUpdateDemo,
  onRefresh,
  busy,
  notice,
}: Props & {
  health?: Health;
  onUpdateDemo: (reset: boolean) => void;
  onRefresh: () => void;
  busy: boolean;
  notice: string;
}) {
  const overview = useData<{
    orders: number;
    completed: number;
    revenue: number;
    available: number;
    skus: number;
    hourly: Point[];
    simulation_hour: number;
  }>("overview", revision);
  const orders = useData<
    { order_id: string; status: string; sim_time: number; fulfilled_total_value: number }[]
  >("orders?limit=6", revision);
  const inv = useData<InventoryRow[]>("inventory", revision);
  const risks = useData<RiskPayload>("risks", revision);

  const healthBuckets = useMemo(() => {
    const rows = inv.data || [];
    let healthy = 0;
    let low = 0;
    let oos = 0;
    for (const r of rows) {
      if (r.available <= 0) oos += 1;
      else if (r.available <= r.reorder_point) low += 1;
      else healthy += 1;
    }
    return [
      { status: "Healthy", count: healthy },
      { status: "Low stock", count: low },
      { status: "Out of stock", count: oos },
    ];
  }, [inv.data]);

  if (!overview.data) return <State error={overview.error} />;

  const data = overview.data;
  const byHour = new Map(data.hourly.map((p) => [p.hour, p]));
  const end = data.simulation_hour;
  const hourly = Array.from({ length: Math.min(24, end + 1) }, (_, i) => {
    const hour = Math.max(0, end - 23) + i;
    return byHour.get(hour) ?? { hour, requested: 0, served: 0 };
  });

  const highRisks = (risks.data?.sku_risks || []).slice(0, 6);
  const completionRate = data.completed / (data.orders || 1);

  return (
    <>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Operations / Executive Overview</p>
          <h1>Executive Overview</h1>
          <p className="page-desc">
            Store ledger, hourly demand fulfilment, and 24-hour stockout risk for{" "}
            {health?.store || "STORE_01"} at simulation hour {data.simulation_hour}.
          </p>
        </div>
        <div className="header-actions">
          <button onClick={onRefresh} disabled={busy} aria-label="Refresh overview">
            <RefreshCw size={14} /> Refresh
          </button>
          <button
            className="primary"
            disabled={busy || !health}
            onClick={() => onUpdateDemo(false)}
          >
            Advance 12h
          </button>
          <button
            className="danger"
            disabled={busy}
            onClick={() => onUpdateDemo(true)}
          >
            Reset demo
          </button>
        </div>
      </div>

      {notice && (
        <div className="notice-bar" role="status">
          {notice}
        </div>
      )}

      <div className="kpi-grid">
        <Metric
          label="Realized revenue"
          value={money(data.revenue)}
          hint={`${data.orders} orders recorded`}
          tone="brand"
        />
        <Metric
          label="Basket completion rate"
          value={pct(completionRate)}
          hint={`${data.completed} of ${data.orders} orders completed`}
        />
        <Metric
          label="Available inventory"
          value={data.available.toLocaleString("en-US")}
          hint={`Across ${data.skus} active SKUs`}
        />
        <Metric
          label="Primary risk SKUs"
          value={risks.data ? risks.data.summary.primary_risk_skus : "—"}
          hint={
            risks.data
              ? `${risks.data.summary.secondary_risk_increase_skus} secondary cascade alerts`
              : "Calculating horizon"
          }
          tone={
            risks.data && risks.data.summary.primary_risk_skus > 0 ? "warn" : "neutral"
          }
        />
      </div>

      <div className="grid-2">
        <Panel
          title="Hourly demand & fulfilment"
          subtitle="Trailing 24 simulation hours (units requested vs fulfilled)"
        >
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={hourly} margin={{ left: -12, right: 12, top: 8 }}>
                <CartesianGrid stroke={GRID_STROKE} vertical={false} />
                <XAxis
                  dataKey="hour"
                  tickFormatter={(x) => `H${x}`}
                  tick={AXIS_TICK}
                  axisLine={{ stroke: GRID_STROKE }}
                  tickLine={false}
                />
                <YAxis
                  tick={AXIS_TICK}
                  axisLine={false}
                  tickLine={false}
                  allowDecimals={false}
                />
                <Tooltip
                  content={<DarkTooltip valueFormatter={(v) => `${v} units`} />}
                />
                <Legend wrapperStyle={{ fontSize: 11.5, color: "#9299A3" }} />
                <Area
                  isAnimationActive={false}
                  type="monotone"
                  name="Requested units"
                  dataKey="requested"
                  stroke="#648AB5"
                  fill="#648AB5"
                  fillOpacity={0.18}
                  strokeWidth={1.75}
                />
                <Area
                  isAnimationActive={false}
                  type="monotone"
                  name="Fulfilled units"
                  dataKey="served"
                  stroke="#34866B"
                  fill="#34866B"
                  fillOpacity={0.22}
                  strokeWidth={1.75}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel
          title="Inventory health distribution"
          subtitle="SKU availability relative to configured reorder points"
        >
          {inv.data ? (
            <>
              <div className="chart-box" style={{ height: 202 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={healthBuckets} margin={{ left: -12, right: 12, top: 8 }}>
                    <CartesianGrid stroke={GRID_STROKE} vertical={false} />
                    <XAxis
                      dataKey="status"
                      tick={AXIS_TICK}
                      axisLine={{ stroke: GRID_STROKE }}
                      tickLine={false}
                    />
                    <YAxis
                      tick={AXIS_TICK}
                      axisLine={false}
                      tickLine={false}
                      allowDecimals={false}
                    />
                    <Tooltip content={<DarkTooltip valueFormatter={(v) => `${v} SKUs`} />} />
                    <Bar isAnimationActive={false} dataKey="count" name="SKUs" radius={[4, 4, 0, 0]}>
                      {healthBuckets.map((entry) => (
                        <Cell
                          key={entry.status}
                          fill={HEALTH_COLORS[entry.status] || "#648AB5"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <div className="chart-legend">
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: HEALTH_COLORS.Healthy }} />
                  Healthy ({healthBuckets[0].count})
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: HEALTH_COLORS["Low stock"] }} />
                  Low stock ({healthBuckets[1].count})
                </span>
                <span className="legend-item">
                  <span className="legend-swatch" style={{ background: HEALTH_COLORS["Out of stock"] }} />
                  Out of stock ({healthBuckets[2].count})
                </span>
              </div>
            </>
          ) : (
            <State error={inv.error} />
          )}
        </Panel>
      </div>

      <div className="grid-2">
        <Panel
          title="High-risk SKUs (24h horizon)"
          subtitle="Ranked by cascade-aware stockout probability"
        >
          {risks.data ? (
            <Table
              heads={["SKU", "Product", "Driver", "Avail", "Cascade"]}
              numericCols={[3, 4]}
              rows={highRisks.map((r) => [
                <span className="sku-code">{r.sku_id}</span>,
                r.name,
                <Badge tone={driverTone(r.risk_driver)}>{r.risk_driver}</Badge>,
                r.available_inventory,
                pct(r.cascade_stockout_probability),
              ])}
            />
          ) : (
            <State error={risks.error} />
          )}
        </Panel>

        <Panel title="Recent orders" subtitle="Latest synthetic store order receipts">
          {orders.data ? (
            <Table
              heads={["Order ID", "Hour", "Status", "Revenue"]}
              numericCols={[1, 3]}
              rows={orders.data.map((o) => [
                <span className="sku-code">{o.order_id}</span>,
                o.sim_time.toFixed(1),
                <Badge tone={o.status === "completed" ? "brand" : "warn"}>{o.status}</Badge>,
                money(o.fulfilled_total_value),
              ])}
            />
          ) : (
            <State error={orders.error} />
          )}
        </Panel>
      </div>

      <Panel title="Operational summary" subtitle="Derived directly from live inventory and 24h scenario risk">
        <div className="alert-list">
          <div className="alert-item">
            <span>
              <strong>{healthBuckets[2].count}</strong> out-of-stock SKUs and{" "}
              <strong>{healthBuckets[1].count}</strong> low-stock SKUs at or below reorder point
            </span>
            <Badge tone={healthBuckets[2].count > 0 ? "critical" : "brand"}>
              {healthBuckets[2].count > 0 ? "Action needed" : "Nominal"}
            </Badge>
          </div>
          {risks.data && (
            <div className="alert-item">
              <span>
                <strong>{risks.data.summary.secondary_risk_increase_skus}</strong> SKUs exhibit
                secondary cascade exposure · projected unmet:{" "}
                <strong className="tnum">{risks.data.summary.cascade_expected_unmet.toFixed(2)}</strong> units
              </span>
              <Badge tone="info">{risks.data.horizon_hours}h horizon</Badge>
            </div>
          )}
        </div>
      </Panel>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* B. Inventory Intelligence                                                  */
/* -------------------------------------------------------------------------- */

type SortCol = "sku" | "name" | "available" | "on_hand" | "forecast";

export function Inventory({ revision }: Props) {
  const stock = useData<InventoryRow[]>("inventory", revision);
  const products = useData<Product[]>("products", revision);
  const forecast = useData<Record<string, number[]>>("forecasts", revision);

  const [search, setSearch] = useState("");
  const [catFilter, setCatFilter] = useState("all");
  const [statusFilter, setStatusFilter] = useState("all");
  const [sortBy, setSortBy] = useState<SortCol>("available");
  const [sortAsc, setSortAsc] = useState(true);
  const [selectedSku, setSelectedSku] = useState("");

  if (!stock.data || !forecast.data || !products.data) {
    return <State error={stock.error || forecast.error || products.error} />;
  }

  const prodMap = new Map(products.data.map((p) => [p.product_id, p]));
  const categories = ["all", ...Array.from(new Set(products.data.map((p) => p.category))).sort()];

  const enriched = stock.data.map((row) => {
    const p = prodMap.get(row.sku);
    const fc24 = (forecast.data![row.sku] || []).reduce((a, b) => a + b, 0);
    const st = stockStatus(row.available, row.reorder_point);
    return {
      ...row,
      category: p?.category || "other",
      brand: p?.brand || "—",
      price: p?.price ?? 0,
      packQty: p?.quantity ?? 0,
      forecast24: fc24,
      status: st,
    };
  });

  const filtered = enriched
    .filter((r) => {
      if (catFilter !== "all" && r.category !== catFilter) return false;
      if (statusFilter === "healthy" && r.status.label !== "Healthy") return false;
      if (statusFilter === "low" && r.status.label !== "Low stock") return false;
      if (statusFilter === "oos" && r.status.label !== "Out of stock") return false;
      const q = search.trim().toLowerCase();
      if (q && !(r.sku + " " + r.name + " " + r.brand).toLowerCase().includes(q)) return false;
      return true;
    })
    .sort((a, b) => {
      const dir = sortAsc ? 1 : -1;
      if (sortBy === "sku") return dir * a.sku.localeCompare(b.sku);
      if (sortBy === "name") return dir * a.name.localeCompare(b.name);
      if (sortBy === "available") return dir * (a.available - b.available);
      if (sortBy === "on_hand") return dir * (a.on_hand - b.on_hand);
      return dir * (a.forecast24 - b.forecast24);
    });

  const activeSku = selectedSku || filtered[0]?.sku || enriched[0]?.sku;
  const activeDetail = enriched.find((r) => r.sku === activeSku);
  const fcPoints = (forecast.data[activeSku] || []).map((n, i) => ({
    hour: i + 1,
    requested: +n.toFixed(2),
  }));

  const totalOnHand = enriched.reduce((s, r) => s + r.on_hand, 0);
  const totalAvail = enriched.reduce((s, r) => s + r.available, 0);
  const lowCount = enriched.filter((r) => r.available > 0 && r.available <= r.reorder_point).length;
  const oosCount = enriched.filter((r) => r.available <= 0).length;

  function toggleSort(col: SortCol) {
    if (sortBy === col) setSortAsc(!sortAsc);
    else {
      setSortBy(col);
      setSortAsc(col === "sku" || col === "name" || col === "available");
    }
  }

  function sortIcon(col: SortCol) {
    if (sortBy !== col) return <ArrowUpDown size={11} />;
    return sortAsc ? <ArrowUp size={11} /> : <ArrowDown size={11} />;
  }

  const hasFilters = Boolean(search.trim() || catFilter !== "all" || statusFilter !== "all");

  return (
    <>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Operations / Inventory Intelligence</p>
          <h1>Inventory Intelligence</h1>
          <p className="page-desc">
            Live store ledger, incoming replenishments, reorder thresholds, and 24-hour SKU demand forecasts.
          </p>
        </div>
      </div>

      <div className="kpi-grid">
        <Metric label="Total on-hand units" value={totalOnHand.toLocaleString("en-US")} />
        <Metric label="Total available units" value={totalAvail.toLocaleString("en-US")} tone="brand" />
        <Metric label="Low-stock SKUs" value={lowCount} tone={lowCount > 0 ? "warn" : "neutral"} />
        <Metric label="Out-of-stock SKUs" value={oosCount} tone={oosCount > 0 ? "critical" : "neutral"} />
      </div>

      <div className="grid-detail">
        <Panel
          title="SKU inventory ledger"
          subtitle={`${filtered.length} of ${enriched.length} SKUs shown · click column headers to sort`}
          aside={
            hasFilters ? (
              <button
                type="button"
                className="quick-btn"
                onClick={() => {
                  setSearch("");
                  setCatFilter("all");
                  setStatusFilter("all");
                }}
              >
                Clear filters
              </button>
            ) : undefined
          }
        >
          <div className="toolbar">
            <div className="search-box">
              <input
                aria-label="Search inventory SKUs"
                placeholder="Search SKU, product, or brand…"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <select
              aria-label="Filter by category"
              value={catFilter}
              onChange={(e) => setCatFilter(e.target.value)}
            >
              {categories.map((c) => (
                <option key={c} value={c}>
                  {c === "all" ? "All categories" : c}
                </option>
              ))}
            </select>
            <select
              aria-label="Filter by stock status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
            >
              <option value="all">All statuses</option>
              <option value="healthy">Healthy</option>
              <option value="low">Low stock</option>
              <option value="oos">Out of stock</option>
            </select>
          </div>

          {filtered.length ? (
            <div className="table-scroll bounded">
              <table>
                <thead>
                  <tr>
                    <th>
                      <button
                        type="button"
                        className={`sort-th ${sortBy === "sku" ? "active" : ""}`}
                        onClick={() => toggleSort("sku")}
                      >
                        SKU {sortIcon("sku")}
                      </button>
                    </th>
                    <th>
                      <button
                        type="button"
                        className={`sort-th ${sortBy === "name" ? "active" : ""}`}
                        onClick={() => toggleSort("name")}
                      >
                        Product {sortIcon("name")}
                      </button>
                    </th>
                    <th>Category</th>
                    <th>Status</th>
                    <th className="num">
                      <button
                        type="button"
                        className={`sort-th ${sortBy === "available" ? "active" : ""}`}
                        onClick={() => toggleSort("available")}
                      >
                        Avail {sortIcon("available")}
                      </button>
                    </th>
                    <th className="num">
                      <button
                        type="button"
                        className={`sort-th ${sortBy === "on_hand" ? "active" : ""}`}
                        onClick={() => toggleSort("on_hand")}
                      >
                        On hand {sortIcon("on_hand")}
                      </button>
                    </th>
                    <th className="num">On order</th>
                    <th className="num">Reorder</th>
                    <th className="num">
                      <button
                        type="button"
                        className={`sort-th ${sortBy === "forecast" ? "active" : ""}`}
                        onClick={() => toggleSort("forecast")}
                      >
                        24h Fcst {sortIcon("forecast")}
                      </button>
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {filtered.map((r) => (
                    <tr
                      key={r.sku}
                      className={"clickable " + (r.sku === activeSku ? "selected-row" : "")}
                      onClick={() => setSelectedSku(r.sku)}
                    >
                      <td className="sku-code">{r.sku}</td>
                      <td>{r.name}</td>
                      <td style={{ color: "var(--muted)" }}>{r.category}</td>
                      <td>
                        <Badge tone={r.status.tone}>{r.status.label}</Badge>
                      </td>
                      <td className="num">{r.available}</td>
                      <td className="num">{r.on_hand}</td>
                      <td className="num">{r.on_order}</td>
                      <td className="num">{r.reorder_point}</td>
                      <td className="num">{r.forecast24.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="state">No SKUs match the selected filters.</p>
          )}
        </Panel>

        <Panel
          className="sticky-aside"
          title={activeDetail ? `${activeDetail.sku} · ${activeDetail.name}` : "SKU detail"}
          subtitle={activeDetail ? `${activeDetail.brand} · ${activeDetail.category}` : undefined}
          aside={
            activeDetail ? (
              <Badge tone={activeDetail.status.tone}>{activeDetail.status.label}</Badge>
            ) : undefined
          }
        >
          {activeDetail ? (
            <div className="form-stack">
              <div className="spec-grid">
                <div className="spec-cell">
                  <span className="spec-label">Available</span>
                  <span className="spec-val">{activeDetail.available} units</span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">24h Forecast</span>
                  <span className="spec-val">{activeDetail.forecast24.toFixed(2)} units</span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">On hand / On order</span>
                  <span className="spec-val">
                    {activeDetail.on_hand} / {activeDetail.on_order}
                  </span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">Unit price · Pack</span>
                  <span className="spec-val">
                    {money(activeDetail.price)} · {activeDetail.packQty}
                  </span>
                </div>
              </div>

              <div style={{ fontSize: 12, color: "var(--muted)" }}>
                Reorder point: <strong style={{ color: "var(--text)" }}>{activeDetail.reorder_point}</strong> units
              </div>

              <div>
                <div style={{ fontSize: 11.5, color: "var(--muted)", marginBottom: 6 }}>
                  Hourly demand forecast (next 24h)
                </div>
                <div className="chart-box" style={{ height: 190 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={fcPoints} margin={{ left: -16, right: 8, top: 6 }}>
                      <CartesianGrid stroke={GRID_STROKE} vertical={false} />
                      <XAxis
                        dataKey="hour"
                        tickFormatter={(h) => `+${h}h`}
                        tick={AXIS_TICK}
                        axisLine={{ stroke: GRID_STROKE }}
                        tickLine={false}
                      />
                      <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                      <Tooltip
                        content={
                          <DarkTooltip
                            valueFormatter={(v) => `${v.toFixed(2)} req/h`}
                          />
                        }
                      />
                      <Area
                        isAnimationActive={false}
                        type="monotone"
                        name="Forecast rate"
                        dataKey="requested"
                        stroke="#34866B"
                        fill="#34866B"
                        fillOpacity={0.22}
                        strokeWidth={1.75}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          ) : (
            <p className="state">Select a SKU row to inspect details.</p>
          )}
        </Panel>
      </div>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* C. Risk Intelligence + SVG Propagation Network                             */
/* -------------------------------------------------------------------------- */

function nodeColor(driver?: string) {
  if (driver === "PRIMARY" || driver === "MIXED") {
    return { stroke: "#C65D5D", fill: "rgba(198, 93, 93, 0.14)", dot: "#C65D5D" };
  }
  if (driver === "SECONDARY_CASCADE") {
    return { stroke: "#C49A49", fill: "rgba(196, 154, 73, 0.14)", dot: "#C49A49" };
  }
  return { stroke: "#648AB5", fill: "rgba(100, 138, 181, 0.10)", dot: "#9299A3" };
}

function PropagationGraph({
  paths,
  risksBySku,
  selectedSku,
  onSelectSku,
  scope,
}: {
  paths: PropagationPath[];
  risksBySku: Map<string, RiskRow>;
  selectedSku: string;
  onSelectSku: (sku: string) => void;
  scope: "top" | "focused";
}) {
  const visiblePaths = useMemo(() => {
    const sorted = [...paths].sort(
      (a, b) => b.avg_redirected_requested_units - a.avg_redirected_requested_units,
    );
    if (scope === "focused" && selectedSku) {
      const direct = sorted.filter(
        (p) => p.source_sku_id === selectedSku || p.target_sku_id === selectedSku,
      );
      if (direct.length) return direct.slice(0, 10);
    }
    return sorted.slice(0, 8);
  }, [paths, scope, selectedSku]);

  const layout = useMemo(() => {
    if (!visiblePaths.length) return null;
    const nodeIds = new Set<string>();
    const colMap = new Map<string, number>();

    for (const p of visiblePaths) {
      nodeIds.add(p.source_sku_id);
      nodeIds.add(p.target_sku_id);
      colMap.set(p.source_sku_id, 0);
      colMap.set(p.target_sku_id, 0);
    }

    // Strict topological left-to-right column assignment so multi-hop targets never share a column with their source
    const maxIter = Math.min(nodeIds.size, 5);
    for (let step = 0; step < maxIter; step++) {
      let changed = false;
      for (const p of visiblePaths) {
        const sCol = colMap.get(p.source_sku_id) ?? 0;
        const tCol = colMap.get(p.target_sku_id) ?? 0;
        const nextCol = Math.min(3, sCol + 1);
        if (tCol < nextCol) {
          colMap.set(p.target_sku_id, nextCol);
          changed = true;
        }
      }
      if (!changed) break;
    }

    const colBuckets = new Map<number, string[]>();
    for (const id of nodeIds) {
      const c = colMap.get(id) ?? 0;
      const list = colBuckets.get(c) || [];
      list.push(id);
      colBuckets.set(c, list);
    }
    const activeCols = Array.from(colBuckets.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([, list]) =>
        list.sort((a, b) => {
          const ra = risksBySku.get(a)?.cascade_stockout_probability ?? 0;
          const rb = risksBySku.get(b)?.cascade_stockout_probability ?? 0;
          return rb - ra || a.localeCompare(b);
        }),
      );

    const colCount = activeCols.length;
    const nodeW = 166;
    const nodeH = 44;
    const width = colCount >= 3 ? 820 : 660;
    const padX = 20;
    const colSpan = colCount > 1 ? (width - 2 * padX - nodeW) / (colCount - 1) : 0;
    const maxRows = Math.max(...activeCols.map((c) => c.length), 1);
    const rowGap = 56;
    const height = Math.max(210, maxRows * rowGap + 32);

    const pos = new Map<string, { x: number; y: number; col: number }>();
    activeCols.forEach((colNodes, ci) => {
      const colHeight = (colNodes.length - 1) * rowGap + nodeH;
      const startY = (height - colHeight) / 2;
      const x = padX + ci * colSpan;
      colNodes.forEach((id, ri) => {
        pos.set(id, { x, y: startY + ri * rowGap, col: ci });
      });
    });

    return { width, height, nodeW, nodeH, pos };
  }, [visiblePaths, risksBySku]);

  if (!layout) {
    return (
      <p className="state">
        No redirected substitute propagation paths observed across the {paths.length ? "filter" : "24-hour scenario horizon"}.
      </p>
    );
  }

  const { width, height, nodeW, nodeH, pos } = layout;

  return (
    <div className="graph-wrap">
      <svg
        className="graph-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label="Directed stockout demand propagation graph"
      >
        <defs>
          <marker
            id="arrow-default"
            markerWidth="8"
            markerHeight="6"
            refX="7"
            refY="3"
            orient="auto"
          >
            <polygon points="0 0, 8 3, 0 6" fill="#648AB5" />
          </marker>
          <marker
            id="arrow-active"
            markerWidth="8"
            markerHeight="6"
            refX="7"
            refY="3"
            orient="auto"
          >
            <polygon points="0 0, 8 3, 0 6" fill="#C49A49" />
          </marker>
        </defs>

        {visiblePaths.map((p, idx) => {
          const s = pos.get(p.source_sku_id);
          const t = pos.get(p.target_sku_id);
          if (!s || !t) return null;
          const forward = s.col < t.col;
          const x1 = forward ? s.x + nodeW : s.x + nodeW;
          const y1 = s.y + nodeH / 2;
          const x2 = forward ? t.x - 4 : t.x + nodeW + 4;
          const y2 = t.y + nodeH / 2;
          const dx = forward ? Math.max(40, Math.abs(x2 - x1) * 0.45) : 56;
          const isIncident =
            p.source_sku_id === selectedSku || p.target_sku_id === selectedSku;
          const frac = idx % 2 === 0 ? 0.44 : 0.56;
          const mx = forward ? x1 + (x2 - x1) * frac : x1 + 42;
          const my = forward ? y1 + (y2 - y1) * frac : (y1 + y2) / 2;
          const d = forward
            ? `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`
            : `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 + dx} ${y2}, ${x2} ${y2}`;
          const labelText = `${p.avg_redirected_requested_units.toFixed(1)} req`;
          return (
            <g key={`${p.source_sku_id}-${p.target_sku_id}-${idx}`}>
              <path
                d={d}
                fill="none"
                stroke={isIncident ? "#C49A49" : "#49525E"}
                strokeWidth={isIncident ? 2 : 1.3}
                strokeOpacity={isIncident ? 0.95 : 0.72}
                markerEnd={isIncident ? "url(#arrow-active)" : "url(#arrow-default)"}
              />
              <rect
                x={mx - 26}
                y={my - 9}
                width={52}
                height={18}
                rx={4}
                fill="#111315"
                stroke={isIncident ? "#C49A49" : "#30353C"}
                strokeWidth={0.8}
              />
              <text
                x={mx}
                y={my + 3}
                textAnchor="middle"
                fill={isIncident ? "#DFBA71" : "#9299A3"}
                fontSize={10}
                fontFamily="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
              >
                {labelText}
              </text>
            </g>
          );
        })}

        {Array.from(pos.entries()).map(([skuId, pt]) => {
          const info = risksBySku.get(skuId);
          const tone = nodeColor(info?.risk_driver);
          const isSelected = skuId === selectedSku;
          const title = info?.name || skuId;
          const shortName = title.length > 20 ? title.slice(0, 19) + "…" : title;
          const probLabel = info ? `${(info.cascade_stockout_probability * 100).toFixed(0)}%` : "—";
          return (
            <g
              key={skuId}
              className="graph-node"
              tabIndex={0}
              role="button"
              aria-label={`Inspect ${skuId} ${title}`}
              onClick={() => onSelectSku(skuId)}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  e.preventDefault();
                  onSelectSku(skuId);
                }
              }}
            >
              <rect
                x={pt.x}
                y={pt.y}
                width={nodeW}
                height={nodeH}
                rx={6}
                fill={isSelected ? "#22262B" : "#191C20"}
                stroke={isSelected ? "#E8EAED" : tone.stroke}
                strokeWidth={isSelected ? 1.8 : 1.1}
              />
              <circle cx={pt.x + 12} cy={pt.y + 14} r={3.5} fill={tone.dot} />
              <text
                x={pt.x + 21}
                y={pt.y + 17}
                fill="#E8EAED"
                fontSize={11}
                fontWeight={600}
                fontFamily="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
              >
                {skuId}
              </text>
              <text
                x={pt.x + nodeW - 10}
                y={pt.y + 17}
                textAnchor="end"
                fill="#9299A3"
                fontSize={10.5}
                fontFamily="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
              >
                {probLabel}
              </text>
              <text x={pt.x + 10} y={pt.y + 33} fill="#9299A3" fontSize={10.5}>
                {shortName}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function Risks({ revision }: Props) {
  const { data, error } = useData<RiskPayload>("risks", revision);
  const [selectedSku, setSelectedSku] = useState("");
  const [graphScope, setGraphScope] = useState<"top" | "focused">("top");

  if (!data) return <State error={error} />;

  const risksBySku = new Map(data.sku_risks.map((r) => [r.sku_id, r]));
  const topChart = data.sku_risks.slice(0, 8).map((r) => ({
    sku: r.sku_id,
    Independent: +(r.independent_stockout_probability * 100).toFixed(1),
    Cascade: +(r.cascade_stockout_probability * 100).toFixed(1),
  }));

  const activeSku = selectedSku || data.sku_risks[0]?.sku_id || "";
  const activeRisk = risksBySku.get(activeSku);
  const relatedPaths = data.propagation_paths.filter(
    (p) => p.source_sku_id === activeSku || p.target_sku_id === activeSku,
  );

  return (
    <>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Operations / Risk Intelligence</p>
          <h1>Risk Intelligence</h1>
          <p className="page-desc">
            Independent vs cascade-aware stockout exposure and redirected substitute demand over a{" "}
            {data.horizon_hours}-hour scenario horizon.
          </p>
        </div>
        <Badge tone="info">Conditional scenario projection</Badge>
      </div>

      <div className="kpi-grid">
        <Metric
          label="Primary risk SKUs"
          value={data.summary.primary_risk_skus}
          tone={data.summary.primary_risk_skus > 0 ? "critical" : "neutral"}
        />
        <Metric
          label="Secondary cascade alerts"
          value={data.summary.secondary_risk_increase_skus}
          tone={data.summary.secondary_risk_increase_skus > 0 ? "warn" : "neutral"}
        />
        <Metric
          label="Cascade expected unmet"
          value={data.summary.cascade_expected_unmet.toFixed(2)}
          hint={`Independent baseline: ${data.summary.independent_expected_unmet.toFixed(2)} units`}
        />
        <Metric
          label="Net unmet reduction"
          value={data.summary.net_unmet_reduction.toFixed(2)}
          hint="Expected recovery via substitutions"
          tone="brand"
        />
      </div>

      <Panel
        title="Stockout demand propagation graph"
        subtitle="Directed substitute flow from primary-risk SKUs to downstream replacements · click any node to inspect"
        aside={
          <div className="seg-group" role="group" aria-label="Graph scope">
            <button
              type="button"
              className={graphScope === "top" ? "active" : ""}
              onClick={() => setGraphScope("top")}
            >
              Top flows
            </button>
            <button
              type="button"
              className={graphScope === "focused" ? "active" : ""}
              onClick={() => setGraphScope("focused")}
            >
              Selected SKU neighborhood
            </button>
          </div>
        }
      >
        <PropagationGraph
          paths={data.propagation_paths}
          risksBySku={risksBySku}
          selectedSku={activeSku}
          onSelectSku={setSelectedSku}
          scope={graphScope}
        />
        <div className="chart-legend" style={{ justifyContent: "space-between" }}>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 14 }}>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: "#C65D5D" }} />
              Primary / Mixed risk
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: "#C49A49" }} />
              Secondary cascade risk
            </span>
            <span className="legend-item">
              <span className="legend-swatch" style={{ background: "#9299A3" }} />
              Other connected SKU
            </span>
          </div>
          <span>Edge labels: avg redirected requested units</span>
        </div>
      </Panel>

      <Panel
        title="Independent vs cascade-aware stockout probability (%)"
        subtitle="Top 8 exposed SKUs across seeded demand scenarios"
      >
        <div className="chart-box" style={{ height: 210 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={topChart} margin={{ left: -12, right: 12, top: 8 }}>
              <CartesianGrid stroke={GRID_STROKE} vertical={false} />
              <XAxis
                dataKey="sku"
                tick={AXIS_TICK}
                axisLine={{ stroke: GRID_STROKE }}
                tickLine={false}
              />
              <YAxis
                tick={AXIS_TICK}
                axisLine={false}
                tickLine={false}
                unit="%"
              />
              <Tooltip content={<DarkTooltip valueFormatter={(v) => `${v.toFixed(1)}%`} />} />
              <Legend wrapperStyle={{ fontSize: 11.5, color: "#9299A3" }} />
              <Bar isAnimationActive={false} dataKey="Independent" fill="#648AB5" radius={[3, 3, 0, 0]} />
              <Bar isAnimationActive={false} dataKey="Cascade" fill="#C49A49" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </Panel>

      <div className="grid-detail">
        <Panel
          title="Ranked affected SKUs"
          subtitle="Click a row to highlight propagation paths and inspect SKU metrics"
        >
          <div className="table-scroll bounded">
            <table>
              <thead>
                <tr>
                  <th>SKU</th>
                  <th>Product</th>
                  <th>Driver</th>
                  <th className="num">Avail</th>
                  <th className="num">Indep</th>
                  <th className="num">Cascade</th>
                  <th className="num">Exp unmet</th>
                  <th className="num">Redir in</th>
                </tr>
              </thead>
              <tbody>
                {data.sku_risks.map((r) => (
                  <tr
                    key={r.sku_id}
                    className={"clickable " + (r.sku_id === activeSku ? "selected-row" : "")}
                    onClick={() => setSelectedSku(r.sku_id)}
                  >
                    <td className="sku-code">{r.sku_id}</td>
                    <td>{r.name}</td>
                    <td>
                      <Badge tone={driverTone(r.risk_driver)}>{r.risk_driver}</Badge>
                    </td>
                    <td className="num">{r.available_inventory}</td>
                    <td className="num">{pct(r.independent_stockout_probability)}</td>
                    <td className="num">{pct(r.cascade_stockout_probability)}</td>
                    <td className="num">{r.cascade_expected_unmet.toFixed(2)}</td>
                    <td className="num">{r.expected_redirected_demand_in.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>

        <Panel
          className="sticky-aside"
          title={activeRisk ? `${activeRisk.sku_id} · Risk profile` : "SKU risk details"}
          subtitle={activeRisk ? activeRisk.name : undefined}
          aside={
            activeRisk ? (
              <Badge tone={driverTone(activeRisk.risk_driver)}>{activeRisk.risk_driver}</Badge>
            ) : undefined
          }
        >
          {activeRisk ? (
            <div className="form-stack">
              <div className="spec-grid">
                <div className="spec-cell">
                  <span className="spec-label">Independent risk</span>
                  <span className="spec-val">{pct(activeRisk.independent_stockout_probability)}</span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">Cascade risk</span>
                  <span className="spec-val">{pct(activeRisk.cascade_stockout_probability)}</span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">Cascade delta</span>
                  <span className="spec-val">{signedPp(activeRisk.incremental_stockout_probability)}</span>
                </div>
                <div className="spec-cell">
                  <span className="spec-label">Revenue at risk</span>
                  <span className="spec-val">{money(activeRisk.cascade_revenue_at_risk)}</span>
                </div>
              </div>

              <div style={{ fontSize: 12, color: "var(--muted)" }}>
                Available: <strong style={{ color: "var(--text)" }}>{activeRisk.available_inventory}</strong> ·
                Redirected physical in:{" "}
                <strong style={{ color: "var(--text)" }}>
                  {activeRisk.expected_redirected_physical_in.toFixed(2)}
                </strong>{" "}
                units
              </div>

              <Table
                bounded="sm"
                heads={["Source", "Target", "Depth", "Req units", "Phys units"]}
                numericCols={[2, 3, 4]}
                emptyText="No redirected substitute paths involve this SKU."
                rows={relatedPaths.map((p) => [
                  <span className="sku-code">{p.source_sku_id}</span>,
                  <span className="sku-code">{p.target_sku_id}</span>,
                  p.cascade_depth,
                  p.avg_redirected_requested_units.toFixed(2),
                  p.avg_redirected_physical_units.toFixed(2),
                ])}
              />

              <div className="callout-warn">
                <strong>Attribution limitation:</strong> Scenario figures reflect conditional batch-accounting
                projections holding non-substituted withdrawals, scheduled receipts, and expiry fixed.
                They identify exposure pathways rather than isolated causal proof.
              </div>
            </div>
          ) : (
            <p className="state">Select a SKU to inspect risk paths.</p>
          )}
        </Panel>
      </div>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* D. BARC Decision Lab                                                       */
/* -------------------------------------------------------------------------- */

type Plan = {
  policy?: string;
  objective: number;
  expected_net_contribution: number;
  expected_served: number;
  expected_unmet: number;
  solver_status: string;
  runtime_seconds: number;
  procurement_spend: number;
  explanations: string[];
  replenishments: Record<string, number>;
  allocations: {
    period: number;
    requested: string;
    supply: string;
    requested_units: number;
    physical_units: number;
  }[];
};

export function Planner() {
  const [settings, set] = useState({
    budget: 60,
    acceptance: 0.65,
    lead_hours: 12,
    time_limit: 1,
    policy: "joint" as "joint" | "greedy" | "v2",
  });
  const [plan, show] = useState<Plan>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);

  const fields = [
    ["budget", "Procurement budget ($)", 0, 1000, 1],
    ["acceptance", "Substitute acceptance prob.", 0, 1, 0.05],
    ["lead_hours", "Supplier lead time (hours)", 1, 24, 1],
    ["time_limit", "Solver time limit (seconds)", 0.1, 3, 0.1],
  ] as const;

  const repEntries = plan ? Object.entries(plan.replenishments) : [];

  return (
    <>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Operations / BARC Decision Lab</p>
          <h1>BARC Decision Lab</h1>
          <p className="page-desc">
            Operations-research preview for joint replenishment and substitute allocation. Does not mutate store stock.
          </p>
        </div>
        <Badge tone="info">Preview only · Read-only</Badge>
      </div>

      <div className="grid-lab">
        <div className="form-stack">
          <Panel title="Planning controls" subtitle="BARC V1 recommended · V2 experimental">
            <form
              className="form-stack"
              onSubmit={async (e) => {
                e.preventDefault();
                wait(true);
                fail("");
                show(undefined);
                try {
                  show(await api<Plan>("optimization", settings));
                } catch (err) {
                  fail(String(err));
                } finally {
                  wait(false);
                }
              }}
            >
              <label>
                Optimization policy
                <select
                  aria-label="Optimization policy"
                  disabled={settings.policy === "v2"}
                  value={settings.policy === "v2" ? "joint" : settings.policy}
                  onChange={(e) => {
                    set({ ...settings, policy: e.target.value as "joint" | "greedy" });
                    show(undefined);
                  }}
                >
                  <option value="joint">BARC V1 (Recommended joint)</option>
                  <option value="greedy">Greedy baseline</option>
                </select>
              </label>
              <details
                style={{
                  border: "1px solid var(--border)",
                  borderRadius: "var(--radius-ctrl)",
                  padding: "8px 10px",
                  background: "var(--bg)",
                }}
              >
                <summary
                  style={{
                    cursor: "pointer",
                    fontSize: 12,
                    fontWeight: 500,
                    color: "var(--muted)",
                  }}
                >
                  Advanced / Experimental algorithms
                </summary>
                <div style={{ marginTop: 8, display: "grid", gap: 6 }}>
                  <label
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      fontSize: 12,
                      color: "var(--text)",
                      cursor: "pointer",
                    }}
                  >
                    <input
                      type="checkbox"
                      aria-label="Use BARC V2 (Experimental)"
                      checked={settings.policy === "v2"}
                      onChange={(e) => {
                        set({ ...settings, policy: e.target.checked ? "v2" : "joint" });
                        show(undefined);
                      }}
                    />
                    <span>BARC V2 (Experimental service-floor)</span>
                  </label>
                  <span style={{ fontSize: 11.5, color: "var(--muted)", lineHeight: 1.4 }}>
                    Experimental variant; underperformed BARC V1 in Stage 14 profit evaluations.
                  </span>
                </div>
              </details>
              {fields.map(([key, title, min, max, step]) => (
                <label key={key}>
                  {title}
                  <input
                    required
                    type="number"
                    {...{ min, max, step }}
                    value={settings[key]}
                    onChange={(e) => {
                      set({ ...settings, [key]: Number(e.target.value) });
                      show(undefined);
                    }}
                  />
                </label>
              ))}
              <button className="primary" disabled={busy}>
                {busy ? "Solving…" : "Generate optimization preview"}
              </button>
            </form>
          </Panel>

          <Panel title="Forecast assumptions" subtitle="Active solver inputs">
            <div className="spec-grid">
              <div className="spec-cell">
                <span className="spec-label">Budget cap</span>
                <span className="spec-val">{money(settings.budget)}</span>
              </div>
              <div className="spec-cell">
                <span className="spec-label">Acceptance</span>
                <span className="spec-val">{pct(settings.acceptance)}</span>
              </div>
              <div className="spec-cell">
                <span className="spec-label">Lead window</span>
                <span className="spec-val">{settings.lead_hours}h</span>
              </div>
              <div className="spec-cell">
                <span className="spec-label">Horizon</span>
                <span className="spec-val">24h (6 × 4h)</span>
              </div>
            </div>
          </Panel>
        </div>

        <div>
          {error && <State error={error} />}
          {!plan && !error && (
            <Panel title="Optimization output" subtitle="Forecast expectations vs realized store execution">
              <p className="state">
                Configure planning parameters and run <strong>Generate optimization preview</strong> to
                inspect solver status, expected contribution, unmet demand, and physical allocations.
              </p>
            </Panel>
          )}
          {plan && (
            <>
              <div className="kpi-grid">
                <Metric
                  label="Solver status"
                  value={plan.solver_status}
                  hint={`Wall runtime: ${plan.runtime_seconds.toFixed(3)}s`}
                  tone={plan.solver_status === "OPTIMAL" ? "brand" : "warn"}
                />
                <Metric
                  label="Expected net contribution"
                  value={money(plan.expected_net_contribution)}
                  hint={`Objective: ${moneyPlain(plan.objective)}`}
                  tone="brand"
                />
                <Metric
                  label="Expected unmet demand"
                  value={plan.expected_unmet.toFixed(2)}
                  hint={`Expected served: ${plan.expected_served.toFixed(2)} req units`}
                />
                <Metric
                  label="Planned procurement"
                  value={money(plan.procurement_spend)}
                  hint={`Cap: ${money(settings.budget)}`}
                />
              </div>

              <div className="grid-2">
                <Panel
                  title="Recommended replenishments"
                  subtitle="Physical supply packs/units ordered for supplier delivery"
                  aside={<Badge>{repEntries.length} SKUs</Badge>}
                >
                  {repEntries.length ? (
                    <Table
                      bounded="sm"
                      heads={["Supply SKU", "Physical units ordered"]}
                      numericCols={[1]}
                      rows={repEntries.map(([sku, units]) => [
                        <span className="sku-code">{sku}</span>,
                        units,
                      ])}
                    />
                  ) : (
                    <p className="state">
                      No replenishments recommended under current inventory, lead time ({settings.lead_hours}h),
                      and budget ({money(settings.budget)}).
                    </p>
                  )}
                </Panel>

                <Panel
                  title="Substitute & direct allocations"
                  subtitle="Requested units vs physical supply units across 4h periods"
                  aside={<Badge>{plan.allocations.length} rows</Badge>}
                >
                  <Table
                    bounded="sm"
                    heads={["Period", "Req SKU", "Supply SKU", "Req units", "Phys packs"]}
                    numericCols={[0, 3, 4]}
                    rows={plan.allocations.map((a) => [
                      `P${a.period}`,
                      <span className="sku-code">{a.requested}</span>,
                      <span className="sku-code">{a.supply}</span>,
                      a.requested_units,
                      a.physical_units,
                    ])}
                  />
                  <p className="panel-sub" style={{ marginTop: 8 }}>
                    Note: Substituted lines scale requested units into physical supply packs via item pack equivalence.
                  </p>
                </Panel>
              </div>

              <Panel
                title="Decision explanations"
                subtitle="Solver expectations under deterministic forecast assumptions; realized outcomes depend on live arrivals"
              >
                <ul style={{ display: "grid", gap: 6, color: "var(--muted)", fontSize: 12.5 }}>
                  {plan.explanations.map((s, i) => (
                    <li key={i} style={{ color: "var(--text)" }}>{s}</li>
                  ))}
                </ul>
              </Panel>
            </>
          )}
        </div>
      </div>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* E. Research & Benchmarking (Stage 14 + Stage 09)                           */
/* -------------------------------------------------------------------------- */

type Stage14Summary = {
  config: {
    scenarios: string[];
    policies: string[];
    seeds: number[];
    skus: number;
    warmup_days: number;
    scored_days: number;
  };
  integrity_checks: {
    completed_main_runs: number;
    completed_ablation_runs: number;
    all_demand_conserved: boolean;
    all_budget_compliant: boolean;
  };
  attribution_methodology_note: string;
  overall_policy_summary: Record<string, Record<string, number>>;
  scenario_policy_summary: Record<string, Record<string, Record<string, number>>>;
  overall_paired_summary: Record<string, Record<string, number>>;
  seed41_v2_ablations: Record<string, any>[];
};

type Stage09Summary = {
  days: number;
  seeds: number[];
  policy: Record<string, Record<string, number>>;
  paired_means: Record<string, Record<string, number>>;
};

export function Results({ revision }: Props) {
  const s14 = useData<Stage14Summary>("evaluation/comprehensive", revision);
  const s09 = useData<Stage09Summary>("evaluation", revision);
  const [scenario, setScenario] = useState("overall");
  const [metric, setMetric] = useState<
    "profit" | "fulfilment" | "basket_completion_rate" | "wastage_cost" | "lost_sales_value"
  >("profit");

  if (!s14.data) return <State error={s14.error} />;

  const d14 = s14.data;
  const activeStats =
    scenario === "overall"
      ? d14.overall_policy_summary
      : d14.scenario_policy_summary[scenario] || d14.overall_policy_summary;

  const isPctMetric = metric === "fulfilment" || metric === "basket_completion_rate";
  const chartData = d14.config.policies.map((pol) => {
    const row = activeStats[pol] || {};
    const val = Number(row[`${metric}_mean`] ?? 0);
    const scaled = isPctMetric ? +(val * 100).toFixed(2) : +val.toFixed(2);
    return {
      key: pol,
      policy: POLICY_LABELS[pol] || pol,
      value: scaled,
    };
  });

  const v1v2 = d14.overall_paired_summary["barc-v2 minus barc"];
  const v1Greedy = d14.overall_paired_summary["barc minus greedy"];
  const scenarioOptions = ["overall", ...d14.config.scenarios];

  return (
    <>
      <div className="page-header">
        <div>
          <p className="breadcrumb">Operations / Research &amp; Benchmarking</p>
          <h1>Research &amp; Benchmarking</h1>
          <p className="page-desc">
            Verified Stage 14 multi-scenario evaluation ({d14.integrity_checks.completed_main_runs} main runs +{" "}
            {d14.integrity_checks.completed_ablation_runs} seed-41 ablations) and preserved Stage 09 20-SKU baseline.
          </p>
        </div>
        <div className="header-actions">
          <Badge tone="brand">Demand conserved: {String(d14.integrity_checks.all_demand_conserved)}</Badge>
          <Badge tone="info">Budget compliant: {String(d14.integrity_checks.all_budget_compliant)}</Badge>
        </div>
      </div>

      <div className="kpi-grid">
        <Metric
          label="BARC V1 mean profit"
          value={money(d14.overall_policy_summary.barc.profit_mean)}
          hint="Recommended balanced joint optimizer"
          tone="brand"
        />
        <Metric
          label="BARC V1 vs Greedy"
          value={<SignedValue val={v1Greedy?.profit_mean ?? 0} type="money" />}
          hint={`Fulfilment: ${signedPp(v1Greedy?.fulfilment_mean ?? 0)}`}
        />
        <Metric
          label="BARC V2 vs V1 (Negative)"
          value={<SignedValue val={v1v2?.profit_mean ?? 0} type="money" />}
          hint={`Experimental service-floor · ${signedPp(v1v2?.fulfilment_mean ?? 0)}`}
          tone={(v1v2?.profit_mean ?? 0) < 0 ? "warn" : "neutral"}
        />
        <Metric
          label="Similarity baseline (60 SKUs)"
          value={money(d14.overall_policy_summary.similarity.profit_mean)}
          hint="Reactive policy without subset planning cap"
        />
      </div>

      <Panel
        title="Policy comparison across matched seeds"
        subtitle="Consistent policy color coding · BARC V1 recommended; reactive baselines exceed V1 profit in unconstrained 60-SKU runs"
        aside={
          <div className="toolbar" style={{ marginBottom: 0 }}>
            <div className="seg-group" role="group" aria-label="Filter scenario">
              {scenarioOptions.map((sc) => (
                <button
                  key={sc}
                  type="button"
                  className={scenario === sc ? "active" : ""}
                  onClick={() => setScenario(sc)}
                >
                  {SCENARIO_LABELS[sc] || sc}
                </button>
              ))}
            </div>
            <select
              aria-label="Select metric"
              value={metric}
              onChange={(e) => setMetric(e.target.value as typeof metric)}
            >
              <option value="profit">Profit ($)</option>
              <option value="fulfilment">Unit fulfilment (%)</option>
              <option value="basket_completion_rate">Basket completion (%)</option>
              <option value="wastage_cost">Wastage cost ($)</option>
              <option value="lost_sales_value">Lost sales value ($)</option>
            </select>
          </div>
        }
      >
        <div className="chart-box" style={{ height: 230 }}>
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ left: -4, right: 12, top: 8 }}>
              <CartesianGrid stroke={GRID_STROKE} vertical={false} />
              <XAxis
                dataKey="policy"
                tick={AXIS_TICK}
                axisLine={{ stroke: GRID_STROKE }}
                tickLine={false}
              />
              <YAxis
                tick={AXIS_TICK}
                axisLine={false}
                tickLine={false}
                unit={isPctMetric ? "%" : undefined}
              />
              <Tooltip
                content={
                  <DarkTooltip
                    valueFormatter={(v) => (isPctMetric ? `${v.toFixed(2)}%` : money(v))}
                  />
                }
              />
              <Bar isAnimationActive={false} dataKey="value" name={metric} radius={[4, 4, 0, 0]}>
                {chartData.map((entry) => (
                  <Cell key={entry.key} fill={POLICY_COLORS[entry.key] || "#648AB5"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="chart-legend">
          {d14.config.policies.map((pol) => (
            <span className="legend-item" key={pol}>
              <span className="legend-swatch" style={{ background: POLICY_COLORS[pol] || "#648AB5" }} />
              {POLICY_LABELS[pol] || pol}
            </span>
          ))}
        </div>
      </Panel>

      <Panel
        title={`Financial & service breakdown (${SCENARIO_LABELS[scenario] || scenario})`}
        subtitle={`${d14.config.skus} SKUs · ${d14.config.warmup_days} warm-up + ${d14.config.scored_days} scored days · seeds ${d14.config.seeds.join(", ")}`}
      >
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Policy</th>
                <th className="num">Profit ± SD</th>
                <th className="num">Fulfilment</th>
                <th className="num">Completion</th>
                <th className="num">Lost sales</th>
                <th className="num">Wastage cost</th>
                <th className="num">Stockouts</th>
              </tr>
            </thead>
            <tbody>
              {d14.config.policies.map((pol) => {
                const r = activeStats[pol];
                return (
                  <tr key={pol} className={pol === "barc" ? "selected-row" : undefined}>
                    <td>
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
                        <span
                          className="legend-swatch"
                          style={{ background: POLICY_COLORS[pol] || "#648AB5" }}
                        />
                        <strong>{POLICY_LABELS[pol] || pol}</strong>
                        {pol === "barc" && <Badge tone="brand">Recommended</Badge>}
                        {pol === "barc-v2" && <Badge tone="warn">Exp</Badge>}
                      </span>
                    </td>
                    <td className="num">
                      {money(r.profit_mean)} ± {moneyPlain(r.profit_std)}
                    </td>
                    <td className="num">{pct(r.fulfilment_mean)}</td>
                    <td className="num">{pct(r.basket_completion_rate_mean)}</td>
                    <td className="num">{money(r.lost_sales_value_mean)}</td>
                    <td className="num">{money(r.wastage_cost_mean)}</td>
                    <td className="num">{r.stockout_events_mean.toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid-2">
        <Panel title="Paired comparisons (overall)" subtitle="Identical exogenous demand, preferences, and supplier delays">
          <Table
            heads={["Comparison", "Profit Δ", "Fulfilment Δ", "Completion Δ", "Wastage Δ"]}
            numericCols={[1, 2, 3, 4]}
            rows={Object.entries(d14.overall_paired_summary).map(([comp, r]) => [
              comp,
              <SignedValue val={r.profit_mean} type="money" />,
              <SignedValue val={r.fulfilment_mean} type="pp" />,
              <SignedValue val={r.basket_completion_rate_mean} type="pp" />,
              <SignedValue val={r.wastage_cost_mean} type="money" />,
            ])}
          />
        </Panel>

        <Panel
          title="Seed-41 BARC V2 ablations (development)"
          subtitle="Isolated from evaluation seeds 42–44 · highlights why V2 stays experimental"
        >
          <Table
            bounded="sm"
            heads={["Variant", "Profit", "Fulfilment", "Completion", "vs V2", "vs Greedy"]}
            numericCols={[1, 2, 3, 4, 5]}
            rows={d14.seed41_v2_ablations.map((r) => [
              <span className="sku-code">{r.policy}</span>,
              money(r.profit),
              pct(r.fulfilment),
              pct(r.basket_completion_rate),
              <SignedValue val={r.profit_vs_v2} type="money" />,
              <SignedValue val={r.profit_vs_greedy} type="money" />,
            ])}
          />
        </Panel>
      </div>

      {s09.data && (
        <Panel
          title="Preserved Stage 09 benchmark (20 SKUs)"
          subtitle={`${s09.data.days} scored days · seeds ${s09.data.seeds.join(", ")}`}
        >
          <Table
            heads={["Policy", "Mean profit", "Mean fulfilment", "Mean completion"]}
            numericCols={[1, 2, 3]}
            rows={Object.entries(s09.data.policy).map(([pol, r]) => [
              pol,
              money(r.profit_mean),
              pct(r.fulfilment_mean),
              pct(r.basket_completion_rate_mean),
            ])}
          />
        </Panel>
      )}

      <Panel title="Research limitations & conditional attribution">
        <p style={{ color: "var(--muted)", fontSize: 12.5, lineHeight: 1.6 }}>
          {d14.attribution_methodology_note} All figures reflect synthetic dark-store simulations rather than
          commercial POS data. No single policy dominates all scenarios and metrics; BARC V1 improves upon
          greedy planning in aggregate, whereas reactive similarity/inventory baselines yield higher raw profit
          under 60-SKU unconstrained planning horizons and BARC V2 service-floor constraints remain experimental.
        </p>
      </Panel>
    </>
  );
}

/* -------------------------------------------------------------------------- */
/* F. Manager Operations Assistant Drawer                                     */
/* -------------------------------------------------------------------------- */

type ManagerReply = {
  mode: string;
  model: string | null;
  fallback_reason: string | null;
  read_only: boolean;
  action_blocked: boolean;
  answer: string;
};

type ChatEntry = {
  role: "user" | "assistant";
  text: string;
  meta?: string;
};

export function ManagerAssistantDrawer({
  open,
  onClose,
  status,
}: {
  open: boolean;
  onClose: () => void;
  status?: AssistantStatus;
}) {
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState<ChatEntry[]>([]);

  if (!open) return null;

  const presets = [
    "Summarize inventory, low-stock SKUs, and 24h forecasts",
    "Explain cascading stockout risks and redirected demand",
    "Explain BARC V1 preview decisions",
    "Compare BARC V1 vs experimental BARC V2 in Stage 14",
  ];

  async function ask(q: string) {
    const trimmed = q.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setError("");
    setQuestion("");
    setHistory((prev) => [...prev, { role: "user", text: trimmed }]);
    try {
      const res = await api<ManagerReply>("assistant/manager", { query: trimmed });
      const meta =
        res.mode === "gemini"
          ? `Gemini · ${res.model || "configured"}`
          : `Fallback (${res.fallback_reason || "offline"})`;
      setHistory((prev) => [...prev, { role: "assistant", text: res.answer, meta }]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="assistant-drawer" aria-label="Manager Assistant">
      <div className="drawer-head">
        <div>
          <strong style={{ fontSize: 13 }}>Operations Assistant</strong>
          <div style={{ fontSize: 11.5, color: "var(--muted)" }}>
            {status?.enabled && status?.model_available
              ? `Read-only · Gemini (${status.model})`
              : `Read-only · Deterministic (${status?.reason || "disabled"})`}
          </div>
        </div>
        <button className="ghost" onClick={onClose} aria-label="Close manager assistant" style={{ padding: 5 }}>
          <X size={15} />
        </button>
      </div>

      <div className="drawer-body">
        <div className="quick-actions">
          {presets.map((p) => (
            <button
              key={p}
              type="button"
              className="quick-btn"
              disabled={busy}
              onClick={() => ask(p)}
            >
              {p}
            </button>
          ))}
        </div>

        {!history.length && (
          <p className="product-meta">
            Ask grounded read-only questions about live inventory, forecasts, cascade risks,
            BARC V1 preview plans, or Stage 14 benchmark results.
          </p>
        )}

        {history.map((m, idx) => (
          <div
            key={idx}
            className={`msg-entry ${m.role === "user" ? "msg-user" : "msg-assistant"}`}
          >
            <div className="msg-role">
              <span>{m.role === "user" ? "Manager" : "Assistant"}</span>
              {m.meta && <span>{m.meta}</span>}
            </div>
            <p className="prewrap">{m.text}</p>
          </div>
        ))}

        {busy && <p className="product-meta">Querying store ledger…</p>}
        {error && <p className="state-error">{error}</p>}
      </div>

      <form
        className="drawer-foot"
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <input
          aria-label="Ask manager assistant"
          placeholder="Ask a grounded operational question…"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={busy}
        />
        <button className="primary" disabled={busy || !question.trim()} aria-label="Send question">
          <Send size={13} />
        </button>
      </form>
    </aside>
  );
}
