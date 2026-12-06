import { useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, money, pct, useData } from "./api";
import { Metric, Panel, State, Table } from "./ui";

type Props = { revision: number };
type Point = { hour: number; requested: number; served?: number };
function Trend({
  points,
  forecast = false,
}: {
  points: Point[];
  forecast?: boolean;
}) {
  return (
    <div className="plot">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={points} margin={{ left: -16, right: 12, top: 12 }}>
          <CartesianGrid stroke="#e4e9e3" vertical={false} />
          <XAxis
            dataKey="hour"
            tickLine={false}
            axisLine={false}
            tickFormatter={(x) => "H" + x}
          />
          <YAxis tickLine={false} axisLine={false} />
          <Tooltip />
          <Area
            isAnimationActive={false}
            type="monotone"
            name={forecast ? "Forecast units" : "Requested units"}
            dataKey="requested"
            stroke="#477e70"
            strokeWidth={2}
            fill="#dbeadf"
          />
          {!forecast && (
            <Area
              isAnimationActive={false}
              type="monotone"
              name="Fulfilled units"
              dataKey="served"
              stroke="#a87329"
              strokeWidth={2}
              fill="#eeddbd"
              fillOpacity={0.7}
            />
          )}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
type InventoryRow = {
  sku: string;
  name: string;
  available: number;
  on_order: number;
  on_hand: number;
  reorder_point: number;
};
export function Overview({ revision }: Props) {
  const { data, error } = useData<{
    orders: number;
    completed: number;
    revenue: number;
    available: number;
    skus: number;
    hourly: Point[];
    simulation_hour: number;
  }>("overview", revision);
  const orders = useData<
    {
      order_id: string;
      status: string;
      sim_time: number;
      fulfilled_total_value: number;
    }[]
  >("orders?limit=6", revision);
  if (!data) return <State error={error} />;
  const byHour = new Map(data.hourly.map((p) => [p.hour, p]));
  const end = data.simulation_hour;
  const hourly = Array.from({ length: Math.min(24, end + 1) }, (_, i) => {
    const hour = Math.max(0, end - 23) + i;
    return byHour.get(hour) ?? { hour, requested: 0, served: 0 };
  });
  return (
    <>
      <div className="metrics">
        <Metric label="Realized revenue" value={money(data.revenue)} />
        <Metric label="Orders received" value={data.orders} />
        <Metric
          label="Basket completion"
          value={pct(data.completed / (data.orders || 1))}
        />
        <Metric
          label="Available units"
          value={data.available.toLocaleString()}
        />
      </div>
      <Panel
        title="Demand and fulfilment"
        aside={<small>Last 24 simulation hours</small>}
      >
        <div className="legend">
          <i />
          Requested units <i />
          Fulfilled units
        </div>
        <Trend points={hourly} />
      </Panel>
      <Panel title="Recent orders" aside={<small>Latest first</small>}>
        {orders.data ? (
          <Table
            heads={["Order", "Simulation hour", "Status", "Revenue"]}
            rows={orders.data.map((o) => [
              o.order_id,
              o.sim_time.toFixed(1),
              <span className="pill">{o.status}</span>,
              money(o.fulfilled_total_value),
            ])}
          />
        ) : (
          <State error={orders.error} />
        )}
      </Panel>
    </>
  );
}
export function Inventory({ revision }: Props) {
  const stock = useData<InventoryRow[]>("inventory", revision),
    forecast = useData<Record<string, number[]>>("forecasts", revision);
  const [selected, select] = useState(""),
    [search, filter] = useState("");
  if (!stock.data || !forecast.data)
    return <State error={stock.error || forecast.error} />;
  const sku = selected || stock.data[0]?.sku;
  return (
    <>
      <Panel
        title="Hourly demand forecast"
        aside={
          <select
            aria-label="Forecast SKU"
            value={sku}
            onChange={(e) => select(e.target.value)}
          >
            {stock.data.map((s) => (
              <option key={s.sku} value={s.sku}>
                {s.name}
              </option>
            ))}
          </select>
        }
      >
        <Trend
          forecast
          points={(forecast.data[sku] || []).map((n, i) => ({
            hour: i + 1,
            requested: +n.toFixed(2),
          }))}
        />
      </Panel>
      <Panel
        title="Stock ledger"
        aside={
          <input
            aria-label="Search inventory"
            placeholder="Find a SKU…"
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
        }
      >
        <Table
          heads={[
            "SKU",
            "Product",
            "Available",
            "On hand",
            "On order",
            "Reorder point",
          ]}
          rows={stock.data
            .filter((s) =>
              (s.sku + s.name).toLowerCase().includes(search.toLowerCase()),
            )
            .map((s) => [
              s.sku,
              s.name,
              s.available,
              s.on_hand,
              s.on_order,
              s.reorder_point,
            ])}
        />
      </Panel>
    </>
  );
}
type Risk = {
  sku_id: string;
  name: string;
  risk_driver: string;
  independent_stockout_probability: number;
  cascade_stockout_probability: number;
  expected_redirected_demand_in: number;
};
export function Risks({ revision }: Props) {
  const { data, error } = useData<{
    sku_risks: Risk[];
    horizon_hours: number;
    summary: {
      primary_risk_skus: number;
      secondary_risk_increase_skus: number;
      cascade_expected_unmet: number;
    };
  }>("risks", revision);
  if (!data) return <State error={error} />;
  return (
    <>
      <div className="metrics three">
        <Metric
          label="Primary risk SKUs"
          value={data.summary.primary_risk_skus}
        />
        <Metric
          label="Secondary risk increases"
          value={data.summary.secondary_risk_increase_skus}
        />
        <Metric
          label="Expected unmet units"
          value={data.summary.cascade_expected_unmet}
        />
      </div>
      <Panel
        title="Stockout exposure"
        aside={<small>{data.horizon_hours}-hour scenario horizon</small>}
      >
        <Table
          heads={[
            "Product",
            "Driver",
            "Independent risk",
            "Cascade risk",
            "Redirected units in",
          ]}
          rows={data.sku_risks.map((r) => [
            r.name,
            r.risk_driver,
            pct(r.independent_stockout_probability),
            pct(r.cascade_stockout_probability),
            r.expected_redirected_demand_in,
          ])}
        />
      </Panel>
    </>
  );
}
type Plan = {
  objective: number;
  solver_status: string;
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
  });
  const [plan, show] = useState<Plan>(),
    [error, fail] = useState(""),
    [busy, wait] = useState(false);
  const fields = [
    ["budget", "Procurement budget", 0, 1000, 0.01],
    ["acceptance", "Acceptance probability", 0, 1, 0.01],
    ["lead_hours", "Supplier lead (hours)", 1, 24, 1],
    ["time_limit", "Solver limit (seconds)", 0.01, 3, 0.01],
  ] as const;
  return (
    <>
      <Panel
        title="Planning inputs"
        aside={<span className="pill">Preview only</span>}
      >
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            wait(true);
            fail("");
            show(undefined);
            try {
              show(await api<Plan>("optimization", settings));
            } catch (e) {
              fail(String(e));
            } finally {
              wait(false);
            }
          }}
        >
          <fieldset disabled={busy}>
            <div className="fields">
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
            </div>
            <button className="primary">
              {busy ? "Solving…" : "Preview decisions"}
            </button>
          </fieldset>
        </form>
      </Panel>
      {error && <State error={error} />}{" "}
      {plan && (
        <>
          <div className="metrics three">
            <Metric label="Solver status" value={plan.solver_status} />
            <Metric label="Objective" value={money(plan.objective)} />
            <Metric
              label="Planned spend"
              value={money(plan.procurement_spend)}
            />
          </div>
          <Panel title="Replenishment preview">
            <Table
              heads={["SKU", "Units to order"]}
              rows={Object.entries(plan.replenishments)}
            />
          </Panel>
          <Panel title="Allocation preview">
            <Table
              heads={[
                "Period",
                "Request",
                "Supply",
                "Requested units",
                "Physical units",
              ]}
              rows={plan.allocations.map((a) => [
                a.period,
                a.requested,
                a.supply,
                a.requested_units,
                a.physical_units,
              ])}
            />
          </Panel>
          <Panel title="Decision explanations">
            <ul>
              {plan.explanations.map((s, i) => (
                <li key={i}>{s}</li>
              ))}
            </ul>
          </Panel>
        </>
      )}
    </>
  );
}
type Summary = {
  days: number;
  seeds: number[];
  policy: Record<string, Record<string, number>>;
  paired_means: Record<string, Record<string, number>>;
};
export function Results({ revision }: Props) {
  const { data, error } = useData<Summary>("evaluation", revision);
  if (!data) return <State error={error} />;
  const names: Record<string, string> = {
    none: "No substitution",
    similarity: "Similarity",
    inventory: "Inventory-aware",
    greedy: "Greedy",
    barc: "BARC",
  };
  const gap = data.paired_means["barc minus greedy"];
  return (
    <>
      <div className="metrics three">
        <Metric
          label="Paired profit · BARC minus greedy"
          value={money(gap.profit)}
        />
        <Metric
          label="Unit fulfilment difference"
          value={(gap.fulfilment * 100).toFixed(2) + " pp"}
        />
        <Metric
          label="Basket completion difference"
          value={(gap.basket_completion_rate * 100).toFixed(2) + " pp"}
        />
      </div>
      <Panel
        title="Realized policy outcomes"
        aside={
          <small>
            {data.days} days · {data.seeds.length} matched seeds
          </small>
        }
      >
        <Table
          heads={[
            "Policy",
            "Profit ± SD",
            "Revenue",
            "Fulfilment",
            "Basket completion",
            "Abandonment",
          ]}
          rows={Object.entries(names).map(([k, v]) => {
            const r = data.policy[k];
            return [
              v,
              money(r.profit_mean) + " ± " + money(r.profit_std),
              money(r.revenue_mean),
              pct(r.fulfilment_mean),
              pct(r.basket_completion_rate_mean),
              pct(r.abandonment_mean),
            ];
          })}
        />
      </Panel>
      <Panel
        title="Sensitivity and ablations"
        aside={<small>Seed {data.seeds[0]} · difference from BARC</small>}
      >
        <Table
          heads={[
            "Variant",
            "Profit difference",
            "Fulfilment difference",
            "Completion difference",
          ]}
          rows={Object.entries(data.paired_means)
            .filter(([k]) => k.endsWith(" minus barc"))
            .map(([k, r]) => [
              k.replace(" minus barc", "").replaceAll("_", " "),
              money(r.profit),
              (100 * r.fulfilment).toFixed(2) + " pp",
              (100 * r.basket_completion_rate).toFixed(2) + " pp",
            ])}
        />
      </Panel>
      <Panel title="Interpretation">
        <p>
          These synthetic runs measure simulated store outcomes. The 20-SKU
          catalog provided at most one compatible alternative per product type.
          Cross-order stockout attribution remains unresolved.
        </p>
      </Panel>
    </>
  );
}
