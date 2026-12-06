import { useState } from "react";
import {
  Apple,
  Beef,
  Coffee,
  Cookie,
  Milk,
  Package,
  Plus,
  Search,
  ShoppingBasket,
  Snowflake,
  Sparkles,
  Trash2,
} from "lucide-react";
import { api, money, useData, type Product } from "./api";
import { Panel, State } from "./ui";

type Offer = {
  product_id: string;
  name: string;
  units_needed: number;
  total_price: number;
};
type Line = { sku: string; quantity: number; offer?: Offer };
type Cart = { id: string; lines: Line[] };
type CustomerAssistantReply = {
  status: string;
  mode: string;
  model: string | null;
  fallback_reason: string | null;
  read_only: boolean;
  requires_explicit_approval: boolean;
  approval_note: string;
  action_blocked: boolean;
  message: string;
  action_notice: string | null;
  intent: {
    product_type: string | null;
    requested_sku: string | null;
    quantity: number;
    max_budget: number | null;
    dietary_tags: string[];
    allow_substitutes: boolean;
    allow_multipack: boolean;
    preferred_brand: string | null;
  };
  primary_matches: {
    product_id: string;
    name: string;
    unit_price: number;
    requested_units: number;
    total_price: number;
    available: number;
    in_stock_for_request: boolean;
    dietary_tags: string[];
  }[];
  substitutes: {
    anchor_sku: string;
    anchor_name: string;
    product_id: string;
    name: string;
    units_needed: number;
    total_price: number;
    available: number;
    explanation: string;
    reason: string;
  }[];
};
const empty = (): Cart => ({ id: crypto.randomUUID(), lines: [] });
function Alternatives({
  line,
  accept,
  revision,
}: {
  line: Line;
  accept: (o: Offer) => void;
  revision: number;
}) {
  const { data, error } = useData<Offer[]>(
    "recommendations/" + line.sku + "?quantity=" + line.quantity,
    revision,
  );
  if (!data) return <State error={error} />;
  return (
    <div className="alternatives">
      {data.length
        ? data.map((o) => (
            <div key={o.product_id}>
              <small>
                {o.name} · {o.units_needed} pack(s) · {money(o.total_price)}
              </small>
              <button onClick={() => accept(o)}>Accept substitute</button>
            </div>
          ))
        : "No compatible stock available."}
    </div>
  );
}
export function Shopping({
  revision,
  changed,
}: {
  revision: number;
  changed: () => void;
}) {
  const { data, error } = useData<Product[]>("products", revision);
  const [search, filter] = useState(""),
    [expanded, expand] = useState(""),
    [message, notify] = useState(""),
    [busy, wait] = useState(false),
    [prompt, setPrompt] = useState(""),
    [asking, setAsking] = useState(false),
    [reply, setReply] = useState<CustomerAssistantReply>(),
    [askError, setAskError] = useState("");
  const [cart, setCart] = useState<Cart>(() => {
    try {
      return (
        JSON.parse(sessionStorage.getItem("stockrescue-basket") || "null") ||
        empty()
      );
    } catch {
      return empty();
    }
  });
  function save(lines: Line[]) {
    const next = { ...empty(), lines };
    sessionStorage.setItem("stockrescue-basket", JSON.stringify(next));
    setCart(next);
    notify("");
  }
  if (!data) return <State error={error} />;
  const products = new Map(data.map((p) => [p.product_id, p]));
  const matching = data.filter((p) =>
    (p.name + p.product_id + p.category)
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  async function checkout() {
    wait(true);
    notify("");
    try {
      const receipt = await api<{
        order_id: string;
        fulfilled_total_value: number;
      }>("orders", {
        request_id: cart.id,
        lines: cart.lines.map((l) => ({
          sku: l.sku,
          quantity: l.quantity,
          accepted_substitute: l.offer?.product_id,
        })),
      });
      save([]);
      notify(
        "Order confirmed · " +
          money(receipt.fulfilled_total_value) +
          " · " +
          receipt.order_id,
      );
      changed();
    } catch (e) {
      notify(String(e));
    } finally {
      wait(false);
    }
  }
  async function askCustomerAssistant(text: string) {
    if (!text.trim()) return;
    setAsking(true);
    setAskError("");
    try {
      const res = await api<CustomerAssistantReply>("assistant/customer", {
        query: text.trim(),
      });
      setReply(res);
    } catch (e) {
      setAskError(e instanceof Error ? e.message : String(e));
    } finally {
      setAsking(false);
    }
  }
  function addFromAssistant(sku: string, qty: number, offer?: Offer) {
    const existing = cart.lines.find((l) => l.sku === sku);
    const clamped = Math.min(50, Math.max(1, qty));
    save(
      existing
        ? cart.lines.map((l) =>
            l.sku === sku ? { sku, quantity: clamped, offer } : l,
          )
        : [...cart.lines, { sku, quantity: clamped, offer }],
    );
  }
  return (
    <>
      <Panel
        title="Shopping assistant"
        aside={
          <span className="pill">
            <Sparkles size={13} /> Read-only intent &amp; substitutes
          </span>
        }
      >
        <form
          className="assistant-form"
          onSubmit={(e) => {
            e.preventDefault();
            askCustomerAssistant(prompt);
          }}
        >
          <input
            aria-label="Describe what you want to shop for"
            placeholder="e.g., 2 packs of vegan bread under $8, or organic yogurt, no substitutes"
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            disabled={asking}
          />
          <button className="primary" disabled={asking || !prompt.trim()}>
            {asking ? "Checking…" : "Find options"}
          </button>
        </form>
        <div className="chips">
          {[
            "2 packs of vegan bread under $8",
            "1 organic yogurt",
            "vegan eggs under $6",
          ].map((ex) => (
            <button
              type="button"
              key={ex}
              disabled={asking}
              onClick={() => {
                setPrompt(ex);
                askCustomerAssistant(ex);
              }}
            >
              {ex}
            </button>
          ))}
        </div>
        {askError && <p className="notice">{askError}</p>}
        {reply && (
          <div className="assistant-box">
            <div className="tags">
              <span className="pill">
                {reply.mode === "gemini"
                  ? "Gemini · " + (reply.model || "configured")
                  : "Deterministic fallback"}
              </span>
              {reply.intent.product_type && (
                <span className="pill">type: {reply.intent.product_type}</span>
              )}
              <span className="pill">qty: {reply.intent.quantity}</span>
              {reply.intent.max_budget !== null && (
                <span className="pill">
                  budget: ${money(reply.intent.max_budget)}
                </span>
              )}
              {reply.intent.dietary_tags.map((t) => (
                <span className="pill" key={t}>
                  {t}
                </span>
              ))}
              {!reply.intent.allow_substitutes && (
                <span className="pill">no substitutes</span>
              )}
            </div>
            <p>{reply.message}</p>
            {reply.action_notice && (
              <p className="notice">{reply.action_notice}</p>
            )}
            {reply.primary_matches.length > 0 && (
              <div className="alternatives">
                {reply.primary_matches.map((m) => (
                  <div key={m.product_id}>
                    <small>
                      <b>{m.name}</b> ({m.product_id}) · {m.available} available · $
                      {money(m.unit_price)}/pack · total ${money(m.total_price)}
                    </small>
                    <button
                      disabled={!m.in_stock_for_request || busy}
                      onClick={() =>
                        addFromAssistant(m.product_id, m.requested_units)
                      }
                    >
                      {m.in_stock_for_request
                        ? "Add to basket"
                        : "Insufficient stock"}
                    </button>
                  </div>
                ))}
              </div>
            )}
            {reply.substitutes.length > 0 && (
              <div className="alternatives">
                {reply.substitutes.map((s) => (
                  <div key={s.product_id}>
                    <small>
                      Substitute for {s.anchor_name}: <b>{s.name}</b> (
                      {s.product_id}) · {s.units_needed} pack(s) · $
                      {money(s.total_price)} ({s.available} avail)
                    </small>
                    <small>{s.reason}</small>
                    <button
                      disabled={busy}
                      onClick={() =>
                        addFromAssistant(s.anchor_sku, reply.intent.quantity, {
                          product_id: s.product_id,
                          name: s.name,
                          units_needed: s.units_needed,
                          total_price: s.total_price,
                        })
                      }
                    >
                      Add substitute to basket
                    </button>
                  </div>
                ))}
              </div>
            )}
            <small>{reply.approval_note}</small>
          </div>
        )}
      </Panel>
      <div className="shop">
      <Panel
        title="Product catalog"
        aside={<small>{matching.length} SKUs</small>}
      >
        <label className="search">
          <Search size={16} />
          <input
            placeholder="Search products or SKU"
            value={search}
            onChange={(e) => filter(e.target.value)}
          />
        </label>
        <div className="catalog">
          {matching.map((p) => {
            const Icon =
              (
                {
                  produce: Apple,
                  beverages: Coffee,
                  bakery: Cookie,
                  dairy: Milk,
                  pantry: Package,
                  frozen: Snowflake,
                } as Record<string, typeof Beef>
              )[p.category] || Package;
            const line = cart.lines.find((l) => l.sku === p.product_id);
            return (
              <article key={p.product_id}>
                <div className={"producticon " + p.category}>
                  <Icon size={22} />
                </div>
                <div className="desc">
                  <small>
                    {p.product_id} · {p.category}
                  </small>
                  <h3>{p.name}</h3>
                  <small>
                    {p.available} available · {money(p.price)} / pack
                  </small>
                </div>
                <button
                  className="icon"
                  disabled={
                    busy ||
                    (line?.quantity ?? 0) >= 50 ||
                    (!p.available && !!line)
                  }
                  aria-label={"Add " + p.name}
                  onClick={() => {
                    save(
                      line
                        ? cart.lines.map((l) =>
                            l === line
                              ? { sku: l.sku, quantity: l.quantity + 1 }
                              : l,
                          )
                        : [...cart.lines, { sku: p.product_id, quantity: 1 }],
                    );
                    if (!p.available) expand(p.product_id);
                  }}
                >
                  <Plus size={16} />
                </button>
              </article>
            );
          })}
        </div>
        {!matching.length && <p>No matching products.</p>}
      </Panel>
      <Panel title="Your basket" aside={<ShoppingBasket size={19} />}>
        <fieldset disabled={busy}>
          {cart.lines.map((l) => {
            const p = products.get(l.sku)!;
            return (
              <div className="line" key={l.sku}>
                <div className="between">
                  <b>{p.name}</b>
                  <button
                    className="icon"
                    aria-label={"Remove " + p.name}
                    onClick={() => save(cart.lines.filter((v) => v !== l))}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
                <label>
                  Quantity{" "}
                  <input
                    type="number"
                    min={1}
                    max={50}
                    value={l.quantity}
                    onChange={(e) => {
                      const n = Number(e.target.value);
                      if (Number.isInteger(n) && n >= 1 && n <= 50)
                        save(
                          cart.lines.map((v) =>
                            v === l ? { sku: l.sku, quantity: n } : v,
                          ),
                        );
                    }}
                  />
                </label>
                {l.offer ? (
                  <p>
                    Accepted · {l.offer.units_needed} × {l.offer.name}{" "}
                    <button
                      onClick={() =>
                        save(
                          cart.lines.map((v) =>
                            v === l ? { sku: l.sku, quantity: l.quantity } : v,
                          ),
                        )
                      }
                    >
                      Undo
                    </button>
                  </p>
                ) : (
                  <button
                    onClick={() => expand(expanded === l.sku ? "" : l.sku)}
                  >
                    View substitutes
                  </button>
                )}
                {expanded === l.sku && !l.offer && (
                  <Alternatives
                    key={l.sku + l.quantity}
                    line={l}
                    revision={revision}
                    accept={(o) => {
                      save(
                        cart.lines.map((v) =>
                          v === l ? { ...v, offer: o } : v,
                        ),
                      );
                      expand("");
                    }}
                  />
                )}
                {!l.offer && p.available < l.quantity && (
                  <p>
                    Insufficient stock. Reduce quantity or accept an
                    alternative.
                  </p>
                )}
              </div>
            );
          })}
          {!cart.lines.length ? (
            <p className="state">Your basket is empty.</p>
          ) : (
            <>
              <div className="between">
                <b>Total</b>
                <strong>
                  {money(
                    cart.lines.reduce(
                      (sum, l) =>
                        sum +
                        (l.offer?.total_price ??
                          products.get(l.sku)!.price * l.quantity),
                      0,
                    ),
                  )}
                </strong>
              </div>
              <button
                className="primary checkout"
                disabled={
                  busy ||
                  cart.lines.some(
                    (l) =>
                      !l.offer && products.get(l.sku)!.available < l.quantity,
                  )
                }
                onClick={checkout}
              >
                {busy ? "Placing order…" : "Place order"}
              </button>
            </>
          )}
        </fieldset>
        {message && (
          <p role="status" className="notice">
            {message}
          </p>
        )}
      </Panel>
      </div>
    </>
  );
}
