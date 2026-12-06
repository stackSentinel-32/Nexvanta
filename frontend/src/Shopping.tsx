import { useEffect, useState } from "react";
import {
  MessageSquare,
  Plus,
  Search,
  Send,
  ShoppingBasket,
  Trash2,
  X,
} from "lucide-react";
import { api, money, signedMoney, useData, type AssistantStatus, type Product } from "./api";
import { Badge, Panel, State } from "./ui";

type Offer = {
  product_id: string;
  name: string;
  units_needed: number;
  total_price: number;
  available?: number;
  explanation?: string;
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
  originalProduct,
  accept,
  revision,
}: {
  line: Line;
  originalProduct: Product;
  accept: (o: Offer) => void;
  revision: number;
}) {
  const { data, error } = useData<Offer[]>(
    "recommendations/" + line.sku + "?quantity=" + line.quantity,
    revision,
  );
  if (!data) return <State error={error} />;
  const origTotal = originalProduct.price * line.quantity;

  return (
    <div className="sub-compare">
      <div className="product-meta">
        Original item: <strong style={{ color: "var(--text)" }}>{originalProduct.name}</strong> ({line.quantity} ×{" "}
        {originalProduct.quantity} units · {money(origTotal)})
      </div>
      {data.length ? (
        data.map((o) => {
          const diff = o.total_price - origTotal;
          return (
            <div className="sub-option" key={o.product_id}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <strong style={{ fontSize: 12.5 }}>{o.name}</strong>
                <Badge tone="info">{o.units_needed} pack(s)</Badge>
              </div>
              <div className="product-meta tnum">
                Total: <strong style={{ color: "var(--text)" }}>{money(o.total_price)}</strong> (
                <span className={diff <= 0 ? "pos-val" : undefined}>{signedMoney(diff)}</span> vs original)
                {o.available !== undefined ? ` · ${o.available} avail` : ""}
              </div>
              {o.explanation && <small className="product-meta">{o.explanation}</small>}
              <button className="primary" onClick={() => accept(o)}>
                Accept replacement
              </button>
            </div>
          );
        })
      ) : (
        <small className="product-meta">No compatible in-stock replacement found.</small>
      )}
    </div>
  );
}

export function Shopping({
  revision,
  aiStatus,
  changed,
}: {
  revision: number;
  aiStatus?: AssistantStatus;
  changed: () => void;
}) {
  const { data, error } = useData<Product[]>("products", revision);
  const [search, setSearch] = useState("");
  const [catFilter, setCatFilter] = useState("all");
  const [cardQty, setCardQty] = useState<Record<string, number>>({});
  const [expanded, setExpanded] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  const [assistantOpen, setAssistantOpen] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [asking, setAsking] = useState(false);
  const [reply, setReply] = useState<CustomerAssistantReply>();
  const [askError, setAskError] = useState("");

  const [cart, setCart] = useState<Cart>(() => {
    try {
      return JSON.parse(sessionStorage.getItem("stockrescue-basket") || "null") || empty();
    } catch {
      return empty();
    }
  });

  useEffect(() => {
    window.scrollTo({ top: 0, left: 0 });
  }, [catFilter]);

  function save(lines: Line[]) {
    const next = { ...empty(), lines };
    sessionStorage.setItem("stockrescue-basket", JSON.stringify(next));
    setCart(next);
    setMessage("");
  }

  if (!data) return <State error={error} />;

  const products = new Map(data.map((p) => [p.product_id, p]));
  const categories = ["all", ...Array.from(new Set(data.map((p) => p.category))).sort()];
  const matching = data.filter((p) => {
    if (catFilter !== "all" && p.category !== catFilter) return false;
    const q = search.trim().toLowerCase();
    if (!q) return true;
    return (p.name + " " + p.product_id + " " + p.category + " " + p.brand).toLowerCase().includes(q);
  });

  const orderTotal = cart.lines.reduce((sum, l) => {
    const p = products.get(l.sku);
    return sum + (l.offer?.total_price ?? (p ? p.price * l.quantity : 0));
  }, 0);

  async function checkout() {
    setBusy(true);
    setMessage("");
    try {
      const receipt = await api<{ order_id: string; fulfilled_total_value: number }>("orders", {
        request_id: cart.id,
        lines: cart.lines.map((l) => ({
          sku: l.sku,
          quantity: l.quantity,
          accepted_substitute: l.offer?.product_id,
        })),
      });
      save([]);
      setMessage(
        `Order confirmed · ${money(receipt.fulfilled_total_value)} · Receipt ${receipt.order_id.slice(0, 12)}`,
      );
      changed();
    } catch (e) {
      setMessage(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }

  async function askCustomerAssistant(text: string) {
    if (!text.trim() || asking) return;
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
        ? cart.lines.map((l) => (l.sku === sku ? { sku, quantity: clamped, offer } : l))
        : [...cart.lines, { sku, quantity: clamped, offer }],
    );
  }

  const basketPanel = (
    <Panel
      title="Basket & checkout"
      subtitle={`${cart.lines.length} item line(s)`}
      aside={
        <span className="status-item tnum" style={{ color: "var(--muted)", fontSize: 12 }}>
          <ShoppingBasket size={14} /> {money(orderTotal)}
        </span>
      }
      className="basket-panel"
    >
      <fieldset disabled={busy} style={{ border: 0, margin: 0, padding: 0 }}>
        {cart.lines.map((l) => {
          const p = products.get(l.sku);
          if (!p) return null;
          return (
            <div className="basket-line" key={l.sku}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 600, fontSize: 13 }}>{p.name}</div>
                  <div className="product-meta">
                    Pack: {p.quantity} units · {money(p.price)}/pack
                  </div>
                </div>
                <button
                  className="ghost"
                  aria-label={"Remove " + p.name}
                  onClick={() => save(cart.lines.filter((v) => v !== l))}
                  style={{ padding: 5 }}
                >
                  <Trash2 size={14} />
                </button>
              </div>

              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--muted)" }}>
                  Qty
                  <input
                    type="number"
                    min={1}
                    max={50}
                    aria-label={`Basket quantity for ${p.name}`}
                    value={l.quantity}
                    style={{ width: 60, padding: "4px 6px" }}
                    onChange={(e) => {
                      const n = Number(e.target.value);
                      if (Number.isInteger(n) && n >= 1 && n <= 50)
                        save(cart.lines.map((v) => (v === l ? { sku: l.sku, quantity: n } : v)));
                    }}
                  />
                </label>
                <strong className="tnum" style={{ fontSize: 13.5 }}>
                  {money(l.offer?.total_price ?? p.price * l.quantity)}
                </strong>
              </div>

              {l.offer ? (
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <Badge tone="brand">
                    Replacement accepted: {l.offer.units_needed} × {l.offer.name}
                  </Badge>
                  <button
                    className="quick-btn"
                    onClick={() =>
                      save(cart.lines.map((v) => (v === l ? { sku: l.sku, quantity: l.quantity } : v)))
                    }
                  >
                    Undo
                  </button>
                </div>
              ) : (
                <button onClick={() => setExpanded(expanded === l.sku ? "" : l.sku)}>
                  {expanded === l.sku ? "Hide substitutes" : "Compare substitutes"}
                </button>
              )}

              {expanded === l.sku && !l.offer && (
                <Alternatives
                  key={l.sku + l.quantity}
                  line={l}
                  originalProduct={p}
                  revision={revision}
                  accept={(o) => {
                    save(cart.lines.map((v) => (v === l ? { ...v, offer: o } : v)));
                    setExpanded("");
                  }}
                />
              )}

              {!l.offer && p.available < l.quantity && (
                <Badge tone="critical">
                  Only {p.available} avail — accept substitute or lower qty
                </Badge>
              )}
            </div>
          );
        })}

        {!cart.lines.length ? (
          <p className="state">Your basket is empty. Add products from the catalog to begin checkout.</p>
        ) : (
          <div className="form-stack" style={{ marginTop: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="product-meta">Order total</span>
              <strong className="tnum" style={{ fontSize: 17 }}>
                {money(orderTotal)}
              </strong>
            </div>
            <button
              className="primary"
              style={{ width: "100%" }}
              disabled={
                busy ||
                cart.lines.some((l) => {
                  const p = products.get(l.sku);
                  return !l.offer && (!p || p.available < l.quantity);
                })
              }
              onClick={checkout}
            >
              {busy ? "Placing order…" : "Place order"}
            </button>
          </div>
        )}
      </fieldset>
      {message && (
        <div className="notice-bar" role="status" style={{ marginTop: 12, marginBottom: 0 }}>
          {message}
        </div>
      )}
    </Panel>
  );

  return (
    <>
      <div className="store-bar">
        <nav className="store-cats" aria-label="Product categories">
          {categories.map((cat) => (
            <button
              key={cat}
              type="button"
              className={catFilter === cat ? "active" : ""}
              onClick={() => setCatFilter(cat)}
            >
              {cat === "all" ? "All items" : cat}
            </button>
          ))}
        </nav>

        <div className="topbar-right">
          <div className="search-box" style={{ minWidth: 220 }}>
            <Search size={14} />
            <input
              aria-label="Search products"
              placeholder="Search items, brand, SKU…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>
          <button
            className={assistantOpen ? "primary" : ""}
            onClick={() => setAssistantOpen((o) => !o)}
          >
            <MessageSquare size={14} /> Shopping Assistant
          </button>
        </div>
      </div>

      <div className="workspace-body">
        <main className="page-container">
          <div className="page-header">
            <div>
              <p className="breadcrumb">Storefront / Synthetic Grocery Catalog</p>
              <h1>Store Catalog</h1>
              <p className="page-desc">
                {matching.length} synthetic SKUs available for local dispatch · explicit substitute confirmation before checkout.
              </p>
            </div>
          </div>

          <div className="shop-layout">
            <div>
              {matching.length ? (
                <div className="product-grid">
                  {matching.map((p) => {
                    const qty = cardQty[p.product_id] ?? 1;
                    const oos = p.available <= 0;
                    return (
                      <article className="product-card" key={p.product_id}>
                        <div className="product-card-top">
                          <span className="sku-code" style={{ color: "var(--muted)", fontSize: 11 }}>
                            {p.product_id} · {p.category}
                          </span>
                          <Badge tone={oos ? "critical" : p.available <= 5 ? "warn" : "brand"}>
                            {oos ? "Out of stock" : `${p.available} avail`}
                          </Badge>
                        </div>

                        <div>
                          <h3>{p.name}</h3>
                          <div className="product-meta" style={{ marginTop: 3 }}>
                            {p.brand} · Pack size: <strong style={{ color: "var(--text)" }}>{p.quantity}</strong>
                          </div>
                          {p.dietary_tags && p.dietary_tags.length > 0 && (
                            <div className="product-meta" style={{ marginTop: 2 }}>
                              {p.dietary_tags.join(" · ")}
                            </div>
                          )}
                        </div>

                        <div className="product-price-row">
                          <strong>{money(p.price)}</strong>
                          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                            <input
                              type="number"
                              min={1}
                              max={50}
                              aria-label={`Quantity for ${p.name}`}
                              value={qty}
                              style={{ width: 52, padding: "5px 6px" }}
                              onChange={(e) => {
                                const v = Math.min(50, Math.max(1, Number(e.target.value) || 1));
                                setCardQty({ ...cardQty, [p.product_id]: v });
                              }}
                            />
                            <button
                              className={oos ? "" : "primary"}
                              disabled={busy}
                              aria-label={oos ? `Compare substitutes for ${p.name}` : `Add ${p.name}`}
                              onClick={() => {
                                const existing = cart.lines.find((l) => l.sku === p.product_id);
                                const nextQty = existing ? Math.min(50, existing.quantity + qty) : qty;
                                save(
                                  existing
                                    ? cart.lines.map((l) =>
                                        l.sku === p.product_id ? { sku: l.sku, quantity: nextQty } : l,
                                      )
                                    : [...cart.lines, { sku: p.product_id, quantity: nextQty }],
                                );
                                if (oos) setExpanded(p.product_id);
                              }}
                            >
                              <Plus size={13} /> {oos ? "Substitute" : "Add"}
                            </button>
                          </div>
                        </div>
                      </article>
                    );
                  })}
                </div>
              ) : (
                <Panel title="Catalog search">
                  <p className="state">No products match your search or category filter.</p>
                </Panel>
              )}
            </div>

            <div>{basketPanel}</div>
          </div>
        </main>

        {assistantOpen && (
          <aside className="assistant-drawer" aria-label="Shopping Assistant">
            <div className="drawer-head">
              <div>
                <strong style={{ fontSize: 13 }}>Shopping Assistant</strong>
                <div style={{ fontSize: 11.5, color: "var(--muted)" }}>
                  {aiStatus?.enabled && aiStatus?.model_available
                    ? `Read-only · Gemini (${aiStatus.model})`
                    : `Read-only · Fallback (${aiStatus?.reason || "disabled"})`}
                </div>
              </div>
              <button
                className="ghost"
                onClick={() => setAssistantOpen(false)}
                aria-label="Close shopping assistant"
                style={{ padding: 5 }}
              >
                <X size={15} />
              </button>
            </div>

            <div className="drawer-body">
              <div className="quick-actions">
                {[
                  "2 packs of vegan bread under $8",
                  "1 organic yogurt",
                  "vegan eggs under $6",
                ].map((ex) => (
                  <button
                    type="button"
                    className="quick-btn"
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

              {!reply && !askError && (
                <p className="product-meta">
                  Describe product type, quantity, budget, and dietary constraints. Recommendations require your explicit basket confirmation.
                </p>
              )}

              {askError && <p className="state-error">{askError}</p>}

              {reply && (
                <div className="form-stack">
                  <div className="msg-entry msg-assistant">
                    <div className="msg-role">
                      <span>Recommendation</span>
                      <span>
                        {reply.mode === "gemini" ? `Gemini · ${reply.model || "active"}` : "Fallback"}
                      </span>
                    </div>
                    <p>{reply.message}</p>
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                      {reply.intent.product_type && <Badge>type: {reply.intent.product_type}</Badge>}
                      <Badge>qty: {reply.intent.quantity}</Badge>
                      {reply.intent.max_budget !== null && (
                        <Badge>budget: {money(reply.intent.max_budget)}</Badge>
                      )}
                      {reply.intent.dietary_tags.map((t) => (
                        <Badge key={t} tone="info">
                          {t}
                        </Badge>
                      ))}
                    </div>
                  </div>

                  {reply.action_notice && <div className="notice-bar">{reply.action_notice}</div>}

                  {reply.primary_matches.map((m) => (
                    <div className="sub-option" key={m.product_id}>
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                        <strong style={{ fontSize: 12.5 }}>{m.name}</strong>
                        <Badge tone={m.in_stock_for_request ? "brand" : "warn"}>
                          {m.available} avail
                        </Badge>
                      </div>
                      <small className="product-meta tnum">
                        {m.product_id} · {money(m.unit_price)}/pack · Total: {money(m.total_price)}
                      </small>
                      <button
                        className="primary"
                        disabled={!m.in_stock_for_request || busy}
                        onClick={() => addFromAssistant(m.product_id, m.requested_units)}
                      >
                        {m.in_stock_for_request ? "Add to basket" : "Insufficient stock"}
                      </button>
                    </div>
                  ))}

                  {reply.substitutes.map((s) => (
                    <div className="sub-option" key={s.product_id}>
                      <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                        <strong style={{ fontSize: 12.5 }}>Substitute: {s.name}</strong>
                        <Badge tone="info">{s.units_needed} pack(s)</Badge>
                      </div>
                      <small className="product-meta">{s.reason}</small>
                      <button
                        className="primary"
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

                  <small className="product-meta">{reply.approval_note}</small>
                </div>
              )}
            </div>

            <form
              className="drawer-foot"
              onSubmit={(e) => {
                e.preventDefault();
                askCustomerAssistant(prompt);
              }}
            >
              <input
                aria-label="Ask shopping assistant"
                placeholder="e.g., 2 packs vegan bread under $8…"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                disabled={asking}
              />
              <button
                className="primary"
                disabled={asking || !prompt.trim()}
                aria-label="Find options"
              >
                <Send size={13} />
              </button>
            </form>
          </aside>
        )}
      </div>
    </>
  );
}
