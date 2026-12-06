"""Local synthetic operations console. All mutations target the demo copy."""
import json
import os
import sqlite3
from collections import deque
from contextlib import asynccontextmanager, closing, contextmanager
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore, Lock
from tempfile import TemporaryDirectory
import time
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src import assistant, basket, database as db, optimization, risk
from src.recommendation import recommend_substitutes
from src.simulator import build_catalog_similarity_fn

ROOT = Path(__file__).resolve().parents[1]
STORE = "STORE_01"
HOUR = 48
MAX_HOUR = HOUR + 14 * 24
SOURCE = ROOT / "dataset/synthetic/dark_store_1s_2d_seed42.sqlite"
Sku = Annotated[str, Field(pattern=r"^SYN_[0-9]{3}$")]
Units = Annotated[int, Field(strict=True, ge=1, le=50)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Line(Input):
    sku: Sku
    quantity: Units
    accepted_substitute: Sku | None = None


class Checkout(Input):
    request_id: UUID
    lines: list[Line] = Field(min_length=1, max_length=30)


class Planning(Input):
    budget: float = Field(default=60, ge=0, le=1000)
    acceptance: float = Field(default=0.65, ge=0, le=1)
    lead_hours: int = Field(default=12, ge=1, le=24)
    time_limit: float = Field(default=1, gt=0, le=3)
    policy: Literal["joint", "greedy", "v2"] = "joint"


class Advance(Input):
    hours: Annotated[int, Field(strict=True, ge=1, le=24)]


class AssistantQuery(Input):
    query: str = Field(min_length=1, max_length=500)


class _RateLimiter:
    """Thread-safe sliding-window rate limiter for public demo endpoints."""

    def __init__(self, max_calls: int, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._hits: deque[float] = deque()
        self._lock = Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._hits and now - self._hits[0] >= self.window_seconds:
                self._hits.popleft()
            if len(self._hits) >= self.max_calls:
                return False
            self._hits.append(now)
            return True


def create_app(directory: Path | None = None, public_demo: bool | None = None):
    path = (directory or Path(os.getenv("STOCKRESCUE_DEMO_DIR", ROOT / "artifacts/demo"))) / "console.sqlite"
    is_public = (
        public_demo
        if public_demo is not None
        else os.getenv("STOCKRESCUE_PUBLIC_DEMO", "").strip().lower() in ("1", "true", "yes")
    )
    risk_cache = {}
    demo_lock = Lock()
    solver_sem = BoundedSemaphore(1)
    order_limiter = _RateLimiter(max_calls=12, window_seconds=60.0)
    opt_limiter = _RateLimiter(max_calls=12, window_seconds=60.0)

    def initialize():
        if not SOURCE.is_file():
            raise HTTPException(503, "Demo seed missing. Generate it with python -m src.simulator smoke, then reset.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            draft = Path(temp) / "console.sqlite"
            with closing(db.get_connection(draft)) as target, closing(
                sqlite3.connect(SOURCE.as_uri() + "?mode=ro", uri=True)
            ) as source:
                source.backup(target)
                prepare(target)
            draft.replace(path)
        risk_cache.clear()

    def prepare(conn):
        with conn:
            conn.execute("CREATE TABLE IF NOT EXISTS demo_clock (hour INTEGER NOT NULL)")
            conn.execute("INSERT INTO demo_clock SELECT ? WHERE NOT EXISTS (SELECT 1 FROM demo_clock)", (HOUR,))
            db.expire_batches(conn, STORE, clock(conn))
        catalog, subs = risk._build_catalog_and_substitutes(conn)
        similarity = build_catalog_similarity_fn(catalog)
        app.state.catalog = {p["product_id"]: p for p in catalog}
        app.state.subs = subs
        app.state.similarity = similarity

    def clock(conn):
        return conn.execute("SELECT hour FROM demo_clock").fetchone()[0]

    @contextmanager
    def session(write=False):
        with demo_lock:
            if not path.is_file():
                raise HTTPException(503, "Demo database unavailable. Restore the seed snapshot and reset the demo.")
            with closing(db.get_connection(path)) as conn, conn:
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield conn

    @asynccontextmanager
    async def lifespan(app):
        if path.is_symlink() or (path.exists() and path.stat().st_nlink > 1):
            raise RuntimeError("The demo database must be a separate file")
        if path.is_file():
            with closing(db.get_connection(path)) as conn:
                prepare(conn)
        elif SOURCE.is_file():
            initialize()
        yield

    app = FastAPI(title="StockRescue synthetic store", lifespan=lifespan)

    def product(sku):
        if sku not in app.state.catalog:
            raise HTTPException(404, "Unknown synthetic SKU")
        return app.state.catalog[sku]

    def recommendations(conn, sku, units):
        return recommend_substitutes(product(sku), list(app.state.catalog.values()),
                                     db.get_available_inventory(conn, STORE),
                                     {"requested_units": units, "allow_multipack": True},
                                     similarity_fn=app.state.similarity, top_k=10)

    def scores(conn, acceptance):
        revision = conn.execute("SELECT MAX(event_id) FROM inventory_events").fetchone()[0]
        now = clock(conn)
        key = (revision, now, acceptance)
        if key not in risk_cache:
            result = risk.predict_cascading_risk(conn, STORE, now, n_scenarios=8,
                        substitute_acceptance_prob=acceptance, substitute_map=app.state.subs)
            if len(risk_cache) >= 4:
                risk_cache.clear()
            risk_cache[key] = result
        return risk_cache[key]

    @app.get("/api/health")
    def health():
        with session() as conn:
            now = clock(conn)
        return dict(
            status="online",
            environment="Synthetic",
            store=STORE,
            simulation_hour=now,
            public_demo=is_public,
        )

    @app.post("/api/demo/reset")
    def reset():
        if is_public:
            raise HTTPException(403, "Demo reset is disabled in public demo mode.")
        with demo_lock:
            initialize()
        return dict(simulation_hour=HOUR)

    @app.post("/api/demo/advance")
    def advance(body: Advance):
        if is_public:
            raise HTTPException(403, "Demo time advance is disabled in public demo mode.")
        with session(True) as conn:
            now = clock(conn)
            target = now + body.hours
            if target > MAX_HOUR:
                raise HTTPException(422, f"Demo clock caps at hour {MAX_HOUR}. Reset to start over.")
            arrivals = conn.execute("""SELECT replenishment_id, expected_arrival FROM replenishments
                WHERE store_id=? AND status='ordered' AND expected_arrival<=?
                ORDER BY expected_arrival, replenishment_id""", (STORE, target)).fetchall()
            received = expired = 0
            for arrival in arrivals:
                event_hour = max(now, arrival["expected_arrival"])
                expired += db.expire_batches(conn, STORE, event_hour, manage_transaction=False)[0]
                received += db.receive_replenishment(conn, arrival["replenishment_id"], event_hour,
                                                     manage_transaction=False)
            expired += db.expire_batches(conn, STORE, target, manage_transaction=False)[0]
            conn.execute("UPDATE demo_clock SET hour=?", (target,))
        return dict(simulation_hour=target, received=received, expired=expired)

    @app.get("/api/products")
    def products():
        with session() as conn:
            stock = db.get_available_inventory(conn, STORE)
        return [dict(p, available=stock.get(s, 0)) for s, p in app.state.catalog.items()]

    @app.get("/api/inventory")
    def inventory():
        with session() as conn:
            available = db.get_available_inventory(conn, STORE)
            levels = db.get_on_hand_and_on_order(conn, STORE)
        return [dict(sku=s, name=p["name"], reorder_point=p["reorder_point"],
                     available=available.get(s, 0), on_hand=levels.get(s, (0, 0))[0],
                     on_order=levels.get(s, (0, 0))[1]) for s, p in app.state.catalog.items()]

    @app.get("/api/overview")
    def overview():
        with session() as conn:
            now = clock(conn)
            totals = dict(conn.execute("""SELECT COUNT(*) orders, SUM(status='completed') completed,
                ROUND(SUM(fulfilled_total_value),2) revenue FROM orders WHERE store_id=?""",(STORE,)).fetchone())
            hourly = conn.execute("""SELECT CAST(sim_time AS INTEGER) hour, SUM(requested_qty) requested,
                SUM(requested_qty-unmet_qty) served FROM orders JOIN order_items USING(order_id)
                WHERE store_id=? GROUP BY 1 ORDER BY 1""",(STORE,)).fetchall()
            stock = db.get_available_inventory(conn, STORE)
        return dict(**totals, available=sum(stock.values()), skus=len(app.state.catalog), simulation_hour=now,
                    hourly=[dict(r) for r in hourly])

    @app.get("/api/orders")
    def orders(limit: int = Query(20, ge=1, le=100)):
        with session() as conn:
            return [dict(r) for r in conn.execute("""SELECT * FROM orders WHERE store_id=?
                        ORDER BY sim_time DESC,rowid DESC LIMIT ?""", (STORE, limit))]

    @app.get("/api/recommendations/{sku}")
    def recommend(sku: Sku, quantity: int = Query(1, ge=1, le=50)):
        with session() as conn:
            return recommendations(conn, sku, quantity)

    @app.post("/api/orders", status_code=201)
    def checkout(body: Checkout):
        if is_public:
            if not order_limiter.allow():
                raise HTTPException(429, "Order rate limit exceeded in public demo mode. Please retry shortly.")
            if len(body.lines) > 10 or any(line.quantity > 10 for line in body.lines):
                raise HTTPException(422, "Public demo orders are limited to 10 lines and 10 units per item.")
        oid = str(body.request_id)
        if len({line.sku for line in body.lines}) != len(body.lines):
            raise HTTPException(422, "Combine duplicate SKUs in one line")
        with session(True) as conn:
            now = clock(conn)
            prior = conn.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone()
            if prior:
                saved = sorted(tuple(r) for r in conn.execute("""SELECT requested_sku_id, requested_qty,
                    fulfilled_sku_id FROM order_items WHERE order_id=?""",(oid,)))
                if saved != sorted((l.sku,l.quantity,l.accepted_substitute or l.sku) for l in body.lines):
                    raise HTTPException(409, "Request ID already used for another basket")
                return dict(prior)
            items, allocations = [], []
            requested = total = 0.0
            for line in body.lines:
                original = product(line.sku)
                supplied = original
                units = line.quantity
                if line.accepted_substitute is not None:
                    offers = recommendations(conn, line.sku, units)
                    offer = next((o for o in offers if o["product_id"] == line.accepted_substitute), None)
                    if offer is None:
                        raise HTTPException(409, "Accepted substitute is incompatible or unavailable")
                    supplied = product(line.accepted_substitute)
                    units = offer["units_needed"]
                sku = supplied["product_id"]
                try:
                    allocations.append((sku, db.reserve_stock(conn, STORE, sku, units, now)))
                except ValueError as exc:
                    raise HTTPException(409, str(exc)) from exc
                requested += line.quantity * original["price"]
                total += units * supplied["price"]
                items.append(dict(requested_sku_id=line.sku, fulfilled_sku_id=sku, requested_qty=line.quantity,
                                  fulfilled_qty=units, unmet_qty=0, is_substituted=int(line.sku != sku),
                                  unit_price=supplied["price"], unit_cost=supplied["cost"],
                                  outcome="substituted" if line.accepted_substitute else "fulfilled"))
            order = dict(order_id=oid, store_id=STORE, sim_time=now, status="completed",
                         requested_total_value=round(requested,2), fulfilled_total_value=round(total,2))
            db.finalize_order_atomically(conn, order, items, allocations, commit=not is_public)
            if is_public:
                conn.rollback()
            return order

    @app.get("/api/forecasts")
    def forecasts():
        with session() as conn:
            now = clock(conn)
            history = risk.extract_hourly_requested_demand(conn, STORE, now)
        means = risk.forecast_hourly_demand(history, now, 24)
        return {sku: values.tolist() for sku, values in means.items()}

    @lru_cache(maxsize=1)
    def graph():
        return basket.load_association_graph()[0]

    @app.get("/api/basket/associations/{product_id}")
    def associations(product_id: int):
        try:
            rows = basket.get_associated_products(graph(), product_id)
        except FileNotFoundError as exc:
            raise HTTPException(503, "Basket benchmark artifacts unavailable") from exc
        return dict(source="Instacart benchmark", associations=rows.to_dict("records"))

    @app.get("/api/risks")
    def risks():
        with session() as conn:
            return scores(conn, 0.65)

    @app.post("/api/optimization")
    def preview(body: Planning):
        if is_public and not opt_limiter.allow():
            raise HTTPException(429, "Optimization rate limit exceeded in public demo mode. Please retry shortly.")
        if not solver_sem.acquire(timeout=0.1):
            raise HTTPException(429, "Solver is busy handling another request. Please retry shortly.")
        try:
            effective_limit = min(body.time_limit, 1.0) if is_public else body.time_limit
            with session() as conn:
                problem = optimization.build_problem(
                    conn,
                    STORE,
                    clock(conn),
                    scores(conn, body.acceptance)["sku_risks"],
                    app.state.subs,
                    budget=body.budget,
                    lead_hours=body.lead_hours,
                    acceptance=body.acceptance,
                    basket_context=(body.policy == "v2"),
                )
            return dict(
                preview=True,
                policy=body.policy,
                **optimization.optimize(
                    problem,
                    policy=body.policy,
                    time_limit=effective_limit,
                    service=optimization.ServicePolicy() if body.policy == "v2" else None,
                ),
            )
        finally:
            solver_sem.release()

    @app.get("/api/evaluation")
    def evaluation():
        try:
            return json.loads((ROOT / "artifacts/evaluation/quick/summary.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise HTTPException(503, "Stage 09 quick results unavailable") from exc

    @app.get("/api/evaluation/comprehensive")
    def evaluation_comprehensive():
        try:
            return json.loads((ROOT / "artifacts/evaluation/comprehensive/summary.json").read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise HTTPException(503, "Stage 14 comprehensive results unavailable") from exc

    @app.get("/api/assistant/status")
    def assistant_status():
        return assistant.genai_status()

    @app.post("/api/assistant/customer")
    def assistant_customer(body: AssistantQuery):
        with session(False) as conn:
            conn.execute("PRAGMA query_only = ON")
            return assistant.resolve_customer_request(
                conn,
                STORE,
                body.query,
                app.state.catalog,
                app.state.similarity,
            )

    @app.post("/api/assistant/manager")
    def assistant_manager(body: AssistantQuery):
        with session(False) as conn:
            conn.execute("PRAGMA query_only = ON")
            now = clock(conn)
            return assistant.answer_manager_query(
                conn,
                STORE,
                now,
                body.query,
                app.state.catalog,
                app.state.subs,
                scores,
                ROOT,
            )

    dist_dir = Path(os.getenv("STOCKRESCUE_FRONTEND_DIR", ROOT / "frontend/dist")).resolve()
    if dist_dir.is_dir():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(404, "API route not found")
            candidate = (dist_dir / full_path).resolve()
            if full_path and candidate.is_file() and candidate.is_relative_to(dist_dir):
                return FileResponse(candidate)
            return FileResponse(dist_dir / "index.html")

    return app


app = create_app()
