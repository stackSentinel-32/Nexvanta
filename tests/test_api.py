from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src import api, database


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        yield client


def payload(*lines):
    return {"request_id": str(uuid4()), "lines": lines}


def test_reads_and_preview(client):
    for path in ("health","overview","products","inventory","orders","forecasts","risks",
                 "basket/associations/24852","evaluation","evaluation/comprehensive"):
        assert client.get("/api/" + path).status_code == 200, path
    before = client.get("/api/inventory").json()
    for pol in ("joint", "greedy", "v2"):
        plan = client.post("/api/optimization", json={"budget": 10, "policy": pol}).json()
        assert plan["preview"] and plan["solver_status"] and plan["procurement_spend"] <= 10
        assert not plan["constraint_violations"]
    assert before == client.get("/api/inventory").json()
    assert client.post("/api/optimization", json={"acceptance": 2}).status_code == 422


def test_atomic_failure_and_validation(client):
    before = client.get("/api/products").json()
    item = next(p for p in before if p["available"] > 0)
    line = dict(sku=item["product_id"], quantity=1)
    for bad, status in [(dict(sku="SYN_999",quantity=1),404), (dict(line,quantity=0),422),
                        (dict(line,sku="SYN_999",accepted_substitute="bad"),422)]:
        assert client.post("/api/orders", json=payload(line,bad)).status_code == status
    assert client.get("/api/products").json() == before


def test_explicit_pack_and_retry(client):
    products = client.get("/api/products").json()
    p = next(p for p in products if p["quantity"] == 1000)
    offers = client.get("/api/recommendations/"+p["product_id"]).json()
    offer = next(o for o in offers if o["units_needed"] > 1)
    sku = offer["product_id"]
    before = next(s["available"] for s in products if s["product_id"] == sku)
    line = dict(sku=p["product_id"],quantity=1,accepted_substitute=sku)
    body = payload(line)
    assert client.post("/api/orders",json=body).json()["fulfilled_total_value"] == offer["total_price"]
    assert client.post("/api/orders",json=body).status_code == 201
    after = {s["product_id"]:s["available"] for s in client.get("/api/products").json()}
    assert after[sku] == before - offer["units_needed"] and after[line["sku"]] == p["available"]
    incompatible = next(s for s in products if s["product_type"] != p["product_type"])
    assert client.post("/api/orders",json=payload(dict(line,accepted_substitute=incompatible["product_id"]))).status_code == 409


def test_competing_orders_never_oversell(client):
    item = next(p for p in client.get("/api/products").json() if 0 < p["available"] <= 50)
    def buy(_):
        return client.post("/api/orders",json=payload(dict(sku=item["product_id"],quantity=item["available"]))).status_code
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(buy, range(2))) == [201,409]


def test_advance_and_reset_preserve_seed_and_results(client, tmp_path):
    results = api.ROOT / "artifacts/evaluation/quick/summary.json"
    originals = {path: path.read_bytes() for path in (api.SOURCE, results)}
    stock = client.get("/api/inventory").json()
    assert client.post("/api/demo/advance", json={"hours": 25}).status_code == 422
    advance = client.post("/api/demo/advance", json={"hours": 12}).json()
    assert advance["simulation_hour"] == 60 and advance["received"] > 0
    assert client.get("/api/risks").json()["as_of_hour"] == 60
    assert client.get("/api/inventory").json() != stock
    conn = database.get_connection(tmp_path / "console.sqlite")
    try:
        assert database.verify_inventory_conservation(conn)["conserved"]
    finally:
        conn.close()
    item = next(row for row in stock if row["available"] > 0)
    assert client.post("/api/orders", json=payload(dict(sku=item["sku"], quantity=1))).json()["sim_time"] == 60
    assert client.post("/api/demo/reset").json()["simulation_hour"] == 48
    assert client.get("/api/inventory").json() == stock
    assert client.get("/api/risks").json()["as_of_hour"] == 48
    assert all(path.read_bytes() == original for path, original in originals.items())


def test_missing_seed_keeps_reset_available(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "SOURCE", tmp_path / "absent.sqlite")
    with TestClient(create_app(tmp_path)) as client:
        assert client.get("/api/health").status_code == 503
        assert client.post("/api/demo/reset").status_code == 503
    assert not (tmp_path / "console.sqlite").exists()


def test_public_demo_restrictions_and_rate_limits(tmp_path):
    with TestClient(create_app(tmp_path, public_demo=True)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["public_demo"] is True
        assert client.post("/api/demo/reset").status_code == 403
        assert client.post("/api/demo/advance", json={"hours": 12}).status_code == 403

        before_inv = client.get("/api/inventory").json()
        item = next(row for row in before_inv if row["available"] >= 2)
        assert client.post("/api/orders", json=payload(dict(sku=item["sku"], quantity=11))).status_code == 422
        ok = client.post("/api/orders", json=payload(dict(sku=item["sku"], quantity=1)))
        assert ok.status_code == 201
        assert client.get("/api/inventory").json() == before_inv

        for _ in range(12):
            assert client.post("/api/optimization", json={"budget": 10, "time_limit": 3}).status_code == 200
        assert client.post("/api/optimization", json={"budget": 10, "time_limit": 1}).status_code == 429


def test_spa_serving_does_not_intercept_api(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>StockRescue SPA</body></html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setenv("STOCKRESCUE_FRONTEND_DIR", str(dist))
    with TestClient(create_app(tmp_path / "db")) as client:
        assert "StockRescue SPA" in client.get("/").text
        assert "StockRescue SPA" in client.get("/risk-intelligence").text
        assert client.get("/assets/app.js").status_code == 200
        api_404 = client.get("/api/nonexistent")
        assert api_404.status_code == 404
        assert "StockRescue SPA" not in api_404.text
