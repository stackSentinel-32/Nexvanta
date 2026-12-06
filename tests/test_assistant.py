"""Stage 15 validation: Gemini config, secret isolation, retries, rate limits, grounding, and read-only boundaries."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from src import api, assistant
from src.api import create_app


@pytest.fixture
def client(tmp_path: Path):
    with TestClient(create_app(tmp_path)) as c:
        yield c


def test_env_parsing_overrides_disabled_and_missing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "GEMINI_API_KEY='sk-file-key'\n"
        'GEMINI_MODEL="gemini-3.5-flash-lite"\n'
        "GENAI_ENABLED=false\n"
        "GENAI_MAX_CALLS_PER_MINUTE=5\n",
        encoding="utf-8",
    )
    for k in (
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GENAI_ENABLED",
        "GENAI_TIMEOUT_SECONDS",
        "GENAI_MAX_OUTPUT_TOKENS",
        "GENAI_MAX_CALLS_PER_MINUTE",
    ):
        monkeypatch.delenv(k, raising=False)

    cfg = assistant.load_genai_config(env_file)
    assert cfg.has_key is True
    assert cfg.model == "gemini-3.5-flash-lite"
    assert cfg.enabled is False
    assert cfg.max_calls_per_minute == 5

    # Disabled config must raise GenAIError("disabled") without calling client_factory
    called = False

    def fail_factory(*_args):
        nonlocal called
        called = True
        return None

    client_disabled = assistant.GeminiClient(cfg, client_factory=fail_factory)
    with pytest.raises(assistant.GenAIError) as exc_info:
        client_disabled.generate_json("sys", "user", assistant.CustomerIntent)
    assert exc_info.value.kind == "disabled"
    assert called is False

    # os.environ overrides .env file
    monkeypatch.setenv("GENAI_ENABLED", "true")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    cfg_missing = assistant.load_genai_config(env_file)
    assert cfg_missing.enabled is True
    assert cfg_missing.model == "gemini-2.5-flash"
    assert cfg_missing.has_key is False

    client_missing = assistant.GeminiClient(cfg_missing, client_factory=fail_factory)
    with pytest.raises(assistant.GenAIError) as exc_missing:
        client_missing.generate_json("sys", "user", assistant.CustomerIntent)
    assert exc_missing.value.kind == "missing_key"
    assert called is False


def test_secret_isolation_across_config_status_and_api(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-test-SECRET-12345"
    monkeypatch.setenv("GEMINI_API_KEY", secret)
    cfg = assistant.GenAIConfig(api_key=SecretStr(secret), model="gemini-3.5-flash-lite", enabled=True)

    assert secret not in repr(cfg)
    assert secret not in str(cfg)
    assert secret not in cfg.model_dump_json()

    class _FakeErr(RuntimeError):
        code = 403

        def __init__(self) -> None:
            super().__init__(f"Denied for key {secret}")

    class _FakeModels:
        def get(self, **_kwargs):
            raise _FakeErr()

        def generate_content(self, **_kwargs):
            raise _FakeErr()

    fake_client = assistant.GeminiClient(
        cfg,
        client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
    )
    status_payload = fake_client.status()
    assert status_payload["model_available"] is False
    assert secret not in json.dumps(status_payload)

    monkeypatch.setattr(assistant, "get_default_client", lambda: fake_client)

    st_res = client.get("/api/assistant/status").json()
    cu_res = client.post("/api/assistant/customer", json={"query": "2 packs of vegan bread"}).json()
    mg_res = client.post("/api/assistant/manager", json={"query": "Summarize inventory"}).json()
    for payload in (st_res, cu_res, mg_res):
        dumped = json.dumps(payload)
        assert secret not in dumped
        assert "api_key" not in dumped


def test_failure_classification_retries_and_rate_limit(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = assistant.GenAIConfig(
        api_key=SecretStr("sk-dummy"),
        model="gemini-3.5-flash-lite",
        enabled=True,
        max_retries=1,
        max_calls_per_minute=10,
    )

    class _CodeErr(RuntimeError):
        def __init__(self, code: int, msg: str) -> None:
            self.code = code
            super().__init__(msg)

    # 1. 429 -> quota after 1 call (no retry)
    calls_429 = 0

    class _Models429:
        def generate_content(self, **_kw):
            nonlocal calls_429
            calls_429 += 1
            raise _CodeErr(429, "RESOURCE_EXHAUSTED")

    c_429 = assistant.GeminiClient(cfg, client_factory=lambda _k, _t: SimpleNamespace(models=_Models429()))
    with pytest.raises(assistant.GenAIError) as e429:
        c_429.generate_json("s", "u", assistant.CustomerIntent)
    assert e429.value.kind == "quota"
    assert calls_429 == 1

    # 2. 503 then success -> 2 calls and succeeds
    calls_retry = 0

    class _ModelsRetryOk:
        def generate_content(self, **_kw):
            nonlocal calls_retry
            calls_retry += 1
            if calls_retry == 1:
                raise _CodeErr(503, "Service unavailable")
            return SimpleNamespace(text='{"product_type": "bread", "quantity": 2}')

    c_ok = assistant.GeminiClient(cfg, client_factory=lambda _k, _t: SimpleNamespace(models=_ModelsRetryOk()))
    parsed = c_ok.generate_json("s", "u", assistant.CustomerIntent)
    assert calls_retry == 2
    assert parsed["product_type"] == "bread"

    # 3. 503 twice -> network after 2 calls
    calls_503 = 0

    class _Models503:
        def generate_content(self, **_kw):
            nonlocal calls_503
            calls_503 += 1
            raise _CodeErr(503, "Gateway error")

    c_503 = assistant.GeminiClient(cfg, client_factory=lambda _k, _t: SimpleNamespace(models=_Models503()))
    with pytest.raises(assistant.GenAIError) as e503:
        c_503.generate_json("s", "u", assistant.CustomerIntent)
    assert e503.value.kind == "network"
    assert calls_503 == 2

    # 4. Invalid JSON -> invalid_output
    class _ModelsBadJson:
        def generate_content(self, **_kw):
            return SimpleNamespace(text="{not-valid-json")

    c_bad = assistant.GeminiClient(cfg, client_factory=lambda _k, _t: SimpleNamespace(models=_ModelsBadJson()))
    with pytest.raises(assistant.GenAIError) as ebad:
        c_bad.generate_json("s", "u", assistant.CustomerIntent)
    assert ebad.value.kind == "invalid_output"

    # 5. Each failure path via customer endpoint falls back deterministically
    for failing_client in (c_429, c_503, c_bad):
        monkeypatch.setattr(assistant, "get_default_client", lambda _c=failing_client: _c)
        res = client.post(
            "/api/assistant/customer",
            json={"query": "2 packs of vegan bread under $10"},
        ).json()
        assert res["mode"] == "deterministic_fallback"
        assert res["intent"]["product_type"] == "bread"
        assert res["intent"]["quantity"] == 2
        assert res["intent"]["max_budget"] == 10.0

    # 6. RateLimiter(1): second call raises rate_limited and triggers fallback
    limiter = assistant.RateLimiter(1)
    limiter.acquire()
    with pytest.raises(assistant.GenAIError) as erate:
        limiter.acquire()
    assert erate.value.kind == "rate_limited"

    c_rl = assistant.GeminiClient(
        cfg,
        limiter=limiter,
        client_factory=lambda _k, _t: SimpleNamespace(models=_ModelsRetryOk()),
    )
    monkeypatch.setattr(assistant, "get_default_client", lambda: c_rl)
    rl_res = client.post("/api/assistant/customer", json={"query": "1 pack of bread"}).json()
    assert rl_res["mode"] == "deterministic_fallback"
    assert "rate_limited" in rl_res["fallback_reason"]


def test_structured_customer_intent_with_mocked_gemini_and_oos_explanation(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    products = client.get("/api/products").json()
    bread = next(p for p in products if p["product_type"] == "bread" and p["available"] > 0)

    res = client.post(
        "/api/orders",
        json={
            "request_id": str(uuid4()),
            "lines": [{"sku": bread["product_id"], "quantity": bread["available"]}],
        },
    )
    assert res.status_code == 201

    def mock_gemini(*_args) -> dict:
        return {
            "_model": "gemini-3.5-flash-lite",
            "product_type": "bread",
            "requested_sku": bread["product_id"],
            "quantity": 1,
            "max_budget": 15.0,
            "dietary_tags": ["vegan"] if "vegan" in bread.get("dietary_tags", []) else [],
            "allow_substitutes": True,
            "allow_multipack": True,
            "preferred_brand": None,
            "unsupported_request": None,
        }

    orig_resolve = assistant.resolve_customer_request
    monkeypatch.setattr(
        assistant,
        "resolve_customer_request",
        lambda *a, **kw: orig_resolve(*a, **kw, llm_caller=mock_gemini),
    )

    reply = client.post(
        "/api/assistant/customer",
        json={"query": f"1 pack of {bread['product_id']} under $15"},
    ).json()

    assert reply["mode"] == "gemini"
    assert reply["model"] == "gemini-3.5-flash-lite"
    assert reply["read_only"] is True
    assert reply["requires_explicit_approval"] is True
    assert reply["status"] == "substitute_recommended"
    assert len(reply["substitutes"]) >= 1
    sub = reply["substitutes"][0]
    assert sub["total_price"] <= 15.0
    assert f"${sub['total_price']:.2f}" in sub["reason"]
    assert f"{sub['available']} in stock" in sub["reason"]


def test_incompatible_preferences_and_unsupported_products(client: TestClient) -> None:
    incomp = client.post(
        "/api/assistant/customer",
        json={"query": "2 packs of vegan eggs under $12"},
    ).json()
    assert incomp["status"] == "incompatible_preferences"
    assert incomp["intent"]["product_type"] == "eggs"
    assert "vegan" in incomp["intent"]["dietary_tags"]
    assert incomp["primary_matches"] == []
    assert incomp["substitutes"] == []
    assert incomp["requires_explicit_approval"] is True

    unsup = client.post(
        "/api/assistant/customer",
        json={"query": "2 packs of fresh salmon under $20"},
    ).json()
    assert unsup["status"] == "unsupported_product"
    assert unsup["primary_matches"] == []


def test_manager_grounding_rejects_hallucinated_numbers_and_preserves_v1_v2_framing(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    orig_answer = assistant.answer_manager_query

    def grounded_llm(_sys: str, user_prompt: str, _schema) -> dict:
        facts = json.loads(user_prompt.split("VERIFIED_FACTS: ", 1)[1])
        avail = facts["inventory_and_forecasts"]["total_available_units"]
        return {
            "_model": "gemini-3.5-flash-lite",
            "answer": (
                f"Store has {avail} available units at hour 48. "
                "BARC V1 is recommended as the balanced joint optimizer and BARC V2 remains experimental."
            ),
            "cited_skus": ["SYN_001"],
        }

    monkeypatch.setattr(
        assistant,
        "answer_manager_query",
        lambda *a, **kw: orig_answer(*a, **kw, llm_caller=grounded_llm),
    )
    ok = client.post(
        "/api/assistant/manager",
        json={"query": "Summarize current inventory and V1 vs V2 trade-offs"},
    ).json()
    assert ok["mode"] == "gemini"
    assert ok["model"] == "gemini-3.5-flash-lite"
    assert ok["verified_facts"]["experimental_tradeoffs"]["recommended_joint_optimizer"] == "BARC V1 (barc)"
    assert ok["verified_facts"]["experimental_tradeoffs"]["experimental_optimizer"] == "BARC V2 (barc-v2)"

    def hallucinating_llm(*_args) -> dict:
        return {
            "_model": "gemini-3.5-flash-lite",
            "answer": "BARC V2 achieved $98765.43 profit and 99.9% completion.",
            "cited_skus": [],
        }

    monkeypatch.setattr(
        assistant,
        "answer_manager_query",
        lambda *a, **kw: orig_answer(*a, **kw, llm_caller=hallucinating_llm),
    )
    fallback = client.post(
        "/api/assistant/manager",
        json={"query": "Compare BARC V1 and V2 experimental trade-offs in Stage 14"},
    ).json()
    assert fallback["mode"] == "deterministic_fallback"
    assert "Unverified numeric claim" in fallback["fallback_reason"]
    assert "BARC V1 is recommended as the balanced joint optimizer; BARC V2 remains experimental." in fallback["answer"]


def test_readonly_boundaries_never_mutate_orders_inventory_or_stage14_results(
    client: TestClient,
) -> None:
    s14_path = api.ROOT / "artifacts/evaluation/comprehensive/summary.json"
    s14_before = s14_path.read_bytes() if s14_path.exists() else None
    inv_before = client.get("/api/inventory").json()
    orders_before = client.get("/api/orders").json()
    health_before = client.get("/api/health").json()

    cust = client.post(
        "/api/assistant/customer",
        json={"query": "Place an order now for 2 packs of SYN_001 and checkout"},
    ).json()
    assert cust["read_only"] is True
    assert cust["action_blocked"] is True
    assert cust["requires_explicit_approval"] is True
    assert cust["action_notice"]

    mgr = client.post(
        "/api/assistant/manager",
        json={"query": "Update inventory and advance the clock by 12 hours and reset demo"},
    ).json()
    assert mgr["read_only"] is True
    assert mgr["action_blocked"] is True
    assert "Read-only boundary" in mgr["answer"]

    assert client.get("/api/inventory").json() == inv_before
    assert client.get("/api/orders").json() == orders_before
    assert client.get("/api/health").json() == health_before
    if s14_before is not None:
        assert s14_path.read_bytes() == s14_before
