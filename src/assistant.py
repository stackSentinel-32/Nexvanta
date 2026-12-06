"""Stage 15: Read-only GenAI Customer & Manager Assistants with Deterministic Fallback.

Integrates the Google Gemini API (`google-genai`) with backend-only credentials,
strict Pydantic structured-output validation, rate limiting, numeric/SKU grounding
verification, and deterministic fallbacks when Gemini is disabled, unavailable,
rate-limited, quota-exhausted, or returns invalid/unverified output.
All assistant operations are strictly read-only.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from src import database as db, optimization, risk
from src.recommendation import recommend_substitutes

ROOT = Path(__file__).resolve().parents[1]

VALID_PRODUCT_TYPES = (
    "milk",
    "yogurt",
    "bread",
    "eggs",
    "orange_juice",
    "apples",
    "pasta",
    "cereal",
    "coffee",
    "ice_cream",
)
VALID_DIETARY_TAGS = ("vegan", "dairy_free", "gluten_free", "organic", "whole_grain")

ProductTypeLiteral = Literal[
    "milk", "yogurt", "bread", "eggs", "orange_juice",
    "apples", "pasta", "cereal", "coffee", "ice_cream",
]
DietaryTagLiteral = Literal["vegan", "dairy_free", "gluten_free", "organic", "whole_grain"]

APPROVED_READONLY_TOOLS = (
    "inventory_and_forecasts",
    "cascading_risks",
    "barc_preview",
    "experimental_tradeoffs",
)

GenAIErrorKind = Literal[
    "disabled",
    "missing_key",
    "rate_limited",
    "quota",
    "auth",
    "network",
    "invalid_output",
]


class GenAIError(RuntimeError):
    """Classified error raised by the Gemini backend layer."""

    def __init__(self, kind: GenAIErrorKind, message: str = "") -> None:
        self.kind: GenAIErrorKind = kind
        super().__init__(message or kind)


def load_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines from an env file without mutating os.environ or failing if absent."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


class GenAIConfig(BaseModel):
    """Backend-only Gemini configuration loaded from .env and environment overrides."""

    model_config = ConfigDict(extra="forbid")

    api_key: SecretStr | None = Field(default=None, repr=False)
    model: str = Field(default="gemini-3.5-flash-lite", min_length=1, max_length=120)
    enabled: bool = False
    timeout_seconds: float = Field(default=15.0, ge=0.2, le=60.0)
    max_output_tokens: int = Field(default=512, ge=64, le=4096)
    max_retries: int = Field(default=1, ge=0, le=3)
    max_calls_per_minute: int = Field(default=8, ge=1, le=120)
    max_input_chars: int = Field(default=500, ge=50, le=5000)

    @property
    def has_key(self) -> bool:
        return bool(self.api_key is not None and self.api_key.get_secret_value().strip())


def load_genai_config(env_path: Path | None = None) -> GenAIConfig:
    """Load GenAIConfig from .env file with os.environ overrides."""
    file_vals = load_env_file(env_path or (ROOT / ".env"))

    def _get(key: str, default: str | None = None) -> str | None:
        if key in os.environ:
            return os.environ[key]
        return file_vals.get(key, default)

    raw_key = (_get("GEMINI_API_KEY") or "").strip()
    api_key = SecretStr(raw_key) if raw_key and "your-gemini-api-key" not in raw_key.lower() else None
    model = (_get("GEMINI_MODEL", "gemini-3.5-flash-lite") or "gemini-3.5-flash-lite").strip()
    enabled_raw = (_get("GENAI_ENABLED", "false") or "false").strip().lower()
    enabled = enabled_raw in ("true", "1", "yes")

    return GenAIConfig(
        api_key=api_key,
        model=model,
        enabled=enabled,
        timeout_seconds=float(_get("GENAI_TIMEOUT_SECONDS", "15") or 15),
        max_output_tokens=int(_get("GENAI_MAX_OUTPUT_TOKENS", "512") or 512),
        max_retries=int(_get("GENAI_MAX_RETRIES", "1") or 1),
        max_calls_per_minute=int(_get("GENAI_MAX_CALLS_PER_MINUTE", "8") or 8),
        max_input_chars=int(_get("GENAI_MAX_INPUT_CHARS", "500") or 500),
    )


def _redact_secret(text: str, secret: str | None) -> str:
    if secret and secret in text:
        return text.replace(secret, "[REDACTED]")
    return text


def classify_genai_exception(exc: Exception, secret: str | None = None) -> GenAIError:
    """Map SDK/HTTP/network exceptions into a bounded GenAIError kind without leaking secrets."""
    if isinstance(exc, GenAIError):
        return exc
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = _redact_secret(str(exc), secret)
    upper = msg.upper()

    if code == 429 or "RESOURCE_EXHAUSTED" in upper:
        return GenAIError("quota", f"quota: {msg[:160]}")
    if code in (401, 403):
        return GenAIError("auth", f"auth: {msg[:160]}")
    if code == 404:
        return GenAIError("invalid_output", "model not found")
    if isinstance(code, int) and 500 <= code < 600:
        return GenAIError("network", f"network ({code}): {msg[:160]}")
    if isinstance(exc, (TimeoutError, ConnectionError)) or "httpx" in type(exc).__module__:
        return GenAIError("network", f"network: {msg[:160]}")
    if isinstance(code, int) and 400 <= code < 500:
        return GenAIError("invalid_output", f"request error ({code}): {msg[:160]}")
    return GenAIError("network", f"network: {msg[:160]}")


class RateLimiter:
    """Thread-safe sliding-window rate limiter (requests per 60 seconds)."""

    def __init__(self, max_per_minute: int) -> None:
        self.max_per_minute = max(1, int(max_per_minute))
        self._lock = threading.Lock()
        self._timestamps: deque[float] = deque()

    def acquire(self) -> None:
        now = time.monotonic()
        with self._lock:
            while self._timestamps and now - self._timestamps[0] >= 60.0:
                self._timestamps.popleft()
            if len(self._timestamps) >= self.max_per_minute:
                raise GenAIError(
                    "rate_limited",
                    f"rate_limited: exceeded {self.max_per_minute} calls/minute",
                )
            self._timestamps.append(now)


class GeminiClient:
    """Bounded Google Gemini client with status caching, retries, and schema fallback."""

    def __init__(
        self,
        cfg: GenAIConfig,
        limiter: RateLimiter | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.limiter = limiter or RateLimiter(cfg.max_calls_per_minute)
        self._client_factory = client_factory
        self._client: Any = None
        self._status_cache: tuple[float, dict[str, Any]] | None = None
        self._status_lock = threading.Lock()

    def _secret_value(self) -> str | None:
        return self.cfg.api_key.get_secret_value() if self.cfg.has_key and self.cfg.api_key else None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        secret = self._secret_value()
        if not secret:
            raise GenAIError("missing_key", "GEMINI_API_KEY is not configured")
        if self._client_factory is not None:
            self._client = self._client_factory(secret, self.cfg.timeout_seconds)
            return self._client

        from google import genai
        from google.genai import types

        self._client = genai.Client(
            api_key=secret,
            http_options=types.HttpOptions(timeout=int(self.cfg.timeout_seconds * 1000)),
        )
        return self._client

    def _build_generate_config(
        self,
        system: str,
        schema: type[BaseModel] | None,
    ) -> Any:
        if self._client_factory is not None:
            cfg_dict: dict[str, Any] = {
                "system_instruction": system,
                "response_mime_type": "application/json",
                "temperature": 0,
                "max_output_tokens": self.cfg.max_output_tokens,
                "candidate_count": 1,
            }
            if schema is not None:
                cfg_dict["response_schema"] = schema
            return cfg_dict

        from google.genai import types

        kwargs: dict[str, Any] = {
            "system_instruction": system,
            "response_mime_type": "application/json",
            "temperature": 0,
            "max_output_tokens": self.cfg.max_output_tokens,
            "candidate_count": 1,
        }
        if schema is not None:
            kwargs["response_schema"] = schema
        return types.GenerateContentConfig(**kwargs)

    def generate_json(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
    ) -> dict[str, Any]:
        """Generate a bounded JSON response validated downstream by Pydantic."""
        if not self.cfg.enabled:
            raise GenAIError("disabled", "disabled: GENAI_ENABLED is false")
        if not self.cfg.has_key:
            raise GenAIError("missing_key", "missing_key: GEMINI_API_KEY not set")

        capped_user = user[:6000]
        self.limiter.acquire()
        client = self._get_client()
        secret = self._secret_value()

        last_err: GenAIError | None = None
        use_schema: type[BaseModel] | None = schema
        attempts = 1 + self.cfg.max_retries

        for _ in range(attempts):
            try:
                gen_cfg = self._build_generate_config(system, use_schema)
                response = client.models.generate_content(
                    model=self.cfg.model,
                    contents=capped_user,
                    config=gen_cfg,
                )
                raw_text = getattr(response, "text", None)
                if not isinstance(raw_text, str) or not raw_text.strip():
                    raise GenAIError("invalid_output", "invalid_output: empty model response")
                try:
                    parsed = json.loads(raw_text)
                except json.JSONDecodeError as exc:
                    raise GenAIError("invalid_output", f"invalid_output: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise GenAIError("invalid_output", "invalid_output: JSON root must be an object")
                parsed["_model"] = self.cfg.model
                return parsed
            except GenAIError as g_err:
                if g_err.kind != "network":
                    raise
                last_err = g_err
            except Exception as exc:
                msg = str(exc)
                if use_schema is not None and any(
                    tok in msg.lower() for tok in ("additionalproperties", "schema", "extra")
                ):
                    use_schema = None
                    try:
                        gen_cfg = self._build_generate_config(system, None)
                        response = client.models.generate_content(
                            model=self.cfg.model,
                            contents=capped_user,
                            config=gen_cfg,
                        )
                        raw_text = getattr(response, "text", None)
                        if not isinstance(raw_text, str) or not raw_text.strip():
                            raise GenAIError("invalid_output", "invalid_output: empty model response")
                        parsed = json.loads(raw_text)
                        if not isinstance(parsed, dict):
                            raise GenAIError("invalid_output", "invalid_output: JSON root must be an object")
                        parsed["_model"] = self.cfg.model
                        return parsed
                    except GenAIError:
                        raise
                    except Exception as inner_exc:
                        classified = classify_genai_exception(inner_exc, secret)
                        if classified.kind != "network":
                            raise classified from inner_exc
                        last_err = classified
                        continue

                classified = classify_genai_exception(exc, secret)
                if classified.kind != "network":
                    raise classified from exc
                last_err = classified

        assert last_err is not None
        raise last_err

    def status(self, force_refresh: bool = False) -> dict[str, Any]:
        """Verify configured model availability without exposing credentials."""
        base = {
            "enabled": self.cfg.enabled,
            "configured": self.cfg.has_key,
            "model": self.cfg.model,
        }
        if not self.cfg.enabled:
            return {**base, "model_available": False, "reason": "GenAI disabled"}
        if not self.cfg.has_key:
            return {**base, "model_available": False, "reason": "GEMINI_API_KEY missing"}

        now = time.monotonic()
        with self._status_lock:
            if not force_refresh and self._status_cache is not None:
                cached_at, cached_payload = self._status_cache
                if now - cached_at < 600.0:
                    return dict(cached_payload)

            secret = self._secret_value()
            try:
                client = self._get_client()
                client.models.get(model=self.cfg.model)
                payload = {**base, "model_available": True, "reason": None}
            except Exception as exc:
                classified = classify_genai_exception(exc, secret)
                payload = {
                    **base,
                    "model_available": False,
                    "reason": _redact_secret(str(classified), secret),
                }
            self._status_cache = (now, payload)
            return dict(payload)


_DEFAULT_CLIENT: GeminiClient | None = None
_DEFAULT_CLIENT_LOCK = threading.Lock()


def get_default_client() -> GeminiClient:
    """Lazily construct and return the module-level GeminiClient singleton."""
    global _DEFAULT_CLIENT
    with _DEFAULT_CLIENT_LOCK:
        if _DEFAULT_CLIENT is None:
            _DEFAULT_CLIENT = GeminiClient(load_genai_config())
        return _DEFAULT_CLIENT


def default_llm_caller(system: str, user: str, schema: type[BaseModel]) -> dict[str, Any]:
    """Invoke the default GeminiClient for JSON generation."""
    return get_default_client().generate_json(system, user, schema)


def genai_status() -> dict[str, Any]:
    """Return non-secret Gemini status for the operations console."""
    return get_default_client().status()


# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------


class CustomerIntent(BaseModel):
    """Validated structured customer shopping intent."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product_type: ProductTypeLiteral | None = None
    requested_sku: str | None = Field(default=None, pattern=r"^SYN_[0-9]{3}$")
    quantity: int = Field(default=1, strict=True, ge=1, le=50)
    max_budget: float | None = Field(default=None, gt=0.0, le=5000.0)
    dietary_tags: list[DietaryTagLiteral] = Field(default_factory=list)
    allow_substitutes: bool = True
    allow_multipack: bool = True
    preferred_brand: str | None = Field(default=None, max_length=60)
    unsupported_request: str | None = Field(default=None, max_length=120)


class ManagerLLMOutput(BaseModel):
    """Validated structured manager explanation constrained to verified facts."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    answer: str = Field(min_length=10, max_length=1600)
    cited_skus: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Customer Assistant: Intent Extraction + Grounded Catalog/Substitute Lookup
# ---------------------------------------------------------------------------

_WORD_NUMBERS = {
    "one": 1, "a": 1, "an": 1, "two": 2, "couple": 2, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_PRODUCT_SYNONYMS: tuple[tuple[str, ProductTypeLiteral], ...] = (
    ("orange juice", "orange_juice"),
    ("orange_juice", "orange_juice"),
    ("juice", "orange_juice"),
    ("oj", "orange_juice"),
    ("ice cream", "ice_cream"),
    ("ice_cream", "ice_cream"),
    ("gelato", "ice_cream"),
    ("milk", "milk"),
    ("yogurt", "yogurt"),
    ("yoghurt", "yogurt"),
    ("bread", "bread"),
    ("loaf", "bread"),
    ("loaves", "bread"),
    ("eggs", "eggs"),
    ("egg", "eggs"),
    ("apples", "apples"),
    ("apple", "apples"),
    ("pasta", "pasta"),
    ("spaghetti", "pasta"),
    ("noodles", "pasta"),
    ("cereal", "cereal"),
    ("granola", "cereal"),
    ("oats", "cereal"),
    ("coffee", "coffee"),
    ("espresso", "coffee"),
)

_UNSUPPORTED_TERMS = (
    "chicken", "beef", "pork", "fish", "salmon", "meat", "steak", "rice",
    "butter", "cheese", "banana", "strawberries", "soda", "beer", "wine", "tea", "water",
)

_MUTATION_PATTERNS = re.compile(
    r"\b(place\s+(an?\s+)?order|checkout|buy\s+now|purchase\s+now|deduct\s+stock|"
    r"update\s+inventory|modify\s+inventory|set\s+stock|delete\s+order|"
    r"reset\s+(the\s+)?demo|advance\s+(the\s+)?(clock|time|hours|demo)|"
    r"execute\s+replenishment|commit\s+order)\b",
    re.IGNORECASE,
)

_APPROVAL_NOTE = (
    "Review and add an option to your basket, then select Place order. The assistant never checks out."
)


def extract_intent_deterministic(query: str, catalog: dict[str, dict[str, Any]]) -> CustomerIntent:
    """Deterministic parser for customer shopping requests when Gemini is offline or invalid."""
    text = query.strip()
    lower = text.lower()

    sku_match = re.search(r"\b(SYN_[0-9]{3})\b", text, re.IGNORECASE)
    req_sku = sku_match.group(1).upper() if sku_match else None

    ptype: ProductTypeLiteral | None = None
    if req_sku and req_sku in catalog:
        c_type = catalog[req_sku].get("product_type")
        if c_type in VALID_PRODUCT_TYPES:
            ptype = c_type  # type: ignore[assignment]

    if ptype is None:
        for phrase, target in _PRODUCT_SYNONYMS:
            if re.search(rf"\b{re.escape(phrase)}\b", lower):
                ptype = target
                break

    unsupported: str | None = None
    if ptype is None and req_sku is None:
        for term in _UNSUPPORTED_TERMS:
            if re.search(rf"\b{re.escape(term)}\b", lower):
                unsupported = term
                break

    cleaned_for_qty = re.sub(r"syn_[0-9]{3}", " ", lower)
    cleaned_for_qty = re.sub(
        r"(?:under|below|max|maximum|budget|up\s+to|less\s+than|\$)\s*\$?\s*\d+(?:\.\d+)?",
        " ",
        cleaned_for_qty,
    )
    cleaned_for_qty = re.sub(r"\$\s*\d+(?:\.\d+)?", " ", cleaned_for_qty)
    cleaned_for_qty = re.sub(r"\b\d+\s*(?:ml|g|kg|l|oz)\b", " ", cleaned_for_qty)

    qty = 1
    qty_match = re.search(
        r"\b([1-9][0-9]?)\s*(?:x|packs?|units?|cartons?|bottles?|bags?|boxes?|loaves|dozen)?\b",
        cleaned_for_qty,
    )
    if qty_match:
        qty = min(50, max(1, int(qty_match.group(1))))
    else:
        for word, val in _WORD_NUMBERS.items():
            if re.search(rf"\b{word}\s+(?:packs?|units?|cartons?|bottles?|bags?|boxes?|loaves)\b", cleaned_for_qty):
                qty = val
                break

    budget: float | None = None
    b_match = re.search(
        r"(?:under|below|max|maximum|budget(?:\s+of)?|up\s+to|less\s+than)\s*\$?\s*(\d+(?:\.\d+)?)"
        r"|\$\s*(\d+(?:\.\d+)?)",
        lower,
    )
    if b_match:
        raw_b = float(b_match.group(1) or b_match.group(2))
        if 0 < raw_b <= 5000:
            budget = round(raw_b, 2)

    tags: list[DietaryTagLiteral] = []
    if re.search(r"\bvegan\b", lower):
        tags.append("vegan")
    if re.search(r"\b(dairy[\s-]?free|lactose[\s-]?free|non[\s-]?dairy)\b", lower):
        tags.append("dairy_free")
    if re.search(r"\b(gluten[\s-]?free|celiac)\b", lower):
        tags.append("gluten_free")
    if re.search(r"\borganic\b", lower):
        tags.append("organic")
    if re.search(r"\bwhole[\s-]?grain\b", lower):
        tags.append("whole_grain")

    allow_subs = not bool(
        re.search(r"\b(no\s+substitut\w*|without\s+substitut\w*|exact\s+only|do\s+not\s+substitut\w*)\b", lower)
    )
    allow_mp = not bool(
        re.search(r"\b(no\s+multi[\s-]?pack\w*|single\s+pack\s+only|no\s+smaller\s+packs?)\b", lower)
    )

    all_brands = sorted({str(p["brand"]) for p in catalog.values()}, key=len, reverse=True)
    pref_brand = next((b for b in all_brands if b.lower() in lower), None)

    return CustomerIntent(
        product_type=ptype,
        requested_sku=req_sku,
        quantity=qty,
        max_budget=budget,
        dietary_tags=tags,
        allow_substitutes=allow_subs,
        allow_multipack=allow_mp,
        preferred_brand=pref_brand,
        unsupported_request=unsupported,
    )


def extract_customer_intent(
    query: str,
    catalog: dict[str, dict[str, Any]],
    *,
    llm_caller: Callable[[str, str, type[BaseModel]], dict[str, Any]] = default_llm_caller,
) -> tuple[CustomerIntent, str, str | None, str | None]:
    """Extract and validate CustomerIntent via Gemini with deterministic fallback.

    Data minimization: sends only the user query and allowed catalog schema terms.
    Returns (intent, mode, model_used, fallback_reason).
    """
    brands = sorted({str(p["brand"]) for p in catalog.values()})
    sys_prompt = (
        "Extract synthetic grocery shopping intent into strict JSON with ONLY these keys: "
        "product_type (one of " + ", ".join(VALID_PRODUCT_TYPES) + " or null), "
        "requested_sku (SYN_001..SYN_999 or null), "
        "quantity (integer 1..50), "
        "max_budget (positive number for total spend cap or null), "
        "dietary_tags (array from " + ", ".join(VALID_DIETARY_TAGS) + "), "
        "allow_substitutes (boolean), allow_multipack (boolean), "
        "preferred_brand (one of " + ", ".join(brands) + " or null), "
        "unsupported_request (string if user asks for an item outside the allowed product_type list, else null). "
        "Never invent SKUs, prices, or extra keys."
    )
    try:
        raw = llm_caller(sys_prompt, query, CustomerIntent)
        model_used = str(raw.pop("_model", "")) or None
        intent = CustomerIntent.model_validate(raw)
        if intent.requested_sku and intent.requested_sku not in catalog:
            raise ValueError(f"Unknown SKU {intent.requested_sku}")
        if intent.preferred_brand and intent.preferred_brand not in brands:
            intent = intent.model_copy(update={"preferred_brand": None})
        return intent, "gemini", model_used, None
    except GenAIError as exc:
        fallback_intent = extract_intent_deterministic(query, catalog)
        return fallback_intent, "deterministic_fallback", None, f"{exc.kind}: {exc}"
    except (ValidationError, ValueError, TypeError) as exc:
        fallback_intent = extract_intent_deterministic(query, catalog)
        return fallback_intent, "deterministic_fallback", None, f"invalid_output: {exc}"


def resolve_customer_request(
    conn,
    store_id: str,
    query: str,
    catalog: dict[str, dict[str, Any]],
    similarity_fn: Callable[[str, list[str]], list[float]],
    *,
    llm_caller: Callable[[str, str, type[BaseModel]], dict[str, Any]] = default_llm_caller,
) -> dict[str, Any]:
    """Read-only customer assistant: validates intent and grounds matches in live catalog/stock."""
    action_blocked = bool(_MUTATION_PATTERNS.search(query))
    intent, mode, model_used, fallback_reason = extract_customer_intent(
        query, catalog, llm_caller=llm_caller
    )

    stock = db.get_available_inventory(conn, store_id)
    action_notice = (
        "Assistant is strictly read-only and did not place an order. "
        "Add a verified option to your basket and select 'Place order' to checkout."
        if action_blocked
        else None
    )

    def _envelope(**extra: Any) -> dict[str, Any]:
        return {
            "mode": mode,
            "model": model_used,
            "fallback_reason": fallback_reason,
            "read_only": True,
            "requires_explicit_approval": True,
            "approval_note": _APPROVAL_NOTE,
            "action_blocked": action_blocked,
            "intent": intent.model_dump(),
            "action_notice": action_notice,
            **extra,
        }

    if intent.unsupported_request and intent.product_type is None and intent.requested_sku is None:
        return _envelope(
            status="unsupported_product",
            primary_matches=[],
            substitutes=[],
            message=(
                f"'{intent.unsupported_request}' is not in the synthetic store catalog. "
                f"Supported types: {', '.join(VALID_PRODUCT_TYPES)}."
            ),
        )

    if intent.product_type is None and intent.requested_sku is None:
        return _envelope(
            status="clarification_needed",
            primary_matches=[],
            substitutes=[],
            message=(
                "Specify a supported product type ("
                + ", ".join(VALID_PRODUCT_TYPES)
                + ") or SKU (e.g., SYN_001)."
            ),
        )

    req_tags = set(intent.dietary_tags)
    candidates_by_type = [
        p for p in catalog.values()
        if (intent.requested_sku and p["product_id"] == intent.requested_sku)
        or (not intent.requested_sku and p["product_type"] == intent.product_type)
    ]

    dietary_compatible = [
        p for p in candidates_by_type if req_tags.issubset(set(p.get("dietary_tags") or []))
    ]
    if not dietary_compatible:
        target_label = intent.requested_sku or intent.product_type
        return _envelope(
            status="incompatible_preferences",
            primary_matches=[],
            substitutes=[],
            message=(
                f"No '{target_label}' products in the catalog satisfy mandatory dietary restriction(s): "
                f"{', '.join(intent.dietary_tags)}."
            ),
        )

    budget_compatible = [
        p for p in dietary_compatible
        if intent.max_budget is None or round(p["price"] * intent.quantity, 4) <= intent.max_budget
    ]

    def _rank_primary(prod: dict[str, Any]) -> tuple[int, int, float, str]:
        avail = stock.get(prod["product_id"], 0)
        brand_match = int(
            bool(intent.preferred_brand and prod["brand"].lower() == intent.preferred_brand.lower())
        )
        enough = int(avail >= intent.quantity)
        return (-enough, -brand_match, float(prod["price"]), prod["product_id"])

    ranked_primary = sorted(budget_compatible, key=_rank_primary)

    primary_out = [
        {
            "product_id": p["product_id"],
            "name": p["name"],
            "brand": p["brand"],
            "category": p["category"],
            "product_type": p["product_type"],
            "pack_quantity": p["quantity"],
            "unit_price": p["price"],
            "requested_units": intent.quantity,
            "total_price": round(p["price"] * intent.quantity, 2),
            "available": stock.get(p["product_id"], 0),
            "in_stock_for_request": stock.get(p["product_id"], 0) >= intent.quantity,
            "dietary_tags": list(p.get("dietary_tags") or []),
        }
        for p in ranked_primary[:5]
    ]

    anchor = ranked_primary[0] if ranked_primary else sorted(
        dietary_compatible, key=lambda p: (float(p["price"]), p["product_id"])
    )[0]
    in_stock_primary = any(m["in_stock_for_request"] for m in primary_out)

    substitutes_out: list[dict[str, Any]] = []
    if (not in_stock_primary) and intent.allow_substitutes:
        recs = recommend_substitutes(
            requested_product=anchor,
            candidates=list(catalog.values()),
            inventory=stock,
            constraints={
                "requested_units": intent.quantity,
                "allow_multipack": intent.allow_multipack,
                "max_budget": intent.max_budget,
                "required_dietary_tags": list(intent.dietary_tags),
            },
            similarity_fn=similarity_fn,
            top_k=5,
        )
        orig_total_price = round(float(anchor["price"]) * intent.quantity, 2)
        req_total_qty = float(anchor["quantity"]) * intent.quantity
        for rec in recs:
            sub_prod = catalog[rec["product_id"]]
            sub_avail = stock.get(rec["product_id"], 0)
            supplied_qty = rec["units_needed"] * float(sub_prod["quantity"])
            reason = (
                f"{rec['units_needed']} × {sub_prod['quantity']:g} supplies {supplied_qty:g} vs "
                f"requested {intent.quantity} × {float(anchor['quantity']):g} ({req_total_qty:g}); "
                f"total ${rec['total_price']:.2f} vs ${orig_total_price:.2f} for the original; "
                f"{sub_avail} in stock"
            )
            substitutes_out.append(
                {
                    "anchor_sku": anchor["product_id"],
                    "anchor_name": anchor["name"],
                    "product_id": rec["product_id"],
                    "name": rec["name"],
                    "brand": sub_prod["brand"],
                    "pack_quantity": sub_prod["quantity"],
                    "units_needed": rec["units_needed"],
                    "unit_price": sub_prod["price"],
                    "total_price": rec["total_price"],
                    "available": sub_avail,
                    "dietary_tags": list(sub_prod.get("dietary_tags") or []),
                    "explanation": rec["explanation"],
                    "reason": reason,
                }
            )

    if not primary_out and not substitutes_out:
        status = "budget_or_stock_unavailable"
        msg = (
            f"No '{intent.requested_sku or intent.product_type}' item or compatible substitute fits "
            f"quantity={intent.quantity}"
            + (f" within budget ${intent.max_budget:.2f}." if intent.max_budget is not None else " with current stock.")
        )
    elif in_stock_primary:
        top = next(m for m in primary_out if m["in_stock_for_request"])
        status = "matched_in_stock"
        msg = (
            f"Found in-stock match {top['name']} ({top['product_id']}): "
            f"{top['available']} available at ${top['unit_price']:.2f}/pack "
            f"(${top['total_price']:.2f} for {intent.quantity})."
        )
    elif substitutes_out:
        top_s = substitutes_out[0]
        status = "substitute_recommended"
        msg = (
            f"Primary match {anchor['name']} ({anchor['product_id']}) has {stock.get(anchor['product_id'], 0)} "
            f"available (< {intent.quantity}). Recommended compatible substitute: "
            f"{top_s['units_needed']} × {top_s['name']} ({top_s['product_id']}) for ${top_s['total_price']:.2f} "
            f"({top_s['reason']})."
        )
    else:
        status = "out_of_stock"
        msg = (
            f"Matching item {anchor['name']} ({anchor['product_id']}) has {stock.get(anchor['product_id'], 0)} "
            f"available (< {intent.quantity})"
            + (" and substitutes were disabled." if not intent.allow_substitutes else " and no compatible substitute has sufficient stock.")
        )

    return _envelope(
        status=status,
        primary_matches=primary_out,
        substitutes=substitutes_out,
        message=msg,
    )


# ---------------------------------------------------------------------------
# Manager Assistant: Read-Only Grounded Operational & Experimental Q&A
# ---------------------------------------------------------------------------


def select_readonly_tools(question: str) -> list[str]:
    """Select allowlisted read-only context builders relevant to a manager question."""
    lower = question.lower()
    chosen: list[str] = []
    if re.search(r"\b(stock\b|inventory|available|on[\s-]?hand|on[\s-]?order|reorder|forecast|demand|sku|syn_)", lower):
        chosen.append("inventory_and_forecasts")
    if re.search(r"\b(risk|stockout|cascad\w*|redirect\w*|shortage|secondary|exposure)", lower):
        chosen.append("cascading_risks")
    if re.search(r"\b(barc|optimi[sz]\w*|allocat\w*|replenish\w*|plan\w*|budget|cp[\s-]?sat|preview)", lower):
        chosen.append("barc_preview")
    if re.search(r"\b(v1|v2|experiment\w*|evaluat\w*|trade[\s-]?off\w*|greedy|ablat\w*|scenario\w*|stage\s*14|stage\s*09|profit|wastage|completion)", lower):
        chosen.append("experimental_tradeoffs")
    if not chosen:
        chosen = ["inventory_and_forecasts", "cascading_risks", "barc_preview", "experimental_tradeoffs"]
    return [t for t in chosen if t in APPROVED_READONLY_TOOLS]


def gather_verified_manager_facts(
    conn,
    store_id: str,
    now_hour: int,
    catalog: dict[str, dict[str, Any]],
    subs_map: dict[str, list[dict[str, Any]]],
    risk_scores_fn: Callable[[Any, float], dict[str, Any]],
    root_dir: Path,
    tools: list[str],
    question: str = "",
) -> dict[str, Any]:
    """Execute ONLY approved read-only queries and return verified numeric facts."""
    facts: dict[str, Any] = {
        "store_id": store_id,
        "simulation_hour": int(now_hour),
        "catalog_skus": len(catalog),
    }

    mentioned_skus = sorted(
        {m.upper() for m in re.findall(r"\bSYN_[0-9]{3}\b", question, re.IGNORECASE) if m.upper() in catalog}
    )

    if "inventory_and_forecasts" in tools:
        avail = db.get_available_inventory(conn, store_id)
        levels = db.get_on_hand_and_on_order(conn, store_id)
        history = risk.extract_hourly_requested_demand(conn, store_id, now_hour)
        forecasts_24h = risk.forecast_hourly_demand(history, now_hour, 24)

        low_stock = []
        for sid, prod in sorted(catalog.items()):
            av = avail.get(sid, 0)
            oh, oo = levels.get(sid, (0, 0))
            fc_sum = round(float(sum(forecasts_24h.get(sid, []))), 2)
            if av <= prod["reorder_point"]:
                low_stock.append(
                    {
                        "sku": sid,
                        "name": prod["name"],
                        "price": prod["price"],
                        "available": av,
                        "on_hand": oh,
                        "on_order": oo,
                        "reorder_point": prod["reorder_point"],
                        "forecast_24h_units": fc_sum,
                    }
                )
        low_stock.sort(key=lambda r: (r["available"], -r["forecast_24h_units"], r["sku"]))

        inspected_skus = []
        for sid in mentioned_skus:
            prod = catalog[sid]
            oh, oo = levels.get(sid, (0, 0))
            inspected_skus.append(
                {
                    "sku": sid,
                    "name": prod["name"],
                    "price": prod["price"],
                    "available": avail.get(sid, 0),
                    "on_hand": oh,
                    "on_order": oo,
                    "reorder_point": prod["reorder_point"],
                    "forecast_24h_units": round(float(sum(forecasts_24h.get(sid, []))), 2),
                }
            )

        facts["inventory_and_forecasts"] = {
            "total_available_units": int(sum(avail.values())),
            "zero_stock_sku_count": sum(1 for sid in catalog if avail.get(sid, 0) == 0),
            "at_or_below_reorder_count": len(low_stock),
            "total_forecast_24h_units": round(
                sum(float(sum(v)) for v in forecasts_24h.values()), 2
            ),
            "top_low_stock_skus": low_stock[:6],
            "queried_skus": inspected_skus,
        }

    if "cascading_risks" in tools:
        risk_payload = risk_scores_fn(conn, 0.65)
        top_risks = [
            {
                "sku": r["sku_id"],
                "name": r["name"],
                "driver": r["risk_driver"],
                "available": r["available_inventory"],
                "independent_prob": r["independent_stockout_probability"],
                "cascade_prob": r["cascade_stockout_probability"],
                "redirected_in_units": r["expected_redirected_demand_in"],
            }
            for r in risk_payload["sku_risks"][:5]
        ]
        facts["cascading_risks"] = {
            "horizon_hours": risk_payload["horizon_hours"],
            "summary": risk_payload["summary"],
            "top_sku_risks": top_risks,
            "top_propagation_paths": risk_payload["propagation_paths"][:5],
        }

    if "barc_preview" in tools:
        risk_payload = risk_scores_fn(conn, 0.65)
        problem = optimization.build_problem(
            conn, store_id, now_hour, risk_payload["sku_risks"], subs_map,
            budget=60.0, lead_hours=12, acceptance=0.65,
        )
        v1_plan = optimization.optimize(problem, policy="joint", time_limit=1.0)
        greedy_plan = optimization.optimize(problem, policy="greedy", time_limit=1.0)
        facts["barc_preview"] = {
            "recommended_optimizer": "BARC V1 (joint)",
            "preview_only": True,
            "review_budget": 60.0,
            "managed_skus": list(problem.items.keys()),
            "barc_v1": {
                "solver_status": v1_plan["solver_status"],
                "objective": v1_plan["objective"],
                "expected_net_contribution": v1_plan["expected_net_contribution"],
                "procurement_spend": v1_plan["procurement_spend"],
                "expected_served": v1_plan["expected_served"],
                "expected_unmet": v1_plan["expected_unmet"],
                "replenishments": v1_plan["replenishments"],
                "substitute_allocations": [
                    a for a in v1_plan["allocations"] if a["requested"] != a["supply"]
                ][:6],
            },
            "greedy_baseline_objective": greedy_plan["objective"],
        }

    if "experimental_tradeoffs" in tools:
        exp: dict[str, Any] = {
            "recommended_joint_optimizer": "BARC V1 (barc)",
            "experimental_optimizer": "BARC V2 (barc-v2)",
        }
        s09_path = root_dir / "artifacts/evaluation/quick/summary.json"
        if s09_path.is_file():
            s09 = json.loads(s09_path.read_text(encoding="utf-8"))
            gap09 = s09.get("paired_means", {}).get("barc minus greedy", {})
            exp["stage09_20sku_quick"] = {
                "days": s09.get("days"),
                "seeds": s09.get("seeds"),
                "barc_minus_greedy_profit": round(float(gap09.get("profit", 0.0)), 2),
                "barc_minus_greedy_fulfilment_pp": round(100.0 * float(gap09.get("fulfilment", 0.0)), 2),
                "barc_minus_greedy_completion_pp": round(
                    100.0 * float(gap09.get("basket_completion_rate", 0.0)), 2
                ),
            }
        s14_path = root_dir / "artifacts/evaluation/comprehensive/summary.json"
        if s14_path.is_file():
            s14 = json.loads(s14_path.read_text(encoding="utf-8"))
            over = s14.get("overall_policy_summary", {})
            paired = s14.get("overall_paired_summary", {})
            exp["stage14_60sku_comprehensive"] = {
                "runs": s14.get("integrity_checks", {}).get("completed_main_runs"),
                "scenarios": s14.get("config", {}).get("scenarios"),
                "overall_means": {
                    pol: {
                        "profit": round(float(over[pol]["profit_mean"]), 2),
                        "fulfilment_pct": round(100.0 * float(over[pol]["fulfilment_mean"]), 2),
                        "basket_completion_pct": round(
                            100.0 * float(over[pol]["basket_completion_rate_mean"]), 2
                        ),
                        "wastage_cost": round(float(over[pol]["wastage_cost_mean"]), 2),
                    }
                    for pol in ("none", "similarity", "inventory", "greedy", "barc", "barc-v2")
                    if pol in over
                },
                "paired_profit_diffs": {
                    k: round(float(v["profit_mean"]), 2)
                    for k, v in paired.items()
                    if "profit_mean" in v
                },
            }
            ab_rows = {r["policy"]: r for r in s14.get("seed41_v2_ablations", [])}
            if ab_rows:
                exp["seed41_dev_v2_diagnostics"] = {
                    k: {
                        "profit": round(float(ab_rows[k]["profit"]), 2),
                        "fulfilment_pct": round(100.0 * float(ab_rows[k]["fulfilment"]), 2),
                        "completion_pct": round(100.0 * float(ab_rows[k]["basket_completion_rate"]), 2),
                    }
                    for k in ("greedy", "barc", "barc-v2", "v2_no_service_floor", "v2_independent_ranking")
                    if k in ab_rows
                }
        facts["experimental_tradeoffs"] = exp

    return facts


def _collect_allowed_numbers(obj: Any, out: set[float] | None = None) -> set[float]:
    """Collect all verified numeric scalars (plus x100 percentage equivalents) from facts."""
    if out is None:
        out = {
            0.0, 1.0, 2.0, 4.0, 9.0, 12.0, 14.0, 15.0, 20.0, 24.0,
            41.0, 42.0, 43.0, 44.0, 60.0, 72.0, 85.0, 100.0, 110.0,
        }
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        val = float(obj)
        out.add(val)
        out.add(abs(val))
        out.add(val * 100.0)
        out.add(abs(val * 100.0))
        return out
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_allowed_numbers(v, out)
    return out


def verify_manager_grounding(
    text: str,
    cited_skus: list[str],
    facts: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
) -> None:
    """Reject LLM text that cites unknown SKUs or unverified numbers."""
    for sku in cited_skus:
        if sku not in catalog:
            raise ValueError(f"LLM cited unknown SKU: {sku}")
    for match in re.findall(r"\bSYN_[0-9]{3}\b", text.upper()):
        if match not in catalog:
            raise ValueError(f"LLM mentioned unknown SKU: {match}")

    allowed = _collect_allowed_numbers(facts)
    # Include computed V2 - V1 gap if Stage 14 facts exist
    s14 = facts.get("experimental_tradeoffs", {}).get("stage14_60sku_comprehensive", {})
    om = s14.get("overall_means", {})
    if "barc" in om and "barc-v2" in om:
        gap = round(float(om["barc-v2"]["profit"]) - float(om["barc"]["profit"]), 2)
        allowed.update({gap, abs(gap)})

    scrubbed = re.sub(r"\bSYN_[0-9]{3}\b", " ", text, flags=re.IGNORECASE)
    scrubbed = re.sub(r"\b(?:stage\s*\d+|v[12]|seed\s*\d+)\b", " ", scrubbed, flags=re.IGNORECASE)

    for raw_num in re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?", scrubbed):
        val = float(raw_num)
        if not any(abs(val - ref) <= max(0.06, abs(ref) * 0.005) for ref in allowed):
            raise ValueError(f"Unverified numeric claim in LLM output: {raw_num}")


def build_deterministic_manager_answer(facts: dict[str, Any], action_blocked: bool) -> str:
    """Build a concise, strictly grounded deterministic explanation from verified backend facts."""
    parts: list[str] = []
    if action_blocked:
        parts.append(
            "Read-only boundary: The manager assistant cannot place orders, modify inventory, "
            "or advance/reset the clock. Use Customer Shopping ('Place order') or Overview "
            "('Advance 12 hours' / 'Reset demo') for explicit state changes."
        )

    parts.append(
        f"Store {facts['store_id']} at simulation hour {facts['simulation_hour']} "
        f"({facts['catalog_skus']} catalog SKUs):"
    )

    if "inventory_and_forecasts" in facts:
        inv = facts["inventory_and_forecasts"]
        line = (
            f"Inventory & Forecasts: {inv['total_available_units']} total available units across the store, "
            f"{inv['zero_stock_sku_count']} zero-stock SKUs, and {inv['at_or_below_reorder_count']} SKUs at/below "
            f"reorder point. Projected 24h store demand is {inv['total_forecast_24h_units']:.2f} units."
        )
        if inv["queried_skus"]:
            q_desc = "; ".join(
                f"{r['sku']} ({r['name']}): {r['available']} avail, {r['on_order']} on order, "
                f"${r['price']:.2f}, 24h forecast {r['forecast_24h_units']:.2f}"
                for r in inv["queried_skus"]
            )
            line += f" Queried SKUs — {q_desc}."
        elif inv["top_low_stock_skus"]:
            top = inv["top_low_stock_skus"][0]
            line += (
                f" Lowest-stock alert: {top['sku']} ({top['name']}) has {top['available']} available "
                f"(reorder point {top['reorder_point']}, 24h forecast {top['forecast_24h_units']:.2f})."
            )
        parts.append(line)

    if "cascading_risks" in facts:
        cr = facts["cascading_risks"]
        s = cr["summary"]
        line = (
            f"Cascading Risk ({cr['horizon_hours']}h horizon): {s['primary_risk_skus']} primary-risk SKUs, "
            f"{s['secondary_risk_increase_skus']} SKUs with secondary cascade risk increases, and "
            f"{s['cascade_expected_unmet']:.2f} expected unmet units (down from "
            f"{s['independent_expected_unmet']:.2f} without substitution)."
        )
        if cr["top_sku_risks"]:
            r0 = cr["top_sku_risks"][0]
            line += (
                f" Highest exposure: {r0['sku']} ({r0['name']}, driver {r0['driver']}, "
                f"independent {100 * r0['independent_prob']:.1f}%, cascade {100 * r0['cascade_prob']:.1f}%)."
            )
        parts.append(line)

    if "barc_preview" in facts:
        bp = facts["barc_preview"]
        v1 = bp["barc_v1"]
        reps = (
            ", ".join(f"{k}: {v} units" for k, v in v1["replenishments"].items())
            if v1["replenishments"]
            else "no new orders within horizon"
        )
        parts.append(
            f"BARC V1 Preview (read-only, ${bp['review_budget']:.2f} review budget, "
            f"managed SKUs {', '.join(bp['managed_skus'])}): status {v1['solver_status']}, "
            f"objective {v1['objective']:.2f} (vs greedy {bp['greedy_baseline_objective']:.2f}), "
            f"planned spend ${v1['procurement_spend']:.2f}, replenishments [{reps}]."
        )

    if "experimental_tradeoffs" in facts:
        exp = facts["experimental_tradeoffs"]
        t_lines = [
            "BARC V1 is recommended as the balanced joint optimizer; BARC V2 remains experimental. "
            "Results are synthetic and policy-dependent."
        ]
        if "stage09_20sku_quick" in exp:
            s9 = exp["stage09_20sku_quick"]
            t_lines.append(
                f"Stage 09 (20 SKUs): BARC V1 differed from greedy by ${s9['barc_minus_greedy_profit']:.2f} mean profit, "
                f"{s9['barc_minus_greedy_fulfilment_pp']:.2f} pp fulfilment, and "
                f"{s9['barc_minus_greedy_completion_pp']:.2f} pp basket completion."
            )
        if "stage14_60sku_comprehensive" in exp:
            s14 = exp["stage14_60sku_comprehensive"]
            om = s14.get("overall_means", {})
            paired = s14.get("paired_profit_diffs", {})
            if "barc" in om and "barc-v2" in om and "greedy" in om:
                if "barc-v2 minus barc" in paired:
                    v2_gap = float(paired["barc-v2 minus barc"])
                else:
                    v2_gap = round(float(om["barc-v2"]["profit"]) - float(om["barc"]["profit"]), 2)
                sim_profit = om.get("similarity", {}).get("profit", 0.0)
                inv_profit = om.get("inventory", {}).get("profit", 0.0)
                t_lines.append(
                    f"Stage 14 ({s14['runs']} runs, 60 SKUs, 4 scenarios): BARC V1 averaged "
                    f"${om['barc']['profit']:.2f} profit and {om['barc']['fulfilment_pct']:.2f}% unit fulfilment, "
                    f"compared with greedy (${om['greedy']['profit']:.2f} profit, "
                    f"{om['greedy']['fulfilment_pct']:.2f}% fulfilment) and experimental BARC V2 "
                    f"(${om['barc-v2']['profit']:.2f} profit, {om['barc-v2']['fulfilment_pct']:.2f}% fulfilment, "
                    f"${om['barc-v2']['wastage_cost']:.2f} wastage; V2 minus V1 profit delta ${v2_gap:.2f}). "
                    f"Reactive similarity (${sim_profit:.2f}) and inventory-aware (${inv_profit:.2f}) policies "
                    f"earned slightly higher mean profit on 60 SKUs, so no policy is universally superior."
                )
        parts.append(" ".join(t_lines))

    return "\n\n".join(parts)


def answer_manager_query(
    conn,
    store_id: str,
    now_hour: int,
    question: str,
    catalog: dict[str, dict[str, Any]],
    subs_map: dict[str, list[dict[str, Any]]],
    risk_scores_fn: Callable[[Any, float], dict[str, Any]],
    root_dir: Path,
    *,
    llm_caller: Callable[[str, str, type[BaseModel]], dict[str, Any]] = default_llm_caller,
) -> dict[str, Any]:
    """Answer manager operational & experimental questions using verified read-only facts."""
    action_blocked = bool(_MUTATION_PATTERNS.search(question))
    tools = select_readonly_tools(question)
    facts = gather_verified_manager_facts(
        conn=conn,
        store_id=store_id,
        now_hour=now_hour,
        catalog=catalog,
        subs_map=subs_map,
        risk_scores_fn=risk_scores_fn,
        root_dir=root_dir,
        tools=tools,
        question=question,
    )

    if action_blocked:
        return {
            "mode": "deterministic_fallback",
            "model": None,
            "fallback_reason": "mutation_request_refused_readonly",
            "read_only": True,
            "action_blocked": True,
            "tools_used": tools,
            "answer": build_deterministic_manager_answer(facts, action_blocked=True),
            "verified_facts": facts,
        }

    sys_prompt = (
        "You are the read-only StockRescue Manager Assistant. Answer ONLY using the exact numbers "
        "and SKUs in VERIFIED_FACTS. Never invent prices, inventory counts, probabilities, or metrics. "
        "Recommend BARC V1 as the balanced joint optimizer and treat BARC V2 as experimental, stating "
        "policy trade-offs honestly without claiming universal superiority. "
        "Return JSON with keys: answer (string) and cited_skus (array of SYN_XXX strings)."
    )
    user_prompt = f"QUESTION: {question}\nVERIFIED_FACTS: {json.dumps(facts)}"

    try:
        raw = llm_caller(sys_prompt, user_prompt, ManagerLLMOutput)
        model_used = str(raw.pop("_model", "")) or None
        parsed = ManagerLLMOutput.model_validate(raw)
        verify_manager_grounding(parsed.answer, parsed.cited_skus, facts, catalog)
        return {
            "mode": "gemini",
            "model": model_used,
            "fallback_reason": None,
            "read_only": True,
            "action_blocked": False,
            "tools_used": tools,
            "answer": parsed.answer,
            "verified_facts": facts,
        }
    except GenAIError as exc:
        return {
            "mode": "deterministic_fallback",
            "model": None,
            "fallback_reason": f"{exc.kind}: {exc}",
            "read_only": True,
            "action_blocked": False,
            "tools_used": tools,
            "answer": build_deterministic_manager_answer(facts, action_blocked=False),
            "verified_facts": facts,
        }
    except (ValidationError, ValueError, TypeError) as exc:
        return {
            "mode": "deterministic_fallback",
            "model": None,
            "fallback_reason": f"invalid_output: {exc}",
            "read_only": True,
            "action_blocked": False,
            "tools_used": tools,
            "answer": build_deterministic_manager_answer(facts, action_blocked=False),
            "verified_facts": facts,
        }
