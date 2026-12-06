# StockRescue

**Stockout risk prediction, compatible product substitution, and joint replenishment optimization for quick-commerce dark stores.**

StockRescue addresses a core operational trade-off in micro-fulfilment: when an item stocks out, reactive substitution shifts demand onto adjacent SKUs and can trigger secondary stockouts down the shelf. StockRescue models that demand propagation across a 24-hour horizon, recommends compatible multi-pack replacements with explicit customer confirmation, and coordinates replenishment and substitute quotas using OR-Tools CP-SAT (**BARC** — **Basket-Aware Risk and Cascade Control**).

---

## Live Demo

**Live Demo:** [Launch StockRescue](https://stockrescue-production.up.railway.app/)

The application is deployed on Railway using Docker. The public demonstration includes inventory intelligence, cascading stockout prediction, BARC optimization previews, experimental comparisons, and Gemini-powered assistants.

> The service may experience a cold start after inactivity. All operational data is synthetic and intended for demonstration purposes.

---

## Project Highlights

- **85 synthetic experiments** across **6 policies** and **4 operational scenarios** (`72` main evaluation runs on seeds `42–44` plus `13` development ablations on seed `41`).
- **82 passing automated tests** covering data pipelines, forecasting, basket graphs, substitution compatibility, SimPy conservation, OR-Tools constraints, FastAPI security, and GenAI fallbacks.
- **BARC V1** achieved a **16.19% simulated profit improvement** over no substitution (`$1,965.91` vs `$1,691.95`) and **18.70% fewer stockout events** than similarity-based substitution (`1,000.5` vs `1,230.6`) across the 72-run evaluation.

---

## Architecture

```mermaid
flowchart LR
  UI["React 19 + TypeScript SPA"] -->|"/api/* (Vite proxy / StaticFiles)"| API["FastAPI (src/api.py)"]
  API --> DB[("SQLite Ledger\nconsole.sqlite")]
  API --> RISK["Cascade Risk Engine\n(src/risk.py)"]
  API --> REC["Substitute Engine\n(src/recommendation.py)"]
  API --> BARC["BARC CP-SAT Optimizer\n(src/optimization.py)"]
  API --> AI["Read-Only Assistants\n(src/assistant.py)"]
  AI -.->|"Optional (default off)"| GEM["Google Gemini API"]
```

---

## BARC Optimization: V1 vs V2

**BARC (Basket-Aware Risk and Cascade Control)** formulates joint replenishment and substitute allocation over a 24-hour horizon (`6 × 4h` periods):

- **BARC V1 (`joint`, recommended):** Solves an integer program over affected high-risk SKUs and their compatible substitutes. Protects direct demand against 110% of the cumulative forecast, enforces a per-review procurement budget (`$60.00` default) and store capacity, models multi-pack equivalence, and optimizes expected net contribution (sold margin minus holding, expiry, and `$0.25`/unmet unit service penalty) plus an item-level basket service bonus.
- **BARC V2 (`v2`, experimental):** Replaces the item-level bonus with representative-basket completion terms, an 85% service-floor constraint with penalized slack, and a cascade-weighted redirection penalty (`0.40`). Across the 72-run Stage 14 evaluation, V2 did not outperform V1 or simpler baselines in aggregate profit and remains experimental.

---

## Application Features

- **Executive Overview:** Realized revenue, basket completion rate, inventory health distribution, trailing 24h demand vs fulfilment, high-risk SKUs, and recent orders.
- **Inventory Intelligence:** Sortable, filterable 100-SKU ledger with sticky headers, bounded scrolling, reorder thresholds, and per-SKU 24h demand forecasts.
- **Risk Intelligence:** Directed SVG demand-propagation graph linking primary-risk SKUs to downstream substitutes, paired with independent vs cascade-aware stockout probability charts and conditional attribution disclosures.
- **BARC Decision Lab:** Read-only optimization preview distinguishing requested units from physical supply packs, with solver status, budget utilization, and decision explanations.
- **Research & Benchmarking:** Interactive Stage 14 (60 SKUs, 4 scenarios, 6 policies) and Stage 09 (20 SKUs) experimental comparison tables, paired differences, and seed-41 ablations.
- **Customer Storefront & Assistants:** Category-filtered catalog, explicit substitute comparison and acceptance before atomic checkout, plus optional read-only Gemini assistants with deterministic offline fallbacks.

---

## Screenshots

| Executive Overview | Inventory Intelligence |
| --- | --- |
| ![Executive Overview](docs/screenshots/01_overview.png) | ![Inventory Intelligence](docs/screenshots/02_inventory.png) |

| Risk Intelligence & Propagation Graph | BARC Decision Lab |
| --- | --- |
| ![Risk Intelligence](docs/screenshots/03_risks.png) | ![BARC Decision Lab](docs/screenshots/04_barc.png) |

| Research & Benchmarking | Customer Storefront & Assistant |
| --- | --- |
| ![Research & Benchmarking](docs/screenshots/05_research.png) | ![Customer Storefront](docs/screenshots/06_storefront.png) |

---

## Verified Stage 14 Experimental Findings

Stage 14 evaluated **6 policies** across **4 synthetic scenarios** (`normal`, `demand-surge`, `supplier-disruption`, `perishable-inventory`), **3 evaluation seeds** (`42`, `43`, `44`), **60 SKUs**, 1 warm-up day, and 7 scored days (**72 main runs** plus **13 seed-41 V2 ablations**; 100% demand-conserved and budget-compliant).

All six policies begin from a **common 1-day substitution-enabled warm-up** using the similarity policy before the 7-day scored window diverges. This ensures identical starting inventory and order history at `t = 24h` (and explains why even `No substitution` records carry-over prior-substitution stockouts from warm-up batches).

| Policy | Mean Profit ($) | Unit Fulfilment | Basket Completion | Stockout Events | Role / Observation |
| --- | ---: | ---: | ---: | ---: | --- |
| Similarity | `$1,979.91` | `48.1%` | `24.6%` | `1,230.6` | Full-catalog reactive baseline; highest raw mean profit |
| Inventory-aware | `$1,976.73` | `48.2%` | `24.9%` | `1,220.9` | Full-catalog reactive baseline prioritizing stock above reorder point |
| **BARC V1** | **`$1,965.91`** | **`49.2%`** | **`25.0%`** | **`1,000.5`** | **Recommended joint optimizer** (`+$7.51` profit, `+0.23 pp` fulfilment vs Greedy) |
| BARC V2 (Exp) | `$1,965.63` | `49.0%` | `24.8%` | `1,005.2` | Experimental service-floor variant (`-$0.28` profit, `-0.16 pp` fulfilment vs V1) |
| Greedy | `$1,958.40` | `48.9%` | `25.1%` | `999.8` | Myopic subset planning baseline |
| No substitution | `$1,691.95` | `45.9%` | `20.4%` | `824.8` | Baseline without scored substitute offers |

**Limitations:** All results derive from synthetic dark-store simulations rather than commercial POS logs. Because BARC plans over a bounded subset of high-risk SKUs while full-catalog reactive baselines (`Similarity`, `Inventory-aware`) operate across all 60 SKUs without a planning subset cap, reactive baselines achieve higher raw profit in 60-SKU runs while BARC V1 achieves the highest unit fulfilment (`49.2%`) and 18.70% fewer stockouts than `Similarity`. No policy dominates every scenario and metric, and cascade stockout indicators reflect conditional batch-accounting attribution rather than isolated single-order causal proof.

---

## Tech Stack

- **Backend & Optimization:** Python 3.12, FastAPI, Uvicorn, Pydantic v2, SQLite, OR-Tools CP-SAT, SimPy, scikit-learn, NumPy, pandas, Google GenAI SDK (`google-genai`)
- **Frontend:** React 19, TypeScript, Vite, Recharts, Lucide Icons
- **Offline Research Pipeline:** DuckDB, NetworkX, LightGBM, PyArrow, Sentence-Transformers

---

## Local Development

**Prerequisites:** Python 3.12 and Node.js 22+. A fresh clone runs immediately using the included synthetic store snapshot (`dataset/synthetic/dark_store_1s_2d_seed42.sqlite`) and verified evaluation summaries—no external dataset downloads or Gemini API keys are required.

```powershell
# 1. Create virtual environment & install dependencies
#    Use requirements-runtime.txt for lightweight API/UI execution only,
#    or requirements.txt to also run offline training/benchmarking notebooks and tests.
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt

# 2. Optional: configure environment (.env.example defaults GENAI_ENABLED=false)
Copy-Item .env.example .env

# 3. Start FastAPI backend (single worker; creates ephemeral console.sqlite in artifacts/demo/)
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# 4. In a second terminal, install & start Vite frontend
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open `http://127.0.0.1:5173` (or API docs at `http://127.0.0.1:8000/docs`).

> **Demo storage, resets, and container lifecycle:** Checkout and time-advance actions mutate only the mutable SQLite copy at `artifacts/demo/console.sqlite`. Clicking **Reset demo** restores it from the immutable `dark_store_1s_2d_seed42.sqlite` snapshot. In container deployments, an in-place container restart preserves the container's writable layer (`console.sqlite`), whereas **container replacement or redeployment** wipes ephemeral disk state and re-initializes from the seed snapshot.

---

## Docker Production Launch

The multi-stage [Dockerfile](Dockerfile) builds the React bundle, installs only lightweight runtime Python dependencies ([requirements-runtime.txt](requirements-runtime.txt)), and serves both the API and SPA from a single FastAPI process (`PORT=8000`, `GENAI_ENABLED=false`, `STOCKRESCUE_PUBLIC_DEMO=true`):

```bash
docker build -t stockrescue:1.0.0 .
docker run --rm -p 8000:8000 -e PORT=8000 stockrescue:1.0.0
```

Open `http://127.0.0.1:8000`.

---

## Configuration

| Variable | Default (Local) | Default (Docker) | Purpose |
| --- | --- | --- | --- |
| `PORT` | `8000` | `8000` | HTTP listen port |
| `STOCKRESCUE_PUBLIC_DEMO` | `false` | `true` | Disables `/api/demo/reset` & `/api/demo/advance` (`403`), caps solver `time_limit` to `1.0s`, enforces concurrency & rate limits (`429`) |
| `GENAI_ENABLED` | `false` | `false` | Enables Google Gemini integration; deterministic fallback runs when `false` or unavailable |
| `GEMINI_API_KEY` | — | — | Backend-only Gemini credential (never exposed to browser) |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | `gemini-3.5-flash-lite` | Configured Gemini model |
| `STOCKRESCUE_DEMO_DIR` | `artifacts/demo` | `artifacts/demo` | Directory for mutable `console.sqlite` |

> **Public demo inventory note:** When deployed with `STOCKRESCUE_PUBLIC_DEMO=true`, visitors share a single `console.sqlite` instance per container. Time-advance and reset endpoints are disabled (`403`) and checkout/optimization requests are rate-limited (`12/min`, `429`) to prevent shared-state abuse; full multi-hour simulation control is enabled in local mode (`STOCKRESCUE_PUBLIC_DEMO=false`).

---

## Datasets & Research Reproduction

External research datasets are **not redistributed** in this repository in accordance with their respective terms. The runtime application and synthetic dark-store simulator operate independently without them:

- **M5 Forecasting (Walmart):** [Kaggle M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
- **Instacart Market Basket:** [Kaggle Instacart Market Basket Analysis](https://www.kaggle.com/competitions/instacart-market-basket-analysis)
- **Amazon ESCI Shopping Queries:** [amazon-science/esci-data](https://github.com/amazon-science/esci-data)

To regenerate the synthetic seed snapshot locally, run the test suite, or reproduce Stage 14 experiments (requires full `requirements.txt`):

```powershell
# Regenerate the 2-day synthetic store seed (no external datasets required)
.\.venv\Scripts\python.exe -m src.simulator smoke

# Run Stage 14 multi-scenario evaluation (writes under artifacts/evaluation/comprehensive/)
.\.venv\Scripts\python.exe -m src.evaluation comprehensive

# Run the Python test suite
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Future Improvements

- Expand BARC subset coverage beyond high-risk SKUs using warm-started decomposition to close the profit gap with full-catalog reactive baselines on 60+ SKU catalogs.
- Replace shared per-instance SQLite demo state with isolated per-session storage for concurrent multi-user public deployments.
- Add client-side code splitting for Recharts/Lucide bundles to reduce initial JavaScript payload size.
