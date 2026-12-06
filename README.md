# StockRescue AI

A learning-first quick-commerce inventory intelligence, basket recovery, and cascading stockout prevention system.

## Project Structure

```text
stockRescue/
├── dataset/
│   ├── raw/          # Original downloaded datasets (M5, Instacart, Amazon ESCI)
│   ├── processed/    # Cleaned, normalized Parquet outputs (and samples/)
│   └── synthetic/    # Reserved for future synthetic dark-store simulation
├── src/
│   └── data_pipeline.py
├── tests/
│   └── test_data_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Use Python 3.12 with the existing `.venv` virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Usage (Stage 00 & Stage 01)

Verify raw dataset files (headers, Parquet metadata, file sizes, LFS pointer check):

```powershell
python -m src.data_pipeline --verify
```

Inspect raw dataset schemas, row counts, keys, and data quality:

```powershell
python -m src.data_pipeline --inspect
```

Run deterministic sample preprocessing:

```powershell
python -m src.data_pipeline --dataset m5 --sample
python -m src.data_pipeline --dataset instacart --sample
python -m src.data_pipeline --dataset esci --sample
```

Run full preprocessing (writes compressed Parquet to `dataset/processed/`):

```powershell
python -m src.data_pipeline --dataset all --full
```

Pass `--overwrite` to replace existing processed outputs.

Run automated tests:

```powershell
pytest -v
```

## Stage 02: Demand Forecasting (M5)

Train baselines and LightGBM on a deterministic 100-series subset and evaluate a 7-day recursive horizon:

```powershell
python -m src.forecasting train --n-series 100 --horizon 7
```

Run 7-day recursive inference with the saved model:

```powershell
python -m src.forecasting predict --n-series 100 --horizon 7
```

## Stage 03: Basket Intelligence (Instacart)

Mine co-purchase associations from 100,000 complete prior orders, evaluate on held-out train orders, and inspect product associations:

```powershell
python -m src.basket mine --n-orders 100000
python -m src.basket evaluate --n-eval-orders 10000 --k 10
python -m src.basket lookup --product-id 24852 --top-k 5
```

## Stage 04: Substitute Recommendation (ESCI)

Run the bounded 2,000-query ESCI benchmark (`TF-IDF` vs `all-MiniLM-L6-v2`):

```powershell
python -m src.recommendation benchmark --n-test-queries 2000 --batch-size 64 --k 5
```

## Stage 05: Virtual Dark Store Simulation

Run a 2-day smoke test or a 30-day dark store simulation:

```powershell
python -m src.simulator smoke
python -m src.simulator run --stores 1 --days 30 --seed 42
```

## Stage 06: Stockout Risk Prediction

Predict SKU stockout risk or evaluate chronological snapshots on the simulation database:

```powershell
python -m src.risk predict --db-path dataset/synthetic/dark_store_1s_30d_seed42.sqlite --horizon 24
python -m src.risk evaluate --db-path dataset/synthetic/dark_store_1s_30d_seed42.sqlite --horizons 6 12 24
```

## Stage 07: Cascading Stockout Prediction

Predict cascading stockout risks and compare independent vs cascade-aware risk over chronological snapshots:

```powershell
python -m src.risk cascade --db-path dataset/synthetic/dark_store_1s_30d_seed42.sqlite --horizon 24
python -m src.risk evaluate-cascade --db-path dataset/synthetic/dark_store_1s_30d_seed42.sqlite --horizon 24
```

## Stage 08 — BARC joint optimization

Compare greedy allocation with OR-Tools CP-SAT on the same read-only synthetic store snapshot.

```powershell
python -m src.optimization --time-limit 2 --acceptance 0.65
```

The demo uses the saved Stage 07 cascade rankings at hour 672, two affected SKUs and their compatible alternatives. Six four-hour periods protect direct service against 110% of the cumulative Stage 06 demand forecast. Each offer reserves a full pack. Rejected stock incurs holding and applicable expiry cost through the horizon. New orders share a 60-unit currency budget, store-wide free space and per-SKU supplier limits from the synthetic reorder quantities.

The reported objective combines expected net contribution with a synthetic basket-service bonus of up to 0.50 per served requested unit, weighted by prior multi-line basket frequency. Net contribution includes sold-unit margin, holding, expiry and a separate 0.25 service cost per unmet unit. CP-SAT uses millionth-unit coefficients and breaks ties by buying fewer units. Stage 07's unmet-demand reduction measures a different comparison. Neither result establishes realized profit or abandonment impact.

The simulator accepts `--policy barc` on its `run` command. It replans every four hours using four seeded cascade scenarios, applies first-period offer quotas after checking live customer constraints, and schedules purchases with the simulator's delivery delays. Unmanaged SKUs use the remaining review budget and space. A time limit or infeasibility triggers the greedy policy. The default simulator policy is the existing reorder-point policy.

## Stage 09: Matched policy evaluation

Run `python -m src.evaluation quick` for seeds 42, 43 and 44, a common one-day similarity-policy warm-up and seven scored days in one 20-SKU store. Every policy receives the same customer stream, keyed customer preferences, per-SKU supplier delays, four-hour reviews and 60.00 review budget. Inventory-aware offers prioritize physical stock above the reorder point after filling the pack. Greedy and BARC share the Stage 08 planning inputs and objectives.

Quick mode also runs three fixed BARC variants on the first seed: a 2.00 unmet-unit penalty (default 0.25), zero basket utility, and independent-risk subset ranking. Direct-demand reserves remain active in the ranking ablation. Extended mode uses 14 days and evaluates variants on every seed. Both accept `--days`, `--seeds`, `--warmup`, `--solver-limit` and `--output`.

Results under `artifacts/evaluation/<mode>/` include per-run metrics, paired differences, summary statistics and a profit/fulfilment plot. Procurement measures order commitments. Profit uses sold-unit costs. The induced-stockout count covers earlier substitute reservations in the same basket that suffice to explain a later shortage. Cross-order attribution is unresolved.

## Stage 10?11: Local operations console and final demo

Use Python 3.12 and Node.js 22.12+ for the console. From the project root, install dependencies and start the API in one PowerShell terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Start the React app in a second terminal.

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open the [console](http://127.0.0.1:5173) or [API documentation](http://127.0.0.1:8000/docs). Vite proxies requests to FastAPI. FastAPI stores orders and inventory in `artifacts/demo/console.sqlite` and calls the existing forecasting, compatibility, cascade and OR-Tools engines. Overview KPIs use the order and inventory ledgers. Experimental Results reads `artifacts/evaluation/quick/summary.json`. Basket associations use the separate Instacart benchmark namespace.

### Demo walkthrough

1. In Overview, select **Reset demo** and confirm. The API initializes a demo copy at hour 48 from the existing seed-42 two-day SQLite snapshot. Reset discards demo orders, stock changes and the active basket.
2. In Customer Shopping, search for `SYN_001`. Add both available units to the basket and place the order. Add the same SKU again when its availability reaches zero.
3. Explicitly accept a compatible alternative and place the order. Check Inventory for the substitute's physical pack deduction. Check Overview for the receipt and updated totals.
4. Open **Risk Intelligence** to review independent and cascade estimates and incoming redirected demand. Open **BARC Optimization** and select **Preview decisions** to inspect suggested allocations and orders.
5. In Overview, **Advance 12 hours** processes scheduled receipts and expiry. **Reset demo** restores the initial snapshot. The demo supports a maximum of 14 days beyond the initial hour.

The seed snapshot is `dataset/synthetic/dark_store_1s_2d_seed42.sqlite`. If it is missing, run `python -m src.simulator smoke` to generate the seed at its default path, then use **Reset demo**. Keep a copy of saved Stage 09 and basket benchmark artifacts when moving the project. Those views report missing artifacts explicitly. Reset reads the seed and replaces only the demo database. Run the local API with its default single worker.

### Experimental results and limitations

Across three matched Stage 09 seeds, BARC versus greedy averaged **+41.04 realized profit**, **+0.65 percentage points unit fulfilment** and **1.24 percentage points lower basket completion**. These are synthetic results. Stockout attribution is limited to directly attributable same-basket substitution events. The console uses a bounded eight-scenario cascade estimate. Advancing time processes stock events with the existing simulator inventory rules. Manual checkout supplies new customer demand, and BARC decisions stay in preview.

## Stage 12: Simulation realism

```powershell
python -m src.evaluation scenario-smoke
```

The smoke run prints results for one seed, one warm-up day and two scored days. It compares no substitution, similarity ranking and inventory-aware ranking on 60 SKUs. Use `--skus` for 60-100 SKUs. The richer catalog includes three brands per product type, multiple pack sizes and shared dietary traits. Pass a `Scenario` to `run_simulation` to configure the inputs. Stage 09 quick and extended modes keep their original settings.

| Scenario | Synthetic inputs |
| --- | --- |
| Normal | Hourly demand profile with 8-20 hour supplier lead times |
| Demand surge | Double the arrival rate daily from 16:00 up to 21:00 |
| Supplier disruption | Add 18 hours for dairy, bakery and produce orders placed during the first 24 scored hours |
| Perishable inventory | One-day shelf life for bakery and produce, two days for dairy |

Within each scenario, policies share customer events, preferences, keyed supplier lead times and a 60.00 budget per four-hour review. Fresh receipts start their shelf life on arrival. Batches become unavailable at expiry. Procurement measures committed orders, while profit deducts sold-unit costs, holding and wastage.

Stockout logs distinguish shortages covered by restoring unexpired, previously sold substitute packs from shortages that also require releasing same-basket reservations. The batch comparison holds other withdrawals, receipts and expiry fixed. The matched no-substitution run separately reports which original requests were short in only one policy. Those differences include changes in basket decisions and replenishment. They cannot isolate individual causal chains.

## Stage 13: BARC V2 service-level planning

Run `python -m src.evaluation service-dev` for the bounded seed-41 comparison (60 SKUs, one warm-up day, two scored days). All three policies use the same basket sampling rule, decision budget, forecasts and four-hour review interval. Each samples up to four complete patterns from the latest 128 observed requested baskets, fitting them into period demand with at most 14 managed SKUs. Forecast completions refer to that sample across overlapping 24-hour plans. Realized basket completion comes from distinct simulated customer orders.

Select V1 with `--policy barc` or V2 with `--policy barc-v2` on the simulator's `run` command. V2 adds 3.00 per expected completed representative basket to expected net contribution, charges 2.00 per expected requested unit below an 85% target, and charges 0.40 per expected redirected physical pack weighted by its supply SKU's cascade stockout probability. Net contribution already includes the 0.25 unmet-unit service cost. V2 replaces the V1 item-level basket bonus. Each complete basket consumes offers for every required line. With k substitute lines and independent acceptance decisions, its completion probability is acceptance raised to k. The service constraint uses conservative thousandths of a unit and allows penalized slack.

Use `--completion-value`, `--unmet-penalty`, `--service-target`, `--slack-cost`, and `--cascade-cost` to change those synthetic assumptions. V2 retains the greedy fallback and caps CP-SAT at three seconds per review. Only first-period quotas are available to arriving customers. The simulator checks actual availability, dietary constraints, customer budgets and acceptance at order time.

## Stage 14: Comprehensive evaluation

Run a bounded smoke check or the full 72-run multi-scenario comparison (plus development seed-41 V2 ablations and sensitivity runs):

```powershell
.\.venv\Scripts\python.exe -m src.evaluation comprehensive-smoke
.\.venv\Scripts\python.exe -m src.evaluation comprehensive
```

`comprehensive` freezes 60 SKUs, 1 warm-up day, 7 scored days, seeds `42 43 44`, and a 3.0s solver limit across all four scenarios (`normal`, `demand-surge`, `supplier-disruption`, `perishable-inventory`) and six policies (`none`, `similarity`, `inventory`, `greedy`, `barc`, `barc-v2`). Bounded V2 ablations and sensitivity runs execute separately on development seed `41` (`1+2` days). Outputs are written under `artifacts/evaluation/comprehensive/` (`checkpoint.jsonl`, `runs.csv`, `scenario_summary.csv`, `paired_differences.csv`, `paired_summary.csv`, `ablation_seed41.csv`, `comparison.png`, `summary.json`) without modifying earlier stage artifacts. Re-running the command resumes from `checkpoint.jsonl` and skips completed matching runs; pass `--overwrite` to restart from scratch. Cascade stockout metrics reflect conditional batch-accounting indicators and matched counterfactual differences rather than proven single-order causality.

## Stage 15: Read-only GenAI assistants (Google Gemini API)

Customer Shopping includes a natural-language **Shopping assistant** (extracting validated product type, quantity, budget, dietary restrictions, and substitution preferences into live catalog/substitute lookups with explicit approval before checkout), and the sidebar includes a **Manager Assistant** explaining live inventory, 24h forecasts, cascading stockout risks, BARC V1 preview decisions, and Stage 09/14 experimental policy trade-offs (keeping BARC V1 as recommended and BARC V2 as experimental).

Copy `.env.example` to `.env` in the project root and configure your Gemini settings (credentials stay backend-only; deterministic grounded fallbacks run automatically if `GENAI_ENABLED=false`, quota is exhausted, or any API/network/validation error occurs):

```powershell
Copy-Item .env.example .env
# Edit .env: GEMINI_API_KEY, GEMINI_MODEL, GENAI_ENABLED,
# GENAI_TIMEOUT_SECONDS=15, GENAI_MAX_OUTPUT_TOKENS=512, GENAI_MAX_CALLS_PER_MINUTE=8
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
npm.cmd --prefix frontend run dev
```

All assistant endpoints (`/api/assistant/status`, `/api/assistant/customer`, `/api/assistant/manager`) run with SQLite `PRAGMA query_only = ON`, bound input length/output tokens/rate/retries, and never place orders or mutate stock.
