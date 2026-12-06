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

## Stage 09 ? Matched policy evaluation

Run `python -m src.evaluation quick` for seeds 42, 43 and 44, a common one-day similarity-policy warm-up and seven scored days in one 20-SKU store. Every policy receives the same customer stream, keyed customer preferences, per-SKU supplier delays, four-hour reviews and 60.00 review budget. Inventory-aware offers prioritize physical stock above the reorder point after filling the pack. Greedy and BARC share the Stage 08 planning inputs and objectives.

Quick mode also runs three fixed BARC variants on the first seed: a 2.00 unmet-unit penalty (default 0.25), zero basket utility, and independent-risk subset ranking. Direct-demand reserves remain active in the ranking ablation. Extended mode uses 14 days and evaluates variants on every seed. Both accept `--days`, `--seeds`, `--warmup`, `--solver-limit` and `--output`.

Results under `artifacts/evaluation/<mode>/` include per-run metrics, paired differences, summary statistics and a profit/fulfilment plot. Procurement measures order commitments. Profit uses sold-unit costs. The induced-stockout count covers earlier substitute reservations in the same basket that suffice to explain a later shortage. Cross-order attribution is unresolved.

## Stage 10 ? Local operations console

From the project root, launch the API and React frontend in separate PowerShell terminals.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run dev
```

Open http://127.0.0.1:5173 for the console or http://127.0.0.1:8000/docs for the API. The API seeds a persistent demo copy in `artifacts/demo/console.sqlite` from the existing two-day synthetic store snapshot. The simulation clock stays at hour 48. Orders change the demo ledger and optimization returns a preview. Experimental Results reads the saved Stage 09 quick summary. Basket associations use the separate Instacart benchmark namespace.
