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
