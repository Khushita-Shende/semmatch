# SemMatch — Semantic Transaction Matching

A FastAPI-based AI system for matching equivalent financial transaction records across heterogeneous platforms using **sentence embeddings**, **fuzzy string similarity (`rapidfuzz`)**, and an ensemble of **gradient-boosted / calibrated ML classifiers** (`XGBoost`, `LightGBM`, `CatBoost`, `scikit-learn`).

## Key Endpoints (`app.py`)
- `GET /` — Interactive web dashboard (`index.html`)
- `GET /api/overview` — Summary metrics and dataset stats
- `GET /api/search` — Search and inspect transaction records
- `GET /api/queue` — Human-review queue for ambiguous matches
- `POST /api/resolve` — Resolve/approve a flagged match
- `POST /api/upload-match` — Upload CSV files and run batch matching
- `POST /api/match-custom` — Match custom transaction pairs on demand
- `GET /api/export-matches` — Export matched results as CSV
- `GET /api/sample-csv/{which}` — Download sample input CSVs
- `POST /api/reset-demo` — Reset demo state

## Quick Start
```bash
pip install -r requirements.txt
uvicorn app:app --reload
```
Open `http://localhost:8000` in your browser.

## Results & Visualizations
The repository includes evaluation figures (`Figure_1.png`–`Figure_11.png`) generated during model benchmarking and threshold analysis.
