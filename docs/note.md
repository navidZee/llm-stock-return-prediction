# Notes

Explanations saved with the `tn` command, newest at the bottom. Each entry: the topic, the date, the explanation, and terms to search.
The main documentation is in [PROJECT_GUIDE.md](PROJECT_GUIDE.md).

---

## DuckDB in memory, and the interim folder — 2026-10-20

*(Your note, lightly edited.)* We use DuckDB **in memory**. The `data/interim/` folder is our **extracted data** (`prices.py` does the extracting).

*(Added for accuracy, checked against the code.)*
- **In memory** means no database file: `duckdb.connect()` with no file name (`news.py:23`, `build_dataset.py:35`) creates a temporary database that disappears when the command ends. Only the Parquet files stay on disk.
- **Prices extraction** (zip → `data/interim/prices.parquet`) is `prices_zip_to_parquet` in `prices.py`. It uses `zipfile`, `pandas` and `pyarrow`, not DuckDB.
- **News extraction** (CSV → `data/interim/news.parquet`) is in `news.py`, and it does use DuckDB.
- **Next step:** `build_dataset.py` (DuckDB again) reads `data/interim/` and writes `data/processed/` (train, val, test, universe). `prices.py` also has `build_price_features`, which computes forward returns with DuckDB.

**Terms to search:** "in-memory database", "ETL (extract, transform, load)", "intermediate data".
