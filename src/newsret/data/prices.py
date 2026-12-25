"""Daily prices -> forward returns and trailing liquidity.

The FNSPID price zip holds one CSV per ticker (``full_history/<TICKER>.csv``) with
columns ``date, open, high, low, close, adj close, volume`` in varying order.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PRICE_SCHEMA = pa.schema([
    ("symbol", pa.string()),
    ("date", pa.date32()),
    ("close", pa.float64()),
    ("adj_close", pa.float64()),
    ("volume", pa.float64()),
])


def prices_zip_to_parquet(zip_path: str | Path, out_path: str | Path) -> int:
    """Convert the per-ticker CSVs into one long parquet table. Returns the row count."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with zipfile.ZipFile(zip_path) as zf, pq.ParquetWriter(out_path, PRICE_SCHEMA) as writer:
        members = [m for m in zf.namelist()
                   if m.startswith("full_history/") and m.endswith(".csv") and "__MACOSX" not in m]
        for i, member in enumerate(sorted(members)):
            with zf.open(member) as fh:
                df = pd.read_csv(fh)
            df.columns = [c.strip().lower() for c in df.columns]
            if not {"date", "close", "adj close", "volume"} <= set(df.columns) or df.empty:
                continue
            df = pd.DataFrame({
                "symbol": Path(member).stem.upper(),
                "date": pd.to_datetime(df["date"], errors="coerce").dt.date,
                "close": pd.to_numeric(df["close"], errors="coerce"),
                "adj_close": pd.to_numeric(df["adj close"], errors="coerce"),
                "volume": pd.to_numeric(df["volume"], errors="coerce"),
            }).dropna(subset=["date", "adj_close"])
            writer.write_table(pa.Table.from_pandas(df, schema=PRICE_SCHEMA, preserve_index=False))
            rows += len(df)
            if (i + 1) % 500 == 0:
                print(f"  prices: {i + 1}/{len(members)} tickers, {rows:,} rows")
    return rows


def build_price_features(con: duckdb.DuckDBPyConnection, prices_parquet: str | Path,
                         horizon_days: int, liquidity_window: int) -> None:
    """Create table ``px`` with, per (symbol, trading day):

    * ``fwd_ret``  : % return from today's close to the close ``horizon_days`` trading days later
    * ``dollar_vol``: trailing mean of close*volume over ``liquidity_window`` days (incl. today)
    """
    con.execute(f"""
        CREATE OR REPLACE TABLE px AS
        WITH p AS (
            SELECT DISTINCT ON (symbol, date) symbol, date, close, adj_close, volume
            FROM read_parquet('{Path(prices_parquet).as_posix()}')
            WHERE adj_close > 0 AND close > 0
            ORDER BY symbol, date
        )
        SELECT symbol, date, close, adj_close,
               (LEAD(adj_close, {horizon_days}) OVER w / adj_close - 1) * 100 AS fwd_ret,
               LEAD(date, {horizon_days}) OVER w AS exit_date,
               AVG(close * volume) OVER (w ROWS BETWEEN {liquidity_window - 1} PRECEDING AND CURRENT ROW)
                   AS dollar_vol,
               COUNT(*) OVER (w ROWS BETWEEN {liquidity_window - 1} PRECEDING AND CURRENT ROW) AS hist_days
        FROM p
        WINDOW w AS (PARTITION BY symbol ORDER BY date)
    """)
