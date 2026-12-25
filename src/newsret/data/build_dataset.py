"""Build (date, stock, news text, forward return) instances, as in Sec. 3.1 / App. A.1.

For every weekly date ``t`` (default Thursday):

* universe(t)  = top-``universe_size`` stocks by trailing average dollar volume, measured on
  the last trading day *before* t (point-in-time, no look-ahead), price >= ``min_price``;
* target       = % return from the close of the first trading day >= t to the close
  ``horizon_days`` trading days later;
* news         = items with timestamp in ``[t - lookback_days, t)`` (strictly before t),
  concatenated chronologically. Only instances with at least one news item are kept.

Splits are by date. A training/validation row is dropped if its forward-return window ends
on or after the start of the next split, so no target overlaps a later split.

Outputs in ``processed_dir``: ``train/val/test.parquet`` (instances), ``universe.parquet``
(all universe members incl. those without news, for the equal-weighted benchmark) and
``stats.json`` (paper Table 2 analogue).
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd

from newsret.config import DataConfig
from newsret.data.prices import build_price_features

SEP = "\n"


def build_dataset(cfg: DataConfig, prices_parquet: str | Path, news_parquet: str | Path,
                  con: duckdb.DuckDBPyConnection | None = None) -> dict:
    con = con or duckdb.connect()
    out_dir = Path(cfg.processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Computing forward returns and liquidity ...")
    build_price_features(con, prices_parquet, cfg.horizon_days, cfg.liquidity_window)

    # market calendar: days on which a reasonable number of stocks traded
    con.execute("""
        CREATE OR REPLACE TABLE cal AS
        SELECT date FROM px GROUP BY date HAVING COUNT(*) >= 20 ORDER BY date
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE dates AS
        WITH d AS (
            SELECT CAST(x AS DATE) AS t
            FROM range(DATE '{cfg.start_date}', DATE '{cfg.end_date}' + INTERVAL 1 DAY, INTERVAL 1 DAY) r(x)
            WHERE isodow(x) = {cfg.weekday + 1}
        )
        SELECT t,
               (SELECT MIN(date) FROM cal WHERE date >= t) AS entry_date,
               (SELECT MAX(date) FROM cal WHERE date < t) AS prev_date
        FROM d
    """)
    con.execute("DELETE FROM dates WHERE entry_date IS NULL OR prev_date IS NULL OR entry_date - t > 4")

    print("Selecting point-in-time universe ...")
    con.execute(f"""
        CREATE OR REPLACE TABLE universe AS
        WITH liq AS (
            SELECT d.t, d.entry_date, p.symbol, p.dollar_vol,
                   ROW_NUMBER() OVER (PARTITION BY d.t ORDER BY p.dollar_vol DESC, p.symbol) AS liq_rank
            FROM dates d JOIN px p ON p.date = d.prev_date
            WHERE p.hist_days >= {cfg.liquidity_window} AND p.close >= {cfg.min_price}
        )
        SELECT l.t AS date, l.symbol, l.liq_rank, e.fwd_ret AS target, e.exit_date
        FROM liq l JOIN px e ON e.symbol = l.symbol AND e.date = l.entry_date
        WHERE l.liq_rank <= {cfg.universe_size}
          AND e.fwd_ret IS NOT NULL AND ABS(e.fwd_ret) <= {cfg.max_abs_return}
    """)

    print("Linking news in the look-back window ...")
    summary_expr = (
        f"CASE WHEN n.summary IS NOT NULL AND n.summary <> n.title "
        f"THEN n.title || '. ' || LEFT(n.summary, {cfg.max_summary_chars}) ELSE n.title END"
        if cfg.use_summary else "n.title"
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE inst AS
        SELECT u.date, u.symbol, u.target, u.exit_date,
               LIST({summary_expr} ORDER BY n.ts) AS items
        FROM universe u
        JOIN read_parquet('{Path(news_parquet).as_posix()}') n
          ON n.symbol = u.symbol
         AND n.ts >= CAST(u.date AS TIMESTAMP) - INTERVAL {cfg.lookback_days} DAY
         AND n.ts <  CAST(u.date AS TIMESTAMP)
        GROUP BY u.date, u.symbol, u.target, u.exit_date
    """)
    k = cfg.max_news_per_instance
    con.execute(f"UPDATE inst SET items = list_slice(items, -{k}, -1) WHERE len(items) > {k}")

    splits = {
        "train": f"date >= DATE '{cfg.start_date}' AND date <= DATE '{cfg.train_end}' "
                 f"AND exit_date < DATE '{cfg.val_start}'",
        "val": f"date >= DATE '{cfg.val_start}' AND date <= DATE '{cfg.val_end}' "
               f"AND exit_date < DATE '{cfg.test_start}'",
        "test": f"date >= DATE '{cfg.test_start}' AND date <= DATE '{cfg.end_date}'",
    }
    stats: dict = {}
    for name, where in splits.items():
        df = con.execute(f"SELECT * FROM inst WHERE {where} ORDER BY date, symbol").df()
        df["n_news"] = df["items"].apply(len).astype("int32")
        df["text"] = df["items"].apply(SEP.join)
        df.to_parquet(out_dir / f"{name}.parquet", index=False)
        stats[name] = {
            "instances": int(len(df)),
            "stocks": int(df["symbol"].nunique()),
            "dates": int(df["date"].nunique()),
            "avg_news_per_instance": round(float(df["n_news"].mean()), 2) if len(df) else 0.0,
            "avg_text_chars": round(float(df["text"].str.len().mean()), 1) if len(df) else 0.0,
            "first_date": str(df["date"].min()) if len(df) else None,
            "last_date": str(df["date"].max()) if len(df) else None,
        }
        print(f"  {name}: {stats[name]}")

    uni = con.execute(f"""
        SELECT u.date, u.symbol, u.target, (i.symbol IS NOT NULL) AS has_news
        FROM universe u LEFT JOIN inst i ON i.date = u.date AND i.symbol = u.symbol
        WHERE u.date >= DATE '{cfg.start_date}' ORDER BY u.date, u.symbol
    """).df()
    uni.to_parquet(out_dir / "universe.parquet", index=False)
    stats["universe"] = {
        "stocks": int(uni["symbol"].nunique()),
        "avg_stocks_per_date": round(float(uni.groupby("date").size().mean()), 1) if len(uni) else 0.0,
        "news_coverage": round(float(uni["has_news"].mean()), 3) if len(uni) else 0.0,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_split(processed_dir: str | Path, split: str) -> pd.DataFrame:
    return pd.read_parquet(Path(processed_dir) / f"{split}.parquet")
