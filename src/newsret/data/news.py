"""Load and clean FNSPID news CSVs out-of-core with DuckDB.

Output parquet columns: ``symbol, ts (UTC timestamp), title, summary``.
Cleaning follows the paper's preprocessing: remove special spaces/newlines and empty content.
"""
from __future__ import annotations

from pathlib import Path

import duckdb


def _clean(col: str) -> str:
    # collapse any whitespace (incl. non-breaking spaces, newlines, tabs) into single spaces
    pattern = r"[\s\x{00a0}\x{200b}]+"  # RE2 syntax, evaluated by DuckDB
    return f"NULLIF(TRIM(REGEXP_REPLACE(COALESCE({col}, ''), '{pattern}', ' ', 'g')), '')"


def news_csv_to_parquet(csv_paths: list[str | Path], out_path: str | Path,
                        con: duckdb.DuckDBPyConnection | None = None) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    con = con or duckdb.connect()
    selects = []
    for p in csv_paths:
        p = Path(p).as_posix()
        selects.append(f"""
            SELECT UPPER(TRIM(Stock_symbol)) AS symbol,
                   TRY_CAST(REPLACE(Date, ' UTC', '') AS TIMESTAMP) AS ts,
                   {_clean('Article_title')} AS title,
                   {_clean('Lsa_summary')} AS summary
            FROM read_csv('{p}', header = true, all_varchar = true, quote = '"', escape = '"',
                          ignore_errors = true, max_line_size = 50000000)
        """)
    con.execute(f"""
        COPY (
            SELECT DISTINCT ON (symbol, title, CAST(ts AS DATE)) symbol, ts, title, summary
            FROM ({' UNION ALL '.join(selects)})
            WHERE symbol IS NOT NULL AND symbol <> '' AND ts IS NOT NULL AND title IS NOT NULL
            ORDER BY symbol, CAST(ts AS DATE), title, summary NULLS LAST
        ) TO '{out_path.as_posix()}' (FORMAT PARQUET)
    """)
    return con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path.as_posix()}')").fetchone()[0]
