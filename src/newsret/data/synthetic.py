"""Synthetic prices + news with a planted news->return signal, for CPU smoke tests.

Each news event carries a tone (-1, 0, +1) expressed through its headline wording; the
stock's daily return gets a drift of ``tone * drift`` over the following month. A working
pipeline should therefore produce positive long-short returns on this data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

POS = ["beats Q{q} EPS estimates", "raises FY guidance", "upgraded to Buy at {broker}",
       "announces positive Phase III data", "wins major contract", "authorizes new buyback"]
NEG = ["misses Q{q} EPS estimates", "cuts FY guidance", "downgraded to Sell at {broker}",
       "announces CFO departure", "faces SEC investigation", "recalls flagship product"]
NEU = ["to present at {broker} conference", "declares regular dividend",
       "files 10-Q report", "announces date of Q{q} earnings call"]
BROKERS = ["Morgan Stanley", "Goldman Sachs", "UBS", "Barclays", "Citi"]


def make_synthetic(prices_out: str | Path, news_out: str | Path, n_symbols: int = 80,
                   start: str = "2015-06-01", end: str = "2021-03-31", news_prob: float = 0.08,
                   drift: float = 0.004, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    price_rows, news_rows = [], []
    for s in symbols:
        rets = rng.normal(0.0003, 0.015, len(days))
        has_news = rng.random(len(days)) < news_prob
        tones = rng.choice([-1, 0, 1], size=len(days), p=[0.35, 0.3, 0.35])
        for i in np.flatnonzero(has_news):
            tone = int(tones[i])
            # signal starts the day after publication
            rets[i + 1:i + 22] += tone * drift
            bank = POS if tone > 0 else NEG if tone < 0 else NEU
            title = f"{s} Corp " + rng.choice(bank).format(q=rng.integers(1, 5), broker=rng.choice(BROKERS))
            ts = days[i] + pd.Timedelta(hours=int(rng.integers(0, 24)), minutes=int(rng.integers(0, 60)))
            news_rows.append((s, ts, title, None))
        close = 50 * np.exp(np.cumsum(rets))
        vol = rng.integers(1e5, 5e6) * np.exp(rng.normal(0, 0.3, len(days)))
        price_rows.append(pd.DataFrame({"symbol": s, "date": days.date, "close": close,
                                        "adj_close": close, "volume": vol}))
    Path(prices_out).parent.mkdir(parents=True, exist_ok=True)
    pd.concat(price_rows).to_parquet(prices_out, index=False)
    pd.DataFrame(news_rows, columns=["symbol", "ts", "title", "summary"]).to_parquet(news_out, index=False)
