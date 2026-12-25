"""Monthly-rebalanced decile portfolios (paper Sec. 3.1 / 4).

On the first weekly date of each month, stocks with a score are ranked into deciles:

* long-only  : equal-weighted top decile (9), held for the 1-month forward horizon
* long-short : top decile (9) minus bottom decile (0)
* universe   : equal-weighted average of all universe stocks (with or without news)

Statistics: annualised return from compounded monthly returns and the annualised Sharpe
ratio mean/std * sqrt(12) with a zero risk-free rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from newsret.eval.metrics import add_deciles


def rebalance_dates(dates: pd.Series) -> list:
    d = pd.Series(pd.to_datetime(sorted(set(dates))))
    return list(d.groupby(d.dt.to_period("M")).min())


def portfolio_returns(pred: pd.DataFrame, universe: pd.DataFrame | None = None,
                      min_stocks: int = 20) -> pd.DataFrame:
    """Monthly portfolio returns in % indexed by rebalance date."""
    pred = pred.assign(date=pd.to_datetime(pred["date"]))
    rb = rebalance_dates(pred["date"])
    df = add_deciles(pred[pred["date"].isin(rb)], min_stocks)
    g = df.groupby("date")
    top = df[df["pred_decile"] == 9].groupby("date")["target"].mean()
    bot = df[df["pred_decile"] == 0].groupby("date")["target"].mean()
    out = pd.DataFrame({"long_only": top, "long_short": top - bot, "n_stocks": g.size()})
    if universe is not None:
        uni = universe.assign(date=pd.to_datetime(universe["date"]))
        out["universe"] = uni[uni["date"].isin(out.index)].groupby("date")["target"].mean()
    return out.sort_index()


def perf_stats(monthly_pct: pd.Series) -> dict:
    r = monthly_pct.dropna() / 100.0
    if len(r) == 0:
        return {"ann_return_pct": float("nan"), "sharpe": float("nan"), "months": 0}
    growth = float(np.prod(1 + r))
    ann = growth ** (12 / len(r)) - 1
    sd = r.std(ddof=1)
    return {
        "ann_return_pct": 100 * ann,
        "sharpe": float(r.mean() / sd * np.sqrt(12)) if sd > 0 else float("nan"),
        "max_drawdown_pct": float(100 * (1 - (np.cumprod(1 + r) / np.maximum.accumulate(np.cumprod(1 + r)))).max()),
        "months": int(len(r)),
    }


def cumulative(monthly_pct: pd.Series) -> pd.Series:
    return (1 + monthly_pct.fillna(0) / 100.0).cumprod()


def portfolio_turnover(pred: pd.DataFrame, min_stocks: int = 20) -> pd.DataFrame:
    """Monthly one-way turnover for top decile (``lo_turnover``) and avg of top+bottom
    deciles (``ls_turnover``) across consecutive rebalance dates (first date is NaN)."""
    pred = pred.assign(date=pd.to_datetime(pred["date"]))
    rb = rebalance_dates(pred["date"])
    df = add_deciles(pred[pred["date"].isin(rb)], min_stocks)
    dates = sorted(df["date"].unique())
    prev_top: set[str] | None = None
    prev_bot: set[str] | None = None
    rows = []
    for d in dates:
        sub = df[df["date"] == d]
        cur_top = set(sub.loc[sub["pred_decile"] == 9, "symbol"])
        cur_bot = set(sub.loc[sub["pred_decile"] == 0, "symbol"])
        if prev_top is None or prev_bot is None:
            lo_to, ls_to = float("nan"), float("nan")
        else:
            lo_to = 1.0 - len(cur_top & prev_top) / max(len(cur_top), 1)
            bot_to = 1.0 - len(cur_bot & prev_bot) / max(len(cur_bot), 1)
            ls_to = 0.5 * (lo_to + bot_to)
        rows.append({"date": d, "lo_turnover": lo_to, "ls_turnover": ls_to})
        prev_top, prev_bot = cur_top, cur_bot
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame(columns=["lo_turnover", "ls_turnover"])


def net_returns(monthly_pct: pd.Series, turnover: pd.Series, cost_bps: float = 15.0) -> pd.Series:
    """Subtract transaction cost (in bps per unit of one-way turnover) from monthly % returns."""
    return monthly_pct - turnover.reindex(monthly_pct.index).fillna(0.0) * (cost_bps / 100.0)
