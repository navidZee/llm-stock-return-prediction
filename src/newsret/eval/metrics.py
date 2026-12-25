"""Decile-wise metrics (paper Sec. 4 / App. A.1).

At each date, predictions are ranked into deciles 0 (lowest) .. 9 (highest). Per predicted
decile, pooled across dates:

* decile RMSE      : RMSE between predicted and true returns
* decile precision : share of stocks whose true-return decile equals the predicted decile
* decile return    : mean true return of the stocks in the decile
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_DECILES = 10


def assign_deciles(values: pd.Series, dates: pd.Series, n: int = N_DECILES) -> pd.Series:
    """Cross-sectional decile per date: ceil(rank_pct * n) - 1, ties broken by order."""
    pct = values.groupby(dates).rank(method="first", pct=True)
    return (np.ceil(pct * n) - 1).clip(0, n - 1).astype(int)


def add_deciles(df: pd.DataFrame, min_stocks: int = 20) -> pd.DataFrame:
    counts = df.groupby("date")["symbol"].transform("size")
    df = df[counts >= min_stocks].copy()
    df["pred_decile"] = assign_deciles(df["score"], df["date"])
    df["true_decile"] = assign_deciles(df["target"], df["date"])
    return df


def decile_metrics(pred: pd.DataFrame, min_stocks: int = 20) -> pd.DataFrame:
    df = add_deciles(pred, min_stocks)
    df["sq_err"] = (df["score"] - df["target"]) ** 2
    df["hit"] = (df["true_decile"] == df["pred_decile"]).astype(float)
    g = df.groupby("pred_decile")
    out = pd.DataFrame({
        "rmse": np.sqrt(g["sq_err"].mean()),
        "precision": g["hit"].mean(),
        "return": g["target"].mean(),
        "count": g.size(),
    })
    out.index.name = "decile"
    return out.reindex(range(N_DECILES))


def overall_metrics(pred: pd.DataFrame) -> dict:
    err = pred["score"] - pred["target"]
    ic = pred.groupby("date").apply(lambda x: x["score"].corr(x["target"], method="spearman"),
                                    include_groups=False).dropna()
    tstat = float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 1 and ic.std(ddof=1) > 0 else float("nan")
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_rank_ic": float(ic.mean()) if len(ic) else float("nan"),
        "rank_ic_tstat": tstat,
        "n": int(len(pred)),
    }
