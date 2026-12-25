"""Evaluate all prediction files and reproduce the paper's Table 1 and Figures 3-5.

Prediction files are ``<pred_dir>/<run>_<split>.parquet``. Runs named
``<family>_bottleneck`` / ``<family>_aggregated`` are paired in Figs. 3-4; files named
``sentiment_<method>_<split>`` are the sentiment baselines.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from newsret.eval.backtest import cumulative, perf_stats, portfolio_returns, rebalance_dates  # noqa: E402
from newsret.eval.metrics import decile_metrics, overall_metrics  # noqa: E402

POOLINGS = ("bottleneck", "aggregated")


def _label(run: str) -> str:
    if run.startswith("sentiment_"):
        return "Sentiment_" + {"finbert": "FinBert", "finvader": "FinVader"}.get(run[10:], run[10:])
    family, _, pooling = run.rpartition("_")
    if pooling in POOLINGS:
        return f"{family.capitalize()}_{pooling.capitalize()}"
    return run


def _family(run: str) -> tuple[str, str] | None:
    family, _, pooling = run.rpartition("_")
    return (family, pooling) if pooling in POOLINGS else None


def evaluate_all(pred_dir: str | Path, universe_path: str | Path, out_dir: str | Path,
                 split: str = "test", min_stocks: int = 20, all_dates: bool = False) -> pd.DataFrame:
    """By default every method is scored on the monthly rebalance dates only, so runs predicted
    with ``--rebalance-only`` and full-split runs are compared on identical dates.
    ``all_dates=True`` computes the decile metrics on every weekly date (as in the paper)."""
    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    universe = pd.read_parquet(universe_path)
    suffix = f"_{split}.parquet"
    runs = {p.name[:-len(suffix)]: pd.read_parquet(p) for p in sorted(pred_dir.glob(f"*{suffix}"))}
    if not runs:
        raise FileNotFoundError(f"No *{suffix} files in {pred_dir}")
    if not all_dates:
        for run, pred in runs.items():
            d = pd.to_datetime(pred["date"])
            runs[run] = pred[d.isin(rebalance_dates(d))].reset_index(drop=True)

    deciles, monthly, rows = {}, {}, []
    for run, pred in runs.items():
        deciles[run] = decile_metrics(pred, min_stocks)
        monthly[run] = portfolio_returns(pred, universe, min_stocks)
        lo, ls = perf_stats(monthly[run]["long_only"]), perf_stats(monthly[run]["long_short"])
        rows.append({"method": _label(run), "run": run,
                     "LO_ann_return_pct": lo["ann_return_pct"], "LO_sharpe": lo["sharpe"],
                     "LS_ann_return_pct": ls["ann_return_pct"], "LS_sharpe": ls["sharpe"],
                     "LO_max_dd_pct": lo.get("max_drawdown_pct"), "LS_max_dd_pct": ls.get("max_drawdown_pct"),
                     "months": lo["months"], **{f"overall_{k}": v for k, v in overall_metrics(pred).items()}})
    any_run = next(iter(monthly.values()))
    uni = perf_stats(any_run["universe"])
    rows.insert(0, {"method": "Universe Equally-Weighted", "run": "universe",
                    "LO_ann_return_pct": uni["ann_return_pct"], "LO_sharpe": uni["sharpe"],
                    "LO_max_dd_pct": uni.get("max_drawdown_pct"), "months": uni["months"]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "table1_portfolios.csv", index=False)
    (out_dir / "table1_portfolios.md").write_text(_markdown(table), encoding="utf-8")
    pd.concat({_label(r): d for r, d in deciles.items()}, names=["method"]).to_csv(out_dir / "decile_metrics.csv")
    pd.concat({_label(r): m for r, m in monthly.items()}, names=["method"]).to_csv(out_dir / "monthly_returns.csv")

    families: dict[str, dict[str, str]] = {}
    for run in runs:
        fp = _family(run)
        if fp:
            families.setdefault(fp[0], {})[fp[1]] = run
    if families:
        _fig3(families, deciles, out_dir / "fig3_decile_bottleneck_vs_aggregated.png")
        _fig4(families, monthly, out_dir / "fig4_cumulative_bottleneck_vs_aggregated.png")
    _fig5(families, runs, table, deciles, monthly, out_dir / "fig5_vs_sentiment.png")
    (out_dir / "runs.json").write_text(json.dumps(sorted(runs), indent=2), encoding="utf-8")
    print(_markdown(table))
    return table


def _markdown(table: pd.DataFrame) -> str:
    cols = ["method", "LO_ann_return_pct", "LO_sharpe", "LS_ann_return_pct", "LS_sharpe", "overall_rmse",
            "overall_mean_rank_ic"]
    t = table[[c for c in cols if c in table]].copy()
    head = "| " + " | ".join(t.columns) + " |\n|" + "---|" * len(t.columns) + "\n"
    body = "".join("| " + " | ".join("" if pd.isna(v) else (f"{v:.2f}" if isinstance(v, float) else str(v))
                                     for v in r) + " |\n" for r in t.itertuples(index=False))
    return head + body


def _fig3(families, deciles, path):
    fams = sorted(families)
    fig, axes = plt.subplots(3, len(fams), figsize=(4.5 * len(fams), 9), squeeze=False)
    for j, fam in enumerate(fams):
        for i, (metric, title) in enumerate([("rmse", "Decile RMSE (↓)"), ("precision", "Decile Precision (↑)"),
                                             ("return", "Decile Return")]):
            ax = axes[i, j]
            width = 0.4
            for k, pooling in enumerate(POOLINGS):
                if pooling in families[fam]:
                    d = deciles[families[fam][pooling]]
                    ax.bar(d.index + (k - 0.5) * width, d[metric], width, label=pooling.capitalize())
            ax.set_title(f"{fam.capitalize()}, {title}")
            ax.set_xticks(range(10))
            if i == 2:
                ax.set_xlabel("Decile")
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig4(families, monthly, path):
    fams = sorted(families)
    fig, axes = plt.subplots(2, len(fams), figsize=(4.5 * len(fams), 6.5), squeeze=False)
    for j, fam in enumerate(fams):
        for i, side in enumerate(["long_only", "long_short"]):
            ax = axes[i, j]
            uni = None
            for pooling, run in sorted(families[fam].items()):
                m = monthly[run]
                ax.plot(cumulative(m[side]), label=_label(run))
                uni = m["universe"]
            if uni is not None:
                ax.plot(cumulative(uni), "k--", label="Universe Equally-Weighted")
            ax.set_title(f"{fam.capitalize()}, {'Long-Only' if i == 0 else 'Long-Short'} Portfolio")
            ax.set_ylabel("Cumulative Return")
            ax.legend(fontsize=7)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _fig5(families, runs, table, deciles, monthly, path):
    # as in the paper: per LLM the better-suited representation (here: higher long-short Sharpe)
    chosen = [r for r in runs if r.startswith("sentiment_")]
    sharpe = table.set_index("run")["LS_sharpe"]
    for fam, variants in sorted(families.items()):
        chosen.append(max(variants.values(), key=lambda r: sharpe.get(r, float("-inf"))))
    chosen += [r for r in runs if not r.startswith("sentiment_") and _family(r) is None]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    width = 0.8 / max(len(chosen), 1)
    for k, run in enumerate(chosen):
        d = deciles[run]
        axes[0].bar(d.index + (k - len(chosen) / 2 + 0.5) * width, d["return"], width, label=_label(run))
        axes[1].plot(cumulative(monthly[run]["long_only"]), label=_label(run))
        axes[2].plot(cumulative(monthly[run]["long_short"]), label=_label(run))
    uni = next(iter(monthly.values()))["universe"]
    for ax in axes[1:]:
        ax.plot(cumulative(uni), "k--", label="Universe Equally-Weighted")
    axes[0].set_title("Decile Return")
    axes[0].set_xticks(range(10))
    axes[1].set_title("Long-Only Portfolio")
    axes[2].set_title("Long-Short Portfolio")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
