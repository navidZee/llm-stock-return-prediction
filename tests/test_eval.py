import numpy as np
import pandas as pd
import pytest

from newsret.eval.backtest import perf_stats, portfolio_returns
from newsret.eval.metrics import assign_deciles, decile_metrics


def _frame(n_dates=24, n_stocks=50, seed=0, noise=None):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-02", periods=n_dates, freq="MS") + pd.Timedelta(days=1)
    rows = []
    for d in dates:
        target = rng.normal(1, 8, n_stocks)
        score = target if noise is None else rng.normal(0, 1, n_stocks)
        rows += [{"date": d, "symbol": f"S{i}", "target": t, "score": s}
                 for i, (t, s) in enumerate(zip(target, score))]
    return pd.DataFrame(rows)


def test_assign_deciles_balanced():
    s = pd.Series(np.arange(100, dtype=float))
    d = assign_deciles(s, pd.Series(["x"] * 100))
    assert d.min() == 0 and d.max() == 9
    assert (d.value_counts() == 10).all()
    assert d.iloc[0] == 0 and d.iloc[-1] == 9


def test_perfect_predictions():
    df = _frame()
    m = decile_metrics(df)
    assert np.allclose(m["precision"], 1.0)
    assert np.allclose(m["rmse"], 0.0)
    assert m["return"].is_monotonic_increasing
    pr = portfolio_returns(df)
    assert (pr["long_short"] > 0).all()


def test_random_predictions_near_universe():
    df = _frame(n_dates=120, n_stocks=200, noise=True)
    uni = df[["date", "symbol", "target"]]
    pr = portfolio_returns(df, uni)
    assert abs(pr["long_only"].mean() - pr["universe"].mean()) < 1.0
    m = decile_metrics(df)
    assert m["precision"].mean() == pytest.approx(0.1, abs=0.03)


def test_perf_stats_constant_return():
    s = perf_stats(pd.Series([1.0] * 12))
    assert s["ann_return_pct"] == pytest.approx(100 * (1.01 ** 12 - 1))
    assert s["months"] == 12


def test_turnover_net_returns_and_tstat():
    from newsret.eval.backtest import net_returns, portfolio_turnover
    from newsret.eval.metrics import overall_metrics
    from newsret.eval.report import _family, _label, _stage

    df = _frame(n_dates=12, n_stocks=40)
    to = portfolio_turnover(df)
    assert pd.isna(to["lo_turnover"].iloc[0])
    assert ((to["ls_turnover"].dropna() >= 0.0) & (to["ls_turnover"].dropna() <= 1.0)).all()
    pr = portfolio_returns(df)
    net = net_returns(pr["long_short"], 2.0 * to["ls_turnover"], cost_bps=15.0)
    assert (net.iloc[1:] <= pr["long_short"].iloc[1:] + 1e-12).all()
    om = overall_metrics(df)
    assert om["mean_rank_ic"] == pytest.approx(1.0)
    assert "rank_ic_tstat" in om
    assert _stage("v0_mistral_zeroshot") == "V0_Base"
    assert _stage("mistral_aggregated") == "V1_Paper"
    assert _stage("v2_mistral_aggregated") == "V2_Improved"
    assert _stage("sentiment_finbert") == "Baseline"
    assert _family("v2_mistral_aggregated") is None
    assert _family("v0_mistral_probe") is None
    assert _family("mistral_aggregated") == ("mistral", "aggregated")
    assert _label("v0_mistral_zeroshot") == "V0_Mistral_ZeroShot"
    assert _label("v2_mistral_aggregated") == "V2_Mistral_Aggregated"
