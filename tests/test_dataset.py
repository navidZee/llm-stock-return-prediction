"""Build the synthetic dataset and check there is no look-ahead."""
import pandas as pd
import pytest

from newsret.config import DataConfig
from newsret.data.build_dataset import build_dataset
from newsret.data.synthetic import make_synthetic


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    prices, news = tmp / "prices.parquet", tmp / "news.parquet"
    make_synthetic(prices, news, n_symbols=40, start="2017-01-01", end="2020-06-30")
    cfg = DataConfig(processed_dir=str(tmp / "processed"), universe_size=30, start_date="2017-06-01",
                     train_end="2018-12-31", val_start="2019-01-01", val_end="2019-06-30",
                     test_start="2019-07-01", end_date="2020-03-31")
    stats = build_dataset(cfg, prices, news)
    return cfg, stats, prices, news


def test_splits_nonempty_and_ordered(built):
    cfg, stats, *_ = built
    for s in ("train", "val", "test"):
        assert stats[s]["instances"] > 0
    tr = pd.read_parquet(f"{cfg.processed_dir}/train.parquet")
    va = pd.read_parquet(f"{cfg.processed_dir}/val.parquet")
    te = pd.read_parquet(f"{cfg.processed_dir}/test.parquet")
    assert pd.to_datetime(tr["exit_date"]).max() < pd.Timestamp(cfg.val_start)
    assert pd.to_datetime(va["exit_date"]).max() < pd.Timestamp(cfg.test_start)
    assert pd.to_datetime(te["date"]).min() >= pd.Timestamp(cfg.test_start)


def test_news_strictly_before_date(built):
    cfg, _, _, news = built
    n = pd.read_parquet(news)
    te = pd.read_parquet(f"{cfg.processed_dir}/test.parquet").head(200)
    for row in te.itertuples():
        t = pd.Timestamp(row.date)
        window = n[(n["symbol"] == row.symbol) & (n["ts"] >= t - pd.Timedelta(days=cfg.lookback_days))
                   & (n["ts"] < t)]
        assert sorted(window["title"]) == sorted(row.items)


def test_target_matches_prices(built):
    cfg, _, prices, _ = built
    px = pd.read_parquet(prices)
    te = pd.read_parquet(f"{cfg.processed_dir}/test.parquet").head(50)
    for row in te.itertuples():
        p = px[px["symbol"] == row.symbol].sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(p["date"])
        i = int((dates >= pd.Timestamp(row.date)).idxmax())
        expected = (p["adj_close"][i + cfg.horizon_days] / p["adj_close"][i] - 1) * 100
        assert row.target == pytest.approx(expected)
