"""Command line entry point: ``newsret <command> --config <yaml>``.

Pipeline:
    download -> prepare-prices -> prepare-news -> build     (data, CPU)
    train -> predict                                        (per model config, GPU)
    sentiment                                               (FinVADER CPU / FinBERT GPU)
    evaluate                                                (tables + figures)
    synth                                                   (synthetic data for smoke tests)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from newsret.config import load_config


def _paths(cfg):
    d = cfg.data
    interim = Path(d.interim_dir)
    return Path(d.raw_dir), interim / "prices.parquet", interim / "news.parquet"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="newsret")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ["download", "prepare-prices", "prepare-news", "build", "synth", "train", "predict",
                 "zeroshot", "sentiment", "evaluate"]:
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/data.yaml")
        if name == "download":
            p.add_argument("--files", nargs="*", help="FNSPID paths (default: news_files + price_zip)")
        if name == "predict":
            p.add_argument("--ckpt", help="checkpoint dir (default: <output_dir>/<run_name>/best)")
            p.add_argument("--split", nargs="+", default=["val", "test"])
            p.add_argument("--rebalance-only", action="store_true",
                           help="score only the monthly rebalance dates (saves GPU time)")
        if name == "zeroshot":
            p.add_argument("--split", nargs="+", default=["test"])
            p.add_argument("--rebalance-only", action="store_true",
                           help="score only the monthly rebalance dates (saves GPU time)")
        if name == "sentiment":
            p.add_argument("--method", choices=["finvader", "finbert"], required=True)
            p.add_argument("--split", nargs="+", default=["test"])
        if name in ("predict", "zeroshot", "sentiment", "evaluate"):
            p.add_argument("--pred-dir", help="default: <output_dir>/predictions")
        if name == "evaluate":
            p.add_argument("--split", default="test")
            p.add_argument("--out", help="default: <output_dir>/results")
            p.add_argument("--min-stocks", type=int, default=20)
            p.add_argument("--all-dates", action="store_true",
                           help="decile metrics on every weekly date instead of rebalance dates only")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    raw, prices_pq, news_pq = _paths(cfg)
    pred_dir = Path(getattr(args, "pred_dir", None) or Path(cfg.train.output_dir) / "predictions")

    if args.cmd == "download":
        from newsret.data.download import download_files
        download_files(args.files or [*cfg.data.news_files, cfg.data.price_zip], raw)
    elif args.cmd == "prepare-prices":
        from newsret.data.prices import prices_zip_to_parquet
        print(f"{prices_zip_to_parquet(raw / cfg.data.price_zip, prices_pq):,} price rows -> {prices_pq}")
    elif args.cmd == "prepare-news":
        from newsret.data.news import news_csv_to_parquet
        n = news_csv_to_parquet([raw / f for f in cfg.data.news_files], news_pq)
        print(f"{n:,} news items -> {news_pq}")
    elif args.cmd == "build":
        from newsret.data.build_dataset import build_dataset
        build_dataset(cfg.data, prices_pq, news_pq)
    elif args.cmd == "synth":
        from newsret.data.build_dataset import build_dataset
        from newsret.data.synthetic import make_synthetic
        make_synthetic(prices_pq, news_pq)
        build_dataset(cfg.data, prices_pq, news_pq)
    elif args.cmd == "train":
        from newsret.train import train
        train(cfg)
    elif args.cmd == "predict":
        from newsret.predict import predict
        ckpt = args.ckpt or Path(cfg.train.output_dir) / cfg.train.run_name / "best"
        for split in args.split:
            predict(cfg, ckpt, split, pred_dir, rebalance_only=args.rebalance_only)
    elif args.cmd == "zeroshot":
        from newsret.baselines.zeroshot import zeroshot_predictions
        for split in args.split:
            zeroshot_predictions(cfg, split, pred_dir, rebalance_only=args.rebalance_only)
    elif args.cmd == "sentiment":
        from newsret.baselines.sentiment import sentiment_predictions
        for split in args.split:
            sentiment_predictions(cfg.data.processed_dir, args.method, split, pred_dir)
    elif args.cmd == "evaluate":
        from newsret.eval.report import evaluate_all
        out = args.out or Path(cfg.train.output_dir) / "results"
        evaluate_all(pred_dir, Path(cfg.data.processed_dir) / "universe.parquet", out, args.split,
                     args.min_stocks, args.all_dates)


if __name__ == "__main__":
    main()
