# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

This repository is a university final project. It reproduces **Guo & Hauptmann, "Fine-Tuning LLMs for Stock Return Prediction Using Newsflow" (EMNLP 2024)**; the PDF is in the repo root. The work has three stages: understand, reproduce, improve.

The current stage is **faithful reproduction only**. Do not add improvements (attention pooling, ranking loss, price-feature fusion, transaction costs, rolling retraining) unless the user asks for them.

The paper's proprietary newsflow is replaced by **FNSPID** (HF dataset `Zihan1004/FNSPID`). All deliberate deviations from the paper are listed in the table in `README.md`. Keep that table current whenever behaviour changes.

## Environment

- Windows machine with **no NVIDIA GPU**. Local work is CPU-only: data building, tests, smoke runs. Real training (DeBERTa-v3-large, Mistral-7B, Llama-3-8B) runs on a rented cloud GPU (Vast.ai), using `scripts/run_all_gpu.sh` or `notebooks/02_cloud_training.ipynb`.
- Python 3.12 lives in `.venv`. There is no `python` on PATH; use `.venv/Scripts/python.exe` / `.venv/Scripts/newsret.exe`, or `py -3.12` for system Python.
- The package is installed editable with `pip install -e . --no-deps`. Dependencies are in `requirements.txt` (CPU) and `requirements-gpu.txt` (cloud).
- If pip backtracks endlessly on `finvader`, run `pip install nltk` and then `pip install finvader --no-deps`.
- **The GPU budget is about $5 of Vast.ai credit, and it cannot be topped up.** Real runs use `configs/budget/` on one RTX 4090: 4-bit QLoRA for the decoders, a training subsample, 1 epoch, and `--rebalance-only` predictions. FinBERT and FinVADER run locally on CPU. Before renting anything, estimate the cost, ask the user, and destroy instances as soon as they are done.
- The FNSPID raw files are large (`All_external.csv` 5.7 GB, `nasdaq_exteral_data.csv` 23 GB, `full_history.zip` 0.6 GB). Ask the user before downloading them.

## Commands

```bash
.venv/Scripts/python.exe -m pytest -q                                   # all tests (~10 s)
.venv/Scripts/python.exe -m pytest tests/test_eval.py::test_perfect_predictions -q   # single test
NEWSRET=.venv/Scripts/newsret.exe bash scripts/run_smoke.sh              # end-to-end CPU smoke test on synthetic data

# real-data pipeline (each step reads the previous step's output; paths come from the config)
newsret download       --config configs/data.yaml
newsret prepare-prices --config configs/data.yaml   # zip -> data/interim/prices.parquet
newsret prepare-news   --config configs/data.yaml   # CSV -> data/interim/news.parquet (DuckDB)
newsret build          --config configs/data.yaml   # -> data/processed/{train,val,test,universe}.parquet, stats.json
newsret train    --config configs/mistral_aggregated.yaml
newsret predict  --config configs/mistral_aggregated.yaml --split val test
newsret sentiment --config configs/data.yaml --method finvader|finbert
newsret evaluate  --config configs/data.yaml       # -> outputs/results/ (Table 1, Figs 3-5)
```

There is no linter or formatter configured.

## Architecture

**Config system (`src/newsret/config.py`).**
- A run YAML has the sections `data`, `model` and `train`, which map to the `DataConfig`, `ModelConfig` and `TrainConfig` dataclasses.
- Unknown keys raise an error.
- The `data_config: data.yaml` line pulls in a shared section, so all six model configs (`configs/{deberta,mistral,llama}_{bottleneck,aggregated}.yaml`) inherit `configs/data.yaml`.
- `smoke.yaml` and `smoke_decoder.yaml` override the paths to `data/synthetic/...` and `outputs/smoke`.
- Every CLI subcommand takes `--config`. The prediction directory defaults to `<train.output_dir>/predictions`.

**Data (`src/newsret/data/`).** All heavy joins are DuckDB SQL over parquet, because the CSVs exceed RAM. `build_dataset.py` holds the core logic and enforces the no-look-ahead rules that `tests/test_dataset.py` checks:
- **Instance dates.** Instances are weekly (default Thursday). The target is the % return from the close of the first trading day ≥ *t* to the close `horizon_days` (21) trading days later.
- **Universe.** It is point-in-time: top `universe_size` stocks by trailing dollar volume, measured on the last trading day before *t*.
- **News window.** News must satisfy `t − lookback_days ≤ ts < t`. Items are joined chronologically, and only the newest `max_news_per_instance` are kept. Instances without news are dropped.
- **Splits.** Splits are by date. A train/val row is dropped if its `exit_date` reaches into the next split.
- **Outputs.** Each split parquet has the columns `date, symbol, target, exit_date, items (list), n_news, text`. `universe.parquet` covers all universe members, including those without news; the equal-weighted benchmark uses it.
- **Synthetic data.** `synthetic.py` generates synthetic prices and news with a planted tone→drift signal, so a working pipeline should show a positive rank IC.

**Model (`src/newsret/models/`).** The model is r̂ = f(g(X)):
- `return_model.py` wraps `AutoModel` with PEFT LoRA (rank 4, `all-linear`), plus a `Linear(hidden, 1)` head trained with MSE. The trainable LoRA weights are cast to fp32, and compute runs under bf16 autocast on CUDA. Checkpoints hold only the adapter, `head.pt` and `model_config.json`. `load_model` rebuilds from the base model name.
- Pooling is selected by `model.pooling`:
  - *aggregated*: masked mean over tokens.
  - *bottleneck*: an index chosen by `Collator.pool_index`. For an encoder, `encode()` inserts `[MASK]` before `[SEP]` (the paper's "EOS = mask token") and the pooled index is `n−2`. For a decoder, it is the last real token, `n−1`, with right padding and pad = eos.
- Tokenizers truncate from the **left**, so the newest news is kept.

**Training (`train.py`).** A custom loop rather than HF Trainer, so that only the adapter and head are saved:
- AdamW, warmup followed by linear decay, gradient accumulation up to `train.batch_size`, and a `LengthGroupedSampler`.
- Validation MSE is computed every `eval_every_steps`. The best checkpoint goes to `outputs/<run>/best`, and early stopping is controlled by `early_stopping_patience`.

**Evaluation (`src/newsret/eval/`).** Prediction files are `<run>_<split>.parquet` with the columns `date, symbol, target, score`. Sentiment baselines use the same format, named `sentiment_<method>_<split>`.
- `metrics.py`: per-date deciles (`ceil(rank_pct·10) − 1`), then decile RMSE, precision and return, pooled across dates.
- `backtest.py`: rebalances on the first weekly date of each month.
  - Long-only = decile 9. Long-short = decile 9 minus decile 0.
  - Annualised return is compounded. Sharpe = mean/std·√12, with rf = 0.
- `report.py`: pairs runs named `<family>_bottleneck` / `<family>_aggregated` for Figs 3–4. For Fig 5 it picks the variant with the higher long-short Sharpe in each family. **Run names therefore matter.**

## Repo-specific gotchas

- The Bash tool in this environment collapses `\\` into `\`. Put Python that needs backslashes or regexes into a file instead of `python -c`.
- `data/` and `outputs/` are gitignored and can be large. Never commit them.
