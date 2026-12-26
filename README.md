# newsret — Fine-tuning LLMs for stock return prediction from newsflow

A reproduction of **Guo & Hauptmann, "Fine-Tuning Large Language Models for Stock Return
Prediction Using Newsflow", EMNLP 2024 Industry Track** ([arXiv 2407.18103](https://arxiv.org/abs/2407.18103)).
The paper is in this folder as a PDF.

## What the paper does

```
news of stock s in the week before t ──► LLM g(·) (LoRA) ──► vector h ──► dense f(·) ──► r̂(s, t+1 month)
                                                                         MSE vs. true forward return
```

* **Representation module `g`** is a pre-trained LLM fine-tuned with LoRA (rank 4, all linear layers):
  * DeBERTa-v3, encoder-only
  * Mistral-7B, decoder-only
  * Llama-3-8B, decoder-only
* **Turning tokens into one vector**:
  * *bottleneck*: the hidden state of the appended `[MASK]` token (encoder) or of the last token (decoder);
  * *aggregated*: the mean over all token states.
* **Forecasting module `f`** is one dense layer, trained jointly with the LLM using MSE loss.
* **Evaluation**:
  * Each month, stocks are ranked by predicted return.
  * The long-only portfolio holds the top decile; the long-short portfolio holds the top decile and shorts the bottom decile. Both are equally weighted.
  * Metrics: decile RMSE, decile precision, decile return, annualised return, Sharpe ratio.
  * Baselines: FinBERT and FinVADER sentiment portfolios, plus the equally weighted universe.

## Differences from the paper (documented on purpose)

| | Paper | This reproduction |
|---|---|---|
| News data | proprietary vendor newsflow 2003–2019 (articles) | **FNSPID** (HF `Zihan1004/FNSPID`, CC BY-NC 4.0) `All_external.csv`: 3.2M stock-tagged **headlines only** (no article text/summaries) |
| Universes | North America, Europe, Emerging | US large caps only: top-600 by trailing dollar volume, point-in-time |
| Split | train/val 2003–2014, test 2015–2019 | train 2010–2015, val 2016, test 2017-01 → 2020-06 (FNSPID `All_external.csv` stock news ends 2020-06-11) |
| Max length | 4096 | 512 (left-truncated, so the newest news is kept; the truncation rate is logged) |
| Epochs | 10 on 2×A100 | 3, keeping the best validation checkpoint (set `epochs: 10` to match) |
| DeepSpeed | yes | not needed for LoRA on one 80 GB GPU |

Known caveat: FNSPID prices only cover stocks that still exist, so the data has **survivorship bias**.

### Budget plan (≈ $5 of Vast.ai credit, one RTX 4090), `configs/budget/`

Additional deviations, used for the actual project runs:

| | Paper | Budget runs |
|---|---|---|
| Models | DeBERTa, Mistral-7B, Llama-3-8B | DeBERTa-v3-large and Mistral-7B; Llama-3-8B only if credit remains |
| Precision | bf16 LoRA | DeBERTa: bf16 LoRA. Mistral/Llama: **4-bit QLoRA** (NF4 base weights) |
| Training data | all instances, 10 epochs | DeBERTa: all 91.8k instances, 2 epochs. Decoders: 50k-instance random subsample, 1 epoch |
| Learning rate | 1e-5 | 5e-5 (DeBERTa) / 1e-4 (decoders), to make up for far fewer optimiser steps |
| Test predictions | every test date | monthly rebalance dates only (`--rebalance-only`); all methods are evaluated on those dates |
| FinBERT / FinVADER | — | run locally on CPU (free) |

```bash
CONFIG_DIR=configs/budget RUNS="deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated" \
  PREDICT_ARGS="--split test --rebalance-only" FINBERT=0 bash scripts/run_all_gpu.sh
```

## Setup (local, Windows/Linux, CPU is enough for data + tests)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux: .venv/bin/python
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e . --no-deps
pytest -q
```

If pip gets stuck resolving `nltk` for `finvader`, run `pip install nltk` and then `pip install finvader --no-deps`.

## 1. Smoke test (synthetic data, CPU, ~5 min)

```bash
bash scripts/run_smoke.sh          # results in outputs/smoke/results
```

The synthetic headlines carry a planted signal. A working pipeline therefore shows a positive rank IC and positive long-short returns.

## 2. Build the real dataset (local, CPU)

```bash
newsret download --config configs/data.yaml          # All_external.csv 5.7 GB + full_history.zip 0.6 GB
newsret prepare-prices --config configs/data.yaml    # -> data/interim/prices.parquet
newsret prepare-news --config configs/data.yaml      # -> data/interim/news.parquet (DuckDB, out-of-core)
newsret build --config configs/data.yaml             # -> data/processed/{train,val,test,universe}.parquet + stats.json
```

The optional 23 GB `nasdaq_exteral_data.csv` adds nasdaq.com articles and summaries. To use it, uncomment it in `configs/data.yaml`.

## 3. Train on a GPU (cloud)

Recommended machine: 1× A100 80 GB or H100, with a PyTorch CUDA image and at least 150 GB of disk.

```bash
pip install -r requirements-gpu.txt && pip install -e . --no-deps
huggingface-cli login                 # Llama-3 is gated: accept the licence on its HF page first
bash scripts/run_all_gpu.sh           # 6 LLM runs + FinBERT + evaluation
RUNS="mistral_aggregated" bash scripts/run_all_gpu.sh   # or a subset
```

Notes:
* Copy only `data/processed/` to the machine; the raw data is not needed there.
* Copy `outputs/predictions/` back to your PC afterwards.
* The step-by-step version is in `notebooks/02_cloud_training.ipynb`.

Using Vast.ai from the CLI (`pip install vastai`, then `vastai set api-key <KEY>` once):

```bash
vastai search offers 'gpu_name=A100_SXM4 num_gpus=1 gpu_ram>=79 disk_space>=150 reliability>0.98' -o 'dph'
vastai create instance <OFFER_ID> --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel --disk 150 --ssh --direct
vastai ssh-url <INSTANCE_ID>
vastai destroy instance <INSTANCE_ID>   # stop paying when done
```

## 4. Evaluate

```bash
newsret sentiment --config configs/data.yaml --method finvader   # CPU is fine
newsret evaluate --config configs/data.yaml                       # -> outputs/results/
```

`outputs/results/` contains:

* `table1_portfolios.{csv,md}`: annualised return and Sharpe ratio for the long-only and long-short portfolios (paper Table 1)
* `fig3_decile_bottleneck_vs_aggregated.png`: decile RMSE, precision and return (Fig. 3)
* `fig4_cumulative_bottleneck_vs_aggregated.png`: cumulative returns (Fig. 4)
* `fig5_vs_sentiment.png`: LLM predictions vs. sentiment baselines (Fig. 5)
* `decile_metrics.csv`, `monthly_returns.csv`

## Code map

```
src/newsret/
  config.py                 YAML -> dataclasses
  data/download.py          FNSPID from the HF Hub
  data/prices.py            price zip -> parquet; forward returns + trailing dollar volume (DuckDB)
  data/news.py              news CSV -> cleaned parquet (DuckDB)
  data/build_dataset.py     weekly instances, point-in-time universe, 7-day news window, splits
  data/synthetic.py         synthetic data with a planted signal
  models/pooling.py         bottleneck / aggregated representations (Eq. 4 / Eq. 5)
  models/tokenization.py    [MASK] insertion, collator, length-grouped sampler
  models/return_model.py    LLM + LoRA + dense head; saves adapter + head only
  train.py                  training loop (AdamW, warm-up + linear decay, bf16, early stopping)
  predict.py                predictions per split
  baselines/sentiment.py    FinBERT / FinVADER
  eval/metrics.py           decile RMSE / precision / return, rank IC
  eval/backtest.py          monthly long-only / long-short portfolios, ann. return, Sharpe
  eval/report.py            Table 1 + Figs. 3–5
```

No look-ahead, by construction (checked in `tests/test_dataset.py`):

* News is strictly before date *t*.
* The return is measured from the close of the first trading day ≥ *t*.
* The universe is ranked on liquidity from the previous trading day.
* Training and validation targets end before the next split begins.

## Results — budget run (Oct 2026)

Test period: 2017-01 → 2020-06, 42 monthly rebalances. Data: FNSPID headlines. Models: `configs/budget/`. Total GPU cost: $1.62 (RTX 4090, ~3.6 h).

| Method | LO ann. % | LO Sharpe | LS ann. % | LS Sharpe | RMSE | Rank IC |
|---|---|---|---|---|---|---|
| Universe Equally-Weighted | 1.79 | 0.20 | | | | |
| Sentiment_FinVader | 1.03 | 0.16 | −4.42 | −0.23 | 12.05 | −0.00 |
| Sentiment_FinBert | 3.47 | 0.27 | −2.70 | −0.05 | 12.06 | 0.01 |
| DeBERTa_Bottleneck | 4.52 | 0.31 | −5.58 | −0.55 | 12.06 | −0.02 |
| DeBERTa_Aggregated | −4.59 | −0.07 | −9.51 | −1.10 | 12.06 | −0.00 |
| Mistral_Bottleneck | 1.60 | 0.19 | 2.63 | 0.30 | 12.13 | 0.00 |
| Mistral_Aggregated | 1.64 | 0.18 | **6.40** | **0.51** | 12.19 | 0.02 |

Observations:

* **Agrees with the paper, on the full test period only:**
  * The decoder LLM (Mistral) gives the best long-short portfolios.
  * Mistral beats the encoder (DeBERTa) and both sentiment baselines.
  * For Mistral, aggregated pooling beats bottleneck on long-short.
* **But this ranking is fragile:**
  * Mistral's long-short gains come from two rebalances, 2020-02-06 and 2020-03-05. Without them, both Mistral long-short portfolios lose about 3% over the other 40 months.
  * Before 2020, FinBERT and FinVADER had the best long-short Sharpe (0.68 and 0.67, against 0.31 for Mistral aggregated).
  * No rank IC is statistically significant: the largest |t| is 1.7.
* **Differs from the paper:**
  * All signals are much weaker. Rank IC is about 0, and no LLM long-only portfolio clearly beats the universe.
  * DeBERTa's short side loses money.
* **Validation RMSE rose with training for every model** (see `outputs/cloud/*_history.csv`). The best checkpoint was the first evaluation for three runs and the second for `mistral_aggregated`.
  * No model beats a constant forecast of the training mean on validation: 12.577 RMSE on DeBERTa's validation sample and 11.386 on Mistral's.
  * MSE on raw returns mostly fits the noisy level of returns, not their ranking.
* **The trained LoRA adapters were not kept.** Only predictions, logs and training curves were copied back before the GPU instance was destroyed. Any new analysis of the models themselves needs retraining (about $1.6 at the budget settings).
* **Likely reasons for the gap:**
  * headline-only news (no article text);
  * a ~4× smaller training set (91,765 vs 366,011 instances), with only 50k used for Mistral;
  * 1–2 epochs instead of 10, and 4-bit QLoRA for Mistral;
  * a test period that includes the COVID crash;
  * survivorship bias in the FNSPID prices.

## Results — V0 vs V1 vs V2 Comparison (Dec 2026)

Evaluated identically across all 42 monthly test rebalances (`2017-01` → `2020-06`). All V0 and V2 `/best/` checkpoints are saved locally and in `outputs/checkpoints/`.

| Stage | Method | LO ann. % | LO Sharpe | LS ann. % | LS Sharpe | Pre-2020 LS Sharpe | Net 15 bps LS Sharpe | RMSE | Rank IC | IC t-stat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | Universe Equally-Weighted | 1.79 | 0.20 | | | | | | | |
| Baseline | Sentiment_FinBert | 3.47 | 0.27 | −2.70 | −0.05 | 0.68 | −0.22 | 12.06 | 0.01 | 0.62 |
| Baseline | Sentiment_FinVader | 1.03 | 0.16 | −4.42 | −0.23 | 0.67 | −0.44 | 12.05 | −0.00 | −0.11 |
| **V0_Base** | **V0_Mistral_ZeroShot** | **10.06** | **0.51** | **13.21** | **1.21** | **1.19** | **0.94** | 12.10 | 0.01 | 1.52 |
| V0_Base | V0_Mistral_Probe | 1.18 | 0.18 | −0.88 | −0.01 | −0.54 | −0.25 | 12.06 | −0.01 | −0.60 |
| V1_Paper | DeBERTa_Aggregated | −4.59 | −0.07 | −9.51 | −1.10 | −1.02 | −1.43 | 12.06 | −0.00 | −0.04 |
| V1_Paper | DeBERTa_Bottleneck | 4.52 | 0.31 | −5.58 | −0.55 | −0.17 | −0.86 | 12.06 | −0.02 | −1.70 |
| V1_Paper | Mistral_Aggregated | 1.64 | 0.18 | 6.40 | 0.51 | 0.31 | 0.32 | 12.19 | 0.02 | 1.67 |
| V1_Paper | Mistral_Bottleneck | 1.60 | 0.19 | 2.63 | 0.30 | 0.03 | 0.01 | 12.13 | 0.00 | 0.39 |
| **V2_Improved** | **V2_Deberta_Aggregated** | −0.93 | 0.08 | −3.92 | −0.29 | −0.13 | −0.55 | **12.05** | 0.02 | 1.72 |
| V2_Improved | V2_Mistral_Aggregated *(step 500)* | 4.38 | 0.30 | 1.48 | 0.22 | −0.14 | −0.15 | 12.07 | 0.00 | 0.35 |
| **V2_Improved** | **V2_Mistral_Prompt_Lora** *(step 400)* | **7.29** | **0.42** | **6.91** | **0.67** | **1.17** | **0.42** | 12.24 | **0.03** | **2.28** |

Key findings:

* **`V2_Mistral_Prompt_Lora` (initializing LoRA from V0's pretrained `logit(" Up") - logit(" Down")` head + length-sorted date-grouped batches + IC loss) beat `V1_Paper` (`Mistral_Aggregated`) on every portfolio and ranking metric:**
  * Long-Only return: `1.64%` → **`7.29%`** (`0.18` → **`0.42`** Sharpe)
  * Long-Short return: `6.40%` → **`6.91%`** (`0.51` → **`0.67`** Sharpe; **15 bps net Sharpe `0.32` → `0.42`**)
  * Pre-2020 Long-Short Sharpe: `0.31` → **`1.17`** (nearly **4× stronger** outside COVID!)
  * **Mean Rank IC: `0.02 (t = 1.67)` → `0.03 (t = 2.28)`** — the **highest Rank IC and the ONLY statistically significant (`|t| ≥ 2`) model of all 11 tested!**
* **`V2_Deberta_Aggregated` strongly beat `V1_Deberta_Aggregated` across every metric:** LS Sharpe jumped from `−1.10` to `−0.29` (pre-2020: `−1.02` → `−0.13`), LO return improved from `−4.59%` to `−0.93%`, and Rank IC jumped from `0.00 (t = −0.04)` to `+0.02 (t = +1.72)`.
* **`V0_Mistral_ZeroShot` (no fine-tuning at all, `logit("Up") - logit("Down")`) achieved the highest Long-Short return/Sharpe (`+13.21%`, `1.21` Sharpe, `0.94` net of 15 bps)**, while `V2_Mistral_Prompt_Lora` achieved the highest overall **cross-sectional Rank IC (`0.03`, `t = 2.28`)** — demonstrating the classic trade-off between extreme-decile tail conviction (V0) and full cross-sectional ranking consistency (V2).
* **Bug fixed during V2:** `prepare_model_for_kbit_training` in PEFT 0.22 silently left gradient checkpointing disabled on `MistralModel` (`gc: False`, 23.5 GB OOM — which also killed the earlier `v2_mistral_aggregated` at step 500). Explicitly calling `gradient_checkpointing_enable` in `src/newsret/models/return_model.py` dropped peak VRAM to **`8.4 GB`**.
* **Side-by-side plots:** see `outputs/results/fig6_v0_v1_v2_comparison.png`.
* **Saved checkpoints:** `outputs/checkpoints/{v0_mistral_probe,v2_deberta_aggregated,v2_mistral_aggregated,v2_mistral_prompt_lora}/best/` (all `< 41 MB` each).
* **Tag `v1-reproduction`** preserves the exact faithful EMNLP 2024 reproduction commit on GitHub.

