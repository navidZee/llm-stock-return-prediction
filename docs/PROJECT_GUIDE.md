# newsret: Project Guide

An onboarding and defence guide for this repository. The repository reproduces Guo & Hauptmann, *"Fine-Tuning Large Language Models for Stock Return Prediction Using Newsflow"* (EMNLP 2024, Industry Track; arXiv 2407.18103). The paper's PDF is in the repository root.

**Who this is for.** You, the project owner. The guide explains the finance and machine-learning ideas from first principles. Each idea is tied to the code that implements it, so you can explain and defend every part of the project.

**Ground rules of this guide.**

- Code references use `path:line` or `path:start-end`. Paths are relative to the repository root, `E:\University\Arshad\LAST\PROJECT\v2`.
- Statements about behaviour come from the code, configs, README, logs and output files. When the guide quotes the paper, it says so (for example "paper App. A.1").
- Some numbers were calculated for this guide, read-only, from files the pipeline had already produced: the prediction files, `outputs/results/monthly_returns.csv`, and a few columns of the processed splits. These numbers are labelled **(computed for this guide)**, and the text says how each was calculated. The pipeline itself does not write them anywhere.
- The guide describes the repository as of 2026-10-19, after the October 2026 budget run.
- Section 9 defines every technical term the guide uses.

## Contents

- [0. At a glance](#0-at-a-glance)
- [1. What the project is and why it exists](#1-what-the-project-is-and-why-it-exists)
- [2. The paper's method, explained simply](#2-the-papers-method-explained-simply)
- [3. The data](#3-the-data)
- [4. Architecture and code walkthrough](#4-architecture-and-code-walkthrough)
- [5. How to run it](#5-how-to-run-it)
- [6. Deviations from the paper and why](#6-deviations-from-the-paper-and-why)
- [7. Results so far and how to read them](#7-results-so-far-and-how-to-read-them)
- [8. Known limitations and open questions](#8-known-limitations-and-open-questions)
- [9. Glossary of terms to search and learn](#9-glossary-of-terms-to-search-and-learn)

---

## 0. At a glance

### 0.1 One-line summary

`newsret` is a Python research pipeline. It turns FNSPID news headlines and daily stock prices into weekly (stock, recent news, next-month return) examples, fine-tunes large language models with LoRA to predict the return from the news, and backtests monthly decile portfolios built from those predictions, reproducing Guo & Hauptmann (EMNLP 2024).

### 0.2 Five-minute explanation

**What the code does, in order**

1. It downloads the FNSPID dataset (one news CSV and one zip of price CSVs) from the Hugging Face Hub (`src/newsret/data/download.py:15-25`).
2. It converts prices and news into clean parquet tables using DuckDB (`src/newsret/data/prices.py:25-50`, `src/newsret/data/news.py:19-43`).
3. It builds examples (`src/newsret/data/build_dataset.py:33-132`). For every Thursday *t* it does three things:
   - takes the 600 stocks with the highest trailing dollar volume;
   - joins each stock's headlines from the 7 days before *t*;
   - attaches the stock's return over the next 21 trading days as the label.
4. It fine-tunes a pre-trained LLM (DeBERTa-v3-large, Mistral-7B or Llama-3-8B) with LoRA plus a one-layer regression head, using mean squared error (`src/newsret/train.py:62-159`).
5. It predicts returns for the test period (`src/newsret/predict.py:23-60`).
6. It scores two sentiment baselines, FinBERT and FinVADER (`src/newsret/baselines/sentiment.py:58-76`).
7. Each month it ranks stocks into deciles, forms long-only and long-short portfolios, and writes the paper's Table 1 and Figures 3–5 (`src/newsret/eval/report.py:38-87`).

**Inputs**

- FNSPID `Stock_news/All_external.csv` and `Stock_price/full_history.zip`.
- YAML config files in `configs/`.
- Pre-trained models and tokenizers from the Hugging Face Hub.
- Command-line arguments.

**Outputs**

- `data/processed/{train,val,test,universe}.parquet` and `stats.json`.
- Model checkpoints: a LoRA adapter plus a head in `outputs/<run>/best/` and `outputs/<run>/last/`.
- Prediction files `outputs/predictions/<run>_<split>.parquet`.
- Results in `outputs/results/`: tables, CSVs and PNG figures.

**Key files**

| File | Responsibility |
|---|---|
| `src/newsret/cli.py` | The `newsret` command. Maps each subcommand to the function that does the work. |
| `src/newsret/config.py` | Loads YAML into the `DataConfig`, `ModelConfig` and `TrainConfig` dataclasses. |
| `src/newsret/data/build_dataset.py` | Builds instances: weekly dates, point-in-time universe, news window, forward return, splits. |
| `src/newsret/models/return_model.py` | The model r̂ = f(g(X)): LLM + LoRA + linear head. Save and load. |
| `src/newsret/models/tokenization.py`, `pooling.py` | Turns text into tokens and batches; turns token vectors into one vector. |
| `src/newsret/train.py`, `predict.py` | Training loop and prediction. |
| `src/newsret/baselines/sentiment.py` | FinBERT and FinVADER baselines. |
| `src/newsret/eval/metrics.py`, `backtest.py`, `report.py` | Decile metrics, portfolios, Table 1 and Figures 3–5. |

**Main code path**

```
newsret <command> --config <yaml>  ->  cli.main  (src/newsret/cli.py:24-88)
  data:      download_files -> prices_zip_to_parquet -> news_csv_to_parquet -> build_dataset
  model:     train -> predict                       (GPU in the cloud)
  baselines: sentiment_predictions                  (CPU, local)
  results:   evaluate_all -> table1 + decile_metrics + monthly_returns + fig3/4/5
```

**Status.** The full pipeline is implemented. The 11 unit tests pass. The real dataset is built. Four LLM runs were trained on a rented GPU in October 2026, and both sentiment baselines were scored. The results are in `outputs/results/` and are discussed in Section 7. The two Llama-3 runs were not done.

### 0.3 Read these five files first

1. `README.md`: the project's own summary, deviation tables, commands and results.
2. `src/newsret/cli.py`: the map from every command to the code that does the work.
3. `src/newsret/data/build_dataset.py`: what one training example is, and the no-look-ahead rules.
4. `src/newsret/models/return_model.py` together with `src/newsret/train.py`: the model and how it learns.
5. `src/newsret/eval/report.py` together with `backtest.py` and `metrics.py`: how predictions become Table 1 and the figures.

### 0.4 How this guide was made (what was inspected)

- **Read in full:**
  - every file under `src/newsret/`, `configs/`, `configs/budget/`, `scripts/` and `tests/`;
  - the cells of the three notebooks;
  - `README.md`, `CLAUDE.md`, `pyproject.toml`, `requirements.txt`, `requirements-gpu.txt` and `.gitignore`;
  - the paper (text extracted from the PDF);
  - every log under `outputs/`;
  - `outputs/results/*`, including the three figures, and `outputs/cloud/*_history.csv`;
  - `outputs/smoke/results/table1_portfolios.md`, plus the smoke histories, run configs and adapter config;
  - `data/processed/stats.json` and `data/synthetic/processed/stats.json`.
- **Read only for summary numbers:**
  - `outputs/predictions/*_test.parquet`;
  - the columns `date`, `symbol`, `target`, `exit_date`, `n_news` and `has_news` of `data/processed/*.parquet`.
- **Executed:** the test suite (11 passed in 22.4 s). It was run with caching disabled so that no repository file changed.
- **Not opened:**
  - `data/raw/*` and `data/interim/*` (large raw and intermediate data);
  - the synthetic parquet files;
  - the smoke-test model weight files.

---

## 1. What the project is and why it exists

### 1.1 The problem: predicting stock returns from news

A stock's **return** over a period is the percentage change in its price over that period. The code measures it with the **adjusted close** price, which corrects for dividends and stock splits:

```
return (%) = (adj_close 21 trading days later / adj_close today - 1) * 100      (src/newsret/data/prices.py:69)
```

21 trading days is about one calendar month.

An investor wants to know, today, which stocks will do best over the next month. Companies are in the news all the time: earnings, analyst upgrades and downgrades, lawsuits, product news. The question this project asks is whether the text of a stock's recent news carries information about its return over the next month.

**Why this is hard: returns are mostly noise.** In this project's training data the one-month return has these properties (computed for this guide from the `target` column of `data/processed/train.parquet`):

- the average is +0.77%;
- the standard deviation is 8.79 percentage points;
- the middle 98% of values lie between −24.1% and +23.9%.

Most of that movement cannot be predicted from anything. A useful model will explain only a small part of it.

**What "useful" means in investing.** You do not need the exact return. You need to **rank** stocks: put the future winners above the future losers more often than chance. That is why the paper judges models with portfolios built from rankings (Section 2.8), not only with prediction error.

### 1.2 The paper's idea

The paper's Figure 1 contrasts two workflows:

- **Conventional (Fig. 1a).** First turn news into a hand-designed number, such as a sentiment score. Then test whether that number predicts returns.
- **The paper's (Fig. 1b).** Fine-tune a large language model end to end, so that it maps the text of a stock's recent news *directly* to a predicted return. This is the paper's Eq. 1, r̂ = f(g(X)) (Section 2.2).

The paper studies three questions:

1. Which works better as the text model `g`: an **encoder-only** LLM (DeBERTa) or a **decoder-only** LLM (Mistral-7B, Llama-3-8B)?
2. Which is the better way to turn the LLM's per-token outputs into one vector: **bottleneck** (one token) or **aggregated** (the average of all tokens)?
3. Do portfolios built from LLM return predictions beat portfolios built from sentiment scores (FinBERT, FinVADER)?

The paper's findings (abstract and Sec. 5):

1. Aggregated representations generally give better portfolios.
2. In the larger universe (North America), decoder LLMs give stronger portfolios. In the smaller universes there is no consistent winner.
3. LLM return predictions beat sentiment scores as a portfolio signal.

### 1.3 The three stages of this project

`CLAUDE.md:7-11` describes three stages:

1. **Understand** the paper.
2. **Reproduce** it faithfully. *This is the current stage.*
3. **Improve** it.

During reproduction, `CLAUDE.md:9` says not to add improvements unless you ask for them. The improvements it names are attention pooling, ranking loss, price-feature fusion, transaction costs and rolling retraining. The paper's proprietary news data is replaced by FNSPID. Every deliberate deviation from the paper must be listed in the README tables (`CLAUDE.md:11`; `README.md:28-52`).

### 1.4 Where the project stands

- The pipeline runs end to end: data, model, baselines and evaluation. All 11 unit tests pass, and the synthetic smoke test works (Section 5).
- The real dataset is built: 91,765 train, 16,661 validation and 66,551 test instances (`data/processed/stats.json`).
- The budget GPU run happened in October 2026 on one rented RTX 4090. It trained four LLM runs: DeBERTa and Mistral, each with bottleneck and with aggregated pooling. The GPU cost was $1.62 (`README.md:160`).
- Both sentiment baselines were scored locally on the CPU (`outputs/logs/sentiment.log`, `outputs/logs/finbert.log`).
- Results are in `outputs/results/` (Section 7). Llama-3-8B was not run: `outputs/results/runs.json` lists six runs, and none of them is Llama.

---

## 2. The paper's method, explained simply

### 2.1 The setting, in the paper's symbols and in the code

| Paper (Sec. 3.1) | Plain meaning | In this repository |
|---|---|---|
| universe *U* | the stocks you may pick from on a date | the top 600 stocks by trailing dollar volume (`universe_size: 600`, `configs/data.yaml:14`) |
| *t* | the date on which a prediction is made | every Thursday (`weekday: 3`, `configs/data.yaml:11`) |
| r<sub>s,t+τ</sub> | stock *s*'s forward return after *t* | % return over 21 trading days (`horizon_days: 21`, `configs/data.yaml:13`) |
| x<sub>s,i</sub> | one news item about *s* at time *i* | one FNSPID headline, plus its summary if one exists (`build_dataset.py:77-81`) |
| *W* | the look-back window | 7 calendar days before *t* (`lookback_days: 7`, `configs/data.yaml:12`) |
| X<sub>s,&lt;t</sub> | all news in the window, joined into one text | the `text` column: up to 20 of the newest items, oldest first, joined with newlines (`build_dataset.py:30,85,93-94,107`) |

Each (stock, date) pair that has at least one news item becomes one example. The code calls an example an **instance**.

### 2.2 The model: r̂ = f(g(X))

```
  headlines about stock s from the 7 days before t   (oldest -> newest, joined by "\n")
                              |
                              v
          tokenizer (max 512 tokens, cut from the LEFT so the newest news survives)
                              |
                              v
   +------------------------------------------------------------+
   |  g(.) = pre-trained LLM (frozen) + small LoRA adapters     |   trainable: ~0.15-0.41 % of weights
   +------------------------------------------------------------+
                              |   one vector per token: h_1 ... h_L
                              v
        pooling   bottleneck : the vector at ONE position ([MASK] for encoders, last token for decoders)
                  aggregated : the AVERAGE of all token vectors (padding ignored)
                              |   one vector h for the whole text
                              v
   +------------------------------------------------------------+
   |  f(.) = Linear(hidden_size, 1)                             |   fully trainable
   +------------------------------------------------------------+
                              |
                              v
          r_hat = predicted 21-trading-day return (%)  --- MSE loss --->  true return
```

**g, the "text representation module".** This is a pre-trained LLM fine-tuned with LoRA. In code it is `NewsReturnModel.backbone` (`src/newsret/models/return_model.py:22-30`). It is loaded with Hugging Face `AutoModel` (`return_model.py:50`). `AutoModel` loads the bare transformer without a word-predicting output layer, so its output is one hidden vector per token, `last_hidden_state` (`return_model.py:30`).

**Pooling.** Pooling turns the token vectors into one vector (`src/newsret/models/pooling.py:22-28`). Section 2.5 explains the two methods.

**f, the "forecasting module".** This is a single dense (linear) layer, `nn.Linear(hidden_size, 1)` (`return_model.py:27`).

Both parts are trained **jointly**, with mean squared error as the loss (`return_model.py:33`; paper App. A.1).

### 2.3 Tokens and hidden states, from first principles

- **Tokens.** A neural network cannot read letters. A **tokenizer** splits the text into **tokens** (words or pieces of words) and replaces each one with an integer id. In the code this is `load_tokenizer` (`src/newsret/models/tokenization.py:20-28`).
- **Hidden states.** A **transformer** turns the sequence of ids into a sequence of vectors, one per token. These vectors are called **hidden states** or **representations**. Each is a list of `hidden_size` numbers that describes the token *in its context*.
- **Why pooling is needed.** We need one number per instance, so we first need one vector per instance. That step is **pooling**.
- **How long the inputs are.** The training logs report the input lengths (`outputs/cloud/run.log`):
  - DeBERTa: a mean of 53.7 to 54.7 tokens per training instance;
  - Mistral, on its 50,000-instance training subsample: a mean of 77.4 tokens;
  - the maximum is 512 in both cases.

  The paper reports an average of about 108 tokens and a maximum of about 2,100 (paper App. A.1).

### 2.4 Encoder-only vs decoder-only LLMs

The two families learn different things in **pre-training**, the huge first training stage on general text (paper Sec. 3.2, Eq. 2 and Eq. 3).

| | Encoder-only (DeBERTa) | Decoder-only (Mistral-7B, Llama-3-8B) |
|---|---|---|
| Pre-training task | **Masked language modelling.** Hide some tokens behind a special `[MASK]` token and predict them. | **Next-token prediction.** Predict each token from the tokens before it. |
| What each token vector can "see" | The whole text, left and right (**bidirectional**). | Only earlier tokens (**autoregressive**, or causal). |
| The paper's argument for a summary token (Sec. 3.2) | In pre-training, the vector at a `[MASK]` position is built from the surrounding context. Appending a `[MASK]` token therefore keeps fine-tuning aligned with pre-training, which may help that vector summarise the text. | Each token's vector depends on the tokens already seen, so the last token naturally summarises the sequence. |
| Size in this project | 435.8 M parameters (DeBERTa-v3-large, `outputs/cloud/run.log:6`) | 7.12 B parameters (Mistral-7B, `outputs/cloud/run.log:269`) |

### 2.5 Bottleneck vs aggregated pooling

Both methods add **no** trainable parameters (paper Sec. 3.2).

**Bottleneck (paper Eq. 4): use the vector of one position.** The paper forces the model to squeeze the information of the whole text into a single token's vector.

- **For encoders,** the paper appends an end-of-sequence token that is identical to the mask token used in pre-training. This keeps fine-tuning consistent with pre-training. In the code, `encode()` tokenizes the text to at most `max_length − 1` tokens and inserts `[MASK]` just before the final `[SEP]` (`tokenization.py:32-34`):

  ```
  [CLS]  headline 1 \n headline 2 \n ... headline k  [MASK]  [SEP]   [PAD] [PAD] ...
                                                        ^ pool_index = n - 2
  ```

  The `Collator` stores that position as `pool_index = n − 2` (`tokenization.py:54-55`).
- **For decoders,** the paper says an extra end-of-sequence token is redundant, because the last token already summarises the sequence. The code uses the last real token, `pool_index = n − 1` (`tokenization.py:56-57`). Padding is added on the right (`tokenization.py:23`), so position `n − 1` is always a real token.
- `index_pool` picks that vector out of the hidden states (`pooling.py:17-19`).

**Aggregated (paper Eq. 5): average all token vectors.**

- `mean_pool` multiplies the hidden states by the **attention mask**, so padding contributes nothing. It then divides by the number of real tokens (`pooling.py:12-14`).
- The paper gives two caveats:
  - for encoders, averaging departs from how the model was pre-trained;
  - for decoders, an average may lean towards early tokens, because early tokens feed into every later token.
- The paper also cites "representation collapse" of the last token as a reason to try averaging.

**Selecting the method.** The config value `model.pooling` chooses between the two (`config.py:48`). `pool()` dispatches on it (`pooling.py:22-28`).

### 2.6 Fine-tuning with LoRA (and QLoRA in the budget runs)

**Fine-tuning** means continuing to train a pre-trained model on your own task. Updating all 7 billion weights of Mistral, with their gradients and optimizer state, would need far more memory than the 24 GB of the RTX 4090 used for the budget runs.

**LoRA (Low-Rank Adaptation)** freezes the original weights. For each targeted linear layer with weight matrix *W*, it learns a small correction:

```
output = W·x + (alpha / r) · B·(A·x)        A: r × d_in,   B: d_out × r,   r = 4
```

Only *A* and *B* are trained. With rank *r* = 4, each layer gains only 4 × (d_in + d_out) trainable numbers.

The project uses the PEFT library's `LoraConfig` with these settings (`return_model.py:66-68`; `configs/*.yaml`):

- `r = 4`, as in the paper;
- `lora_alpha = 8`;
- `lora_dropout = 0`;
- `target_modules = "all-linear"`, which means every linear layer, as in the paper's "all linear layers".

The smoke-test adapter shows what `all-linear` expands to for DeBERTa-v3-xsmall: `dense`, `query_proj`, `key_proj` and `value_proj` (`outputs/smoke/debertaxs_aggregated/best/adapter_config.json`).

The training logs show how small the trained part is:

| Model | Trainable LoRA weights | All weights | Share |
|---|---|---|---|
| DeBERTa-v3-large | 1,769,472 | 435,781,632 | 0.41% (`outputs/cloud/run.log:6`) |
| Mistral-7B | 10,485,760 | 7,121,145,856 | 0.15% (`outputs/cloud/run.log:269`) |

The head `f` is trained in full on top of these. PEFT's count above does not include the head.

**Memory-saving techniques used with LoRA**

- **Mixed precision.** On a GPU, computation runs in the 16-bit **bf16** format under `torch.autocast` (`train.py:42-45`). The trainable LoRA weights are kept in 32-bit **fp32** for stable updates (`return_model.py:69-72`). On a CPU everything stays in fp32 (`return_model.py:37-38`).
- **Gradient checkpointing.** This saves memory by recomputing intermediate values during the backward pass instead of storing them (`return_model.py:57-63`; `gradient_checkpointing: true` in the configs).
- **QLoRA, in the budget decoder runs only.** The frozen base weights are stored in 4-bit **NF4** format with double quantisation, and the LoRA adapters train on top in higher precision (`return_model.py:43-49`, `57-60`; `load_in_4bit: true` in `configs/budget/mistral_*.yaml:14`). This lets a 7B model train on a 24 GB RTX 4090. The paper used bf16 LoRA, not 4-bit (`README.md:48`).

### 2.7 The loss: mean squared error (MSE)

**What MSE is.** MSE is the average of (prediction − truth)², computed with `nn.functional.mse_loss` (`return_model.py:33`). **RMSE** is its square root. RMSE is in the same unit as the target, percentage points of return. The training log prints `train_mse`, and the evaluations print `val_rmse` (`train.py:135-143`).

**What minimising MSE does.** For inputs that look alike, the best MSE prediction is the *average* outcome of those inputs, called the **conditional mean**. When the text carries little information about the future, that average is close to the overall average return. A model trained with MSE then predicts nearly the same number for every stock.

This is exactly what the predictions in this project show. On the evaluation dates the true returns have a standard deviation of 12.05, while the models' predictions have a standard deviation of only 0.31 to 1.58 (computed for this guide; Section 7.5).

To help the head start near the right level, the code sets the head's **bias** to the mean training return before training (`train.py:100-101`).

### 2.8 From predictions to portfolios

On each rebalance date, every stock with a prediction is ranked against the other stocks on that **same date**. This is a **cross-sectional** ranking. The ranking is then split into ten groups:

```
pred_decile = ceil(percentile_rank * 10) - 1      ->  0 (lowest 10 %) ... 9 (highest 10 %)      (src/newsret/eval/metrics.py:18-21)
```

Ties are broken by row order (`method="first"`). Dates with fewer than `min_stocks` (default 20) stocks are skipped (`metrics.py:24-29`; `cli.py:46`).

| Portfolio | What it holds | Return each month (code) |
|---|---|---|
| **Long-only** | Buys the top decile (9), equal amounts in each stock | mean true return of decile 9 (`backtest.py:32`) |
| **Long-short** | Buys decile 9 and **sells short** decile 0 | mean(decile 9) − mean(decile 0) (`backtest.py:33-34`) |
| **Universe equally weighted** (benchmark) | Every universe stock, including those without news | mean true return of all universe stocks (`backtest.py:35-37`) |

**Long and short.** Being **long** means you own the stock and profit if it rises. Being **short** means you borrow shares, sell them now and buy them back later, so you profit if the price falls.

The long-short return here is a **spread**: the top decile's return minus the bottom decile's. It is positive whenever the top decile beats the bottom decile, *whether the market rises or falls*. This matters for reading the 2020 results (Section 7.6).

**Rebalancing.** Portfolios are reset on the **first weekly date of each month** (`rebalance_dates`, `backtest.py:20-22`). Each holding uses the 21-trading-day forward return of that date.

**Only stocks with news are ranked.** Instances exist only for stocks with news, so only those can enter a decile. On the 42 test rebalance dates, between 277 and 424 stocks were ranked (mean 365.7), so each decile held about 36 to 37 stocks (computed for this guide from the `n_stocks` column of `outputs/results/monthly_returns.csv`).

### 2.9 The metrics

| Metric | Definition | Code | How to read it |
|---|---|---|---|
| **Decile RMSE** | RMSE between prediction and truth for the stocks in each *predicted* decile, pooled over dates | `metrics.py:32-44` | Lower is better. It says where the errors are large. |
| **Decile precision** | Share of stocks in a predicted decile whose *true* return falls in the same decile | `metrics.py:35,39` | 10% is chance. Higher is better, especially for deciles 0 and 9. |
| **Decile return** | Mean true return of the stocks in each predicted decile | `metrics.py:40` | A useful signal shows a staircase rising from decile 0 to 9. |
| **Overall RMSE** | RMSE over all evaluated rows | `metrics.py:48,52` | Compare it with a constant prediction (Section 7.5). |
| **Mean rank IC** | For each date, the Spearman rank correlation between prediction and truth, averaged over dates | `metrics.py:49-53` | 0 means no ranking skill; positive means correct ordering. |
| **Annualised return** | (∏(1 + r<sub>m</sub>))<sup>12/n</sup> − 1 over the *n* monthly returns, which is compounded | `backtest.py:45-46` | The yearly growth rate. |
| **Sharpe ratio** | mean(r<sub>m</sub>) / std(r<sub>m</sub>) × √12, with a risk-free rate of 0 | `backtest.py:47-50` | Return per unit of risk. Higher is better. |
| **Maximum drawdown** | Largest fall of the cumulative curve from a previous peak | `backtest.py:51` | Only in `table1_portfolios.csv`, not in the `.md`. |
| **Cumulative return** | ∏(1 + r<sub>m</sub>), plotted over time | `backtest.py:56-57` | Growth of 1 unit of money. |

A worked example of compounding comes from the unit test: 12 months of +1% each give (1.01<sup>12</sup> − 1) = 12.68% a year, not 12% (`tests/test_eval.py:48-51`).

### 2.10 The sentiment baselines

The paper compares its models with portfolios ranked by sentiment instead of by predicted return (paper Sec. 4, App. A.1). The code does the same. It scores every unique news item once, then gives each instance the **mean** score of its items (`sentiment.py:19-20, 69`). The portfolios are built exactly like the LLM ones.

- **FinBERT** (`ProsusAI/finbert`) is a BERT model fine-tuned to classify financial text as positive, negative or neutral. The code's score is P(positive) − P(negative), which lies between −1 and +1 (`sentiment.py:34-55`; texts are cut to 256 tokens at line 48).
- **FinVADER** is a rule-based scorer that uses word lists (**lexicons**): VADER plus the SentiBigNomics and Henry financial lexicons. The score is the `compound` value, between −1 and +1 (`sentiment.py:23-31`).

Because a sentiment score is not a return forecast, the "RMSE" printed for the sentiment rows compares a number between −1 and +1 with a return in %. It is therefore almost exactly the RMSE of always predicting 0 (Section 7.5).

### 2.11 What the paper reported

**The paper's setup** (App. A.1):

- vendor news, 2003–2019;
- train and validation 2003–2014, test 2015–2019;
- batch size 32, learning rate 1e-5, 100 warm-up steps followed by linear decay;
- LoRA rank 4 on all linear layers, maximum length 4,096 tokens;
- 10 epochs on 2 A100 GPUs, with gradient checkpointing, mixed precision and DeepSpeed;
- the model is trained once.

**The paper's Table 2, North America:** 630 stocks, 2.5 news items per instance on average, 366,011 training instances, 10,167 validation instances and 241,367 test instances.

**The paper's Table 1, North America, test period 2015–2019** (also typed into `notebooks/03_results.ipynb`; the values match the PDF):

| Method | LO ann. % | LO Sharpe | LS ann. % | LS Sharpe |
|---|---|---|---|---|
| Universe Equally-Weighted | 9.76 | 0.68 | | |
| Sentiment_FinVader | 12.26 | 0.72 | 2.92 | 0.39 |
| Sentiment_FinBert | 20.64 | 1.22 | 8.81 | 0.92 |
| DeBERTa_Bottleneck | 17.47 | 0.96 | 10.83 | 0.94 |
| DeBERTa_Aggregated | 25.15 | 1.20 | 12.87 | 1.07 |
| Mistral_Bottleneck | 21.27 | 1.15 | 15.08 | 1.49 |
| Mistral_Aggregated | 25.38 | 1.12 | 18.30 | 1.26 |
| Llama_Bottleneck | 27.00 | 1.32 | 20.46 | 1.49 |
| Llama_Aggregated | 18.86 | 1.00 | 14.29 | 1.30 |

(LO = long-only, LS = long-short.)

---

## 3. The data

### 3.1 FNSPID: what it is and what is downloaded

The paper used proprietary vendor news. This project uses **FNSPID**, a public dataset on the Hugging Face Hub (`Zihan1004/FNSPID`, licence CC BY-NC 4.0; `README.md:32`; `CLAUDE.md:11`). The docstring of `src/newsret/data/download.py:3-6` lists its files:

| File | Size | Contents | Used? |
|---|---|---|---|
| `Stock_news/All_external.csv` | 5.7 GB | Stock-tagged news; mostly Benzinga headlines | Yes (`configs/data.yaml:7`) |
| `Stock_news/nasdaq_exteral_data.csv` | 23.2 GB | nasdaq.com articles and summaries | No; commented out (`configs/data.yaml:8`; `README.md:88`) |
| `Stock_price/full_history.zip` | 0.6 GB | One CSV per ticker: daily OHLCV and adjusted close | Yes (`configs/data.yaml:9`) |

`newsret download` calls `download_files` (`cli.py:54-56`), which calls `hf_hub_download` for each file into `data/raw/` (`download.py:15-25`). On disk, `data/raw/Stock_news/All_external.csv` is 5,731,397,037 bytes and `data/raw/Stock_price/full_history.zip` is 589,525,596 bytes.

**Headlines only.** The README states that `All_external.csv` provides "headlines only (no article text/summaries)" (`README.md:32`). The code can append a summary (`use_summary: true`, at most 400 characters; `configs/data.yaml:19-20`; `build_dataset.py:77-81`). However, the dataset statistics give about 59, 62 and 75 characters per news item in train, validation and test (`avg_text_chars ÷ avg_news_per_instance` in `stats.json`, including the newline separators). That is headline length.

### 3.2 Step 1: prices → `data/interim/prices.parquet`

`prices_zip_to_parquet` (`src/newsret/data/prices.py:25-50`) works as follows:

1. It opens the zip and loops over `full_history/<TICKER>.csv` files, skipping `__MACOSX` entries (lines 31-33).
2. It lower-cases the column names and keeps `date`, `close`, `adj close` and `volume`. The ticker comes from the file name (lines 36-45).
3. It drops rows without a date or an adjusted close (line 45).
4. It appends each ticker to one long parquet table with the columns `symbol, date, close, adj_close, volume` (lines 16-22, 46).

The real build processed 7,693 tickers into 29,677,465 price rows (`outputs/logs/data_build.log`).

### 3.3 Step 2: news → `data/interim/news.parquet`

`news_csv_to_parquet` (`src/newsret/data/news.py:19-43`) runs one DuckDB SQL statement over the CSV. DuckDB streams the file from disk (**out-of-core**), because the CSV is larger than memory.

1. **Column mapping** (lines 28-31): `Stock_symbol` becomes an upper-cased `symbol`; `Date`, with the text `" UTC"` removed, becomes the timestamp `ts`; `Article_title` becomes `title`; `Lsa_summary` becomes `summary`.
2. **Cleaning** (lines 13-16). Any run of whitespace (including non-breaking and zero-width spaces and newlines) becomes one space, and empty strings become NULL. This follows the paper's preprocessing, which removes special spaces, newlines and empty content (paper App. A.1).
3. **Filtering** (line 39). Rows without a symbol, timestamp or title are dropped.
4. **Deduplication** (lines 37, 40). One row is kept per (symbol, title, calendar day), preferring a row that has a summary.

The news step logged 3,215,143 news items (`outputs/logs/data_build2.log`).

### 3.4 Step 3: building instances (`build_dataset.py`)

This is the core of the data pipeline. It runs as a sequence of DuckDB SQL statements over the two parquet files (`src/newsret/data/build_dataset.py:33-132`).

**(a) Price features** (`prices.py:53-76`). This step creates the table `px`, with one row per stock per trading day:

- `fwd_ret`: (adj_close 21 rows later ÷ adj_close today − 1) × 100. A SQL **window function**, `LEAD(adj_close, 21)`, looks 21 rows ahead in that stock's own price history (line 69).
- `exit_date`: the date of that 21st row (line 70).
- `dollar_vol`: the average of close × volume over the last 63 rows, including today (lines 71-72).
- `hist_days`: how many rows that 63-row window actually contains (line 73).
- Rows with a non-positive price are dropped, and duplicates are removed (lines 63-66).

**(b) Market calendar** (`build_dataset.py:43-46`). A trading day is any date on which at least 20 stocks have a price.

**(c) Weekly prediction dates** (`build_dataset.py:47-59`). Every Thursday from `start_date` to `end_date` (`isodow = weekday + 1 = 4`) becomes a date *t*. For each *t* the code also finds two trading days:

- `entry_date`: the first trading day **on or after** *t*;
- `prev_date`: the last trading day **strictly before** *t*.

A date is dropped if there is no trading day before it, or if its entry day is more than 4 days after *t* (line 59).

**(d) Point-in-time universe** (`build_dataset.py:62-74`).

1. On `prev_date`, rank stocks by `dollar_vol`. Only stocks with at least 63 days of history and a close of at least $1 are eligible (line 68).
2. Keep the top 600 (`universe_size`, line 72).
3. Attach `target = fwd_ret` and `exit_date` as of `entry_date` (lines 70-71).
4. Drop the stock if `fwd_ret` is missing or its absolute value exceeds 300% (`max_abs_return`; line 73).

**(e) News window** (`build_dataset.py:82-94`).

1. Join the news of each universe stock whose timestamp satisfies `t − 7 days ≤ ts < t` (lines 89-90).
2. Collect the items in time order (line 85).
3. Keep only the newest 20 (`max_news_per_instance`, lines 93-94).

The join is an **inner join**, so stocks with no news in the window produce no instance.

**(f) Text.** `n_news` is the number of items, and `text` is the items joined with `"\n"` (lines 106-107).

**A real example, the first test date.** For *t* = Thursday 2017-01-05:

```
   Wed 2017-01-04          Thu 2017-01-05 00:00            ...                 Mon 2017-02-06
   prev_date               t = entry_date (close)                              exit_date (close)
 ------|-----------------------|--------------------------------------------------------|------>
   rank the universe by    news window = [2016-12-29 00:00, 2017-01-05 00:00)
   63-day dollar volume    buy at the close of 2017-01-05
                           target = (adj_close on 2017-02-06 / adj_close on 2017-01-05 - 1) * 100
```

The exit date 2017-02-06 is the most common `exit_date` for that date in `test.parquet`; it holds for 99.7% of its instances (computed for this guide). Holidays are handled by the calendar. For example, *t* = 2019-07-04 was a market holiday, so its entry day is the next trading day and its most common exit is 2019-08-05 (computed for this guide).

### 3.5 Splits by date, with a purge

Splits are by date (`build_dataset.py:96-102`; dates from `configs/data.yaml:22-27`):

| Split | Dates *t* | Extra condition |
|---|---|---|
| train | 2010-01-01 to 2015-12-31 | `exit_date < 2016-01-01` |
| val | 2016-01-01 to 2016-12-31 | `exit_date < 2017-01-01` |
| test | 2017-01-01 to 2020-06-30 | none (it is the last split) |

**Why there is an extra condition.** A training instance dated in December 2015 would have a label covering January 2016, which is validation time. Dropping such rows (a **purge**) keeps every label inside its own split. This is why the last training date is 2015-11-26 and the last validation date is 2016-11-24 (`data/processed/stats.json`).

The end date is fixed by the news. FNSPID's `All_external.csv` stock news ends on 2020-06-11 (`README.md:34`; `configs/data.yaml:27`), and the last test date is 2020-06-18 (`stats.json`).

### 3.6 How look-ahead bias is prevented

**Look-ahead bias** means using information in a backtest that would not have been known at decision time. It makes backtests look better than reality. The README lists four guards (`README.md:151-156`). The code enforces them and the tests check them:

| Guard | Code | Test |
|---|---|---|
| News is strictly before *t* (`ts < t`) | `build_dataset.py:89-90` | `test_news_strictly_before_date` (`tests/test_dataset.py:34-42`) recomputes the window for 200 test rows and requires an exact match |
| The return starts at the close of the first trading day ≥ *t* | `build_dataset.py:55,71`; `prices.py:69` | `test_target_matches_prices` (`tests/test_dataset.py:45-54`) recomputes the target from raw prices for 50 rows |
| The universe is ranked on the previous trading day | `build_dataset.py:56,67` | (implied by the construction) |
| Train and validation labels end before the next split starts | `build_dataset.py:97-100` | `test_splits_nonempty_and_ordered` (`tests/test_dataset.py:22-31`) |

Two more details make the setup conservative:

- Timestamps are treated as UTC (`news.py:29`), and *t* starts at 00:00. News published on day *t* itself is therefore excluded, even if it appeared before the market close.
- The position is entered at the close of the entry day, which is after every included news item.

**Subtleties that remain.** These are facts about the code. Section 8 lists them as open questions.

- **The universe filter uses the label.** The universe step requires the forward return to exist and to be within ±300% (`build_dataset.py:73`). A stock that has fewer than 21 more price rows after the entry day is left out of the universe on that date. Whether a stock keeps trading for the next month is not known on date *t*.
- **"21 trading days" are counted in the stock's own rows.** `LEAD(adj_close, 21)` runs over the stock's own price rows (`prices.py:69,75`), not over the market calendar. For a stock with missing days, the window covers more calendar time.
- **Survivorship bias.** FNSPID prices only cover stocks that still exist (`README.md:39`).

### 3.7 Output files and their columns

| File | Columns | Notes |
|---|---|---|
| `data/processed/train.parquet`, `val.parquet`, `test.parquet` | `date, symbol, target, exit_date, items, n_news, text` | `items` is the list of news strings, `text` is the joined string (`build_dataset.py:105-108`) |
| `data/processed/universe.parquet` | `date, symbol, target, has_news` | All universe members, **including those without news**. Used for the equally weighted benchmark (`build_dataset.py:120-125`). |
| `data/processed/stats.json` | per-split counts | The analogue of the paper's Table 2 (`build_dataset.py:109-131`) |

### 3.8 Dataset statistics, compared with the paper

From `data/processed/stats.json`, with the paper's North America numbers (Table 2) for comparison:

| | Train | Validation | Test | Paper NA |
|---|---|---|---|---|
| Instances | 91,765 | 16,661 | 66,551 | 366,011 / 10,167 / 241,367 |
| Distinct stocks | 772 | 548 | 732 | 630 (universe) |
| Weekly dates | 308 | 47 | 181 | not reported |
| Average news items per instance | 3.86 | 4.95 | 6.00 | 2.5 |
| Average text length (characters) | 229.6 | 306.6 | 451.5 | about 108 tokens |
| First and last date | 2010-01-07 to 2015-11-26 | 2016-01-07 to 2016-11-24 | 2017-01-05 to 2020-06-18 | train/val 2003–2014, test 2015–2019 |

The universe as a whole has 1,330 distinct stocks and an average of 598.2 stocks per date. On 54.5% of (date, stock) pairs the stock has news (`stats.json`, `universe` block). `universe.parquet` has 327,209 rows over 547 weekly dates, from 2010-01-07 to 2020-06-25 (computed for this guide).

**Target statistics** (computed for this guide from the `target` column):

| | Mean % | Std (percentage points) | 1st and 99th percentiles | Instances with 20 news items (cap reached) |
|---|---|---|---|---|
| Train | 0.773 | 8.787 | −24.1 / +23.9 | 1.78% |
| Validation | 2.070 | 11.135 | −24.8 / +33.6 | 2.70% |
| Test | 0.620 | 11.130 | −35.3 / +29.2 | 4.66% |

Two things change over time:

1. The texts get longer (from 3.86 to 6.00 items per instance).
2. Returns in the validation and test years are more spread out than in the training years (a standard deviation of about 11.1 against 8.8).

Both matter when you read the training curves in Section 7.2.

### 3.9 Synthetic data, for smoke tests only

`make_synthetic` (`src/newsret/data/synthetic.py:23-48`) creates fake prices and news with a **planted signal**, so you can check that the pipeline can learn when there is something to learn:

- It creates 80 symbols over business days from 2015-06-01 to 2021-03-31 (line 23-25).
- Each day, each stock gets a daily return drawn from a normal distribution with a mean of 0.03% and a standard deviation of 1.5% (line 31).
- With 8% probability a news event happens. It has a tone of −1, 0 or +1 (probabilities 0.35, 0.30 and 0.35; lines 32-33). The headline wording reveals the tone, through phrases such as "beats ... EPS estimates", "misses ...", or "files 10-Q report" (lines 14-20, 39).
- The stock's daily return then gets an extra tone × 0.4% for the next 21 days (line 37).

`newsret synth` writes this data and immediately runs `build_dataset` with the smoke config (`cli.py:67-71`). The smoke dataset has 3,177 train, 444 validation and 1,575 test instances (`data/synthetic/processed/stats.json`).

---

## 4. Architecture and code walkthrough

### 4.1 Repository map

| Path | Purpose | Notes |
|---|---|---|
| `src/newsret/cli.py` | The `newsret` command | Entry point `newsret = newsret.cli:main` (`pyproject.toml:12-13`) |
| `src/newsret/config.py` | YAML to dataclasses | Unknown keys raise errors |
| `src/newsret/data/` | `download.py`, `prices.py`, `news.py`, `build_dataset.py`, `synthetic.py` | DuckDB SQL over parquet |
| `src/newsret/models/` | `tokenization.py`, `pooling.py`, `return_model.py` | The model r̂ = f(g(X)) |
| `src/newsret/train.py`, `predict.py` | Training loop and prediction | A custom loop, not the Hugging Face `Trainer` |
| `src/newsret/baselines/sentiment.py` | FinBERT and FinVADER | Runs on CPU or GPU |
| `src/newsret/eval/` | `metrics.py`, `backtest.py`, `report.py` | Table 1 and Figures 3–5 |
| `configs/data.yaml` | Shared data settings | Inherited by every model config |
| `configs/{deberta,mistral,llama}_{bottleneck,aggregated}.yaml` | "Paper setup" runs | bf16 LoRA, 3 epochs, learning rate 1e-5 |
| `configs/budget/*.yaml` | Budget runs on one RTX 4090 | The configs used for the reported results |
| `configs/smoke.yaml`, `smoke_decoder.yaml` | Tiny CPU runs on synthetic data | DeBERTa-v3-xsmall and SmolLM2-135M |
| `scripts/` | Shell scripts for data building, the GPU run and Vast.ai management | Section 5 |
| `tests/` | 11 pytest unit tests | Section 5.2 |
| `notebooks/` | 3 notebooks: data exploration, cloud training, results | None has saved outputs |
| `data/` | raw, interim, processed and synthetic data | Ignored by git (`.gitignore:6`) |
| `outputs/` | checkpoints, predictions, results, logs | Ignored by git (`.gitignore:7`) |
| `src/newsret.egg-info/` | Package metadata created by `pip install -e` | Generated, not source |
| `README.md`, `CLAUDE.md` | Project documentation and assistant guidance | |
| `requirements.txt`, `requirements-gpu.txt` | CPU and GPU dependencies | `bitsandbytes` is only in the GPU list; `finvader` only in the CPU list |

### 4.2 Pipeline diagram

```mermaid
flowchart TD
    HF[("Hugging Face Hub<br/>Zihan1004/FNSPID")]
    RAW["data/raw/<br/>Stock_news/All_external.csv<br/>Stock_price/full_history.zip"]
    PX["data/interim/prices.parquet"]
    NW["data/interim/news.parquet"]
    PROC["data/processed/<br/>train, val, test parquet<br/>universe.parquet, stats.json"]
    CKPT["outputs/RUN/best and last<br/>LoRA adapter, head.pt, model_config.json"]
    PRED["outputs/predictions/RUN_test.parquet"]
    SENT["outputs/predictions/sentiment_METHOD_test.parquet"]
    RES["outputs/results/<br/>table1_portfolios csv and md<br/>decile_metrics.csv, monthly_returns.csv<br/>fig3, fig4, fig5 PNG, runs.json"]

    HF -->|"newsret download (CPU)"| RAW
    RAW -->|"newsret prepare-prices (CPU)"| PX
    RAW -->|"newsret prepare-news (CPU)"| NW
    PX -->|"newsret build (CPU)"| PROC
    NW -->|"newsret build (CPU)"| PROC
    PROC -->|"newsret train (GPU)"| CKPT
    CKPT -->|"newsret predict (GPU)"| PRED
    PROC -->|"newsret predict"| PRED
    PROC -->|"newsret sentiment (CPU)"| SENT
    PRED -->|"newsret evaluate (CPU)"| RES
    SENT -->|"newsret evaluate"| RES
    PROC -->|"universe.parquet"| RES
```

The same flow in plain text, as numbered stages:

```
STAGE                  COMMAND                  WHERE       OUTPUT
1 download             newsret download         local CPU   data/raw/Stock_news/All_external.csv, data/raw/Stock_price/full_history.zip
2 prices to parquet    newsret prepare-prices   local CPU   data/interim/prices.parquet
3 news to parquet      newsret prepare-news     local CPU   data/interim/news.parquet
4 build instances      newsret build            local CPU   data/processed/{train,val,test,universe}.parquet, stats.json
5 fine-tune the LLM    newsret train            cloud GPU   outputs/<run>/{best,last}/, history.csv, run_config.json
6 predict              newsret predict          cloud GPU   outputs/predictions/<run>_test.parquet
7 sentiment baselines  newsret sentiment        local CPU   outputs/predictions/sentiment_<method>_test.parquet
8 evaluate             newsret evaluate         local CPU   outputs/results/ (Table 1, CSVs, Figures 3-5)

Each stage needs:  2 <- 1 | 3 <- 1 | 4 <- 2, 3 | 5 <- 4 | 6 <- 4, 5 | 7 <- 4 | 8 <- 4 (universe.parquet), 6, 7
```

### 4.3 The CLI: every command and what it touches

`main()` parses the arguments, loads the config, and then imports only the module that the chosen command needs (`cli.py:24-88`). Because of these lazy imports, a data command does not load PyTorch.

| Command | Function called | Reads | Writes |
|---|---|---|---|
| `newsret download` | `download_files` (`download.py:15`) | HF Hub `Zihan1004/FNSPID` | `data/raw/Stock_news/All_external.csv`, `data/raw/Stock_price/full_history.zip` |
| `newsret prepare-prices` | `prices_zip_to_parquet` (`prices.py:25`) | the price zip | `<interim_dir>/prices.parquet` |
| `newsret prepare-news` | `news_csv_to_parquet` (`news.py:19`) | the news CSV(s) | `<interim_dir>/news.parquet` |
| `newsret build` | `build_dataset` (`build_dataset.py:33`) | both interim parquets | `<processed_dir>/{train,val,test,universe}.parquet`, `stats.json` |
| `newsret synth` | `make_synthetic`, then `build_dataset` (`cli.py:67-71`) | nothing | synthetic interim and processed data |
| `newsret train` | `train` (`train.py:62`) | `<processed_dir>/train.parquet`, `val.parquet`; HF model | `<output_dir>/<run_name>/best/`, `last/`, `history.csv`, `run_config.json` |
| `newsret predict` | `predict` (`predict.py:23`) | checkpoint (default `<output_dir>/<run_name>/best`, `cli.py:77`), split parquet | `<pred_dir>/<run_name>_<split>.parquet` |
| `newsret sentiment` | `sentiment_predictions` (`sentiment.py:58`) | split parquet | `<pred_dir>/sentiment_<method>_<split>.parquet` |
| `newsret evaluate` | `evaluate_all` (`report.py:38`) | every `<pred_dir>/*_<split>.parquet`, plus `universe.parquet` | `<out>/table1_portfolios.{csv,md}`, `decile_metrics.csv`, `monthly_returns.csv`, `fig3…png`, `fig4…png`, `fig5…png`, `runs.json` |

**Options**

- Every command takes `--config`, which defaults to `configs/data.yaml` (`cli.py:30`).
- `--pred-dir` (for predict, sentiment and evaluate) defaults to `<train.output_dir>/predictions` (`cli.py:52`).
- `predict` also takes `--ckpt`, `--split` (default `val test`) and `--rebalance-only` (`cli.py:33-37`).
- `sentiment` takes `--method finvader` or `--method finbert`, and `--split` (default `test`) (`cli.py:38-40`).
- `evaluate` takes `--split` (default `test`), `--out`, `--min-stocks` (default 20) and `--all-dates` (`cli.py:43-48`).

### 4.4 The config system

**Three dataclasses hold every setting** (`src/newsret/config.py`):

| Dataclass | Lines | Holds |
|---|---|---|
| `DataConfig` | 16-41 | data paths, instance construction, split dates |
| `ModelConfig` | 44-56 | model name, `arch` (`encoder`/`decoder`), `pooling`, `max_length`, LoRA settings, `gradient_checkpointing`, `load_in_4bit` |
| `TrainConfig` | 59-77 | `run_name`, `output_dir`, batch sizes, learning rates, warm-up, epochs, evaluation interval, patience, subsampling, seed, `bf16` |

**How `load_config` reads a file** (`config.py:96-114`). For each section name `data`, `model` and `train`:

1. If the YAML has a key `<section>_config: <file>`, it loads that file relative to the current config's folder, and takes the file's `<section>:` block (or the whole file if there is no such block).
2. It then applies the inline `<section>:` block of the current file on top, so inline values override inherited ones.
3. Any unknown top-level key raises `ValueError` (lines 108-109). So does any unknown key inside a section (`_build`, lines 87-93).

**Example.** `configs/budget/mistral_aggregated.yaml` resolves like this:

- `data_config: ../data.yaml` (line 3) brings in every data setting from `configs/data.yaml`;
- the `model:` block sets Mistral-7B, decoder, aggregated pooling and 4-bit;
- the `train:` block sets the run name, a learning rate of 1e-4, 1 epoch, a 50,000-instance subsample, and so on.

The smoke configs inherit `data.yaml` too, but override the data paths to `data/synthetic/...` and the output directory to `outputs/smoke` (`configs/smoke.yaml:6-15,26`).

**Defaults for the shared commands.** `newsret sentiment` and `newsret evaluate` are usually run with `configs/data.yaml`, which has no `train:` block. The `TrainConfig` defaults then apply: `output_dir = "outputs"`, so predictions go to `outputs/predictions` and results to `outputs/results` (`config.py:62`; `cli.py:52,86`).

**What gets saved with each run**

- `train()` saves the full resolved config as `outputs/<run>/run_config.json` (`train.py:68-70`).
- Every checkpoint saves the model settings as `model_config.json` (`return_model.py:82`). `load_model` uses this file to rebuild the model (`return_model.py:89`).

### 4.5 Data modules

Section 3 already walks through `download.py`, `prices.py`, `news.py`, `build_dataset.py` and `synthetic.py`. Two more points:

- All heavy work is DuckDB SQL over parquet or CSV files. DuckDB can query files that are bigger than RAM (`CLAUDE.md:51`).
- `load_split(processed_dir, split)` is the single helper that every later stage uses to read a split (`build_dataset.py:135-136`).

### 4.6 Model modules

**`tokenization.py`**

- `load_tokenizer` (lines 20-28) sets left truncation, right padding, and `pad_token = eos_token` when the tokenizer has no pad token. It fails if an encoder has no mask token.
- `encode` (lines 31-35) tokenizes one text with truncation at `max_length`. For encoder + bottleneck it inserts `[MASK]` before `[SEP]` (Section 2.5).
- `Collator` (lines 38-61) pads a batch to its longest item. It builds `input_ids`, `attention_mask` and `pool_index`, and adds `labels` when targets exist.
- `EncodedDataset` (lines 64-76) is a minimal PyTorch dataset over the encoded ids and optional labels.
- `LengthGroupedSampler` (lines 79-99) shuffles the data, sorts it by length inside "mega-batches" of 50 batches, cuts it into batches, and shuffles the batch order. Each batch then holds texts of similar length, which wastes less compute on padding while keeping some randomness. The seed changes every epoch (line 90).

**`pooling.py`**: `mean_pool`, `index_pool` and `pool` (Section 2.5).

**`return_model.py`**

- `NewsReturnModel.forward` (lines 29-34) works in four steps. The tensor shapes are B = batch size, L = sequence length and D = hidden size:

  ```
  input_ids, attention_mask  (B, L)
      -> backbone(...).last_hidden_state      (B, L, D)
      -> pool(...)                             (B, D)   cast to float32
      -> head = Linear(D, 1), squeeze          (B,)     = predictions
      -> MSE against labels (if given)         scalar   = loss
  ```

- `build_model` (lines 53-74) does the following, in order:
  1. loads the backbone, in bf16 on CUDA (or 4-bit if `load_in_4bit`);
  2. prepares it for 4-bit training, or enables gradient checkpointing;
  3. turns off the decoder's KV cache (`use_cache = False`, lines 64-65), which is only useful for text generation;
  4. wraps the backbone with LoRA (`get_peft_model`);
  5. casts the trainable weights to fp32;
  6. adds the head.
- `save_model` (lines 77-82) saves only the LoRA adapter (`backbone.save_pretrained`), `head.pt` and `model_config.json`, not the multi-gigabyte base model.
- `load_model` (lines 85-94) reloads the base model by name from the Hub (or the local cache), attaches the adapter with `PeftModel.from_pretrained`, and loads the head.

### 4.7 The training loop, step by step (`train.py:62-159`)

1. **Setup.** Set every random seed (`set_seed`, lines 28-32 and 64). Pick CUDA if available, else CPU (line 65). Create `outputs/<run_name>/` and write `run_config.json` (lines 66-70).
2. **Data.** Load the train and validation splits. Subsample them if `max_train_samples` or `max_eval_samples` is set, with the seed as the random state (lines 72-77).
3. **Tokenize everything once.** Print the mean and maximum tokens per instance and the share of instances that reached `max_length`, which is the truncation rate (lines 80-84; `encode_frame`, lines 35-39).
4. **Batching.** `grad_accum = batch_size // per_device_batch_size` (line 88). The training loader uses `LengthGroupedSampler` (lines 89-91). The validation loader is sorted by length and uses double-size batches (lines 92-95).
5. **Model.** Build it and move it to the device. In 4-bit mode only the head is moved, because the backbone is already on the GPU (lines 97-99). Set the head's bias to the mean training target (lines 100-101). Print the trainable-parameter count (line 102).
6. **Optimizer.** AdamW with two parameter groups: the LoRA weights at `lr`, and the head at `head_lr` (or `lr` if `head_lr` is not set). Weight decay is `weight_decay`, which defaults to 0 (lines 104-109).
7. **Schedule.** `total_steps = ceil(batches_per_epoch / grad_accum) × epochs`. The learning rate rises linearly over `warmup_steps`, then falls linearly to 0 at `total_steps` (`get_linear_schedule_with_warmup`, lines 110-113). The budget DeBERTa log confirms this: 2.50e-05 at step 50 and 5.00e-05 at step 100 (`outputs/cloud/run.log:8-9`).
8. **The loop** (lines 115-156). For each batch:
   1. run the forward pass under autocast;
   2. backpropagate `loss / grad_accum`.
   
   Every `grad_accum` batches:
   1. clip the gradient norm to 1.0;
   2. take an optimizer step;
   3. step the scheduler;
   4. zero the gradients;
   5. increase `step` by one.
   
   Partial accumulations are discarded at the start of each epoch (line 121).
9. **Logging.** Every `log_every_steps` steps (default 50), print the mean training MSE since the last log, and the current learning rate (lines 135-138).
10. **Evaluation and checkpoints.** Every `eval_every_steps` steps, *and* at the final step, the loop runs these checks (lines 139-152):
    1. compute the validation MSE (`evaluate_mse`, lines 48-59);
    2. append a row to `history.csv`;
    3. if the validation MSE is the best so far, save the model to `best/`; otherwise count one "bad" evaluation;
    4. stop after `early_stopping_patience` bad evaluations in a row (default 3).
11. **End.** Save the final model to `last/` and print the best validation RMSE (lines 157-158).

`history.csv` has the columns `step, epoch, val_mse, val_rmse, elapsed_s`. The four budget-run histories were copied to `outputs/cloud/<run>_history.csv` (Section 7.2).

### 4.8 Prediction, step by step (`predict.py:23-60`)

1. Rebuild the model from the checkpoint (`load_model`) and put it on the device. In 4-bit mode only the head is moved (lines 29-31).
2. Load the tokenizer named in the checkpoint's `model_config.json` (line 32).
3. Load the split. With `--rebalance-only`, keep only the first weekly date of each month. These are the only dates that the monthly backtest uses, and the code notes this cuts GPU time about 4× (lines 26-27, 34-36).
4. Encode and sort by length for efficient batches. The batch size is `per_device_batch_size × 2` (lines 37-41).
5. Predict under autocast, then restore the original row order (lines 43-51).
6. Write `date, symbol, target, score` to `<pred_dir>/<run_name>_<split>.parquet` and print the RMSE (lines 53-59).

### 4.9 Sentiment baselines code (`baselines/sentiment.py`)

`sentiment_predictions` (lines 58-76) runs in four steps:

1. Load the split.
2. Collect the unique news strings (241,271 for the test split, according to `outputs/logs/finbert.log`).
3. Score each string once with FinVADER (lines 23-31) or FinBERT (lines 34-55). FinBERT runs on CUDA if available, with batch size 128 and texts sorted by length.
4. Average the scores per instance and write `<pred_dir>/sentiment_<method>_<split>.parquet`, in the same format as the LLM predictions.

### 4.10 Evaluation, tables and figures (`eval/report.py`)

`evaluate_all` (lines 38-87) works in eight steps:

1. Read `universe.parquet` (line 45).
2. Load every `*_<split>.parquet` in the prediction directory. The **run name** is the file name without the `_<split>.parquet` suffix (lines 46-49).
3. Unless `--all-dates` is given, keep only each run's **rebalance dates**. All methods are then compared on the same dates, whether or not they were predicted with `--rebalance-only` (lines 50-53).
4. For each run, compute `decile_metrics`, `portfolio_returns`, `perf_stats` for long-only and long-short, and `overall_metrics` (lines 55-64).
5. Add the "Universe Equally-Weighted" row, taken from the universe column of the first run (lines 65-69).
6. Write `table1_portfolios.csv` and `.md`, `decile_metrics.csv` and `monthly_returns.csv` (lines 70-74).
7. Group runs into **families** by name and draw the figures (lines 76-84). Figures 3 and 4 are drawn only when at least one family exists; Figure 5 is always drawn.
   - **Fig. 3** (`_fig3`, lines 100-119): for each family, three rows of decile bars (RMSE, precision, return), bottleneck vs aggregated.
   - **Fig. 4** (`_fig4`, lines 122-141): for each family, cumulative long-only and long-short curves for both poolings, plus the universe as a dashed line.
   - **Fig. 5** (`_fig5`, lines 144-169): the sentiment baselines plus, *for each family, the variant with the higher long-short Sharpe ratio* (lines 146-150). It shows decile returns and long-only and long-short cumulative curves.
8. Write `runs.json` and print the Markdown table (lines 85-86).

**Run names matter.**

- `_family` splits a name at its last underscore, and a run is paired only if the name ends in `_bottleneck` or `_aggregated` (lines 33-35).
- `_label` turns `deberta_bottleneck` into `Deberta_Bottleneck` and `sentiment_finbert` into `Sentiment_FinBert` (lines 24-30).
- Files named `sentiment_<method>_<split>` are treated as baselines.

**How to read the cumulative curves.** `cumulative()` multiplies the monthly returns together, indexed by the **rebalance date** (`backtest.py:56-57`). The value plotted at a date already includes the return of the month that *starts* on that date. For example, the drop plotted at "2020-02" is the loss earned between 2020-02-06 and 2020-03-09.

### 4.11 Data contracts between stages

| Producer | File | Columns | Consumer |
|---|---|---|---|
| `prices_zip_to_parquet` | `interim/prices.parquet` | `symbol, date, close, adj_close, volume` | `build_price_features` |
| `news_csv_to_parquet` | `interim/news.parquet` | `symbol, ts, title, summary` | `build_dataset` |
| `build_dataset` | `processed/<split>.parquet` | `date, symbol, target, exit_date, items, n_news, text` | `train`, `predict`, `sentiment_predictions` |
| `build_dataset` | `processed/universe.parquet` | `date, symbol, target, has_news` | `evaluate_all` (benchmark) |
| `predict` / `sentiment_predictions` | `predictions/<run>_<split>.parquet` | `date, symbol, target, score` | `evaluate_all` |
| `train` | `outputs/<run>/best/`, `last/` | `adapter_config.json`, `adapter_model.safetensors`, `head.pt`, `model_config.json` | `load_model` |

### 4.12 Things that look important but are not

- **`outputs/logs/data_build2.log` comes from a build with different split dates.** Its split statistics (train up to 2018-11-22, test 2020-01-02 to 2020-06-18, 9,146 test instances) match neither the current `configs/data.yaml` nor `data/processed/stats.json`. Its first lines record the news step: 3,215,143 news items written to `data/interim/news.parquet`.
- **`outputs/logs/data_build.log` shows an old `SyntaxError` in `news.py`.** The current `news.py:15` keeps the regex in a separate variable, and the news step later succeeded (`data_build2.log`).
- **`outputs/logs/sentiment.log` ends with a FinBERT download failure.** The later successful FinBERT run is in `outputs/logs/finbert.log`.
- **`outputs/smoke_run.log` prints slightly different smoke RMSE and IC values** than `outputs/smoke/results/table1_portfolios.md` (for example 12.23 against 12.16). The portfolio columns are identical. The difference is consistent with the current default of scoring rebalance dates only (`report.py:50-53`).
- **`outputs/cloud_bundle.tgz` does not match the current `scripts/` folder.** It contains only five of the ten scripts: no `start_budget_run.sh`, `remote_selfstop.sh`, `vast_watchdog.sh`, `vast_finish.sh` or `fetch_model.py`. Because `pack_for_cloud.sh` packs the whole `scripts/` folder (line 7), those five were not in the folder when the bundle was made.
- **`outputs/smoke/` holds results on synthetic data only.**
- **`src/newsret.egg-info/`, `.pytest_cache/` and `__pycache__/` are generated files.**
- **The trained real-run adapters are not on this PC.** `vast_finish.sh` copies back only predictions, logs, `run.log` and `history.csv` (`scripts/vast_finish.sh:25-33`), and the instance was then destroyed (`outputs/logs/finish.log`).

---

## 5. How to run it

### 5.1 Local setup (Windows, CPU)

- The local PC has no NVIDIA GPU. Local work covers data building, tests and smoke runs (`CLAUDE.md:15`).
- Python 3.12 lives in `.venv`. There is no `python` on PATH, so use `.venv/Scripts/python.exe` and `.venv/Scripts/newsret.exe` (`CLAUDE.md:16`).
- Run the `.sh` scripts with Bash, for example Git Bash.

To set up from scratch (`README.md:59-69`):

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e . --no-deps        # editable install; creates the `newsret` command
```

If pip keeps backtracking on `finvader`, run `pip install nltk` first and then `pip install finvader --no-deps` (`README.md:69`; `CLAUDE.md:18`).

### 5.2 Tests

```bash
.venv/Scripts/python.exe -m pytest -q                                              # all tests
.venv/Scripts/python.exe -m pytest tests/test_eval.py::test_perfect_predictions -q  # one test
```

For this guide, the suite ran with **11 passed in 22.4 s** (`CLAUDE.md:25` says about 10 s).

| Test | What it checks | Code under test |
|---|---|---|
| `test_splits_nonempty_and_ordered` | Every split is non-empty; train exits are before the validation start; validation exits are before the test start; test dates are on or after the test start | `build_dataset.py:96-102` |
| `test_news_strictly_before_date` | For 200 test rows, the items equal exactly the headlines with `t − 7 days ≤ ts < t` | `build_dataset.py:82-94` |
| `test_target_matches_prices` | For 50 test rows, the target equals the 21-row forward return from the first price row on or after *t* | `prices.py:69`, `build_dataset.py:62-74` |
| `test_assign_deciles_balanced` | 100 values form 10 deciles of 10; the lowest value is in decile 0 and the highest in decile 9 | `metrics.py:18-21` |
| `test_perfect_predictions` | With score = target: precision is 1, RMSE is 0, decile returns rise, and every long-short month is positive | `metrics.py`, `backtest.py` |
| `test_random_predictions_near_universe` | With random scores: long-only is close to the universe, and precision is about 0.10 | same |
| `test_perf_stats_constant_return` | 12 months of +1% give an annualised return of 12.68% | `backtest.py:41-53` |
| `test_mean_pool_ignores_padding` | Padding does not change the mean | `pooling.py:12-14` |
| `test_index_pool_picks_row` | The right token vector is selected | `pooling.py:17-19` |
| `test_collator_pool_index_encoder_bottleneck_points_at_mask` | The encoder bottleneck index lands on `[MASK]`; the attention mask is 0 on padding | `tokenization.py:54-55` |
| `test_collator_pool_index_decoder_last_real_token` | The decoder index is the last real token; there is no `labels` key when none is given | `tokenization.py:56-60` |

The dataset tests build a small synthetic dataset in a temporary folder (40 symbols, universe of 30; `tests/test_dataset.py:10-19`).

`train.py`, `predict.py`, `return_model.py`, `sentiment.py`, `report.py` and `cli.py` have no unit tests of their own. The smoke test exercises them end to end.

### 5.3 The smoke test (synthetic data, CPU, about 5 minutes per `README.md:71`)

```bash
NEWSRET=.venv/Scripts/newsret.exe bash scripts/run_smoke.sh      # results in outputs/smoke/results
```

`scripts/run_smoke.sh` does the following:

1. creates the synthetic data and builds the dataset (line 7);
2. trains and predicts with two tiny models (lines 8-11):
   - `configs/smoke.yaml`: DeBERTa-v3-xsmall, aggregated;
   - `configs/smoke_decoder.yaml`: SmolLM2-135M, bottleneck;
3. scores FinVADER (line 12);
4. runs `evaluate --min-stocks 10` (line 13).

Each smoke run trains on 2,000 instances for 125 steps.

**What success looks like.** The planted signal should be found. `outputs/smoke/results/table1_portfolios.md` shows these values:

| Method | LS ann. % | LS Sharpe | Mean rank IC |
|---|---|---|---|
| Debertaxs_Aggregated | 183.02 | 2.91 | 0.38 |
| Smollm_Bottleneck | 411.05 | 6.51 | 0.46 |
| Sentiment_FinVader | 458.12 | 4.85 | 0.38 |

These numbers only show that the code can learn when a signal exists. They have no financial meaning. FinVADER does well here because the synthetic headlines use plainly positive or negative words.

### 5.4 Building the real dataset (local, CPU)

```bash
newsret download       --config configs/data.yaml   # about 6.3 GB from the HF Hub into data/raw/
newsret prepare-prices --config configs/data.yaml   # -> data/interim/prices.parquet (about 560 MB)
newsret prepare-news   --config configs/data.yaml   # -> data/interim/news.parquet   (about 118 MB)
newsret build          --config configs/data.yaml   # -> data/processed/{train,val,test,universe}.parquet + stats.json
```

You can also run everything with automatic download retries:

```bash
NEWSRET=.venv/Scripts/newsret.exe bash scripts/build_real_data.sh
```

This script retries the download up to 50 times with 10-second pauses; partial files resume. It then prints `STEP_*_OK` or `STEP_*_FAILED` markers for each step (`scripts/build_real_data.sh:10-18`). The real build's logs are `outputs/logs/data_build.log` and `data_build2.log`. The first contains an old failure, and the second shows split statistics from a different configuration (Section 4.12).

### 5.5 The cloud GPU workflow on Vast.ai

**The budget.** About $5 of Vast.ai credit, which cannot be topped up. The real runs therefore use `configs/budget/` on one RTX 4090 (`CLAUDE.md:19`). The October 2026 run cost $1.62 for about 3.6 hours (`README.md:160`). The watchdog log is consistent with this: the account credit fell from about $4.59 at 23:35 to about $2.96 at 03:09 (`outputs/logs/watchdog.log`).

**Who runs where**

```
 LOCAL PC (Git Bash)                                   RENTED GPU INSTANCE (Linux, root)
 -------------------                                   ---------------------------------
 1. pack_for_cloud.sh -> outputs/cloud_bundle.tgz
 2. vastai search offers / create instance (README)
 3. copy the bundle to the instance  ----------------> 4. unpack into ~/newsret, run cloud_setup.sh
                                                       5. start_budget_run.sh  (detached; writes run.log)
                                                          -> run_all_gpu.sh: train + predict for each run
                                                       (optional) remote_selfstop.sh: stop the instance
                                                          when the run has ended + 30 min grace
 6a. vast_watchdog.sh  (credit/time guard, every 5 min)
 6b. vast_finish.sh    (poll every 5 min until "Done.")
       <-------------- copy predictions, logs, run.log, history.csv
       vastai destroy instance
       newsret evaluate (local)
 7. newsret sentiment --method finvader / finbert (local CPU, any time)
```

**The scripts one by one**

| Script | Runs on | What it does |
|---|---|---|
| `scripts/pack_for_cloud.sh` | local | Makes `outputs/cloud_bundle.tgz` from `src`, `configs`, `scripts`, `pyproject.toml`, `requirements-gpu.txt`, `README.md` and the five `data/processed` files. Raw data stays local (lines 7-9). |
| `scripts/cloud_setup.sh` | instance | Prints the GPU (`nvidia-smi`) and the torch/CUDA status, installs `requirements-gpu.txt` plus `hf_transfer`, does the editable install, and asserts that torch, transformers, peft and bitsandbytes import and that CUDA works. It then prints an example command (lines 6-18). |
| `scripts/run_all_gpu.sh` | instance | For each run in `$RUNS`: skips it if `outputs/predictions/<run>_test.parquet` exists, otherwise runs `newsret train` and then `newsret predict $PREDICT_ARGS`. Logs go to `outputs/logs/<run>_{train,predict}.log`. Runs FinBERT if `FINBERT=1`. The last line it prints starts with `Done.` (lines 16-28). |
| `scripts/start_budget_run.sh` | instance | Sets `CONFIG_DIR=configs/budget`, the four budget runs, `PREDICT_ARGS="--split test --rebalance-only"`, `FINBERT=0` and `HF_HUB_ENABLE_HF_TRANSFER=1`, then starts `run_all_gpu.sh` with `setsid nohup` so it survives the SSH session ending. Output goes to `run.log` (lines 4-9). |
| `scripts/remote_selfstop.sh` | instance | Reads `CONTAINER_ID` and `CONTAINER_API_KEY` from the container's environment. Waits while `run_all_gpu` runs (with a default cap of 8.5 h), then waits a 30-minute grace period, then calls `vastai stop instance` (stop, not destroy) (lines 7-16). |
| `scripts/vast_watchdog.sh` | local | Every 5 minutes reads the account credit and the instance state with the `vastai` CLI. If the credit falls below `MIN_CREDIT` (default 0.6) or `MAX_HOURS` (default 8.5) has passed, it copies outputs back and destroys the instance. It exits when the instance is gone (lines 7-43). |
| `scripts/vast_finish.sh` | local | Every 5 minutes asks the instance whether `run.log` has a line starting with `Done.`; gives up after 3 checks (15 minutes) with no process running. It then copies `outputs/predictions/`, `outputs/logs`, `run.log` and each run's `history.csv` (as `outputs/cloud/<run>_history.csv`), destroys the instance, and runs `newsret evaluate --config configs/data.yaml` locally (lines 10-39). |
| `scripts/fetch_model.py` | local | Pre-downloads a Hugging Face model with up to 50 retries, for flaky connections (for example `ProsusAI/finbert`). |

**Commands, in order** (the instance commands come from the scripts' own header comments; the `vastai` commands come from `README.md:106-113`):

```bash
# local
bash scripts/pack_for_cloud.sh
vastai search offers 'gpu_name=A100_SXM4 num_gpus=1 gpu_ram>=79 disk_space>=150 reliability>0.98' -o 'dph'
#   ^ README.md:109 searches for an A100; the budget run used an RTX 4090 instead
vastai create instance <OFFER_ID> --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel --disk 150 --ssh --direct
vastai ssh-url <INSTANCE_ID>
#   ...copy outputs/cloud_bundle.tgz to the instance (e.g. with scp to the address printed above)...

# on the instance
mkdir -p ~/newsret && tar xzf cloud_bundle.tgz -C ~/newsret && cd ~/newsret && bash scripts/cloud_setup.sh
bash scripts/start_budget_run.sh                         # progress: tail -f ~/newsret/run.log
setsid nohup bash scripts/remote_selfstop.sh > selfstop.log 2>&1 < /dev/null &   # optional safety net

# local again
INSTANCE=<id> MIN_CREDIT=0.6 MAX_HOURS=8.5 bash scripts/vast_watchdog.sh
INSTANCE=<id> bash scripts/vast_finish.sh
```

Notes:

- Re-run `pack_for_cloud.sh` before a new run. The bundle currently on disk lacks the newer scripts (Section 4.12).
- `remote_selfstop.sh` calls the `vastai` CLI *on the instance*. `cloud_setup.sh` and `requirements-gpu.txt` do not install it.
- Llama-3 is a **gated** model. Accept its licence on its Hugging Face page and run `huggingface-cli login` on the instance first (`README.md:96`; `notebooks/02_cloud_training.ipynb`, cell 2). Never store tokens or API keys in the repository.
- `run_all_gpu.sh` skips runs that already have test predictions, so it can be restarted safely after a crash (lines 17-19).
- To run the paper-setup configs instead of the budget ones, call `bash scripts/run_all_gpu.sh` with no environment variables. That runs six runs from `configs/*.yaml`, with predictions for `val` and `test`, plus FinBERT (lines 10-13). The README recommends one A100 80 GB or H100 and at least 150 GB of disk for this (`README.md:92`).

**What actually happened in the October 2026 run** (from the logs):

| Time | Event | Source |
|---|---|---|
| Oct 18, 23:02 | FinVADER test predictions written locally | `outputs/logs/finish.log` (file listing) |
| 23:35 | Watchdog starts; instance "loading"; credit $4.59 | `outputs/logs/watchdog.log` |
| remote | Runs in order: `deberta_bottleneck`, `deberta_aggregated`, `mistral_bottleneck`, `mistral_aggregated`, then `Done.` | `outputs/cloud/run.log:1,133,265,313,360` |
| Oct 19, 00:25 | FinBERT test predictions written locally (CPU) | `outputs/logs/finish.log` (file listing); `outputs/logs/finbert.log` |
| 03:06 | Finisher sees `Done.`, copies results back, destroys the instance, runs `evaluate` | `outputs/logs/finish.log` |
| 03:09 | Watchdog sees the instance is gone and exits; credit $2.96 | `outputs/logs/watchdog.log` |

Training times per run, from the last `elapsed_s` in each history file:

| Run | Training time |
|---|---|
| `deberta_bottleneck` | 2,139 s |
| `deberta_aggregated` | 2,090 s |
| `mistral_bottleneck` | 2,985 s |
| `mistral_aggregated` | 2,959 s |

### 5.6 Evaluating locally

```bash
.venv/Scripts/newsret.exe sentiment --config configs/data.yaml --method finvader
.venv/Scripts/newsret.exe sentiment --config configs/data.yaml --method finbert
.venv/Scripts/newsret.exe evaluate  --config configs/data.yaml        # -> outputs/results/
```

Useful `evaluate` options:

- `--all-dates` computes the decile metrics on every weekly date, as the paper does, instead of only on rebalance dates.
- `--min-stocks N` changes the minimum number of stocks per date.
- `--out DIR` and `--pred-dir DIR` change the folders (`cli.py:41-48`).

### 5.7 The notebooks

None of the three notebooks contains saved outputs. Each one changes to the repository root when started from `notebooks/`.

| Notebook | What it does |
|---|---|
| `01_data_exploration.ipynb` | Prints `stats.json`. Plots instances per date, the share of the universe with news, and a histogram of training returns (clipped to ±50%). Measures token lengths with the DeBERTa-v3-large tokenizer on 5,000 samples, including the share above 512. Prints three example instances. Set `PROC = 'data/synthetic/processed'` to look at smoke data. |
| `02_cloud_training.ipynb` | The *paper-setup* GPU workflow: installs, `notebook_login` for Llama, a quick Mistral check, then `bash scripts/run_all_gpu.sh` (default `configs/*.yaml`, not the budget configs), single-run cells, FinBERT, and a `tar` of the predictions. |
| `03_results.ipynb` | Shows `outputs/results/table1_portfolios.md` next to the paper's Table 1, the three figures, and a pivot of decile returns. Set `RES = 'outputs/smoke/results'` to look at smoke results. |

### 5.8 Problems you may meet (from the logs and `CLAUDE.md`)

- **Hugging Face downloads drop or time out** (`data_build.log`, `finbert.log`, `smoke_run.log`). Use `scripts/build_real_data.sh` (retries) or `scripts/fetch_model.py` (retries) and run again. Partial files resume.
- **"Xet Storage is enabled ... hf_xet not installed"** is a warning only. The download falls back to plain HTTP.
- **pip backtracking on `finvader`:** see Section 5.1.
- **"Due to a serious vulnerability issue in `torch.load` ... upgrade torch to at least v2.6"** on the GPU machine. DeBERTa-v3 ships only `.bin` weights, and the installed transformers refuses to load those with torch < 2.6. This stopped the first October attempt (`outputs/cloud/run.log` was restarted after it). `scripts/cloud_setup.sh` now upgrades torch to 2.6 (CUDA 12.4) and removes the then-mismatched torchvision/torchaudio. *(Fixed on 2026-10-19 after this guide flagged it.)*
- **Backslashes in one-line Python commands** can be mangled by some shells. `CLAUDE.md:79` notes this for the assistant's Bash tool. Put such code in a file.
- **No GPU locally.** `train` and `predict` fall back to CPU (`train.py:65`; `predict.py:28`). That is fine for smoke runs and far too slow for real models. 4-bit loading needs CUDA and `bitsandbytes` (`config.py:55`).

---

## 6. Deviations from the paper and why

### 6.1 Main deviations (README table, with code locations)

| Topic | Paper | This repository | Reason recorded in the repository | Where |
|---|---|---|---|---|
| News data | Proprietary vendor newsflow, 2003–2019, articles | FNSPID `All_external.csv`: 3.2 M stock-tagged **headlines only** | The paper's newsflow is proprietary (`CLAUDE.md:11`) | `configs/data.yaml:6-9`; `news.py` |
| Universes | North America (630 stocks), Europe (350), Emerging (370) | One US universe: top 600 by 63-day dollar volume, point-in-time | Not stated beyond the README table (`README.md:33`) | `configs/data.yaml:14-16`; `build_dataset.py:62-74` |
| Period and split | Train/val 2003–2014, test 2015–2019 | Train 2010–2015, val 2016, test 2017-01 to 2020-06 | FNSPID stock news ends 2020-06-11 (`README.md:34`) | `configs/data.yaml:22-27` |
| Max input length | 4,096 tokens; no truncation needed (average about 108, max about 2,100) | 512 tokens, cut from the left | Keeps the newest news; the truncation rate is logged (`README.md:35`). Logged rates: 0.00% (DeBERTa) and 0.11% (Mistral) | `max_length` in configs; `tokenization.py:22`; `train.py:38,84` |
| Epochs | 10 on 2× A100 | 3, keeping the best validation checkpoint (paper-setup configs) | "reduced for cloud cost" (`configs/deberta_bottleneck.yaml:20`); set `epochs: 10` to match (`README.md:36`) | `epochs` in configs |
| DeepSpeed | Used | Not used | "not needed for LoRA on one 80 GB GPU" (`README.md:37`) | — |
| Price coverage | Not discussed | Survivorship bias: FNSPID prices only cover stocks that still exist | A stated caveat (`README.md:39`) | — |

### 6.2 The budget plan (the configs that produced the reported results)

| Topic | Paper | Budget runs (`configs/budget/`) | Reason recorded | Where |
|---|---|---|---|---|
| Models | DeBERTa, Mistral-7B, Llama-3-8B | DeBERTa-v3-large and Mistral-7B; Llama-3-8B "only if credit remains". Llama was not run. | About $5 of credit (`CLAUDE.md:19`; `README.md:47`) | `scripts/start_budget_run.sh:6`; `outputs/results/runs.json` |
| Numeric precision | bf16 LoRA | DeBERTa: bf16 LoRA. Mistral and Llama: **4-bit QLoRA** (NF4 base weights) | The configs target "one RTX 4090 (24 GB)" (header of each budget config) | `configs/budget/mistral_*.yaml:14`; `return_model.py:43-49` |
| Training data and epochs | All instances, 10 epochs | DeBERTa: all 91,765 instances, 2 epochs. Decoders: a 50,000-instance random subsample, 1 epoch. | Time estimates in comments: "~15-20 min per epoch on a 4090" (DeBERTa, line 21); "~2 h per run on a 4090" (decoders, line 24) | `train.py:74-75` |
| Learning rate | 1e-5 | 5e-5 (DeBERTa), 1e-4 (decoders) | "raised because this run has ~70x fewer optimizer steps" (decoders, line 21); "raised for the 2-epoch budget run" (DeBERTa, line 19) | `lr` in the budget configs |
| Optimizer steps | about 114,000 (366,011 × 10 ÷ 32, computed for this guide from the paper's numbers) | 5,736 (DeBERTa), 1,563 (Mistral) | Consequence of the rows above | `outputs/cloud/run.log:7,270` |
| Validation during training | Not stated | A random sample of 5,000 (DeBERTa) or 3,000 (decoders); evaluate every 1,500 or 500 steps | Not stated | `max_eval_samples` and `eval_every_steps` in the budget configs |
| Test predictions | Every test date | First weekly date of each month only (`--rebalance-only`); all methods are evaluated on those dates | "score only the monthly rebalance dates (saves GPU time)" (`cli.py:37`); "~4x" (`predict.py:26-27`) | `predict.py:35-36`; `report.py:50-53` |
| FinBERT and FinVADER | — | Run locally on CPU | "(free)" (`README.md:52`) | `outputs/logs/finbert.log`, `sentiment.log` |
| Effective batch | 32 | 32 (DeBERTa 32 × 1; decoders 16 × 2 with gradient accumulation) | Matches the paper | `train.py:88` |

### 6.3 Further implementation choices (not in the README tables)

These are facts about the code. Where the paper text is silent, the code has to make a choice.

- **Prediction dates are Thursdays** (`configs/data.yaml:11`). The dates shown in the paper's Figure 6 (for example 2015-01-08 and 2016-07-21) are Thursdays.
- **The look-back is 7 calendar days, strictly before *t*, in UTC** (`build_dataset.py:89-90`; `news.py:29`).
- **At most the 20 newest items are kept per instance** (`configs/data.yaml:18`). This cap binds for 1.8% to 4.7% of instances (computed for this guide; Section 3.8). The paper mentions no cap.
- **Universe filters:** a price of at least $1, at least 63 days of history, and |target| ≤ 300% (`build_dataset.py:68,73`).
- **The head's bias starts at the mean training return** (`train.py:100-101`). **Gradient clipping is 1.0** (`train.py:130`). **`lora_alpha` is 8 and `lora_dropout` is 0** (configs). The paper states only "rank 4 on all linear layers".
- **The encoder bottleneck token is placed before the final `[SEP]`.** The paper says "appending an EOS token identical to the mask token"; the code places `[MASK]` immediately before the final `[SEP]` (`tokenization.py:34`).
- **Decile metrics use rebalance dates only by default.** The paper groups predictions "at each date in the testing data" (App. A.1). `--all-dates` gives that behaviour (`report.py:50-53`; `cli.py:47-48`).
- **Figure 5 uses a different selection rule.** The code picks, per model family, the variant with the higher long-short Sharpe (`report.py:146-150`). The paper's Figure 5 used aggregated for DeBERTa and Mistral and bottleneck for Llama in North America. With the code's rule, the paper's own Table 1 would pick Mistral_Bottleneck (long-short Sharpe 1.49 against 1.26).
- **The decile return panel is on a different scale.** The code plots the plain mean one-month return in % (`metrics.py:40`). The paper labels its panel "Decile Absolute Return", with an axis that runs to 25–30. The bar heights are therefore not on the paper's scale.
- **Sentiment aggregation is the mean item score per instance** (`sentiment.py:69`). FinBERT inputs are cut at 256 tokens (`sentiment.py:48`). The paper says only that sentiment portfolios are "built using the same method but with sentiment values as the ranking criteria".

**How to get closer to the paper with existing options (no code changes needed)**

- Use the paper-setup configs `configs/*.yaml` (bf16, all data) and set `epochs: 10` (`README.md:36`).
- Predict every date by leaving out `--rebalance-only`.
- Evaluate with `--all-dates`.

---

## 7. Results so far and how to read them

**Test period:** 42 monthly rebalances, from 2017-01-05 to 2020-06-04. Across those 42 dates, 15,358 (stock, date) rows were scored for every method (`outputs/results/table1_portfolios.csv`, columns `months` and `overall_n`).

### 7.1 What was run

| Run | Model | Pooling | Numeric precision | Training data | Epochs | Peak learning rate | Optimizer steps |
|---|---|---|---|---|---|---|---|
| `deberta_bottleneck` | DeBERTa-v3-large | bottleneck | bf16 LoRA | 91,765 (all) | 2 | 5e-5 | 5,736 |
| `deberta_aggregated` | DeBERTa-v3-large | aggregated | bf16 LoRA | 91,765 (all) | 2 | 5e-5 | 5,736 |
| `mistral_bottleneck` | Mistral-7B-v0.1 | bottleneck | 4-bit QLoRA | 50,000 subsample | 1 | 1e-4 | 1,563 |
| `mistral_aggregated` | Mistral-7B-v0.1 | aggregated | 4-bit QLoRA | 50,000 subsample | 1 | 1e-4 | 1,563 |
| `sentiment_finbert` | ProsusAI/finbert | — | — | none (pre-trained) | — | — | — |
| `sentiment_finvader` | FinVADER lexicons | — | — | none | — | — | — |

Sources: the `configs/budget/*.yaml` files and `outputs/cloud/run.log`.

### 7.2 The training curves (`outputs/cloud/*_history.csv`)

Validation RMSE at each evaluation:

| Run | Step: validation RMSE | Saved "best" step | Examples seen by the saved checkpoint |
|---|---|---|---|
| `deberta_bottleneck` | 1,500: **12.568** · 3,000: 12.683 · 4,500: 12.657 · 5,736: 12.679 | 1,500 | 48,000 (about 0.52 epoch) |
| `deberta_aggregated` | 1,500: **12.586** · 3,000: 12.715 · 4,500: 12.762 · 5,736: 12.794 | 1,500 | 48,000 (about 0.52 epoch) |
| `mistral_bottleneck` | 500: **11.429** · 1,000: 11.519 · 1,500: 11.727 · 1,563: 11.718 | 500 | 16,000 (0.32 of the subsample) |
| `mistral_aggregated` | 500: 11.535 · 1,000: **11.518** · 1,500: 11.688 · 1,563: 11.682 | 1,000 | 32,000 (0.64 of the subsample) |

"Examples seen" is the saved step × 32, the effective batch size. Predictions use the `best/` checkpoint, because `run_all_gpu.sh` does not pass `--ckpt` (`cli.py:77`).

**How to read this**

1. **Validation RMSE goes up after the first one or two evaluations in every run.** The `best/` checkpoint was the first evaluation for three runs, and the second for `mistral_aggregated`. The README says "the best checkpoint was the first evaluation" (`README.md:181`); that is exact for three of the four runs.
2. **Early stopping did not shorten any run.**
   - In three runs the third bad evaluation coincided with the final step, so the log prints "Early stopping." at the end.
   - `mistral_aggregated` ended at its planned last step after two bad evaluations.
   
   (`outputs/cloud/run.log:126,258,306`; `train.py:150-155`.)
3. **The training loss never fell below a constant prediction.**
   - The logged `train_mse` stays between about 64 and 106 (DeBERTa) and about 64 and 88 (Mistral), with no downward trend (`outputs/cloud/run.log`).
   - The variance of the training targets is 77.2 (computed for this guide). That is the MSE you get by always predicting the training mean.
4. **Compare the validation RMSE with a constant prediction on the same validation sample.** `train.py:76-77` draws a random validation sample with seed 42. Re-drawing the same samples and always predicting the training mean gives these values (computed for this guide):

   | Runs | Validation sample | RMSE of always predicting the training mean | Best model RMSE |
   |---|---|---|---|
   | DeBERTa | 5,000 instances | **12.577** (mean 0.773) | 12.568 (bottleneck), 12.586 (aggregated) |
   | Mistral | 3,000 instances | **11.386** (mean 0.757) | 11.429 (bottleneck), 11.518 (aggregated) |

   So the best DeBERTa checkpoints are within ±0.01 of a constant prediction, and the best Mistral checkpoints are *worse* than a constant.
5. **DeBERTa's validation RMSE (about 12.6) is not comparable with Mistral's (about 11.5).** They are measured on *different* validation samples. The DeBERTa sample's targets have a standard deviation of 12.49, and the Mistral sample's 11.31 (computed for this guide). The gap comes from the samples, not from the models.
6. **Why validation MSE is about twice training MSE from the very start.** The validation year (2016) has more spread-out returns than the training years (a standard deviation of 11.1 against 8.8; Section 3.8).

**First-principles explanation.** MSE rewards predicting the average (Section 2.7). If a model's predictions move away from the average in ways that are not related to the true returns, every such move adds to the error. The logs are consistent with this: training MSE never fell below the constant-prediction level, validation error rose as training continued, and so an early checkpoint was always the one kept. The README reads it the same way: "MSE on raw returns mostly fits the noisy level of returns, not their ranking" (`README.md:181`).

### 7.3 Table 1: portfolio results (`outputs/results/table1_portfolios.md` and `.csv`)

| Method | LO ann. % | LO Sharpe | LO max DD % | LS ann. % | LS Sharpe | LS max DD % | Overall RMSE | Mean rank IC |
|---|---|---|---|---|---|---|---|---|
| Universe Equally-Weighted | 1.79 | 0.20 | 38.52 | | | | | |
| Deberta_Aggregated | −4.59 | −0.07 | 41.96 | −9.51 | −1.10 | 31.27 | 12.06 | −0.00 |
| Deberta_Bottleneck | 4.52 | 0.31 | 33.86 | −5.58 | −0.55 | 21.30 | 12.06 | −0.02 |
| Mistral_Aggregated | 1.64 | 0.18 | 36.12 | **6.40** | **0.51** | 11.48 | 12.19 | 0.02 |
| Mistral_Bottleneck | 1.60 | 0.19 | 36.21 | 2.63 | 0.30 | 10.88 | 12.13 | 0.00 |
| Sentiment_FinBert | 3.47 | 0.27 | 31.11 | −2.70 | −0.05 | 35.28 | 12.06 | 0.01 |
| Sentiment_FinVader | 1.03 | 0.16 | 33.34 | −4.42 | −0.23 | 29.37 | 12.05 | −0.00 |

(LO = long-only, LS = long-short, DD = drawdown. The max DD columns come from the CSV.)

**Reading the columns**

- **LO ann. % and LO Sharpe:** how a portfolio of the top decile did, before trading costs.
- **LS ann. % and LS Sharpe:** how "top decile minus bottom decile" did. This is the purest measure of ranking skill.
- **Overall RMSE:** the prediction error in percentage points.
- **Mean rank IC:** the average per-date rank correlation. 0 means no ranking skill.

**Next to the paper** (Section 2.11): the paper's North America LLM portfolios had long-only Sharpe ratios of 0.96–1.32 and long-short Sharpe ratios of 0.94–1.49. Its universe benchmark had 9.76% a year with a Sharpe of 0.68. The two studies use different universes, periods and data, so the levels are not directly comparable. The *ordering* of methods can be compared.

### 7.4 The figures

**Figure 3, `outputs/results/fig3_decile_bottleneck_vs_aggregated.png`.** Rows: decile RMSE, precision and return. Columns: DeBERTa and Mistral. Exact values are in `decile_metrics.csv`.

- **RMSE:** highest in decile 0 for all four runs (13.8 to 16.3). Each run's lowest value is in deciles 6–8 (10.3 to 11.0). The biggest errors are among the stocks with the lowest predictions.
- **Precision:** between 0.084 and 0.114 in every decile except decile 0 of the two Mistral runs, so close to the chance level of 0.10. Those exceptions are Mistral_Aggregated's decile 0 (0.166) and Mistral_Bottleneck's decile 0 (0.124). Mistral's lowest predictions caught the true worst stocks more often than chance.
- **Return:** no staircase from decile 0 up to 9.
  - Deberta_Bottleneck's decile 0 has its *highest* mean return (1.07%), the opposite of a useful signal.
  - Mistral_Aggregated's decile 0 is negative (−0.22%), which helps its short side. Its decile 9 is 0.43%.
  - Deberta_Aggregated's decile 9 is also slightly negative (−0.05%), which hurts its long side.
- **Scale:** the paper's figure shows "Decile Absolute Return" on a different scale (Section 6.3).

**Figure 4, `outputs/results/fig4_cumulative_bottleneck_vs_aggregated.png`.**

- **Long-only (top row):** every LLM curve moves with the dashed universe curve. All fall sharply at the 2020-02 and 2020-03 rebalance points and rebound at 2020-04 and 2020-05.
- **Long-short (bottom row):**
  - The DeBERTa curves drift downwards and end at 0.70 (aggregated) and 0.82 (bottleneck).
  - Mistral_Aggregated rises early in 2017, moves sideways between about 1.0 and 1.13 until the end of 2019, jumps to about 1.38 at the 2020-02 and 2020-03 points, and ends at 1.24.
  - Mistral_Bottleneck stays near 1.0 until 2020 and ends at about 1.10.
- Remember that each point already includes the month that starts on that date (Section 4.10).

**Figure 5, `outputs/results/fig5_vs_sentiment.png`.**

- The code's rule picked **Deberta_Bottleneck** (long-short Sharpe −0.55 against −1.10) and **Mistral_Aggregated** (0.51 against 0.30), plus both sentiment baselines.
- In the long-short panel, the sentiment curves are the *highest* lines at the end of 2019 (about 1.15 to 1.17). They spike at the March 2020 point and then fall to 0.85–0.91.
- Mistral_Aggregated ends highest, at 1.24.

### 7.5 An honest reading of the numbers

All numbers in this subsection are computed for this guide from `outputs/predictions/*_test.parquet` (restricted to the 42 rebalance dates) or from `outputs/results/monthly_returns.csv`. They use the same formulas as `metrics.py` and `backtest.py`.

**Prediction diagnostics.** On the 15,358 evaluated rows, the true return has a mean of 0.464% and a standard deviation of 12.046.

| Method | Score mean | Score std | Score range | RMSE | Mean rank IC | IC std | IC t-stat (42 dates) | Dates with IC > 0 |
|---|---|---|---|---|---|---|---|---|
| Deberta_Aggregated | 0.679 | 0.458 | −0.73 to 2.11 | 12.058 | −0.0003 | 0.049 | −0.04 | 45% |
| Deberta_Bottleneck | 0.838 | 0.313 | 0.12 to 1.93 | 12.055 | −0.0155 | 0.059 | −1.70 | 45% |
| Mistral_Aggregated | 1.109 | 1.576 | −8.13 to 5.72 | 12.187 | 0.0223 | 0.087 | 1.67 | 67% |
| Mistral_Bottleneck | 0.465 | 1.103 | −4.41 to 4.44 | 12.125 | 0.0045 | 0.075 | 0.39 | 50% |
| Sentiment_FinBert | 0.074 | 0.326 | −0.97 to 0.94 | 12.062 | 0.0114 | 0.120 | 0.62 | 57% |
| Sentiment_FinVader | 0.084 | 0.168 | −0.94 to 0.93 | 12.054 | −0.0015 | 0.091 | −0.11 | 62% |

Reference points: always predicting 0 gives an RMSE of **12.0545**. Always predicting the test-period mean gives 12.0456, but that uses future information, so it is only a reference.

**What this shows**

1. **No model beats a constant prediction on RMSE.** All LLM RMSEs (12.055 to 12.187) are at or above 12.0545. The sentiment "RMSE" values match the zero forecast because sentiment scores lie between −1 and +1 (Section 2.10).
2. **Predictions are squeezed towards the average.** The predictions' standard deviation is 0.31 to 1.58, against 12.05 for the truth. DeBERTa_Bottleneck predicts a positive return for every stock (its minimum is 0.12).
3. **The ranking skill is close to zero.**
   - Mean rank ICs lie between −0.016 and +0.022.
   - A **t-statistic** is the mean divided by its standard error. Here it is mean IC ÷ (IC std ÷ √42).
   - The largest |t| values are 1.67 (Mistral_Aggregated) and −1.70 (Deberta_Bottleneck). Both are below the usual rule-of-thumb threshold of about 2. Mistral_Aggregated has a positive IC on 67% of the dates.
4. **Long-only results are close to the universe.** The universe's monthly return has a standard deviation of about 6.9 percentage points, so gaps of a few percent a year over 42 months are small. Every long-only portfolio, and the universe, lost heavily in the Feb–Mar 2020 holding periods.

### 7.6 Where the long-short gains come from: the 2020 COVID months

The test period includes the COVID crash (`README.md:186`). Here are the monthly long-short returns, in %, for the six 2020 rebalances. The universe column is the equally weighted long-only universe return for the same holding period.

| Rebalance date (holding period ends) | Universe | Deberta_Agg | Deberta_Bn | Mistral_Agg | Mistral_Bn | FinBert | FinVader |
|---|---|---|---|---|---|---|---|
| 2020-01-02 (02-03) | −1.36 | 2.45 | −2.84 | −0.31 | 0.13 | −1.74 | −0.95 |
| **2020-02-06 (03-09)** | **−18.64** | −1.33 | 2.08 | **14.02** | 5.82 | 4.96 | −0.44 |
| **2020-03-05 (04-03)** | **−23.09** | 2.26 | 4.34 | **12.56** | 7.25 | 16.91 | 5.70 |
| 2020-04-02 (05-04) | 15.86 | −1.46 | −6.68 | −0.12 | −10.08 | −7.21 | −12.41 |
| 2020-05-07 (06-08) | 17.58 | −10.89 | −4.49 | −8.57 | −0.89 | −23.08 | −19.37 |
| 2020-06-04 (07-06) | −6.77 | −6.80 | −6.84 | −1.22 | 8.12 | −9.32 | 0.56 |

(Holding-period end dates are the most common `exit_date` in `test.parquet`.)

The same long-short statistics, recomputed with and without those months:

| Method | All 42 months: cumulative / ann. % / Sharpe | 36 months before 2020 | 40 months without 2020-02-06 and 2020-03-05 |
|---|---|---|---|
| Deberta_Aggregated | −29.53% / −9.51 / −1.10 | −16.70% / −5.91 / −1.02 | −30.16% / −10.21 / −1.18 |
| Deberta_Bottleneck | −18.19% / −5.58 / −0.55 | −4.79% / −1.62 / −0.17 | −23.19% / −7.61 / −0.80 |
| **Mistral_Aggregated** | **+24.24% / 6.40 / 0.51** | +7.66% / 2.49 / 0.31 | **−3.19% / −0.97 / −0.05** |
| **Mistral_Bottleneck** | **+9.53% / 2.63 / 0.30** | +0.02% / 0.01 / 0.03 | **−3.50% / −1.06 / −0.07** |
| Sentiment_FinBert | −9.12% / −2.70 / −0.05 | **+16.46% / 5.21 / 0.68** | −25.94% / −8.61 / −0.47 |
| Sentiment_FinVader | −14.63% / −4.42 / −0.23 | **+15.32% / 4.87 / 0.67** | −18.88% / −6.08 / −0.35 |

**What this shows**

1. **Mistral's long-short result comes from two holding periods.**
   - Mistral_Aggregated's two best months are the 2020-02-06 rebalance (+14.02%) and the 2020-03-05 rebalance (+12.56%).
   - In those months the equally weighted universe fell 18.6% and 23.1%. Mistral_Aggregated's top decile also fell (long-only −15.38% and −19.76%), but its bottom decile fell even more, so the spread was large and positive.
   - Without those two months, *both* Mistral long-short portfolios lose about 3% over the remaining 40 months.
   - Mistral_Aggregated's long-short return is positive in only 21 of the 42 months.
2. **Before 2020, the sentiment baselines were the best long-short strategies.** FinBERT and FinVADER had long-short Sharpe ratios of 0.68 and 0.67. They then lost heavily in the April–June 2020 rebalances.
3. **The ranking of methods depends on a handful of crash months.** With 42 monthly observations, the t-statistic of the mean monthly long-short return is roughly Sharpe × √(42 ÷ 12). For Mistral_Aggregated that is about 0.51 × 1.87 ≈ 0.96, well short of conventional significance.
4. **The holding periods are not perfectly back to back.** Each holding lasts 21 trading days, but rebalances are 4 or 5 weeks apart. In 27 of the 41 consecutive pairs the holding period ends 1 to 5 days *after* the next rebalance (overlap), and in 14 it ends 3 to 6 days *before* (gap) (computed for this guide from `test.parquet`). The compounded series therefore counts a few days twice in some months and skips a few days in others.

### 7.7 The README's claims, stated precisely

The README's "Agrees with the paper" bullets (`README.md:174-177`), checked against the numbers:

- **"The decoder LLM (Mistral) gives the best long-short portfolios."** True for the full test period: Mistral's are the only positive long-short rows. But this depends on the 2020-02-06 and 2020-03-05 rebalances (Section 7.6). Before 2020, the sentiment baselines were best.
- **"Mistral beats the encoder (DeBERTa) and both sentiment baselines."** True for long-short over the full period. Not true for long-only: Deberta_Bottleneck (4.52%, Sharpe 0.31) and FinBERT (3.47%, 0.27) beat Mistral (about 1.6%, 0.18–0.19).
- **"For Mistral, aggregated pooling beats bottleneck on long-short."** True here in both return and Sharpe. In the paper, Mistral aggregated has the higher long-short *return* (18.30 against 15.08) but the lower long-short *Sharpe* (1.26 against 1.49).
- **"Differs from the paper."** The README notes these differences (`README.md:178-180`), and the numbers agree: all signals are weak, the rank IC is about 0, no LLM long-only portfolio clearly beats the universe, and DeBERTa's short side loses money. In addition, the paper found DeBERTa *aggregated* better than bottleneck. Here Deberta_Aggregated is the weakest row of Table 1.
- **Training-set size.** The README first said "4.7× smaller". From the paper's Table 2 (366,011) and `stats.json` (91,765) the ratio is about **4.0×**, and the README now says so. *(Fixed on 2026-10-19 after this guide flagged it.)* For the Mistral runs (50,000 instances) it is about 7.3×.

**Possible reasons for the gap, as listed in the README** (`README.md:182-187`). These are hypotheses, not tested:

- headline-only news;
- a smaller training set;
- 1–2 epochs and 4-bit QLoRA;
- a test period that includes the COVID crash;
- survivorship bias in the prices.

Two more facts belong next to these. The saved checkpoints had seen only 16,000 to 48,000 training examples (Section 7.2). Input truncation was negligible (0.00% to 0.11%).

**A one-paragraph summary you can use.** On FNSPID headlines with the budget training setup, no model predicts one-month returns better than a constant on RMSE, and rank ICs are statistically indistinguishable from zero. Mistral's long-short portfolios end the 2017–2020 test period positive (aggregated pooling: 6.40% a year, Sharpe 0.51), matching the paper's long-short ordering of decoder over encoder and over sentiment. However, almost all of that comes from the two holding periods that start on 2020-02-06 and 2020-03-05, during the COVID crash. Without them, both Mistral long-short portfolios lose about 3% over the remaining 40 months, and before 2020 the sentiment baselines had the best long-short results. The reproduction therefore matches the paper's direction only in a fragile way and does not reach its effect sizes. The README lists the data and budget differences that may explain this.

---

## 8. Known limitations and open questions

These are written as **hints for the improvement stage**. Each item states an observed fact, with its source, and then a question. Nothing here has been implemented. `CLAUDE.md:9` asks that improvements wait until the reproduction stage is finished.

### 8.1 Data and labels

1. **Headlines only.** The inputs are headline-length texts, about 60–75 characters per item (Section 3.1). *Question:* how much would article text change the results? FNSPID has an optional 23 GB file with nasdaq.com articles and summaries (`configs/data.yaml:8`; `README.md:88`).
2. **News coverage and drift.** Only 54.5% of universe (date, stock) pairs have news. Items per instance grow from 3.86 (train) to 6.00 (test), and the 20-item cap binds about 2.6 times more often in test (4.66%) than in train (1.78%). *Question:* does the model see a different kind of input at test time than in training?
3. **Raw-return target.** The label is each stock's raw return (`build_dataset.py:70`). All stocks on a date share a common market move. MSE tries to predict that shared move too, but it does not change how the stocks rank against each other on that date. *Question:* would a target relative to the date's average (cross-sectional demeaning) or a rank target change the rank IC?
4. **The universe filter uses the future.** A stock enters the universe only if its 21-row forward return exists and is within ±300% (`build_dataset.py:73`). *Question:* how many stocks drop out because their price history ends within the month, and how does that interact with FNSPID's survivorship bias (`README.md:39`)?
5. **Horizon in rows, not market days.** The 21 days are counted as rows of the stock's own history (`prices.py:69`). *Question:* how many instances span more than 21 market days?
6. **Timing.** News stamped on day *t* is excluded (UTC, `ts < t`), but the position is entered at the close of *t*. *Question:* would the same-day, pre-close news add signal without creating look-ahead?

### 8.2 Model and training

1. **The models barely learned.** The training MSE stayed at the level of a constant prediction. Validation RMSE was best at the first or second evaluation, and the saved checkpoints saw only 16,000 to 48,000 examples (Section 7.2). *Questions:* is this a learning-rate or warm-up issue (the budget runs raised the learning rate 5–10×), a signal issue, or a loss issue?
2. **MSE versus ranking.** MSE pushes predictions to the average (Section 2.7), while portfolios need only the order. *Hint:* `CLAUDE.md:9` names a **ranking loss** as a candidate improvement.
3. **Pooling.** Only mean pooling and single-token pooling exist (`pooling.py`). *Hint:* **attention pooling** is named in `CLAUDE.md:9`.
4. **Text only.** The model never sees past prices or returns. *Hint:* **price-feature fusion** is named in `CLAUDE.md:9`.
5. **One seed, one run per setting, different validation samples.** Each configuration was trained once (seed 42). DeBERTa and Mistral were validated on different random samples (5,000 against 3,000). *Question:* how much do the results vary across seeds?
6. **Budget compromises.** 4-bit base weights, a 50,000-instance subsample and 1–2 epochs (Section 6.2). The Llama-3 runs were not done. *Question:* which compromise costs the most?
7. **The trained adapters were not kept.** Only predictions, logs and histories were copied back before the instance was destroyed (`scripts/vast_finish.sh:25-33`; `outputs/logs/finish.log`). There are also no validation-split predictions, because the budget run used `--split test`. Any new analysis of the models (for example the paper's Figure 6 phrase analysis, or validation-set diagnostics) needs retraining. For future runs, `vast_finish.sh` and `vast_watchdog.sh` now also copy each run's `best/` adapter and head back to `outputs/<run>/best`. *(Fixed on 2026-10-19 after this guide flagged it.)*

### 8.3 Evaluation and statistics

1. **Little statistical power.** There are 42 monthly observations; the best long-short t-statistic is about 0.96, and the largest |IC t| is about 1.7 (Section 7.5). *Question:* which tests would you report (t-statistics, bootstrap intervals) to back any claim?
2. **COVID concentration.** The method ranking flips when 2020 is removed (Section 7.6). *Hint:* report the results with and without the crash months, or by year.
3. **Overlapping and gapped holding periods.** In 27 of 41 consecutive pairs the holding period overlaps the next one, and in 14 it leaves a gap (Section 7.6). *Question:* would aligning the holding period to the next rebalance date change the statistics?
4. **No trading costs.** The backtest has no transaction costs and does not measure turnover (`backtest.py`). *Hint:* **transaction costs** are named in `CLAUDE.md:9`.
5. **Small deciles and equal weights.** About 36 stocks per decile (Section 2.8), equally weighted. The long-short return is a simple spread, compounded like a fully invested portfolio (`backtest.py:34,45-46`).
6. **A single static split.** The model is trained once and tested for 3.5 years. The paper also trains once (App. A.1). *Hint:* **rolling retraining** is named in `CLAUDE.md:9`.
7. **Comparability with the paper's figures.** The decile-return scale differs, and Figure 5 uses a different selection rule (Section 6.3). The sentiment "RMSE" column is not a forecast error (Section 2.10).
8. **Decile metrics on rebalance dates only.** This is the default. `--all-dates` gives the paper's every-date version (`report.py:50-53`).

### 8.4 Engineering and documentation (facts noticed while writing this guide)

1. **README wording.** *(Fixed on 2026-10-19 after this guide flagged it.)*
   - "4.7× smaller training set" worked out to about 4.0× from the stated numbers; the README now says ~4×.
   - "The best checkpoint was the first evaluation" held for three of the four runs (Sections 7.2 and 7.7); the README now names the exception, adds the constant-forecast comparison, the two-month dependence of Mistral's long-short result and the lost adapters.
2. **Config comments.** *(Fixed on 2026-10-19 after this guide flagged it.)*
   - The budget DeBERTa configs said "raised for the 1-epoch budget run" but set `epochs: 2`; they now say "2-epoch".
   - The decoder configs said "~40x fewer steps". Against the paper's roughly 114,000 steps, 1,563 steps is about 73× fewer (computed for this guide); they now say "~70x".
3. **`vast_watchdog.sh` emergency copy.** It copied every `outputs/*/history.csv` into `outputs/cloud/` under the *same* file name, so only one would have survived. In the October run this path was not used: the watchdog exited because the instance was already gone (`outputs/logs/watchdog.log`). It now saves each as `<run>_history.csv` and also copies each run's `best/` adapter. *(Fixed on 2026-10-19 after this guide flagged it.)*
4. **`remote_selfstop.sh` dependency.** It needs the `vastai` CLI on the instance, which the setup script did not install (it was installed by hand in October). `cloud_setup.sh` now installs it, and also upgrades torch to 2.6 when the image is older (see Section 5.8). *(Fixed on 2026-10-19 after this guide flagged it.)*
5. **Stale artefacts.** `outputs/cloud_bundle.tgz` lacks the newer scripts, and `outputs/logs/data_build2.log` does not match the current split configuration (Section 4.12).
6. **Tests and tooling.** The unit tests cover data building, metrics, backtest, pooling and the collator. The training, prediction, sentiment, report and CLI code is covered only by the smoke run. There is no linter or formatter (`CLAUDE.md:40`).

### 8.5 Questions you may be asked in the defence, and where the facts are

| Question | Where to look |
|---|---|
| Why FNSPID and not the paper's data? What does that change? | 1.3, 3.1, 6.1 |
| How do you guarantee there is no look-ahead bias? What subtleties remain? | 3.6 (and the tests in 5.2) |
| What exactly is the target, and why 21 trading days, 7 days and Thursdays? | 2.1, 3.4, 6.3 |
| What is the difference between bottleneck and aggregated pooling, for encoders and for decoders? | 2.4, 2.5 |
| Why LoRA, and why QLoRA for Mistral? How many weights are trained? | 2.6, 6.2 |
| Why did validation RMSE rise from the first evaluation? | 7.2 |
| Is an RMSE of 12 good? | 7.5 |
| Is Mistral's long-short result real? What happens without 2020? | 7.6 |
| How do your numbers compare with the paper's? | 2.11, 7.3, 7.7 |
| Why only four of the six LLM runs? | 1.4, 6.2 |
| What did the GPU cost, and how did you control it? | 5.5 |
| What would you do in the improvement stage? | 8.1–8.3 |

---

## 9. Glossary of terms to search and learn

278 terms, sorted letter by letter, ignoring capitals, spaces and punctuation. Each definition is one line; search the term to learn more.

- **10-Q**: A quarterly financial report that US-listed companies file with the SEC; one of the neutral headline templates in the synthetic data.
- **A100 / H100 / RTX 4090**: NVIDIA GPU models. The paper used 2× A100; the README suggests one A100 80 GB or H100 for the paper setup; the budget run used one RTX 4090 with 24 GB of memory.
- **Access token**: A secret string that proves your identity to a service, such as a Hugging Face token; never store it in the repository.
- **AdamW**: A widely used optimizer (Adam with decoupled weight decay) that adapts the step size for each weight.
- **Adapter (LoRA adapter)**: The small set of extra trainable weights that LoRA adds to a frozen model, saved separately from the base model.
- **Adjusted close**: A stock's closing price corrected for dividends and stock splits, so that price changes reflect what an investor actually earned.
- **Aggregated representation**: The paper's name for averaging all token vectors of a text into one vector (mean pooling).
- **Analyst rating (upgrade, downgrade)**: A broker analyst's buy, hold or sell opinion on a stock; an upgrade or downgrade is a change of that opinion and is common news.
- **Annualised return**: The constant yearly growth rate that would give the same total growth as the observed monthly returns.
- **API key**: A secret string that identifies you to an online service such as Vast.ai; never store it in the repository.
- **argparse**: Python's standard library for reading command-line arguments; `cli.py` uses it.
- **arXiv**: A free online archive of research preprints; the paper is arXiv 2407.18103.
- **Attention mask**: A 0/1 array that tells the transformer which positions are real tokens (1) and which are padding (0).
- **Attention (mechanism)**: The transformer operation that lets each token's vector combine information from other tokens, weighted by how relevant they are.
- **Attention pooling**: A pooling method that learns a weight for each token instead of taking a plain average; listed in `CLAUDE.md` as a later improvement.
- **Autocast**: A PyTorch feature that automatically runs suitable operations in a lower-precision number format (here bf16).
- **AutoModel (Transformers)**: A Transformers class that loads the bare pre-trained network for a model name, without a task-specific output layer.
- **Autoregressive model**: A model that processes or generates a sequence one token at a time, each token conditioned only on earlier ones.
- **Backbone**: The large pre-trained network inside a model (here the LLM `g`), as opposed to the small task head.
- **Backpropagation**: The algorithm that computes, for every weight, how the loss would change if that weight changed (the gradients).
- **Backtest**: A simulation of how an investment rule would have performed on past data.
- **Base model**: The original pre-trained model whose weights stay frozen while LoRA trains adapters.
- **Bash**: A Unix command-line shell; the project's `.sh` scripts are Bash scripts.
- **Batch / batch size**: A group of examples processed together in one step; the batch size is how many examples it holds.
- **Benchmark**: A reference result to compare against; here the equally weighted universe portfolio.
- **Benzinga**: A financial news provider; `download.py` notes that `All_external.csv` is mostly Benzinga headlines.
- **BERT**: Google's encoder-only transformer language model (Devlin et al., 2019); DeBERTa and FinBERT build on its design.
- **bf16 (bfloat16)**: A 16-bit floating-point number format that saves memory and time on modern GPUs.
- **Bias term**: The constant that a linear layer adds to its output; the head's bias starts at the average training return.
- **Bidirectional context**: When each token's representation can use both earlier and later tokens, as in encoder models.
- **bitsandbytes**: A library that provides 4-bit and 8-bit quantised layers for PyTorch; QLoRA needs it.
- **Bootstrap**: Estimating the uncertainty of a statistic by recomputing it on many random resamples of the data.
- **BOS / EOS token**: Special "beginning of sequence" and "end of sequence" tokens that tokenizers add.
- **Bottleneck representation**: The paper's name for using the hidden vector of a single token position as the summary of the whole text.
- **Business day**: A weekday, Monday to Friday; the synthetic data uses business days and ignores holidays.
- **Calendar day**: Any day of the year, including weekends and holidays, as opposed to a trading day.
- **Causal attention**: Attention in which each token can look only at earlier tokens; the setting of decoder-only models.
- **CC BY-NC 4.0**: A Creative Commons licence that allows reuse with attribution, for non-commercial purposes only; FNSPID is published under it.
- **Checkpoint**: Model weights saved at some point during training (`best/`, `last/`).
- **Classifier**: A model that assigns an input to one of a few classes; FinBERT classifies text as positive, negative or neutral.
- **CLI (command-line interface)**: A program you control by typing commands, here `newsret <command> --config <file>`.
- **Cloud instance**: A rented virtual machine, here with a GPU; "stop" pauses it and "destroy" deletes it together with its disk.
- **[CLS] / [SEP] / [MASK]**: Special tokens of BERT-style encoders: start of text, separator or end of text, and the placeholder for a hidden word in pre-training.
- **Collator**: The function that turns a list of examples into padded tensors for one batch.
- **Compounding**: Earning returns on earlier returns; total growth = (1 + r₁) × (1 + r₂) × …
- **Compound score**: VADER's and FinVADER's single sentiment number, from −1 (most negative) to +1 (most positive).
- **Conditional mean**: The average outcome among cases that share the same inputs; it is what a model trained with MSE tries to predict.
- **Config file**: A text file that holds the settings of a run (the YAML files in `configs/`).
- **Container / container image**: An isolated software environment that a cloud machine runs, started from a packaged image (here a PyTorch CUDA image).
- **Context length (max_length)**: The maximum number of tokens the model reads per instance (512 here, 4,096 in the paper).
- **Correlation**: A number between −1 and +1 that measures how closely two quantities move together.
- **COVID-19 crash (2020)**: The sharp worldwide stock-market fall of February–March 2020 at the start of the COVID-19 pandemic; it falls inside this project's test period.
- **CPU**: The computer's general-purpose processor; slow for large neural networks.
- **Cross-sectional demeaning**: Subtracting each date's average return from every stock's return on that date, keeping only relative performance.
- **Cross-section / cross-sectional**: Across many stocks on the same date, as opposed to across time.
- **CSV**: Comma-separated values; a plain-text table format, used by FNSPID.
- **CUDA**: NVIDIA's platform for running computations on its GPUs; PyTorch uses it when a GPU is available.
- **Cumulative return**: The total growth of one unit of money after compounding all period returns.
- **Dataclass**: A Python class that mainly holds named fields; the configs map to `DataConfig`, `ModelConfig` and `TrainConfig`.
- **Data contract**: The agreed file name and column layout that one pipeline stage writes and the next stage reads.
- **Data leakage**: When information that would not be available at prediction time slips into the inputs or labels.
- **DataLoader**: The PyTorch object that draws examples, groups them into batches and feeds them to the model.
- **Dataset (PyTorch)**: An object that returns one example by its index; the DataLoader draws from it (`EncodedDataset` here).
- **DeBERTa (DeBERTa-v3)**: An encoder-only transformer language model from Microsoft; this project uses `deberta-v3-large`, and `deberta-v3-xsmall` for smoke tests.
- **Decile**: One of ten equal-sized groups after sorting; decile 0 is the lowest 10%, decile 9 the highest 10%.
- **Decile precision**: The share of stocks in a predicted decile whose true return falls in the same decile; 10% is chance.
- **Decile return**: The average true return of the stocks placed in a predicted decile.
- **Decile RMSE**: The RMSE between predicted and true returns, computed separately for each predicted decile.
- **Decoder-only model**: A transformer trained to predict the next token, in which each token sees only earlier tokens (Mistral, Llama).
- **Deduplication**: Removing repeated records, here identical headlines for the same stock on the same day.
- **DeepSpeed**: A library for memory-efficient and distributed training; the paper used it and this project does not.
- **Delisting**: When a stock stops trading on an exchange, for example after a bankruptcy or a takeover.
- **Dense layer (linear layer)**: A layer that computes a weighted sum of its inputs plus a bias; `f` is one such layer.
- **Dependency backtracking (pip)**: When pip tries many combinations of package versions to satisfy all requirements, which can take a very long time.
- **Dispatch**: Choosing which code path to run based on a value, as `pool()` does with the pooling name.
- **Distribution shift**: When the data seen at test time differs systematically from the training data.
- **Dividend**: A cash payment from a company to its shareholders; adjusted prices account for it.
- **Docstring**: The descriptive text at the top of a Python file, class or function.
- **Dollar volume**: Price × number of shares traded; how much money changes hands in a stock, used to measure liquidity.
- **Double quantisation**: A QLoRA technique that also compresses the quantisation constants, saving more memory.
- **Drawdown (maximum drawdown)**: The largest percentage fall of a cumulative return curve from a previous peak.
- **Dropout**: A regularisation method that randomly switches off some values during training; LoRA dropout is 0 here.
- **DuckDB**: An embedded analytical SQL database that can query CSV and parquet files larger than memory.
- **Early stopping**: Stopping training when the validation result has not improved for a set number of evaluations (the patience).
- **Earnings**: A company's profit; earnings announcements are among the most important company news.
- **Editable install**: `pip install -e .`, which makes Python import the package directly from `src/`, so code edits take effect without reinstalling.
- **Effective batch size**: The number of examples behind one optimizer step: per-device batch size × gradient-accumulation steps (32 here).
- **egg-info**: The metadata folder that `pip install -e` creates (`src/newsret.egg-info/`); generated, not source code.
- **Embedding (representation, hidden state)**: A vector of numbers that a neural network produces to describe a token or a text.
- **EMNLP**: Empirical Methods in Natural Language Processing, a major NLP conference; the paper appeared in its 2024 Industry Track.
- **Encoder-only model**: A transformer trained to fill in masked tokens, in which every token sees the whole text (BERT, DeBERTa).
- **End-to-end (joint) training**: Training all parts of a model together on the final task, instead of in separate stages.
- **Entry date / exit date**: The trading day on which a position is bought (the first trading day on or after t) and the day on which it is closed (21 trading days later).
- **Entry point (console script)**: The command name (`newsret`) that pip links to a Python function (`newsret.cli:main`).
- **Environment variable**: A named setting that the shell passes to a program, such as `CONFIG_DIR` or `RUNS`.
- **Epoch**: One full pass over the training data.
- **EPS (earnings per share)**: A company's profit divided by its number of shares; analysts publish estimates of it.
- **Equal weighting**: Putting the same amount of money into every stock of a portfolio.
- **FinBERT**: A BERT model fine-tuned to classify financial text as positive, negative or neutral (`ProsusAI/finbert`).
- **Fine-tuning**: Continuing to train a pre-trained model on a specific task.
- **FinVADER**: A rule-based financial sentiment scorer built on VADER, with extra financial word lists.
- **Floating-point number**: The standard computer format for real numbers; fp32 uses 32 bits and bf16 uses 16.
- **FNSPID**: The Financial News and Stock Price Integration Dataset (`Zihan1004/FNSPID`), the public data used instead of the paper's proprietary news.
- **Forward pass / backward pass**: The forward pass computes predictions and the loss; the backward pass computes the gradients (backpropagation).
- **Forward return**: The return from now to a future date, here 21 trading days ahead.
- **fp32**: Standard 32-bit floating-point numbers.
- **Gated model**: A Hugging Face model that you can download only after accepting its licence and logging in (Llama-3).
- **Git**: A version-control system that records changes to files.
- **Git Bash**: A Bash shell for Windows, installed with Git, used to run the `.sh` scripts locally.
- **.gitignore**: A file listing paths that Git should not track; here `data/` and `outputs/`.
- **GPU**: Graphics processing unit; a processor that runs neural-network maths much faster than a CPU.
- **Gradient**: For each weight, the direction and size of change that would reduce the loss.
- **Gradient accumulation**: Adding up gradients over several small batches before one optimizer step, to imitate a larger batch.
- **Gradient checkpointing**: Saving memory by recomputing intermediate results during the backward pass instead of storing them.
- **Gradient clipping**: Scaling gradients down when their overall size exceeds a limit (1.0 here), to keep training stable.
- **Gradient norm**: The overall size of the vector of all gradients; clipping keeps it at or below a limit.
- **Head (forecasting head)**: The small layer on top of the backbone that produces the final output, here `f`.
- **hf_transfer**: An optional fast downloader for the Hugging Face Hub, switched on with `HF_HUB_ENABLE_HF_TRANSFER=1`.
- **hf_xet**: An optional Hugging Face download backend; when it is missing, downloads fall back to plain HTTP (the warning seen in the logs).
- **Hidden size**: The length of each token vector a model produces (`hidden_size` in the model config).
- **Holding period**: How long a position is kept before it is closed, here 21 trading days.
- **HTTP**: The standard protocol for transferring web content and files.
- **huggingface-cli login**: The command that stores your Hugging Face access token on a machine, so it can download gated models.
- **Hugging Face Hub**: An online repository of models and datasets (FNSPID, DeBERTa, Mistral, FinBERT).
- **Hyperparameter**: A setting chosen before training, such as the learning rate, batch size, epochs or LoRA rank.
- **Inference**: Using a trained model to make predictions.
- **Information coefficient (IC) and rank IC**: The correlation between predictions and realised returns across stocks on one date; rank IC uses Spearman correlation.
- **Instance**: One example in the dataset: (date, stock, news text, forward return).
- **Join (SQL)**: Combining rows of two tables that match on some columns; an inner join keeps only matches, and a left join keeps every row of the left table.
- **JSON**: A plain-text format for structured data made of keys and values (for example `stats.json`).
- **Jupyter notebook**: An interactive document that mixes code, results and text (`notebooks/*.ipynb`).
- **KV cache**: A store of past attention keys and values that speeds up text generation in decoders; it is switched off for training here.
- **Label (target)**: The true value a model learns to predict; here the 21-trading-day forward return in %.
- **Large-cap stock**: The stock of a company with a large market value; the README calls the top-600 universe "US large caps".
- **Large language model (LLM)**: A very large transformer network pre-trained on huge amounts of text.
- **Layer**: One processing stage of a neural network, such as a linear layer or an attention layer.
- **Lazy import**: Importing a library only inside the function that needs it, so that other commands start faster.
- **Learning rate**: How big a step the optimizer takes when it updates the weights.
- **Learning-rate schedule (scheduler)**: A rule that changes the learning rate during training; here it rises from 0 over the warm-up steps, then falls in a straight line to 0 by the last step.
- **Left truncation**: Cutting tokens off the beginning of a text that is too long, keeping the end (here the newest news).
- **Length-grouped sampling**: Building batches from texts of similar length so that less computation is wasted on padding.
- **Lexicon**: A word list with a sentiment value attached to each word.
- **Linter / formatter**: Tools that check code for style problems and simple mistakes, or rewrite its layout automatically; none is configured in this project.
- **Linux**: The operating system of the rented GPU machine.
- **Liquidity**: How easily a stock can be bought or sold without moving its price; measured here by dollar volume.
- **Llama-3-8B**: Meta's 8-billion-parameter decoder-only language model (`meta-llama/Meta-Llama-3-8B`).
- **Logits**: The raw, unnormalised scores that a classifier outputs before softmax turns them into probabilities.
- **Long position / long-only portfolio**: Owning a stock, which profits when its price rises; a long-only portfolio holds only long positions (here decile 9).
- **Long-short portfolio**: A portfolio that is long the top decile and short the bottom decile; here its return is the mean of decile 9 minus the mean of decile 0.
- **Look-ahead bias**: Using information in a backtest that was not available at the time of the decision.
- **Look-back window**: The period before the prediction date from which inputs are taken (7 days of news).
- **LoRA**: Low-Rank Adaptation: a fine-tuning method that freezes the model and learns small low-rank updates for selected weight matrices.
- **LoRA alpha**: A scaling factor for the LoRA update; the update is multiplied by alpha / r.
- **LoRA rank (r)**: The inner size of LoRA's two small matrices; a smaller rank means fewer trainable weights (r = 4 here).
- **Loss function**: The number that training tries to make as small as possible; here MSE.
- **Low-rank matrix**: A matrix that can be written as the product of two thin matrices; LoRA's update B·A has rank at most r.
- **Markdown**: A plain-text format with simple marks for headings, lists and tables; this guide is written in it.
- **Market calendar (trading calendar)**: The list of days on which the market is open; here, the days on which at least 20 stocks have a price.
- **Masked language modelling**: Pre-training by hiding some tokens behind `[MASK]` and predicting them.
- **matplotlib**: The Python plotting library used to draw Figures 3–5.
- **Matrix**: A rectangular table of numbers; the weights of a linear layer form one.
- **Mean pooling**: Averaging the token vectors of a text while ignoring padding.
- **Mega-batch**: A group of consecutive batches inside which `LengthGroupedSampler` sorts texts by length.
- **Mermaid**: A text syntax for diagrams that GitHub and many Markdown viewers draw as pictures.
- **Mistral-7B**: A 7-billion-parameter decoder-only language model from Mistral AI (`mistralai/Mistral-7B-v0.1`).
- **Mixed precision**: Training with some numbers in a 16-bit format and others in 32-bit, to save memory and time.
- **Model cache (Hugging Face)**: The local folder where downloaded models are kept, so that they are not downloaded again.
- **Module (Python)**: One `.py` file of code that can be imported.
- **Monotonic**: Always moving in one direction, for example decile returns that rise steadily from decile 0 to decile 9.
- **MSE (mean squared error)**: The average of the squared differences between predictions and true values.
- **Neural network**: A model made of layers of simple numeric operations whose weights are learned from data.
- **Next-token prediction**: Pre-training by predicting each token from the tokens before it.
- **NF4 (4-bit NormalFloat)**: A 4-bit number format designed for neural-network weights, used by QLoRA.
- **NLP (natural language processing)**: The field of computer methods for understanding and generating human language.
- **NLTK**: The Natural Language Toolkit, a Python library for language processing that FinVADER depends on.
- **nohup / setsid**: Unix commands that keep a program running after you close the SSH session.
- **Noise**: The unpredictable part of a quantity; most month-to-month variation in stock returns is noise.
- **Non-breaking / zero-width space**: Invisible special space characters in text; the news cleaning step turns them into ordinary spaces.
- **Normal distribution**: The bell-shaped probability distribution, described by a mean and a standard deviation.
- **NULL (SQL)**: SQL's marker for a missing value; the news cleaning step turns empty text into NULL.
- **Numeric precision**: How many bits are used to store each number (32-bit fp32, 16-bit bf16, 4-bit NF4); not the same thing as decile precision.
- **nvidia-smi**: NVIDIA's command-line tool that shows the GPUs on a machine and their memory use.
- **Offer (Vast.ai)**: A listing of one rentable machine with its GPU, price in dollars per hour (`dph`) and reliability.
- **OHLCV**: Open, high, low, close and volume; the standard daily price fields.
- **Optimizer**: The algorithm that updates the weights from the gradients; AdamW here.
- **Optimizer step**: One update of the weights; with gradient accumulation it happens once every few batches.
- **Out-of-core processing**: Working on data larger than memory by streaming it from disk.
- **Out-of-sample**: Data that was not used to fit the model, such as the test period.
- **Overfitting**: When a model learns patterns that are specific to its training data and do not carry over to new data.
- **Package (Python)**: A folder of modules that can be installed and imported as one unit, such as `newsret`.
- **Padding**: Filler tokens added so that all texts in a batch have the same length.
- **pandas**: The Python library for working with tables (DataFrames).
- **Parameter group**: A subset of weights that the optimizer treats with its own settings, such as a separate learning rate for the head.
- **Parameter (weight)**: One learned number inside a neural network.
- **Parquet**: A compressed, column-oriented file format for tables.
- **PATH**: The list of folders that the shell searches for commands; `python` is not on it on this PC.
- **PEFT**: Hugging Face's Parameter-Efficient Fine-Tuning library, which implements LoRA.
- **Percentage point**: The unit of a difference between two percentages; 5% minus 3% is 2 percentage points.
- **Percentile / percentile rank**: A value's position in a sorted list, expressed between 0 and 1 (or 0% and 100%).
- **pip**: Python's package installer.
- **Point-in-time**: Using only data that existed on the date in question.
- **Pooling**: Turning many token vectors into one vector.
- **Portfolio**: A set of investments held together.
- **Pre-training**: The first, very large training stage of a language model on general text, before fine-tuning.
- **Price-feature fusion**: Combining numeric price-based inputs, such as past returns, with the text representation; listed in `CLAUDE.md` as a later improvement.
- **Purge (split purge)**: Dropping examples whose label period runs into the next data split, so that labels never cross split boundaries.
- **PyArrow**: A library for columnar data, used here to write parquet files.
- **pytest, unit test and fixture**: pytest is Python's testing tool; a unit test checks one small behaviour; a fixture prepares shared test data.
- **PyTorch**: The deep-learning library used for the model and the training loop.
- **QLoRA**: LoRA trained on top of a base model stored in 4-bit precision, so that big models fit on smaller GPUs.
- **Quantisation**: Storing numbers with fewer bits (for example 4 instead of 16), trading a little accuracy for much less memory.
- **Random seed**: A number that fixes the sequence of "random" choices, so that a run can be repeated.
- **Ranking loss**: A training loss that rewards getting the order of stocks right rather than their exact values; listed in `CLAUDE.md` as a later improvement.
- **Rank target**: Training on a stock's rank among the stocks of the same date instead of on its raw return.
- **Rebalancing**: Periodically resetting a portfolio to the holdings that the strategy selects now (monthly here).
- **Regex (regular expression)**: A pattern language for matching text, used here to collapse whitespace in the news.
- **Regression**: Predicting a continuous number, such as a return, rather than a class.
- **Regularisation**: Any technique that discourages a model from fitting noise, such as weight decay or dropout.
- **Repository (repo)**: The project folder with all its code, configs and documents.
- **Representation collapse**: When the last-token vectors of different inputs become too similar; the paper cites it as one reason to try aggregated pooling.
- **Return (stock return)**: The percentage change in an investment's value over a period.
- **Risk-free rate**: The return of a riskless investment; the Sharpe ratio here assumes it is 0.
- **RMSE (root mean squared error)**: The square root of MSE, in the same unit as the target (percentage points here).
- **Rolling retraining**: Retraining the model at regular intervals as new data arrives, instead of training once; listed in `CLAUDE.md` as a later improvement.
- **Root user**: The administrator account on Linux; the Vast.ai scripts expect the project in `/root/newsret`.
- **Run family**: In `report.py`, the runs whose names share the part before `_bottleneck` or `_aggregated` (for example `mistral`); they are paired in Figures 3 and 4.
- **safetensors**: A safe file format for storing model weights (`adapter_model.safetensors`).
- **Sampler**: The PyTorch object that decides in which order examples are drawn (`LengthGroupedSampler` here).
- **Score**: The number a method gives each (stock, date) for ranking: a predicted return for the LLMs, a sentiment value for the baselines.
- **scp / SSH**: SSH opens a secure terminal on a remote machine; scp copies files over SSH.
- **SentiBigNomics and Henry lexicons**: Two finance-specific sentiment word lists that FinVADER adds to VADER.
- **Sharpe ratio**: Average return divided by the standard deviation of returns, annualised with √12 here; return per unit of risk.
- **Shell**: A program that reads and runs typed commands, such as Bash or PowerShell.
- **Short position (short selling)**: Selling borrowed shares now and buying them back later, which profits if the price falls.
- **Shuffling**: Putting the training examples in a random order before batching.
- **Signal**: An input or prediction that ranks future returns better than chance.
- **Smoke test**: A quick end-to-end run on tiny data that checks that everything runs, not that the results are good.
- **SmolLM2-135M**: A small decoder-only model from Hugging Face (135 million parameters), used only in the CPU smoke test.
- **Softmax**: A function that turns logits into probabilities that add up to 1.
- **Spearman rank correlation**: The correlation between the ranks of two lists; +1 means the same order, 0 unrelated, −1 reversed.
- **Split (train, validation, test)**: Training data fits the model, validation data chooses checkpoints and settings, and test data measures final performance.
- **Spread**: The difference between two returns; the long-short return is the top-decile return minus the bottom-decile return.
- **SQL and window functions**: SQL is the language for querying tables; a window function (such as `LEAD` or `AVG ... OVER`) computes a value from neighbouring rows, for example the price 21 rows later.
- **Standard deviation**: A measure of how spread out values are around their average.
- **Standard error**: The standard deviation of an estimate such as a mean; for a mean of n values it is std / √n.
- **Statistical power**: The ability of a test to detect a real effect; it grows with the number of observations.
- **Statistical significance**: Evidence that a result is unlikely to be due to chance alone; often judged with a t-statistic.
- **Stock split**: When a company divides each share into several shares; adjusted prices correct for it.
- **Subsample (random sample)**: A randomly chosen subset of the data, for example 50,000 of the 91,765 training instances.
- **Survivorship bias**: A distortion caused by including only companies that still exist today, which hides past failures.
- **Synthetic data**: Artificial data generated by a program with known properties, used for testing.
- **tar / .tgz**: A Unix archive file, here gzip-compressed (`cloud_bundle.tgz`).
- **Tensor**: A multi-dimensional array of numbers, the basic data type in PyTorch.
- **Ticker (symbol)**: A short code that identifies a listed stock, such as `AAPL`.
- **Token / tokenizer**: A token is a piece of text (a word or part of a word); a tokenizer splits text into tokens and maps them to integer ids.
- **Trading day**: A day on which the stock market is open.
- **Trailing (window or average)**: Computed over a past window that ends today, such as the average dollar volume over the last 63 trading days.
- **Trainer (Hugging Face)**: A ready-made training loop in the Transformers library; this project writes its own loop instead.
- **Training curve**: A plot or table of the loss over training steps, used to see whether and when a model stops improving.
- **Transaction costs**: Fees and price impact paid when trading; this project's backtest does not include them.
- **Transformer**: The neural-network architecture behind modern LLMs, built from attention and feed-forward layers.
- **Transformers (library)**: Hugging Face's Python library for loading and running pre-trained transformer models and tokenizers.
- **Truncation**: Cutting a text down to a maximum number of tokens.
- **t-statistic**: A mean divided by its standard error; values beyond about ±2 are usually treated as statistically significant.
- **Turnover**: How much of a portfolio is replaced at each rebalance; it drives transaction costs.
- **Universe (investment universe)**: The set of stocks a strategy may choose from on a given date.
- **UTC**: Coordinated Universal Time; FNSPID news timestamps are stored and parsed in UTC.
- **VADER**: A rule-based sentiment scorer for short social-media texts (Hutto and Gilbert, 2014); FinVADER extends it for finance.
- **Variance**: The average squared distance of values from their mean; the square of the standard deviation.
- **Vast.ai**: A marketplace for renting GPU machines by the hour.
- **Vector**: An ordered list of numbers, such as a token's hidden state.
- **Virtual environment (.venv)**: A private Python installation for one project, with its own packages.
- **Volatility**: How much a price or return moves around, usually measured by its standard deviation.
- **VRAM (GPU memory)**: The memory on a GPU; it limits model and batch size (24 GB on an RTX 4090).
- **Watchdog**: A background script that watches a process and acts when a limit is reached; here, low credit or too much time.
- **Weight decay**: A regularisation method that shrinks the weights slightly at every step; set to 0 here.
- **YAML**: A human-readable text format for configuration files.
- **Zip file**: A compressed archive that holds many files; FNSPID's prices come as one.
