#!/usr/bin/env bash
# Train + predict on a GPU machine. Expects data/processed/*.parquet to be present
# (built locally with: newsret download / prepare-prices / prepare-news / build).
#
#   bash scripts/run_all_gpu.sh                                   # paper setup: configs/*.yaml, 6 runs + FinBERT
#   CONFIG_DIR=configs/budget RUNS="deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated" \
#     PREDICT_ARGS="--split test --rebalance-only" FINBERT=0 bash scripts/run_all_gpu.sh   # ~$5 budget plan
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG_DIR="${CONFIG_DIR:-configs}"
RUNS="${RUNS:-deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated llama_bottleneck llama_aggregated}"
PREDICT_ARGS="${PREDICT_ARGS:---split val test}"
FINBERT="${FINBERT:-1}"
mkdir -p outputs/logs

for run in $RUNS; do
  if [ -f "outputs/predictions/${run}_test.parquet" ]; then
    echo "== $run already predicted, skipping"; continue
  fi
  echo "== training $run ($CONFIG_DIR)"
  newsret train --config "$CONFIG_DIR/${run}.yaml" 2>&1 | tee "outputs/logs/${run}_train.log"
  newsret predict --config "$CONFIG_DIR/${run}.yaml" $PREDICT_ARGS 2>&1 | tee "outputs/logs/${run}_predict.log"
done

if [ "$FINBERT" = "1" ] && [ ! -f outputs/predictions/sentiment_finbert_test.parquet ]; then
  newsret sentiment --config configs/data.yaml --method finbert 2>&1 | tee outputs/logs/finbert.log
fi
echo "Done. Copy outputs/predictions/ back and run: newsret evaluate --config configs/data.yaml"
