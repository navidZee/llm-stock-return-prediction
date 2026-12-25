#!/usr/bin/env bash
# Run V0 (no fine-tuning baselines) and V2 (improved fine-tuning) on a rented GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs

if [ ! -f "outputs/predictions/v0_mistral_zeroshot_test.parquet" ]; then
  echo "== V0 zero-shot: v0_mistral_zeroshot"
  newsret zeroshot --config configs/v2/v0_mistral_zeroshot.yaml --split test --rebalance-only \
    2>&1 | tee outputs/logs/v0_mistral_zeroshot.log
else
  echo "== v0_mistral_zeroshot already predicted, skipping"
fi

for run in v0_mistral_probe v2_deberta_aggregated v2_mistral_aggregated; do
  if [ -f "outputs/predictions/${run}_test.parquet" ] && [ -d "outputs/${run}/best" ]; then
    echo "== $run already done, skipping"
    continue
  fi
  echo "== training $run (configs/v2)"
  newsret train --config "configs/v2/${run}.yaml" 2>&1 | tee "outputs/logs/${run}_train.log"
  newsret predict --config "configs/v2/${run}.yaml" --split test --rebalance-only \
    2>&1 | tee "outputs/logs/${run}_predict.log"
done

echo "Done."
