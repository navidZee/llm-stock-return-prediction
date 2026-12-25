#!/usr/bin/env bash
# On the GPU machine: start the budget plan detached from the SSH session.
cd "$(dirname "$0")/.."
export HF_HUB_ENABLE_HF_TRANSFER=1 PYTHONUNBUFFERED=1
export CONFIG_DIR=configs/budget
export RUNS="${RUNS:-deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated}"
export PREDICT_ARGS="--split test --rebalance-only" FINBERT=0
setsid nohup bash scripts/run_all_gpu.sh > run.log 2>&1 < /dev/null &
echo "started pid $!"
