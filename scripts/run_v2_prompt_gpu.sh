#!/usr/bin/env bash
# Run V2 prompt-based LoRA (starts from V0_Mistral_ZeroShot head) on a rented GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p outputs/logs

RUN=v2_mistral_prompt_lora
echo "== training $RUN (configs/v2/${RUN}.yaml)"
newsret train --config "configs/v2/${RUN}.yaml" 2>&1 | tee "outputs/logs/${RUN}_train.log"
newsret predict --config "configs/v2/${RUN}.yaml" --split test --rebalance-only \
  2>&1 | tee "outputs/logs/${RUN}_predict.log"
echo "Done."
