#!/usr/bin/env bash
# End-to-end CPU smoke test on synthetic data (no downloads except two small HF models).
set -euo pipefail
cd "$(dirname "$0")/.."
NR="${NEWSRET:-newsret}"

$NR synth --config configs/smoke.yaml
for cfg in configs/smoke.yaml configs/smoke_decoder.yaml; do
  $NR train --config "$cfg"
  $NR predict --config "$cfg" --split test
done
$NR sentiment --config configs/smoke.yaml --method finvader
$NR evaluate --config configs/smoke.yaml --min-stocks 10
echo "Results in outputs/smoke/results"
