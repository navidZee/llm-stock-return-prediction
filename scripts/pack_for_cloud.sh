#!/usr/bin/env bash
# Bundle code + processed data for the GPU machine (raw data stays local).
#   bash scripts/pack_for_cloud.sh   -> outputs/cloud_bundle.tgz
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs
tar czf outputs/cloud_bundle.tgz src configs scripts pyproject.toml requirements-gpu.txt README.md \
  data/processed/train.parquet data/processed/val.parquet data/processed/test.parquet \
  data/processed/universe.parquet data/processed/stats.json
ls -la outputs/cloud_bundle.tgz
