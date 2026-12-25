#!/usr/bin/env bash
# Download FNSPID (with automatic resume/retry on dropped connections) and build the dataset.
#   NEWSRET=.venv/Scripts/newsret.exe bash scripts/build_real_data.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NR="${NEWSRET:-newsret}"
CFG="${CFG:-configs/data.yaml}"
export PYTHONUNBUFFERED=1 HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}"

for attempt in $(seq 1 50); do
  if $NR download --config "$CFG"; then echo "STEP_DOWNLOAD_OK"; break; fi
  echo "download attempt $attempt failed; retrying in 10 s (partial files are resumed)"
  sleep 10
  [ "$attempt" = 50 ] && { echo "STEP_DOWNLOAD_FAILED"; exit 1; }
done
$NR prepare-prices --config "$CFG" && echo "STEP_PRICES_OK" || { echo "STEP_PRICES_FAILED"; exit 1; }
$NR prepare-news --config "$CFG" && echo "STEP_NEWS_OK" || { echo "STEP_NEWS_FAILED"; exit 1; }
$NR build --config "$CFG" && echo "STEP_BUILD_OK" || { echo "STEP_BUILD_FAILED"; exit 1; }
