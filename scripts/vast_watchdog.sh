#!/usr/bin/env bash
# Budget guard for a Vast.ai instance: when the account credit falls below MIN_CREDIT or
# MAX_HOURS have passed, copy outputs back (best effort) and destroy the instance.
#   INSTANCE=12345 MIN_CREDIT=0.6 MAX_HOURS=8.5 bash scripts/vast_watchdog.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${INSTANCE:?set INSTANCE}"
MIN_CREDIT="${MIN_CREDIT:-0.6}"
MAX_HOURS="${MAX_HOURS:-8.5}"
REMOTE_DIR="${REMOTE_DIR:-/root/newsret}"
PY="${PY:-py -3.12}"
start=$(date +%s)
deadline=$(( start + $($PY -c "print(int($MAX_HOURS * 3600))") ))

fetch_outputs() {
  url=$(vastai ssh-url "$INSTANCE" 2>/dev/null) || return 1
  hostport=${url#ssh://}; host=${hostport%:*}; port=${hostport##*:}
  mkdir -p outputs/cloud
  scp -o StrictHostKeyChecking=no -o ConnectTimeout=20 -P "$port" -r \
    "$host:$REMOTE_DIR/outputs/predictions" "$host:$REMOTE_DIR/outputs/logs" outputs/cloud/ 2>&1 | tail -2
  # per run: training curve (renamed <run>_history.csv so runs don't overwrite each other)
  # and the best LoRA adapter + head (small) so trained models survive the instance
  for run in $(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -p "$port" "$host" \
                 "cd $REMOTE_DIR/outputs && ls -d */history.csv 2>/dev/null | xargs -r -n1 dirname"); do
    scp -o StrictHostKeyChecking=no -o ConnectTimeout=20 -P "$port" \
      "$host:$REMOTE_DIR/outputs/$run/history.csv" "outputs/cloud/${run}_history.csv" 2>/dev/null
    mkdir -p "outputs/$run"
    scp -o StrictHostKeyChecking=no -o ConnectTimeout=20 -P "$port" -r \
      "$host:$REMOTE_DIR/outputs/$run/best" "outputs/$run/" 2>/dev/null
  done
}

while true; do
  credit=$(vastai show user --raw 2>/dev/null | $PY -c "import sys,json; print(json.load(sys.stdin)['credit'])" 2>/dev/null)
  now=$(date +%s)
  state=$(vastai show instance "$INSTANCE" --raw 2>/dev/null | $PY -c "import sys,json; print(json.load(sys.stdin).get('actual_status'))" 2>/dev/null)
  echo "$(date +%H:%M) credit=${credit:-?} state=${state:-?} elapsed_h=$(( (now - start) / 3600 ))"
  if [ -z "$state" ] || [ "$state" = "None" ]; then
    # instance gone (destroyed elsewhere) -> nothing left to guard
    alive=$(vastai show instances --raw 2>/dev/null | $PY -c "import sys,json; print(int(any(i['id'] == $INSTANCE for i in json.load(sys.stdin))))" 2>/dev/null)
    if [ "$alive" = "0" ]; then echo "instance gone; watchdog exit"; exit 0; fi
  fi
  low=$($PY -c "print(1 if '${credit:-}' and float('${credit:-0}') < $MIN_CREDIT else 0)" 2>/dev/null)
  if [ "$low" = "1" ] || [ "$now" -ge "$deadline" ]; then
    echo "WATCHDOG: limit reached (credit=$credit, deadline=$([ "$now" -ge "$deadline" ] && echo yes || echo no)); fetching outputs and destroying"
    fetch_outputs
    vastai destroy instance "$INSTANCE" -y 2>&1 | tail -1 || vastai destroy instance "$INSTANCE" 2>&1 | tail -1
    exit 0
  fi
  sleep 300
done
