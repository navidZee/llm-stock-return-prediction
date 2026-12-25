#!/usr/bin/env bash
# Wait for the remote run to finish, copy results back, destroy the instance, evaluate locally.
#   INSTANCE=12345 bash scripts/vast_finish.sh
set -uo pipefail
cd "$(dirname "$0")/.."
: "${INSTANCE:?set INSTANCE}"
REMOTE_DIR="${REMOTE_DIR:-/root/newsret}"
NR="${NEWSRET:-.venv/Scripts/newsret.exe}"

url=$(vastai ssh-url "$INSTANCE"); hostport=${url#ssh://}; host=${hostport%:*}; port=${hostport##*:}
SSH=(ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 -o ServerAliveInterval=30 -p "$port" "$host")
SCP=(scp -o StrictHostKeyChecking=no -o ConnectTimeout=20 -P "$port")

stopped=0
while true; do
  status=$("${SSH[@]}" "cd $REMOTE_DIR && if grep -q '^Done\.' run.log; then echo DONE; elif pgrep -f '[r]un_all_gpu' >/dev/null; then echo RUNNING; else echo STOPPED; fi" 2>/dev/null | tail -1)
  echo "$(date +%H:%M) remote=$status"
  [ "$status" = "DONE" ] && break
  # a crashed run gets a 15-minute grace period (time to fix and restart) before we give up
  if [ "$status" = "STOPPED" ]; then stopped=$((stopped + 1)); else stopped=0; fi
  [ "$stopped" -ge 3 ] && break
  sleep 300
done

mkdir -p outputs/predictions outputs/cloud
for attempt in 1 2 3 4 5; do
  "${SCP[@]}" -r "$host:$REMOTE_DIR/outputs/predictions/." outputs/predictions/ \
    && "${SCP[@]}" -r "$host:$REMOTE_DIR/outputs/logs" "$host:$REMOTE_DIR/run.log" outputs/cloud/ && break
  echo "copy attempt $attempt failed"; sleep 20
done
for run in deberta_bottleneck deberta_aggregated mistral_bottleneck mistral_aggregated llama_bottleneck llama_aggregated; do
  "${SCP[@]}" "$host:$REMOTE_DIR/outputs/$run/history.csv" "outputs/cloud/${run}_history.csv" 2>/dev/null
  # best LoRA adapter + head (a few MB) -- needed to reuse or analyse the model after the instance is gone
  mkdir -p "outputs/$run"
  "${SCP[@]}" -r "$host:$REMOTE_DIR/outputs/$run/best" "outputs/$run/" 2>/dev/null
done
ls -la outputs/predictions
echo "remote status was: $status"
vastai destroy instance "$INSTANCE" -y 2>&1 | tail -1
echo "DESTROYED $INSTANCE"
PYTHONIOENCODING=utf-8 "$NR" evaluate --config configs/data.yaml 2>&1 | tail -15
echo "FINISHED"
