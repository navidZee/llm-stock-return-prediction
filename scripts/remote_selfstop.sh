#!/usr/bin/env bash
# Runs ON the Vast instance. Stops (not destroys) the instance once the training run has ended
# and a grace period has passed, or after a hard time cap -- so GPU billing ends even if the
# local watchdog/finisher on the user's PC is asleep. Results stay on the stopped instance's disk.
# Uses the instance-scoped key Vast injects into the container (CONTAINER_API_KEY).
#   setsid nohup bash scripts/remote_selfstop.sh > selfstop.log 2>&1 < /dev/null &
GRACE_MIN="${GRACE_MIN:-30}"
MAX_HOURS="${MAX_HOURS:-8.5}"
eval "$(tr '\0' '\n' < /proc/1/environ | grep -E '^(CONTAINER_ID|CONTAINER_API_KEY)=' | sed 's/^/export /')"
start=$(date +%s)
cap=$(( start + ${MAX_HOURS%.*} * 3600 + 1800 ))
while pgrep -f '[r]un_all_gpu' >/dev/null && [ "$(date +%s)" -lt "$cap" ]; do sleep 60; done
echo "$(date) run ended or time cap reached; grace ${GRACE_MIN} min before stopping"
sleep $(( GRACE_MIN * 60 ))
echo "$(date) stopping instance $CONTAINER_ID"
vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
