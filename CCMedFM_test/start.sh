#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$HERE/logs" "$HERE/run"
PID="$HERE/run/ccmedfm_downstream.pid"
if [[ -f "$PID" ]]; then
  old="$(cat "$PID")"
  if kill -0 "$old" 2>/dev/null; then
    echo "Already running PID=$old";exit 1
  fi
fi
stamp="$(date +%Y%m%d_%H%M%S)"
log="$HERE/logs/downstream_${stamp}.log"
ln -sfn "$(basename "$log")" "$HERE/logs/latest.log"
nohup setsid bash "$HERE/run_all.sh" "$@" > "$log" 2>&1 < /dev/null &
pid=$!
echo "$pid" > "$PID"
echo "Started CCMedFM downstream training PID=$pid"
echo "Log: tail -f '$HERE/logs/latest.log'"
