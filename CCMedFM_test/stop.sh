#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID="$HERE/run/ccmedfm_downstream.pid"
if [[ ! -f "$PID" ]];then echo 'No downstream PID file';exit 0;fi
pid="$(cat "$PID")"
if kill -0 "$pid" 2>/dev/null;then
   cmd="$(ps -p "$pid" -o args= || true)"
   if [[ "$cmd" != *run_all.sh* ]];then
      echo "PID $pid is not run_all.sh; refusing to stop";exit 1
   fi
   kill -TERM -- "-$pid" || kill "$pid"
   echo "Stop signal sent to run group $pid (progress saved after each epoch)."
else
   echo "PID $pid has already stopped"
fi
