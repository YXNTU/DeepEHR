#!/usr/bin/env bash
# Exports full original 0-48h embeddings (no augmentation; no GMM Head).
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_NAME="${DeepEHR_RUN_NAME:-foundation_forecasting}"
RUN_DIR="${PROJECT_DIR}/runs/${RUN_NAME}"
DATASET_DIR="${PROJECT_DIR}/dataset"
EXPORT_BATCH_SIZE="${EXPORT_BATCH_SIZE:-16}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ -n "${DeepEHR_PYTHON:-}" ]]; then
  PYTHON_BIN="$DeepEHR_PYTHON"
elif [[ -x "${HOME}/miniforge3/envs/DeepEHR/bin/python" ]]; then
  PYTHON_BIN="${HOME}/miniforge3/envs/DeepEHR/bin/python"
else
  PYTHON_BIN="$(command -v python)"
fi
[[ -f "${RUN_DIR}/checkpoint_last.pt" ]] || { echo "[ERROR] Missing checkpoint: ${RUN_DIR}" >&2;exit 1; }
[[ "${EXPORT_BATCH_SIZE}" =~ ^[0-9]+$ ]] && (( EXPORT_BATCH_SIZE>0 )) || {
  echo '[ERROR] EXPORT_BATCH_SIZE must be positive integer' >&2;exit 1;
}
for pidpath in "${RUN_DIR}/pretrain.pid" "${RUN_DIR}/export.pid"; do
  if [[ -f "$pidpath" ]]; then
    pid="$(cat "$pidpath")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "[ERROR] Another train/export worker active PID=$pid" >&2;exit 1;
    fi
  fi
done
"${PYTHON_BIN}" - "${RUN_DIR}/checkpoint_last.pt" "${ALLOW_EARLY_EXPORT:-0}" <<'PY'
import sys,torch
state=torch.load(sys.argv[1],map_location='cpu',weights_only=False)
if state.get('method')!='continuous_time_gmm':
    raise SystemExit('[ERROR] Checkpoint is not forecasting model.')
epoch=int(state.get('epoch',0));planned=state.get('lr_config',{}).get('planned_epochs')
print('[CHECK] Epoch',epoch,'of',planned,'(None if constant LR)')
if planned and epoch<int(planned) and sys.argv[2]!='1':
    raise SystemExit(f'[ERROR] Intermediate {epoch}/{planned} checkpoint. '
                     'Set ALLOW_EARLY_EXPORT=1 for pilot embeddings.')
PY
PID_FILE="${RUN_DIR}/export.pid"
EXIT_FILE="${RUN_DIR}/export.exitcode"
LOG_FILE="${RUN_DIR}/export_console.log"
CMD=("${PYTHON_BIN}" -u train.py --dataset-dir "${DATASET_DIR}"
     --output-dir "${RUN_DIR}" --device cuda --export-only
     --export-format npy --export-splits both
     --export-batch-size "${EXPORT_BATCH_SIZE}" --num-workers 0)
rm -f -- "$EXIT_FILE"
export DeepEHR_WORKER_EXIT_FILE="$EXIT_FILE"
nohup bash -c '
  cd -- "$1" || exit 99;shift
  printf "[EXPORT START] %s\n" "$(date -Is)"
  "$@"
  code=$?
  printf "%s\n" "$code" > "$DeepEHR_WORKER_EXIT_FILE"
  printf "[EXPORT END] %s exit_code=%s\n" "$(date -Is)" "$code"
  exit "$code"
' bash "${PROJECT_DIR}" "${CMD[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
worker_pid=$!
printf '%s\n' "$worker_pid" > "$PID_FILE"
echo "[STARTED] export PID=$worker_pid"
echo "[LOG] $LOG_FILE"
echo "[OUTPUT] ${RUN_DIR}/embeddings"
