#!/usr/bin/env bash
# Dynamic future forecasting SSL pretraining. Reuses original model.py unchanged.
# Example: RUN_EPOCHS=2 CUDA_VISIBLE_DEVICES=0 bash start_pretrain.sh
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
RUN_NAME="${DeepEHR_RUN_NAME:-foundation_forecasting}"
RUN_DIR="${PROJECT_DIR}/runs/${RUN_NAME}"
DATASET_DIR="${PROJECT_DIR}/dataset"
BATCH_SIZE="${BATCH_SIZE:-64}"
GROUPS_PER_BATCH="${GROUPS_PER_BATCH:-384}"
RUN_EPOCHS="${RUN_EPOCHS:-1}"  # Pilot-safe: one epoch per invocation by default.
EPOCHS="${EPOCHS:-100}"        # Planned TOTAL must stay fixed for cosine resume.
MAX_SHARDS="${MAX_SHARDS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
MAX_STEPS="${MAX_STEPS:-0}"
VAL_FRACTION="${VAL_FRACTION:-0.02}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-1024}"
PRETRAIN_SPLIT="${PRETRAIN_SPLIT:-train}"
QUERIES_PER_STAY="${QUERIES_PER_STAY:-24}"
TYPES_PER_STAY="${TYPES_PER_STAY:-8}"
PROGRESS_LOG_PATIENTS="${PROGRESS_LOG_PATIENTS:-190000}"
NUM_WORKERS="${NUM_WORKERS:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ -n "${DeepEHR_PYTHON:-}" ]]; then
  PYTHON_BIN="${DeepEHR_PYTHON}"
elif [[ -x "${HOME}/miniforge3/envs/DeepEHR/bin/python" ]]; then
  PYTHON_BIN="${HOME}/miniforge3/envs/DeepEHR/bin/python"
else
  PYTHON_BIN="$(command -v python)"
fi
for file in train.py model.py data.py forecasting.py embedding_export.py; do
  [[ -f "${PROJECT_DIR}/${file}" ]] || { echo "[ERROR] Missing $file" >&2; exit 1; }
done
[[ -d "${DATASET_DIR}/data" && -f "${DATASET_DIR}/type_embeddings.npy" && -f "${DATASET_DIR}/event_types.csv" ]] || {
  echo "[ERROR] Missing data/ or event_types.csv or type_embeddings.npy under ${DATASET_DIR}" >&2; exit 1;
}
for pair in "BATCH_SIZE:$BATCH_SIZE" "GROUPS_PER_BATCH:$GROUPS_PER_BATCH" \
            "EPOCHS:$EPOCHS" "NUM_WORKERS:$NUM_WORKERS" \
            "RUN_EPOCHS:$RUN_EPOCHS" "MAX_SHARDS:$MAX_SHARDS" \
            "MAX_SAMPLES:$MAX_SAMPLES" "MAX_STEPS:$MAX_STEPS" \
            "VAL_MAX_SAMPLES:$VAL_MAX_SAMPLES" "QUERIES_PER_STAY:$QUERIES_PER_STAY" \
            "TYPES_PER_STAY:$TYPES_PER_STAY" "PROGRESS_LOG_PATIENTS:$PROGRESS_LOG_PATIENTS"; do
  key="${pair%%:*}";value="${pair#*:}"
  [[ "$value" =~ ^[0-9]+$ ]] || { echo "[ERROR] $key must be a nonnegative integer" >&2;exit 1; }
done
(( BATCH_SIZE>=1 && GROUPS_PER_BATCH>=1 && EPOCHS>=1 && QUERIES_PER_STAY>=1 && TYPES_PER_STAY>=1 )) || {
  echo '[ERROR] Batch/group/epochs/query/type constraints violated' >&2;exit 1;
}
mkdir -p -- "${RUN_DIR}"
PID_FILE="${RUN_DIR}/pretrain.pid"
EXIT_FILE="${RUN_DIR}/pretrain.exitcode"
LOG_FILE="${RUN_DIR}/pretrain_console.log"
for pidpath in "${RUN_DIR}/pretrain.pid" "${RUN_DIR}/export.pid"; do
  if [[ -f "$pidpath" ]]; then
    other="$(cat "$pidpath")"
    if [[ "$other" =~ ^[0-9]+$ ]] && kill -0 "$other" 2>/dev/null; then
      echo "[ERROR] Worker still running PID=$other ($pidpath)" >&2;exit 1
    fi
  fi
done

CMD=("${PYTHON_BIN}" -u train.py
  --dataset-dir "${DATASET_DIR}"
  --output-dir "${RUN_DIR}"
  --device cuda
  --epochs "${EPOCHS}"
  --run-epochs "${RUN_EPOCHS}"
  --batch-size "${BATCH_SIZE}"
  --groups-per-batch "${GROUPS_PER_BATCH}"
  --num-workers "${NUM_WORKERS}"
  --max-shards "${MAX_SHARDS}"
  --max-samples "${MAX_SAMPLES}"
  --max-steps-per-epoch "${MAX_STEPS}"
  --val-fraction "${VAL_FRACTION}"
  --val-max-samples "${VAL_MAX_SAMPLES}"
  --pretrain-split "${PRETRAIN_SPLIT}"
  --queries-per-stay "${QUERIES_PER_STAY}"
  --types-per-stay "${TYPES_PER_STAY}"
  --amp
  --lr 0.0001
  --weight-decay 0.0001
  --grad-clip 1.0
  --lr-schedule cosine
  --lr-warmup-epochs 5
  --min-lr-ratio 0.1
  --d-model 192
  --patient-dim 768
  --var-within-queries 4 --var-across-queries 4
  --patch-within-queries 4 --patch-across-queries 4
  --var-within-layers 3 --var-across-layers 3
  --patch-within-layers 3 --patch-across-layers 3
  --log-every 0
  --progress-log-patients "${PROGRESS_LOG_PATIENTS}"
)
if [[ "${ALLOW_DATA_LIMITS_CHANGE:-0}" == 1 ]]; then
  CMD+=(--allow-data-limits-change)
fi
if [[ "${EVAL_BEFORE:-1}" == 1 ]]; then
  CMD+=(--eval-before-training)
fi
if [[ "${FRESH:-0}" == 1 ]]; then
  CMD+=(--fresh)
fi
rm -f -- "${EXIT_FILE}"
export DeepEHR_WORKER_EXIT_FILE="${EXIT_FILE}"
nohup bash -c '
  cd -- "$1" || exit 99;shift
  printf "[WORKER START] %s\n" "$(date -Is)"
  "$@"
  code=$?
  printf "%s\n" "$code" > "$DeepEHR_WORKER_EXIT_FILE"
  printf "[WORKER END] %s exit_code=%s\n" "$(date -Is)" "$code"
  exit "$code"
' bash "${PROJECT_DIR}" "${CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
worker_pid=$!
printf '%s\n' "$worker_pid" > "$PID_FILE"
echo "[STARTED] training PID=${worker_pid}"
echo "[CONFIG] run=${RUN_NAME} epochs=${EPOCHS} next=${RUN_EPOCHS} batch=${BATCH_SIZE} groups_per_batch=${GROUPS_PER_BATCH}"
echo "[DATA] shards=${MAX_SHARDS} max_samples=${MAX_SAMPLES} max_steps=${MAX_STEPS} scope=${PRETRAIN_SPLIT} val=${VAL_FRACTION}"
echo "[LOG] ${LOG_FILE}"
echo "[TIP] tail -f '${LOG_FILE}'"
