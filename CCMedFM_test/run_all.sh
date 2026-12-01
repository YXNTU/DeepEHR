#!/usr/bin/env bash
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${THREADS:-8}"
export OPENBLAS_NUM_THREADS="${THREADS:-8}"
export MKL_NUM_THREADS="${THREADS:-8}"
read -r -a TASK_ARGS <<< "${TASKS:-mortality los readmission phenotyping procedure medication}"
CMD=(python -u run_downstream.py --dataset-dir "${DATASET_DIR:-$HERE/../HarmoICU/dataset}" \
     --embedding-dir "${EMBEDDING_DIR:-$HERE/../CCMedFM/runs/foundation_forecasting/embeddings}" \
     --result-dir "${RESULT_DIR:-$HERE/result}" --model-name "${MODEL_NAME:-ccmedfm}" \
     --head "${HEAD:-mlp}" --device "${DEVICE:-auto}" \
     --batch-size "${BATCH_SIZE:-256}" --epochs "${EPOCHS:-20}" \
     --patience "${PATIENCE:-2}" --lr "${LR:-0.001}" \
     --weight-decay "${WEIGHT_DECAY:-0.0001}" --seed "${SEED:-42}" \
     --tasks "${TASK_ARGS[@]}")
if [[ "${MAX_TRAIN_SAMPLES:-0}" != "0" ]]; then
   CMD+=(--max-train-samples "$MAX_TRAIN_SAMPLES")
fi
if [[ "${FORCE:-0}" == "1" ]]; then CMD+=(--force); fi
printf '[CONFIG]';printf ' %q' "${CMD[@]}";printf '\n'
"${CMD[@]}"
python -u check_outputs.py --result-dir "${RESULT_DIR:-$HERE/result}" \
     --model-name "${MODEL_NAME:-ccmedfm}" --tasks "${TASK_ARGS[@]}"
echo '[DONE] CCMedFM downstream training and checks complete.'
