# DeepEHR downstream evaluation


## 1. What does this folder do?

The evaluation pipeline reads an existing 768-dimensional representation for each ICU stay and learns a separate shallow prediction head for each supported clinical task. It does not fine-tune the pretrained DeepEHR encoder or reread raw ICU event trajectories. By default, the head is a two-layer MLP; a linear head is also supported.

| CLI task | HarmoICU label file | Learning problem | Reported primary metric |
|---|---|---|---|
| `mortality` | `mortality.csv` | Binary classification | AUROC |
| `los` | `los_6class.csv` | Six-class ICU length-of-stay classification | Linearly weighted Cohen's kappa |
| `readmission` | `icu_readmission_5class.csv` | Five-class ICU readmission classification | Macro one-vs-rest AUROC |
| `phenotyping` | `phenotyping.csv` | 42 separate binary disease labels | Macro AUROC |
| `procedure` | `procedure_after48.csv` | Multi-label future procedure prediction | Macro AUROC |
| `medication` | `medication_after48.csv` | Multi-label future medication-order prediction | Macro AUROC |


## 2. File-by-file guide

| File | Purpose | Keep? |
|---|---|---|
| `run_downstream.py` | Main command-line entry point: trains and scores one or more tasks | **Required** |
| `common.py` | Loads dataset registry, labels, train/test membership, validation split | **Required** |
| `embeddings.py` | Reads exported embedding matrices and joins by `SAMPLE_ID` | **Required** |
| `evaluation.py` | Records failed predictions and implements the explicit failure-penalty policy | **Required** |
| `metrics.py` | Computes scores, exports predictions, per-label reports | **Required** |
| `check_outputs.py` | Verifies result artifacts after training | Recommended |
| `test_synthetic.py` | Local six-task synthetic integration test (no patient data) | Recommended |
| `run_all.sh` | Convenience launcher for all six tasks | Optional; used by `start.sh` |
| `start.sh` | Starts `run_all.sh` detached with a PID and log file | Optional; requires `run_all.sh` |
| `stop.sh` | Stops a detached run started by `start.sh` | Optional |


## 3. Expected repository and data layout

```text
DeepEHR/
├── HarmoICU/
│   └── dataset/
│       ├── train_test.csv
│       └── LABEL/
│           ├── mortality.csv
│           ├── los_6class.csv
│           ├── icu_readmission_5class.csv
│           ├── phenotyping.csv
│           ├── procedure_after48.csv
│           └── medication_after48.csv
├── DeepEHR/
│   └── runs/
│       └── foundation_forecasting/
│           └── embeddings/
│               ├── manifest.json
│               ├── train_embeddings.npy
│               ├── test_embeddings.npy
│               ├── train_index.parquet
│               └── test_index.parquet
└── DeepEHR_test/
    ├── README.md
    ├── requirements.txt
    ├── run_downstream.py
    ├── common.py
    ├── embeddings.py
    ├── evaluation.py
    ├── metrics.py
    ├── check_outputs.py
    ├── test_synthetic.py
    ├── run_all.sh
    ├── start.sh
    └── stop.sh
```


### 3.1 Dataset requirements

`HarmoICU/dataset/train_test.csv` must contain at least `SAMPLE_ID`, `PARTITION` (`TRAIN` or `TEST`), and `SOURCE_DB`. Each of the six listed label files must exist under `dataset/LABEL/`. The label table must contain `SAMPLE_ID`; single-target tasks use `LABEL` and multi-label tasks use additional per-label columns.  See [HarmoICU](../HarmoICU/README.md) for complete data construction and access rules.

### 3.2 Exported embedding requirements

The program requires both train and test exports:

- `train_embeddings.npy`, `test_embeddings.npy`: NumPy matrices with dtype `float32` and shape `(number_of_stays, 768)`.
- `train_index.parquet`, `test_index.parquet`: `sample_id`, `split`, `source_db`, `row_index` columns.
- `manifest.json`: metadata including `format`, `embedding_dim`, `num_samples`, and per-split `num_samples`.

## 4. Install the environment

## 5. Run the synthetic test first

```bash
python test_synthetic.py
```

Expected final line:

```text
ALL SYNTHETIC TASKS PASSED
```

## 6. Verify the real dataset without training

```bash
python run_downstream.py \
  --dataset-dir ../HarmoICU/dataset \
  --embedding-dir ../DeepEHR/runs/foundation_forecasting/embeddings \
  --check-only
```

This validates the embedding export, label tables, official TRAIN/TEST split, and derived TRAIN/validation/test counts for the six tasks. Look for:

```text
[CHECK OK] Embedding files / indices / label tasks / split verified; no training performed.
```

## 7. Train and evaluate

### 7.1 Run a single task (recommended first)

```bash
python run_downstream.py \
  --dataset-dir ../HarmoICU/dataset \
  --embedding-dir ../DeepEHR/runs/foundation_forecasting/embeddings \
  --result-dir result \
  --model-name DeepEHR \
  --tasks mortality \
  --head mlp \
  --device auto \
  --epochs 20 \
  --patience 2 \
  --batch-size 256 \
  --seed 42
```

### 7.2 Run all six supported tasks

```bash
python run_downstream.py \
  --dataset-dir ../HarmoICU/dataset \
  --embedding-dir ../DeepEHR/runs/foundation_forecasting/embeddings \
  --result-dir result \
  --model-name DeepEHR \
  --tasks all
```

`--tasks all` expands to precisely these six tasks: `mortality`, `los`, `readmission`, `phenotyping`, `procedure`, `medication`.

### 7.3 Run selected tasks

```bash
python run_downstream.py --tasks mortality los phenotyping
```

### 7.4 Compare MLP and linear heads

```bash
python run_downstream.py --head mlp --model-name DeepEHR_mlp --tasks all
python run_downstream.py --head linear --model-name DeepEHR_linear --tasks all
```

## 8. What are the default training settings?

| Parameter | Default | Meaning |
|---|---|---|
| `--head` | `mlp` | LayerNorm → Linear(768→256) → GELU → Dropout → Linear; or `linear` |
| `--hidden` | `256` | MLP hidden width |
| `--dropout` | `0.2` | MLP dropout |
| `--epochs` | `20` | Maximum number of training epochs per task |
| `--patience` | `2` | Early stopping based on validation loss |
| `--batch-size` | `256` | Supervised head batch size |
| `--lr` | `0.001` | AdamW learning rate |
| `--weight-decay` | `0.0001` | AdamW weight decay |
| `--seed` | `42` | Random seed |
| `--val-fraction` | `0.1` | Fraction of official TRAIN used for validation |
| `--device` | `auto` | CUDA if available, otherwise CPU |



## 9. Relationship to the rest of DeepEHR

- [`HarmoICU/`](../HarmoICU/README.md) constructs the standardized input events and clinical labels.
- [`DeepEHR/`](../DeepEHR/README.md) creates and exports pretrained patient representations.
- **`DeepEHR_test/` (this folder)** loads those frozen representations and trains/evaluates supervised heads.
