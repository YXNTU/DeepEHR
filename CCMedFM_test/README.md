# CCMedFM downstream evaluation

> Reproducible downstream evaluation of **frozen CCMedFM patient embeddings** using task-specific supervised prediction heads. This folder is part of the [LICFM](../README.md) project.

This is a step-by-step guide for readers who have never used the project before. Commands below assume a Linux shell (`bash`) and the repository layout shown below. They do **not** regenerate patient embeddings: the model must first be pretrained and its embeddings exported using [`../CCMedFM/`](../CCMedFM/README.md).

## 1. What does this folder do?

The evaluation pipeline reads an existing **768-dimensional representation for each ICU stay** and learns a separate shallow prediction head for each supported clinical task. It does not fine-tune the pretrained CCMedFM encoder or reread raw ICU event trajectories. By default, the head is a two-layer MLP; a linear head is also supported.

**Six tasks are implemented in the code provided here:**

| CLI task | HarmoICU label file | Learning problem | Reported primary metric |
|---|---|---|---|
| `mortality` | `mortality.csv` | Binary classification | AUROC |
| `los` | `los_6class.csv` | Six-class ICU length-of-stay classification | Linearly weighted Cohen's kappa |
| `readmission` | `icu_readmission_5class.csv` | Five-class ICU readmission classification | Macro one-vs-rest AUROC |
| `phenotyping` | `phenotyping.csv` | 42 separate binary disease labels | Macro AUROC |
| `procedure` | `procedure_after48.csv` | Multi-label future procedure prediction | Macro AUROC |
| `medication` | `medication_after48.csv` | Multi-label future medication-order prediction | Macro AUROC |

**Not implemented in this folder:** observation imputation and future observation forecasting downstream evaluations. Although HarmoICU contains label files for them, this evaluation program does not read those targets. Do not describe the six-task command as an eight-task evaluation.

The medication target concerns **future newly ordered medication classes**, not retrospective medication administration recorded as an input feature. Procedure and medication evaluation are subject to the coverage and eligibility rules used to generate the HarmoICU labels.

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

All ten source files are retained because they are small and have identifiable roles. There are no duplicate model implementations or obvious historical versions in the supplied archive.

## 3. Expected repository and data layout

```text
LICFM/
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
├── CCMedFM/
│   └── runs/
│       └── foundation_forecasting/
│           └── embeddings/
│               ├── manifest.json
│               ├── train_embeddings.npy
│               ├── test_embeddings.npy
│               ├── train_index.parquet
│               └── test_index.parquet
└── CCMedFM_test/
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

The paths above are the **default locations**, not mandatory locations. You can point the CLI to another dataset, embedding, or result directory using flags.

### 3.1 Dataset requirements

`HarmoICU/dataset/train_test.csv` must contain at least `SAMPLE_ID`, `PARTITION` (`TRAIN` or `TEST`), and `SOURCE_DB`. Each of the six listed label files must exist under `dataset/LABEL/`. The label table must contain `SAMPLE_ID`; single-target tasks use `LABEL` and multi-label tasks use additional per-label columns. Missing multilabel targets are masked. See [HarmoICU](../HarmoICU/README.md) for complete data construction and access rules.

### 3.2 Exported embedding requirements

The program requires **both** train and test exports, NumPy format (`npy` or `both` in `manifest.json`), and embedding dimension **768**:

- `train_embeddings.npy`, `test_embeddings.npy`: NumPy matrices with dtype `float32` and shape `(number_of_stays, 768)`.
- `train_index.parquet`, `test_index.parquet`: `sample_id`, `split`, `source_db`, `row_index` columns.
- `manifest.json`: metadata including `format`, `embedding_dim`, `num_samples`, and per-split `num_samples`.

The pipeline joins by **`SAMPLE_ID` + exported `row_index`**, not by the order of the label CSVs. It checks split membership, source database, duplicate IDs, array sizes, and manifest consistency before training. If you only have a pretrained `.pt` checkpoint, return to `CCMedFM` and export the embeddings first.

## 4. Install the environment

From a terminal in the repository root:

```bash
cd /path/to/LICFM/CCMedFM_test
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install an appropriate CPU or CUDA version of PyTorch for your server following the official PyTorch installation instructions. The requirement list provides the packages imported by these scripts; it does not pin an externally verified CUDA stack.

Check imports:

```bash
python -c "import numpy, pandas, pyarrow, sklearn, torch; print('Dependencies OK; torch=', torch.__version__, 'CUDA=', torch.cuda.is_available())"
```

If using Conda rather than `venv`, activate your existing environment before running the same Python commands.

## 5. Run the synthetic test **first**

```bash
cd /path/to/LICFM/CCMedFM_test
python test_synthetic.py
```

Expected final line:

```text
ALL SYNTHETIC TASKS PASSED
```

This creates a temporary toy dataset and toy 768-dimensional embeddings, executes all six training/evaluation paths on CPU, and cleans up its files. It requires no access to clinical records. **Passing this test does not prove correctness on the full HarmoICU dataset.**

## 6. Verify the real dataset without training

```bash
python run_downstream.py \
  --dataset-dir ../HarmoICU/dataset \
  --embedding-dir ../CCMedFM/runs/foundation_forecasting/embeddings \
  --check-only
```

This validates the embedding export, label tables, official TRAIN/TEST split, and derived TRAIN/validation/test counts for the six tasks. Look for:

```text
[CHECK OK] Embedding files / indices / label tasks / split verified; no training performed.
```

If your export uses another run name or location, replace `--embedding-dir` with its actual path. **Do not proceed if the identifiers or split assignments disagree.**

## 7. Train and evaluate

### 7.1 Run a single task (recommended first)

```bash
python run_downstream.py \
  --dataset-dir ../HarmoICU/dataset \
  --embedding-dir ../CCMedFM/runs/foundation_forecasting/embeddings \
  --result-dir result \
  --model-name ccmedfm \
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
  --embedding-dir ../CCMedFM/runs/foundation_forecasting/embeddings \
  --result-dir result \
  --model-name ccmedfm \
  --tasks all
```

`--tasks all` expands to precisely these six tasks: `mortality`, `los`, `readmission`, `phenotyping`, `procedure`, `medication`.

### 7.3 Run selected tasks

```bash
python run_downstream.py --tasks mortality los phenotyping
```

### 7.4 Compare MLP and linear heads

```bash
python run_downstream.py --head mlp --model-name ccmedfm_mlp --tasks all
python run_downstream.py --head linear --model-name ccmedfm_linear --tasks all
```

Use **different `--model-name` folders** to avoid mixing two experiment configurations. A change of hyperparameters in an incomplete existing training directory may cause a resume-configuration error. See Section 10.

### 7.5 Pilot only (not final paper results)

```bash
python run_downstream.py --tasks mortality --max-train-samples 1000 --model-name pilot_1000
```

`--max-train-samples` limits supervised training rows **after** filtering available train embeddings. Its default `0` uses all eligible TRAIN rows. Do not report pilot results as full-cohort experiments.

## 8. Linux shell launchers

The shell scripts are convenience wrappers and require `bash` on Linux.

### 8.1 Foreground run

```bash
bash run_all.sh
```

The launcher reads optional environment variables such as `DATASET_DIR`, `EMBEDDING_DIR`, `RESULT_DIR`, `MODEL_NAME`, `TASKS`, `HEAD`, `DEVICE`, `EPOCHS`, `BATCH_SIZE`, `PATIENCE`, `LR`, `WEIGHT_DECAY`, `SEED`, `THREADS`, `MAX_TRAIN_SAMPLES`, and `FORCE`.

Example:

```bash
TASKS="mortality phenotyping" DEVICE=cuda MODEL_NAME=ccmedfm_selected bash run_all.sh
```

The launcher calls `check_outputs.py` after the evaluation completes.

### 8.2 Detached server run

```bash
bash start.sh
```

It writes logs to `logs/downstream_YYYYMMDD_HHMMSS.log`, makes `logs/latest.log` point to the latest log, and records the process ID in `run/ccmedfm_downstream.pid`.

Monitor:

```bash
tail -f logs/latest.log
cat run/ccmedfm_downstream.pid
```

Stop this launcher-managed process:

```bash
bash stop.sh
```

`stop.sh` checks the stored process name before attempting termination; avoid editing the PID file by hand. For a foreground run, use normal shell interruption instead.

## 9. What are the default training settings?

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

The validation split is deterministic based on `SAMPLE_ID` and seed, rather than a fresh random sample at each run. The original official `TEST` partition is not used for supervised head training or early stopping. Unknown multilabel targets are masked from loss calculations.

**Important evaluation qualification:** if the CCMedFM encoder was pretrained using all stays, including those assigned to the downstream TEST partition, the encoder training is **transductive (unlabeled pretraining includes test-stay trajectories)**. Supervised head TEST labels are still held out. These are different claims and should be reported separately in the paper.

## 10. Output files, resuming, and overwriting

For each task the program writes to:

```text
CCMedFM_test/result/ccmedfm/<task>/
├── best_model.pt              # Best supervised head based on validation loss
├── training_state.pt          # Last epoch state (model + optimizer + metadata)
├── history.json               # Per-epoch training / validation loss
├── metrics.json               # Primary and supporting test metrics, metadata
├── test_predictions.parquet   # Test probabilities / predictions
├── test_correctness.parquet   # Test correctness information
├── test_failures.csv          # Explicitly recorded failed test rows
└── per_label.csv              # Only when applicable for multi-label tasks
```

Some files are created at different stages and may be absent while a run is still in progress.

**Automatic behavior:**

1. If `metrics.json` and all expected completed outputs exist, the task is skipped (subject to implemented embedding/head checks).
2. If the task is incomplete but a matching `training_state.pt` exists, it resumes at the next epoch.
3. If you intentionally want to delete existing task output and recompute it, pass `--force`. This **deletes selected task directories** under `--result-dir/--model-name`; back up any results you need.
4. When changing substantial hyperparameters or embedding exports, prefer a fresh `--model-name` rather than reusing an existing output path.

Run a post-hoc output validation:

```bash
python check_outputs.py --result-dir result --model-name ccmedfm
```

For a subset:

```bash
python check_outputs.py --result-dir result --model-name ccmedfm --tasks mortality phenotyping
```

Results and prediction tables may contain individual-level derived data. Review data-use agreements before distributing them; do not commit `result/` or exported patient embeddings.

## 11. Understanding the metrics

The primary scores come directly from `metrics.py`:

- **Mortality:** AUROC, plus accuracy using a 0.5 threshold.
- **LOS:** *linearly* weighted Cohen's kappa (not quadratically weighted), plus accuracy and a confusion matrix.
- **Readmission:** macro one-vs-rest AUROC across evaluable classes, plus per-class AUROC and accuracy.
- **Phenotyping:** unweighted macro AUROC over labels with calculable AUROC. Unknown targets are excluded per label.
- **Procedure:** unweighted macro AUROC over evaluable procedure labels.
- **Medication:** unweighted macro AUROC over evaluable medication-order labels.

`metrics.json` stores the reported score and details. The metrics cannot be interpreted independently of the HarmoICU eligibility rules and target definitions.

### Failed test prediction policy

Unlike ordinary metric calculators that might silently drop missing predictions, `evaluation.py` records missing/invalid outputs and **penalizes** them in a separate scoring-only postprocessing step. Those penalty values can depend on the true label; consequently, for flagged failures they **are not valid model probability predictions**. A report includes `n_test_failed`, and the rows appear in `test_failures.csv`. Cite this special policy when comparing results against other systems.

## 12. Troubleshooting

| Problem | What to check |
|---|---|
| `Cannot locate dataset` | Check `--dataset-dir`; `train_test.csv` should be inside that folder. |
| `Embedding folder does not exist` | Export from `../CCMedFM/` first, then point `--embedding-dir` at the directory containing the five files in §3.2. |
| `Expected embedding_dim 768` | The current evaluation loader is fixed to 768-dimensional exported vectors. |
| `Embedding split conflicts with official registry` | The exported embedding index and HarmoICU `PARTITION` assignments must match. Never fix this by reordering label rows. |
| `source_db conflicts with registry` | Ensure the exported indexes and labels were created from the **same** HarmoICU dataset version. |
| `No module named pyarrow` | Install dependencies with `pip install -r requirements.txt`. |
| `no train/test samples` | Check label eligibility, `SAMPLE_ID`s and official split consistency. |
| `Checkpoint settings changed` | Resume with exactly the same settings, or use a new `--model-name`. |
| `Incomplete result` | Inspect the task directory; `--force` intentionally replaces existing results. |
| `CUDA selected but unavailable` | Install the matching CUDA-enabled PyTorch, or run with `--device cpu`. |
| `Permission denied: ./start.sh` | Use `bash start.sh`, or `chmod +x start.sh`. |

## 13. Limitations and reproducibility checklist

Before reporting final results:

- [ ] Verify that `CCMedFM` embeddings were generated from the intended model checkpoint and HarmoICU version.
- [ ] Verify the correct stay-level TRAIN/TEST split and audit possible patient-level overlap across stays.
- [ ] Run `python test_synthetic.py` and the real-data `--check-only` step.
- [ ] Confirm that all six tasks are valid and that no expected task label files are missing.
- [ ] Run the full cohort (`--max-train-samples 0`); preserve the experiment's configuration and logs.
- [ ] Check `n_test_failed`, missing embedding counts, and all output artifacts.
- [ ] Report supervised-head hyperparameters, the encoder's pretraining data policy, and task-specific metrics.
- [ ] Do not publish private patient records, patient-level prediction files, or restricted derived data without permission.

## 14. Relationship to the rest of LICFM

- [`HarmoICU/`](../HarmoICU/README.md) constructs the standardized input events and clinical labels.
- [`CCMedFM/`](../CCMedFM/README.md) creates and exports pretrained patient representations.
- **`CCMedFM_test/` (this folder)** loads those frozen representations and trains/evaluates supervised heads.

The archive reviewed for this release contained no baseline-implementation directories. This package therefore does **not** reproduce comparisons against ETHOS, InfEHR, MIRA, MOTOR, MEME, or LLM embedding baselines by itself. Those need their own code, embeddings, and run instructions if they are part of the final paper.

## Citation and reuse

Please cite the associated LICFM/HarmoICU work and the original data providers when citation details become available. Check dataset redistribution and institutional requirements before publishing artifacts or model weights.
