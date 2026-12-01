# HarmoICU: Reproducible Multi-Database ICU Data Harmonization

**A step-by-step guide to preparing the HarmoICU dataset for LICFM.**

HarmoICU harmonizes longitudinal, structured intensive care unit (ICU) records from eight source databases into a common representation. This directory contains the preprocessing code, mapping resources, dataset packaging scripts, and an optional script for generating frozen clinical concept embeddings. The **final training data are not included in the public repository**: researchers must obtain the original databases under their respective access agreements and generate the derived data locally.

> **Start here if this is your first time:** follow [Part A: Quick start](#part-a-quick-start) in order. Do not run the model on `Stage2data/INPUT`: only `dataset/INPUT` is the final 48-hour model input.
>
> **Version note:** This README documents the code supplied with the HarmoICU project archive and the project's preprocessing/build manual dated 13 November 2026. Counts below describe the recorded build, **not a guarantee** that every independent reconstruction will produce identical counts. Check output reports after each step.

## Contents

- [1. What this pipeline does](#1-what-this-pipeline-does)
- [2. What is in this directory](#2-what-is-in-this-directory)
- [Part A: Quick start](#part-a-quick-start)
  - [3. Obtain and arrange source data](#3-obtain-and-arrange-source-data)
  - [4. Install Python dependencies](#4-install-python-dependencies)
  - [5. Run Stage1 for each database](#5-run-stage1-for-each-database)
  - [6. Build the combined 168-hour Stage2 input](#6-build-the-combined-168-hour-stage2-input)
  - [7. Build downstream task labels](#7-build-downstream-task-labels)
  - [8. Package the final 48-hour dataset](#8-package-the-final-48-hour-dataset)
  - [9. Generate clinical concept embeddings (optional)](#9-generate-clinical-concept-embeddings-optional)
  - [10. Verify the outputs](#10-verify-the-outputs)
- [Part B: Detailed reference](#part-b-detailed-reference)
  - [11. Event representation and cleaning](#11-event-representation-and-cleaning)
  - [12. Downstream task definitions](#12-downstream-task-definitions)
  - [13. Mapping files](#13-mapping-files)
  - [14. Safe reruns and rebuilding](#14-safe-reruns-and-rebuilding)
  - [15. Troubleshooting](#15-troubleshooting)
  - [16. Data governance and leakage precautions](#16-data-governance-and-leakage-precautions)

---

## 1. What this pipeline does

The pipeline has four sequential stages and an optional fifth step:

```text
Eight original ICU databases (downloaded separately by the researcher)
                     |
                     v
Stage1: Source-specific preprocessing       run_stage1.py
                     |
                     v
Stage1data/<DB>/  (per-source normalized events, labels, split, audit)
                     |
                     v
Stage2 Step 1: Unified events, 0 <= HOURS < 168
                     |                     build_stage2_compressed_input.py
                     v
Stage2data/INPUT/ + Stage2data/train_test.csv
                     |
                     v
Stage2 Step 2: Eight downstream labels       build_stage2_all_labels.py
                     |
                     v
Stage2data/LABEL/
                     |
                     v
Stage2 Step 3: Package for modeling          build_stage2_dataset.py
                     |
                     v
dataset/INPUT/ [0, 48 h) + dataset/LABEL/ + dataset/train_test.csv
                     |
                     v
Optional: frozen BioLORD concept embeddings  generate_harmoicu_embeddings_minimal.py
                     |
                     v
dataset/type_embeddings/
```

**The two observation windows have different purposes:**

| Folder | Time interval | Purpose | May be fed directly to the model? |
| --- | --- | --- | --- |
| `Stage2data/INPUT/` | `0 <= HOURS < 168` | Intermediate source for future target construction | **No** — contains future information |
| `dataset/INPUT/` | `0 <= HOURS < 48` | Final longitudinal model input | **Yes**, subject to task-specific masking |

Times are expressed in **hours relative to ICU admission**. A record at exactly hour 48 is **not** part of the final input.

### Source datasets

The code recognizes eight source databases:

| Database key in scripts | Default source folder | Stage1 processor |
| --- | --- | --- |
| `MIMIC3` | `MIMIC-III` | `Stage1/mimic3.py` |
| `MIMIC4` | `MIMIC-IV` | `Stage1/mimic4.py` |
| `EICU` | `eICU` | `Stage1/eicu.py` |
| `HIRID` | `HIRID` | `Stage1/hirid.py` |
| `INSPIRE` | `Inspire` | `Stage1/inspire.py` |
| `SICDB` | `SICdb` | `Stage1/sicdb.py` |
| `NWICU` | `NWICU` | `Stage1/nwicu.py` |
| `EHRSHOT` | `EHRSHOT` | `Stage1/ehrshot.py` |

The launcher accepts aliases such as `eICU` and `SICdb`, but its **output** directories use canonical names such as `EICU` and `SICDB`. Some later processing uses the literal source key `eICU` in its own registry, so **do not manually rename produced directories or change registry values**; keep outputs created by the scripts and verify compatibility before Stage2. See [Troubleshooting](#15-troubleshooting) if paths do not align.

## 2. What is in this directory

The supplied archive contains **scripts and mapping definitions**, not the generated datasets:

```text
HarmoICU/
|-- README.md                          <-- this file
|-- run_stage1.py                     # Stage1 launcher
|-- build_stage2_compressed_input.py  # Stage2 Step 1
|-- build_stage2_all_labels.py        # Stage2 Step 2
|-- build_stage2_dataset.py           # Stage2 Step 3
|-- generate_harmoicu_embeddings_minimal.py
|-- mapping/                          # Source-to-common mappings and policies
|   |-- Mapping_observation.csv
|   |-- Mapping_medication.csv
|   |-- Mapping_medication_label.csv
|   |-- Mapping_medication_ATC3.csv
|   |-- Mapping_procedure.csv
|   |-- Medication_Unit_Selection.csv
|   |-- core_disease_config_icd10.yaml
|   |-- unified_feature_config.py
|   |-- unified_medication_config.py
|   `-- procedure_config.py
|-- Stage1/
|   |-- __init__.py
|   |-- ehrshot.py
|   |-- eicu.py
|   |-- hirid.py
|   |-- inspire.py
|   |-- mimic3.py
|   |-- mimic4.py
|   |-- nwicu.py
|   `-- sicdb.py
|
|-- Stage1data/                        # GENERATED LOCALLY; do not commit
|-- Stage2data/                        # GENERATED LOCALLY; do not commit
`-- dataset/                           # GENERATED LOCALLY; do not commit
```

The top-level `LICFM/README.md` introduces the complete project; `CCMedFM/` contains model training; `CCMedFM_test/` contains downstream evaluation. **This README only covers HarmoICU data construction.**

---

# Part A: Quick start

All commands in this section use **Windows PowerShell**, as in the original project. Run them from the directory containing `run_stage1.py`. Equivalent commands can be adapted for Linux, but the original data locations in the launcher are Windows paths.

## 3. Obtain and arrange source data

**Step 3.1 — Obtain authorized copies of the original datasets.**

Download each required ICU database from its original authorized distributor. Access rules, credentials, required training, download formats, and redistribution permissions vary by database. This repository **does not** bypass access restrictions or contain copies of raw clinical records. Some sources may require credentials and signed agreements.

**Step 3.2 — Arrange input folders.**

The Stage1 launcher expects source folders under `D:\EHR-data` by default:

```text
D:\EHR-data\
|-- MIMIC-III\
|-- MIMIC-IV\
|-- eICU\
|-- HIRID\
|-- Inspire\
|-- SICdb\
|-- NWICU\
`-- EHRSHOT\
```

These names are **the launcher's default directory conventions**, not a guarantee about the distributors' extracted folder structures. Preserve the database's internal files and subdirectories as expected by the relevant `Stage1/<database>.py` processor. Some processors look for specific filenames or subfolders.

**Step 3.3 — If the source data are elsewhere, choose one of these methods.**

For one database:

```powershell
python run_stage1.py --db MIMIC3 --data-dir 'E:\ICU_Data\MIMIC-III'
```

For all eight, with the eight named subdirectories under the specified root:

```powershell
python run_stage1.py --all --data-root 'E:\ICU_Data'
```

**Step 3.4 — Verify the paths before any expensive processing.**

```powershell
Set-Location 'D:\CODE\PRISM\HarmoICU'
python run_stage1.py --list
```

`--list` prints the eight recognized databases, associated processors, and default source paths. It does **not** verify the complete contents of each raw dataset. On other computers, replace the example project path with your own location.

> **Important:** All eight sources are required for an exact eight-database reproduction. If you have fewer sources, do not claim you reproduced the complete HarmoICU cohort; changing the source set can also require changes to Stage2 expectations.

## 4. Install Python dependencies

**Step 4.1 — Open PowerShell in the project directory.**

```powershell
Set-Location 'D:\CODE\PRISM\HarmoICU'
```

**Step 4.2 — Create and activate an isolated environment (recommended).**

```powershell
conda create -n harmoicu python=3.11 -y
conda activate harmoicu
```

Python 3.11 is a suggested setup for a new environment, **not a version lock established by the archived code**. If your organization has a validated environment, use that instead.

**Step 4.3 — Install the packages imported by the processing scripts.**

```powershell
python -m pip install numpy pandas pyarrow tqdm pyyaml
```

**Step 4.4 — Check that essential imports work.**

```powershell
python -c "import numpy, pandas, pyarrow, pyarrow.dataset, pyarrow.parquet, tqdm, yaml; print('READY')"
```

Expected output:

```text
READY
```

If you get `ModuleNotFoundError`, install the missing package in **the environment you activated**. On managed Windows systems, a `pyarrow` DLL error may be caused by application-control policy; see [Troubleshooting](#15-troubleshooting).

**Step 4.5 — Confirm that the scripts are present.**

```powershell
Test-Path .\run_stage1.py
Test-Path .\build_stage2_compressed_input.py
Test-Path .\build_stage2_all_labels.py
Test-Path .\build_stage2_dataset.py
Test-Path .\mapping\Medication_Unit_Selection.csv
Test-Path .\mapping\Mapping_medication_ATC3.csv
```

Each command should print `True`. If one prints `False`, check the current working directory and the extracted repository contents before proceeding.

## 5. Run Stage1 for each database

Stage1 applies source-specific processing and writes standardized event tables, labels, data-split metadata, and audit information.

**Step 5.1 — Check available options.**

```powershell
python run_stage1.py --help
python run_stage1.py --list
```

**Step 5.2 — First run a single database (recommended for setup validation).**

```powershell
python run_stage1.py --db MIMIC3
```

Or specify an explicit raw-data directory:

```powershell
python run_stage1.py --db MIMIC3 --data-dir 'D:\EHR-data\MIMIC-III'
```

**Step 5.3 — Build the remaining databases.**

```powershell
python run_stage1.py --db MIMIC4
python run_stage1.py --db eICU
python run_stage1.py --db HiRID
python run_stage1.py --db INSPIRE
python run_stage1.py --db NWICU
python run_stage1.py --db SICdb
python run_stage1.py --db EHRSHOT
```

Alternatively, if *all eight* raw directories have been verified:

```powershell
python run_stage1.py --all
```

**Step 5.4 — Keep the original split settings when reproducing the recorded build.**

By default, `run_stage1.py` uses:

| Setting | Default |
| --- | --- |
| Random seed | `42` |
| Training proportion | `0.8` |
| Split unit | `stay` |
| Processing chunk size | `300000` |
| Temporal label sampling interval | `1.0` hour |

To write these explicitly:

```powershell
python run_stage1.py --db MIMIC3 --seed 42 --train-ratio 0.8 --split-unit stay
```

**Step 5.5 — Inspect the expected intermediate files.**

For each source, the main Stage2 inputs follow this pattern:

```text
Stage1data/<DB>/
|-- Input/
|   |-- static.csv
|   |-- observations.parquet
|   |-- medications.parquet
|   |-- procedure_events.parquet
|   `-- procedure_continuous.parquet
|-- Label/
|   |-- mortality_48h.csv
|   |-- los_hourly.parquet
|   |-- phenotyping.csv
|   |-- icu_readmission.csv
|   `-- prescription_events.parquet
|-- Split/
|   `-- train_test.csv
`-- Audit/
    `-- cohort_metadata_NOT_INPUT.csv
```

This lists **key files used by later builders**, not necessarily every file Stage1 emits. A particular source may have no valid records for some event classes; check the processor's actual output and audit reports instead of assuming that every table must be nonempty.

Example check:

```powershell
Get-ChildItem 'Stage1data\MIMIC3'
Get-ChildItem 'Stage1data\MIMIC3\Input'
Get-ChildItem 'Stage1data\MIMIC3\Label'
```

For advanced use, `--force` requests replacement of a completed database output. **Do not use `--force` casually**: it can invalidate all downstream outputs.

## 6. Build the combined 168-hour Stage2 input

This step merges standardized event streams across the eight sources, creates a global `SAMPLE_ID`, preserves the recorded train/test assignment, maps event types to numeric IDs, and writes compressed Parquet shards.

**Step 6.1 — Ensure all required Stage1 outputs exist.**

```powershell
Get-ChildItem 'Stage1data' -Directory
Test-Path 'mapping\Medication_Unit_Selection.csv'
```

**Step 6.2 — Optionally run the built-in self-test.**

```powershell
python build_stage2_compressed_input.py --self-test
```

**Step 6.3 — Build Stage2 input.**

```powershell
python build_stage2_compressed_input.py
```

Explicit-path equivalent:

```powershell
python build_stage2_compressed_input.py --stage1-root Stage1data --out Stage2data --medication-policy mapping/Medication_Unit_Selection.csv
```

**Step 6.4 — Check the outputs.**

```text
Stage2data/
|-- INPUT/
|   |-- static.parquet
|   |-- event_types.csv
|   |-- manifest.json
|   `-- events/
|       `-- part-*.parquet
|-- train_test.csv
`-- build_report.json
```

```powershell
Get-ChildItem 'Stage2data\INPUT'
Get-ChildItem 'Stage2data\INPUT\events' -Filter '*.parquet' | Measure-Object
Get-Content 'Stage2data\build_report.json' -TotalCount 50
```

With the archived default sharding configuration, the builder uses **64 primary buckets × 16 secondary buckets = 1,024 logical partitions**. The number of physical files should be checked against the produced manifest; do not assume every environment produces identical file counts without verifying the report.

**Do not use `Stage2data/INPUT` as model input.** It retains events up to but not including hour 168 so that future observation and intervention targets can be computed.

## 7. Build downstream task labels

This step combines Stage1 outcomes and treatment/order evidence with the Stage2 event timeline to create eight downstream-task label files. It does **not** re-split the data.

**Step 7.1 — Confirm prerequisites.**

```powershell
Test-Path 'Stage2data\train_test.csv'
Test-Path 'Stage2data\INPUT\event_types.csv'
Test-Path 'mapping\Mapping_medication_ATC3.csv'
```

**Step 7.2 — Run the built-in label self-test (optional but recommended).**

```powershell
python build_stage2_all_labels.py --self-test
```

A successful self-test prints a `SELF-TEST PASS` message. This is a logic smoke test, **not** a complete validation of your local clinical data.

**Step 7.3 — Generate all eight label groups.**

```powershell
python build_stage2_all_labels.py
```

The default medication-order label sources are `MIMIC4`, `eICU`, and `NWICU`. The script relies on `mapping/Mapping_medication_ATC3.csv` for prescribed-medication categories.

**Step 7.4 — Verify task files.**

```text
Stage2data/LABEL/
|-- mortality.csv
|-- los_6class.csv
|-- phenotyping.csv
|-- icu_readmission_5class.csv
|-- observation_imputation.csv
|-- observation_forecasting.csv
|-- procedure_after48.csv
|-- medication_after48.csv
|-- medication_class_audit.csv
|-- medication_source_audit.csv
|-- procedure_class_audit.csv
|-- observation_target_type_audit.csv
|-- label_distribution.csv
`-- label_build_report.json
```

```powershell
Get-ChildItem 'Stage2data\LABEL' -File
Get-Content 'Stage2data\LABEL\label_build_report.json' -TotalCount 60
```

The first eight CSV files are task supervision. The remaining outputs are distribution and quality-control reports and are not copied into `dataset/LABEL`.

## 8. Package the final 48-hour dataset

This is the **critical finalization step**. The packager selects the union of stays used by the eight tasks; preserves original `SAMPLE_ID`, split, and shard membership; and creates a **strictly earlier than 48 h** input package.

**Step 8.1 — Package the dataset.**

```powershell
python build_stage2_dataset.py
```

**Step 8.2 — Inspect the directory.**

```text
dataset/
|-- INPUT/
|   |-- static.parquet
|   |-- event_types.csv
|   |-- manifest.json
|   `-- events/
|       `-- part-*.parquet
|-- LABEL/
|   |-- mortality.csv
|   |-- los_6class.csv
|   |-- phenotyping.csv
|   |-- icu_readmission_5class.csv
|   |-- observation_imputation.csv
|   |-- observation_forecasting.csv
|   |-- procedure_after48.csv
|   `-- medication_after48.csv
|-- train_test.csv
`-- README_CN.txt
```

An **optional later step** creates the additional `dataset/type_embeddings/` directory.

**Step 8.3 — Check generated documentation.**

```powershell
Get-Content 'dataset\README_CN.txt' -TotalCount 80
```

**Important behavior:**

- Only stays with at least one valid downstream-task label are retained.
- `SAMPLE_ID` values are **not renumbered**, so gaps are expected.
- The existing `TRAIN`/`TEST` assignment is preserved.
- Only events with `0 <= HOURS < 48` are exported as final model inputs.
- Continuous-treatment records that reveal a duration extending beyond the 48-hour cutoff are excluded from the final copy.
- Task labels are copied without recalculating the targets.
- Masking values for observation imputation is **not** done by this script; the downstream DataLoader must perform it.

## 9. Generate clinical concept embeddings (optional)

The archived project also includes an independent script for generating **fixed medical-semantic embeddings** from `dataset/INPUT/event_types.csv`. It uses the pretrained `FremyCompany/BioLORD-2023` text model without task-specific fine-tuning.

**Step 9.1 — Install optional dependencies.**

```powershell
python -m pip install sentence-transformers torch
```

The first real run may download pretrained model weights and requires network access to the hosting service.

**Step 9.2 — Check dictionary/prompts without model download.**

```powershell
python generate_harmoicu_embeddings_minimal.py --dry-run
```

**Step 9.3 — Generate vectors.**

```powershell
python generate_harmoicu_embeddings_minimal.py
```

To select CPU explicitly:

```powershell
python generate_harmoicu_embeddings_minimal.py --device cpu
```

**Step 9.4 — Inspect the products.**

```text
dataset/type_embeddings/
|-- type_embeddings.npy
|-- category_embeddings.npy
|-- type_embedding_index.csv
|-- category_embedding_index.csv
`-- report.txt
```

```powershell
Get-Content 'dataset\type_embeddings\report.txt' -TotalCount 40
```

The recorded build produced **226 × 768** type embeddings and **3 × 768** category embeddings, stored as L2-normalized `float32` arrays. There are 226 event types but only 225 distinct name strings, because one name can appear in different clinical roles. The broad categories are:

| Category ID | Semantic category | Event classes |
| --- | --- | --- |
| `0` | Clinical observations and physiological measurements | OBS |
| `1` | Medication administration and pharmacological treatment | MED |
| `2` | Clinical procedures and therapeutic interventions | PROC, CONT |

**Do not index `type_embeddings.npy` directly using `EVENT_ID` without reading `type_embedding_index.csv`.** The file supplies `ROW_INDEX` for a reason. Type embeddings are intended to remain frozen; a downstream model may learn projection layers.

> **Separate concern:** The frozen BioLORD embeddings are generated by this HarmoICU utility. Any later changes to the CCMedFM/LICFM model's actual embedding initialization or use of semantic vectors must be documented in that model's README. Do not assume this optional step is mandatory for every model variant.

## 10. Verify the outputs

Run the following after packaging the final dataset.

**Check 1 — File existence and splits:**

```powershell
Get-ChildItem 'dataset'
Get-ChildItem 'dataset\LABEL' -File
python -c "import pandas as pd; x=pd.read_csv('dataset/train_test.csv'); print('Total stays:', len(x)); print(x['PARTITION'].value_counts())"
```

**Check 2 — Event dictionary:**

```powershell
python -c "import pandas as pd; x=pd.read_csv('dataset/INPUT/event_types.csv'); print('Event types:',len(x)); print(x['TYPE'].value_counts())"
```

**Check 3 — Inspect packaged manifest:**

```powershell
python -c "import json; x=json.load(open('dataset/INPUT/manifest.json',encoding='utf-8')); print(json.dumps(x,indent=2)[:4000])"
```

**Check 4 — Check the maximum event time directly from Parquet (full scan; may be slow):**

```powershell
@'
from pathlib import Path
import pyarrow.parquet as pq
files = sorted(Path('dataset/INPUT/events').glob('*.parquet'))
assert files, 'No final event shards found'
lo, hi, n = float('inf'), float('-inf'), 0
for file in files:
    pf = pq.ParquetFile(file)
    for batch in pf.iter_batches(columns=['HOURS'], batch_size=200_000):
        values = batch.column(0).to_pylist()
        if values:
            lo = min(lo, min(values))
            hi = max(hi, max(values))
            n += len(values)
assert lo >= 0 and hi < 48, (lo, hi)
print(f'PASS: {len(files)} shard files, {n:,} events, HOURS [{lo}, {hi}]')
'@ | python -
```

**Recorded reference values (2026-11-12 dataset report):**

| Statistic | Recorded value |
| --- | ---: |
| ICU stays | 420,830 |
| Train stays | 336,706 |
| Test stays | 84,124 |
| Input event records, total | 348,705,627 |
| OBS records | 343,125,060 |
| MED records | 5,509,236 |
| PROC records | 41,876 |
| CONT records | 29,455 |
| OBS types | 107 |
| MED types | 97 |
| PROC types | 16 |
| CONT types | 6 |
| **Total event types** | **226** |

These numbers come from the **recorded final dataset report**, not from a fresh run of the scripts in this repository. Check generated reports when reproducing the dataset. Changes to raw dataset releases, mappings, filtering rules, or task eligibility can change these values.

---

# Part B: Detailed reference

## 11. Event representation and cleaning

HarmoICU separates four clinical event classes:

| Event class | Meaning | Stage1 source | Model `VALUE` |
| --- | --- | --- | --- |
| `OBS` | Numerical bedside and laboratory observations | `observations.parquet` | Measured numerical value |
| `MED` | Recorded administered medication/dose | `medications.parquet` | Numerical medication amount under selected unit policy |
| `PROC` | Discrete, verified clinical intervention | `procedure_events.parquet` | Event occurrence representation |
| `CONT` | Continuous treatment with reliable duration | `procedure_continuous.parquet` | Duration in hours, where safe to reveal |

The compressed event schema is:

```text
SAMPLE_ID    HOURS    EVENT_ID    VALUE
```

`EVENT_ID` points to `INPUT/event_types.csv` (`EVENT_ID`, `TYPE`, `NAME`, `UNIT`). `SAMPLE_ID` identifies a harmonized ICU stay and is linked to source information and split through `train_test.csv`.

### How the mapping rules are applied

1. **Observations:** unify names and valid measurement units; retain numerical values that can be parsed reliably.
2. **Medications:** select the dominant accepted `QUANTITY_TYPE + UNIT` branch for each medication name using `mapping/Medication_Unit_Selection.csv`; remove name-only records and minority unit branches instead of inventing doses or converting unverified units.
3. **Procedures:** preserve verified discrete occurrences as event types.
4. **Continuous treatment:** retain only episodes with exact duration; protect downstream predictions against leaking an eventual treatment end time from a still-running intervention.
5. **Time:** express events in ICU-relative hours. The intermediate 168-hour window is kept to construct future targets; the packaged input is restricted to the first 48 hours.

The final input also includes `INPUT/static.parquet`. The archived Stage2 builder defines static attributes such as `AGE`, `GENDER`, `RACE_ETHNICITY`, `ADMISSION_TYPE`, `ICU_TYPE`, and `PRIOR_ICU_STAYS`. **The exact static fields consumed by LICFM depend on the model data loader and should be verified independently; availability in the dataset is not the same as use in the final model.**

## 12. Downstream task definitions

The label builder in this archive generates **eight supervised task groups**. All tasks follow the fixed data split, and a single stay may contribute to multiple tasks.

| Task | Output file in `dataset/LABEL/` | Main target definition |
| --- | --- | --- |
| A1. Mortality | `mortality.csv` | Binary in-hospital mortality associated with the 48-hour landmark |
| A2. Length of stay | `los_6class.csv` | Six remaining ICU length-of-stay categories after 48 h; eligibility restricts to surviving stays with ICU LOS > 48 h, excluding SICDB in the archived label rules |
| A3. Phenotyping | `phenotyping.csv` | 42 separately labeled disease phenotypes, with missing/invalid labels handled per phenotype |
| A4. ICU readmission | `icu_readmission_5class.csv` | Five conservative categories: return within 48 h, 48 h–7 d, 7–14 d, 14–30 d, or no readmission by 30 d with adequate follow-up evidence |
| C1. Observation imputation | `observation_imputation.csv` | Ten selected valid observations in the first 48 h, whose values must be hidden from model input |
| C2. Observation forecasting | `observation_forecasting.csv` | Ten future observation targets in the interval `[48, min(168, ICU discharge))` |
| D1. Procedure prediction | `procedure_after48.csv` | Multi-label prediction of selected future **discrete** procedures; not continuous treatment |
| D2. Medication prediction | `medication_after48.csv` | Multi-label future **new prescription orders**, grouped by ATC level 3; not administered medication events |

### Eligibility and label details

- **A1/A3/A4:** require a nonempty first-48-hour input and the task's relevant valid outcome/follow-up evidence.
- **A2:** six classes correspond to remaining ICU time `<=24`, `24–48`, `48–72`, `72–120`, `120–168`, and `>168` hours.
- **C1:** requires ICU LOS > 48 h and at least ten valid, distinguishable numeric observation targets before hour 48; uses deterministic sampling with seed 42.
- **C2:** requires ICU LOS > 48 h and at least ten valid future observation targets; no future observed value may be included in the encoder input.
- **D1:** the archived builder restricts candidate discrete procedures to endotracheal intubation, tracheostomy creation, gastrostomy tube insertion, pleural drainage with device, and nasal enteral tube insertion; rare target classes may be removed by a minimum test-positive threshold (default 50).
- **D2:** the archived builder uses the `MIMIC4`, `eICU`, and `NWICU` prescription-order streams by default. Candidate ATC3 categories are filtered, including exclusions `A06A`, `A10A`, `D01A`, `J05A`, `N02A`, `N02B`, `R03A`, and `R03B`; degenerate label columns may also be removed.
- **D1/D2:** evidence of data coverage is required before treating an unrecorded event/order as a candidate negative. Missing documentation must not automatically become a negative label.

### Special rules for C1/C2 observation targets

Unlike ordinary one-row-per-stay tasks, each `observation_imputation.csv` and `observation_forecasting.csv` contains **one row per target**. Typical columns:

```text
SAMPLE_ID, SPLIT, SOURCE_DB, TARGET_INDEX, HOURS,
EVENT_ID, NAME, UNIT, TARGET_VALUE
```

For **C1**, find the corresponding observation(s) in the first-48-hour input using `SAMPLE_ID + HOURS + EVENT_ID` and hide the value of **every record with that key** before encoding. Do not hide just one of several duplicate-key records.

For **C2**, targets are in the future; target times/event types may be supplied as queries if the task protocol permits, but the future result values and other future patient events must **never** enter the model input.

> The label files describe the archived eight-task benchmark. Later LICFM experiments may evaluate a different subset or additional tasks; see `../CCMedFM_test/README.md` for the actual reported experimental protocol once published.

## 13. Mapping files

The `mapping/` directory provides reproducible terminology and unit policies. **Keep these files together with the scripts and under version control.**

| File | Role |
| --- | --- |
| `Mapping_observation.csv` | Harmonization of clinical observation names |
| `Mapping_medication.csv` | Medication administration name harmonization |
| `Mapping_medication_label.csv` | Medication names used for prescription-label mapping |
| `Mapping_medication_ATC3.csv` | Medication standardized name to ATC level 3 class; used by D2 label builder |
| `Mapping_procedure.csv` | Procedure/intervention naming |
| `Medication_Unit_Selection.csv` | Selected numerical medication units/quantity-type branches; used by Stage2 input builder |
| `core_disease_config_icd10.yaml` | Disease definition configuration |
| `unified_feature_config.py` | Shared observation harmonization configuration |
| `unified_medication_config.py` | Shared medication harmonization configuration |
| `procedure_config.py` | Shared procedure/intervention configuration |

The supplied archive **does not include** the historical helper scripts `generate_stage2_medication_unit_selection.py` or `build_medication_atc3_mapping.py` mentioned in the older manual. The already-supplied generated mappings can be used as-is; do **not** run commands for absent helper files.

## 14. Safe reruns and rebuilding

**Do not rerun all steps blindly.** Each stage depends on previous outputs.

| Situation | Recommended action |
| --- | --- |
| First run on a new machine | Run Stage1 → Stage2 input → labels → final package |
| Mapping or raw-data processing changed | Rebuild affected Stage1 data and all dependent downstream stages |
| Stage2 input logic changed | Rebuild Stage2 input, labels, and final package |
| Only label rules changed | Rebuild labels and final package; do not need to recreate Stage2 input |
| Only final 48-hour packaging changed | Rebuild final package |
| Only frozen concept embeddings need regeneration | Re-run embedding generator after confirming `event_types.csv` |

Commands that may **replace existing results**:

```powershell
# Stage1: rerun one source, replacing its prior completed output
python run_stage1.py --db MIMIC3 --force

# Stage2 Step 1: rebuild compressed 168-hour input
python build_stage2_compressed_input.py --overwrite

# Stage2 Step 3: replace final dataset after generating/validating a new package
python build_stage2_dataset.py --overwrite

# Optional: replace previously generated BioLORD vectors
python generate_harmoicu_embeddings_minimal.py --overwrite
```

The label builder uses a temporary `Stage2data/.LABEL_new_build` staging folder before committing completed labels; inspect any leftovers after a failed run. **Never delete a staging directory while a builder is still running.**

**Protect optional generated embeddings before rebuilding the final dataset.** A replacement of `dataset/` can remove a preexisting `dataset/type_embeddings/` subdirectory. Make a backup and regenerate/check embeddings if the event dictionary changes.

## 15. Troubleshooting

| Symptom | Likely cause and action |
| --- | --- |
| `run_stage1.py` cannot find the raw-data directory | Verify the default `D:\EHR-data` layout, or pass `--data-dir` (one database) / `--data-root` (all databases). |
| A source processor cannot find a raw CSV/Parquet file | Check the source-specific processor's filename/subdirectory expectations and the extracted dataset release. |
| The expected Stage1 directory name differs (`EICU` vs `eICU`, `SICDB` vs `SICdb`) | Check `run_stage1.py`, Stage2 database keys, and actual output folders. **Do not patch this by renaming files blindly**; the supplied launcher and Stage2 scripts are not fully consistent on `eICU` casing on case-sensitive filesystems. Align the paths in a controlled way and rerun validation. |
| `No module named pandas` / `pyarrow` / `yaml` | Activate the intended Conda environment and install the missing dependency. |
| `ImportError: pyarrow.dataset` or `_dataset` DLL blocked | On managed Windows installations, inspect application-control policy and Python/Arrow binary compatibility. Stage2 input uses `pyarrow.dataset`; labels and packaging use `pyarrow.parquet`. |
| Existing output stops the builder | This is usually deliberate overwrite protection. Only use `--force` or `--overwrite` after checking dependencies/backups. |
| `Stage2data/.LABEL_new_build` already exists | Investigate an unfinished previous label build, confirm no builder is running, and then handle the staging folder safely. |
| `SAMPLE_ID` values have gaps | Expected: final dataset retains original IDs for the union of eligible-task stays; do not assume sequential IDs. |
| Not every stay appears in every label file | Expected: task-specific eligibility criteria differ. |
| Fewer than ten valid C1/C2 targets | The affected stay is excluded from that observation-modeling task. |
| `torch`/`c10.dll` cannot load | Check PyTorch installation and Windows application-control restrictions before assuming that event names or CSV mappings are broken. |
| Regenerated counts differ from the table above | Verify source releases, mappings, raw-data completeness, code revision, split settings, task filters, and build reports. |

## 16. Data governance and leakage precautions

**Never upload restricted EHR records to a public GitHub repository**, including deidentified patient-level derivatives when the source data agreement prohibits redistribution. At minimum, keep the following out of Git:

```gitignore
# Raw data are stored outside this repository.
# Generated, potentially patient-level outputs:
HarmoICU/Stage1data/
HarmoICU/Stage2data/
HarmoICU/dataset/

# When .gitignore is placed inside HarmoICU/ itself instead:
# /Stage1data/
# /Stage2data/
# /dataset/

__pycache__/
*.py[cod]
.venv/
```

The path-prefixed rules above assume `.gitignore` lives at the **LICFM repository root**. Use the commented alternatives when managing a standalone HarmoICU repository. Perform a final review of all staged files before pushing; ignore rules do not automatically untrack files that have already been committed.

### Prevent leakage during modeling

1. Use **only** `dataset/INPUT` for 48-hour encoder inputs; never encode `Stage2data/INPUT` wholesale.
2. For C1 imputation, mask all duplicate matches of the selected `SAMPLE_ID + HOURS + EVENT_ID` key.
3. For C2 forecasting, use future observations only as targets, not as additional encoder context.
4. Do not feed outcome/label files or `Audit/cohort_metadata_NOT_INPUT.csv` to the encoder.
5. A split by ICU stay (the archived default) does **not guarantee patient-disjoint train/test partitions** when one patient has multiple ICU stays. Explicitly audit patient overlap and describe the split policy in the paper.
6. Treat absent medication/procedure documentation cautiously; source-specific coverage determines whether a negative label can be trusted.
7. If using the optional frozen concept vectors, learn the correct embedding row using `type_embedding_index.csv`; keep patient targets out of the concept-encoding process.

### Citation and reuse

Please cite the LICFM/HarmoICU paper and the original data providers when the corresponding citation information is available. Follow each source database's access and publication requirements. Repository licensing, model weights, derived-data distribution, and exact reproducibility claims should be established separately before public release.

---

**Next step:** once `dataset/` has been built and verified, proceed to the model-specific instructions in [`../CCMedFM/README.md`](../CCMedFM/README.md). For task-level evaluation, see [`../CCMedFM_test/README.md`](../CCMedFM_test/README.md).
