# HarmoICU:  Multi-Database ICU Data Harmonization

**A step-by-step guide to preparing the HarmoICU dataset for DeepEHR.**

HarmoICU harmonizes longitudinal, structured intensive care unit (ICU) records from eight source databases into a common representation. 

> **Start here if this is your first time:** follow [Part A: Quick start](#part-a-quick-start) in order. Do not run the model on `Stage2data/INPUT`: only `dataset/INPUT` is the final 48-hour model input.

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
  - [9. Verify the outputs](#10-verify-the-outputs)
- [Part B: Detailed reference](#part-b-detailed-reference)
  - [10. Event representation and cleaning](#11-event-representation-and-cleaning)
  - [11. Mapping files](#13-mapping-files)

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

## 2. What is in this directory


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


---

# Part A: Quick start

All commands in this section use Windows PowerShell. Run them from the directory containing `run_stage1.py`.

## 3. Obtain and arrange source data

**Step 3.1 — Obtain the original datasets.**

Download each required ICU database from its original authorized distributor. 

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

## 4. Install Python dependencies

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

Alternatively, if all eight raw directories have been verified:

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

This lists key files used by later builders, not necessarily every file Stage1 emits. A particular source may have no valid records for some event classes; check the processor's actual output and audit reports instead of assuming that every table must be nonempty.

Example check:

```powershell
Get-ChildItem 'Stage1data\MIMIC3'
Get-ChildItem 'Stage1data\MIMIC3\Input'
Get-ChildItem 'Stage1data\MIMIC3\Label'
```

For advanced use, `--force` requests replacement of a completed database output. 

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

## 7. Build downstream task labels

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

**Step 7.3 — Generate all eight label groups.**

```powershell
python build_stage2_all_labels.py
```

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

## 8. Package the final 48-hour dataset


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


**Step 8.3 — Check generated documentation.**

```powershell
Get-Content 'dataset\README_CN.txt' -TotalCount 80
```

**Important behavior:**

- Only stays with at least one valid downstream-task label are retained.
- `SAMPLE_ID` values are not renumbered, so gaps are expected.
- The existing `TRAIN`/`TEST` assignment is preserved.
- Only events with `0 <= HOURS < 48` are exported as final model inputs.
- Continuous-treatment records that reveal a duration extending beyond the 48-hour cutoff are excluded from the final copy.
- Task labels are copied without recalculating the targets.


## 9. Verify the outputs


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

# Part B: Detailed reference

## 10. Event representation and cleaning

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


## 11. Mapping files

The `mapping/` directory provides reproducible terminology and unit policies.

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


## 12. Safe reruns and rebuilding

**Do not rerun all steps blindly.** Each stage depends on previous outputs.

| Situation | Recommended action |
| --- | --- |
| First run on a new machine | Run Stage1 → Stage2 input → labels → final package |
| Mapping or raw-data processing changed | Rebuild affected Stage1 data and all dependent downstream stages |
| Stage2 input logic changed | Rebuild Stage2 input, labels, and final package |
| Only label rules changed | Rebuild labels and final package; do not need to recreate Stage2 input |
| Only final 48-hour packaging changed | Rebuild final package |
| Only frozen concept embeddings need regeneration | Re-run embedding generator after confirming `event_types.csv` |

Commands that may replace existing results:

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
---

**Next step:** once `dataset/` has been built and verified, proceed to the model-specific instructions in [`../DeepEHR/README.md`](../DeepEHR/README.md). For task-level evaluation, see [`../DeepEHR_test/README.md`](../DeepEHR_test/README.md).
