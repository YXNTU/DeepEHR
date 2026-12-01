<div align="center">

# LICFM

### An EHR foundation model for clinical decision-making in intensive care

**Longitudinal ICU records · Harmonized clinical events · Self-supervised representation learning**

[Overview](#overview) · [Framework](#framework) · [Results](#downstream-benchmark-results) · [Quick start](#quick-start) · [Repository structure](#repository-structure)

</div>

---

## Overview

**LICFM** is an electronic health record (EHR) foundation model designed to learn transferable patient representations from longitudinal intensive care unit (ICU) data. It operates on structured clinical events, including physiological observations, medication administrations, procedures, and continuous interventions, rather than requiring a single fixed feature table.

The project consists of three connected components:

1. **HarmoICU:** a multi-database processing pipeline that harmonizes heterogeneous ICU records into a common event representation.
2. **LICFM model and pretraining:** a dual-view encoder that models ICU records by **event type** and by **event time**, trained using a self-supervised observation-forecasting objective.
3. **Downstream evaluation:** a unified patient-representation benchmark spanning clinical outcomes, disease phenotyping, and intervention-related prediction.

The current HarmoICU dataset contains **420,830 ICU stays** from **eight source databases**, with approximately **348.7 million events** in the first 48 hours of ICU admission and **226 harmonized event types** (107 observations, 97 medications, 16 discrete procedures, and 6 continuous interventions). The original source data are subject to their respective access conditions; this repository provides the processing and modeling code, not unrestricted copies of those clinical records.

## HarmoICU: harmonizing eight ICU databases

<img width="1805" height="620" alt="image" src="https://github.com/user-attachments/assets/95a1ff72-45b6-4ff8-a7b7-5172d19701d5" />

*HarmoICU brings eight heterogeneous ICU data sources into a shared, time-stamped representation. The final model input contains structured events with `SAMPLE_ID`, `HOURS`, `EVENT_ID`, and `VALUE`. The harmonized first-48-hour input supports six currently implemented downstream evaluation groups.*

The harmonized event categories are **OBS** (observations), **MED** (medication administrations), **PROC** (discrete procedures), and **CONT** (continuous treatments). For downstream prediction, the model uses events in the window **0 ≤ HOURS < 48**. The intermediate data-processing pipeline can retain a longer window to construct labels for future outcomes; those future events must not be passed to the 48-hour input encoder.

For original data requirements, mapping policies, staged construction commands, and validation procedures, see **[HarmoICU/README.md](HarmoICU/README.md)**.

## Framework

<img width="1767" height="546" alt="image" src="https://github.com/user-attachments/assets/424aa3b5-eb8a-4c1b-8647-8ade446420ce" />

*Overview of the dual-view architecture. The type-first branch groups repeated events of the same clinical type; the time-first branch groups events into temporal patches. Each branch aggregates longitudinal information through learnable queries, and their outputs are combined to form a patient representation.*

The two branches capture complementary structures:

- **Type-first view:** longitudinal changes within each clinical event type, followed by aggregation across event types.
- **Time-first view:** clinical events within short time windows, followed by aggregation across time windows.

The current published-code candidate uses a **continuous-time observation-forecasting pretraining objective**, with a probabilistic forecasting head, to learn from observed ICU trajectories without relying on downstream task labels. This is the objective implemented in the current training code; it should not be confused with earlier experimental VICReg configurations.

The model produces a **768-dimensional patient representation** for downstream tasks. For implementation, training arguments, checkpoint management, and representation export, see **[CCMedFM/README.md](CCMedFM/README.md)**. The directory name `CCMedFM` is retained temporarily for compatibility with existing code and paths; **LICFM** is the project/model name used here.

### Pretraining dynamics

<img width="1940" height="579" alt="image" src="https://github.com/user-attachments/assets/75d069a7-e18c-4473-ae9f-3a7c03f5f777" />

*Illustrative training history from the supplied experiment: pretraining objective, learning-rate schedule, and observation-forecasting error across 100 epochs. Curves show training and validation behavior; they are not downstream benchmark scores.*

## Downstream benchmark results

LICFM is evaluated against sequence models, clinical-language-based representations, and EHR representation-learning baselines using the same downstream task groups. The charts below reproduce the experimental figures supplied with this project. Scores are percentages except for the length-of-stay metric, which is **weighted κ × 100**. Higher values are better for all six metrics shown.

| Downstream task | Metric | LICFM | Strongest comparator shown | Absolute difference |
|:--|:--|--:|--:|--:|
| Mortality prediction | AUROC (%) | **86.53** | 80.42 (MTM) | +6.11 |
| ICU length of stay | Weighted κ × 100 | **38.80** | 26.85 (MTM) | +11.95 |
| ICU readmission | AUROC (%) | **68.27** | 64.06 (MOTOR) | +4.21 |
| Disease phenotyping | Macro-AUROC (%) | **87.26** | 84.16 (MTM) | +3.10 |
| Procedure prediction | Macro-AUROC (%) | **78.40** | 73.33 (ClinicalLongformer) | +5.07 |
| Medication prediction | Macro-AUROC (%) | **79.70** | 74.69 (GRU-D) | +5.01 |

*“Strongest comparator shown” is the best-performing non-LICFM model in the corresponding supplied figure; the reported differences are absolute metric-point differences, not relative percentage improvements.*

### Clinical outcome prediction

<img width="1487" height="645" alt="image" src="https://github.com/user-attachments/assets/a4b95bb7-27b6-4fbb-b02c-4c83ba0cc9ee" />

*Mortality and readmission are evaluated using AUROC; ICU length of stay is evaluated using weighted κ.*

### Disease phenotyping

<img width="1071" height="522" alt="image" src="https://github.com/user-attachments/assets/af7a35ec-584d-48cf-9339-19fe60f63a98" />

*Macro-AUROC for disease phenotyping across the evaluated methods.*

### Procedure and medication prediction

<img width="1273" height="780" alt="image" src="https://github.com/user-attachments/assets/df76bf9b-8212-42ee-adef-1c3c72322722" />

*Macro-AUROC for procedure and medication prediction. Medication prediction concerns future medication-related labels, which are distinct from the administered-medication events used as inputs.*

### Patient representation visualization

<img width="1313" height="800" alt="image" src="https://github.com/user-attachments/assets/fc9c9cdb-c691-4cd1-bf9d-eb8e54ea269e" />

*Two-dimensional patient-embedding visualizations, colored according to outcome classes or task-specific labels. These plots provide qualitative views of the learned representation geometry; overlap and apparent separation in a two-dimensional projection should not be interpreted as standalone proof of clinical validity.*

For task definitions, data alignment, evaluation metrics, and executable downstream commands, see **[CCMedFM_test/README.md](CCMedFM_test/README.md)**. The current downstream code implements the six groups shown above; separate downstream observation-imputation and future-observation-forecasting benchmark pipelines are not included in that folder.

## Repository structure

```text
LICFM/
├── README.md                    # Project overview (this file)
├── requirements.txt             # Shared Python dependencies
├── figures/                     # Figures displayed in this README
├── HarmoICU/                    # Multi-database harmonization and dataset construction
│   └── README.md
├── CCMedFM/                     # LICFM model, pretraining and representation export
│   └── README.md
└── CCMedFM_test/                # Downstream training and evaluation
    └── README.md
```

| Component | What it provides | Detailed instructions |
|:--|:--|:--|
| **HarmoICU** | Source-database processing, clinical-event harmonization, label generation, and dataset packaging | [HarmoICU README](HarmoICU/README.md) |
| **CCMedFM** | Model implementation, input conversion, self-supervised pretraining, and embedding export | [Model and pretraining README](CCMedFM/README.md) |
| **CCMedFM_test** | Patient-level downstream prediction heads, metrics, evaluation and result checks | [Downstream evaluation README](CCMedFM_test/README.md) |

## Quick start

### 1. Clone and prepare the environment

```bash
git clone https://github.com/YXNTU/LICFM.git
cd LICFM
conda create -n licfm python=3.10 -y
conda activate licfm
pip install -r requirements.txt
```

> **GPU note:** Install a PyTorch build compatible with your CUDA driver and system using the [official PyTorch instructions](https://pytorch.org/get-started/locally/) before installing the remaining dependencies. The provided environment snapshot was developed with Python 3.10; a fresh-platform installation should be verified before large-scale experiments.

### 2. Prepare the harmonized dataset

Obtain any required source-database credentials and source files through the original data providers. Follow the **[HarmoICU data preparation guide](HarmoICU/README.md)** to organize raw data, run Stage 1 processing, construct Stage 2 events and labels, and package the 48-hour model inputs.

### 3. Pretrain LICFM and export patient representations

Follow **[CCMedFM/README.md](CCMedFM/README.md)** to convert the harmonized input into the model-specific representation, verify its dependencies, run pretraining, and export patient embeddings. Model initialization and training may require additional generated normalization statistics; refer to that guide rather than treating the repository's code alone as a prepared dataset.

### 4. Reproduce downstream evaluation

Follow **[CCMedFM_test/README.md](CCMedFM_test/README.md)** to align exported embeddings by `SAMPLE_ID`, run the supported clinical task heads, and inspect saved predictions and metrics.

> **Data leakage:** The downstream encoder must not receive future events or downstream labels. The supplied dataset split is ICU-stay-based; a stay-level split alone does not guarantee that the same individual is absent from both partitions. Any use of unlabeled evaluation-set trajectories during foundation-model pretraining must be disclosed when reporting results.

## Data and model availability

This repository is intended to provide code for harmonization, pretraining, representation extraction, and downstream evaluation. Access to original ICU datasets depends on the policies of each data provider. Do not upload restricted patient-level records, label tables derived from restricted data, or patient-level embeddings unless redistribution is explicitly permitted.

**Pretrained weights:** A public download link has not yet been provided in this repository overview. Please refer to future releases when weights are made available.

## Citation

If you use LICFM or HarmoICU, please cite the associated paper once its bibliographic details are available and acknowledge the original ICU data providers as required by their licenses and data-use agreements.

**Paper title:** *An EHR foundation model for clinical decision-making in intensive care*  
**Citation:** Coming soon.

## License

See the repository's `LICENSE` file once an open-source license has been selected. The availability of source code on GitHub does not by itself grant unrestricted rights to redistribute third-party clinical data or pretrained weights.
