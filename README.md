<div align="center">

<p align="center">
  <img width="650" alt="DeepEHR" src="https://github.com/user-attachments/assets/dcae4b40-643e-4267-8421-f6983413359c" />
</p>

### DeepEHR: a lightweight EHR foundation model for decision support in ICUs

[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv)](https://arxiv.org/abs/2612.09222)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-DeepEHR-FFD21E?logo=huggingface)](https://huggingface.co/YXNTU/DeepEHR)
[![GitHub Stars](https://img.shields.io/github/stars/YXNTU/DeepEHR?logo=github)](https://github.com/YXNTU/DeepEHR)

[Overview](#overview) · [Framework](#framework) · [Results](#downstream-benchmark-results) · [Quick start](#quick-start) · [Repository structure](#repository-structure)

</div>

---

## Overview

**DeepEHR** is a lightweight electronic health record (EHR) foundation model for clinical decision support in intensive care units (ICUs). Its encoder has 5.45 million parameters and learns from structured clinical events recorded during the first 48 hours of an ICU stay. Once frozen, the encoder supports 134 clinical tasks across six task settings.

The project consists of three connected components:

1. **HarmoICU:** a reusable pipeline that maps clinical events from eight EHR databases to a shared set of event types and standardizes their times and values.
2. DeepEHR model and pretraining: a dual-branch hierarchical encoder that organizes events by event type and time window and learns to forecast future clinical observations.
3. Downstream evaluation: task-specific prediction heads trained on frozen ICU stay representations, with comparisons against eight EHR foundation models.

## HarmoICU: harmonizing eight ICU databases

<img width="1988" height="304" alt="ddadc387-5c72-4364-965e-c53257ba448c" src="https://github.com/user-attachments/assets/02734967-7ffb-47dd-8180-13246aa37d13" />


HarmoICU brings together 420,830 ICU stays and 348.7 million clinical events from MIMIC-III, MIMIC-IV, eICU, HiRID, SICdb, EHRSHOT, INSPIRE, and NWICU. The shared dictionary defines 226 clinical event types across four categories: 107 clinical observations (OBS), 97 medications (MED), 16 discrete procedures (PROC), and 6 continuous treatments (CONT).

Each event has a type, a time relative to ICU admission, and a value. Model inputs cover the first 48 hours of each stay or the period up to ICU discharge, whichever is shorter. The predefined split contains 336,706 training stays and 84,124 test stays. Access to the underlying clinical records is governed by each data provider.

For original data requirements, mapping policies, staged construction commands, and validation procedures, see [HarmoICU/README.md](HarmoICU/README.md).

## Framework

<img width="1269" height="418" alt="2832e3ab-ca66-4209-b178-c97f3044952f" src="https://github.com/user-attachments/assets/6a35aef0-5ca1-4380-84a6-a43e4d382b68" />


The two branches capture complementary structures in the same ICU record:

- **Event-type branch:** models the trajectory of each event type over time, then learns interactions across event types.
- **Time-window branch:** combines events within each one-hour window to characterize the local clinical state, then models how that state evolves across windows.

Position–time rotary attention (PTRA) encodes both chronological order and elapsed time. DeepEHR adds the two branch outputs element by element to produce a 768-dimensional ICU stay representation.

For implementation, training arguments, checkpoint management, and representation export, see [DeepEHR/README.md](DeepEHR/README.md).

### Pretraining dynamics

During self-supervised pretraining, DeepEHR encodes events before a randomly sampled cutoff. Given the type and time of a future observation, a three-component Gaussian mixture model predicts the distribution of its value. The training objective uses a censored negative log-likelihood and balances contributions across observation types and ICU stays.

<img width="1266" height="156" alt="e93c4e49-36f4-46aa-8d3b-28e269eeb8dc" src="https://github.com/user-attachments/assets/f6e79c4b-c97f-4c9e-8f68-6d4621e6a66f" />

## Downstream benchmark results

We compared DeepEHR with eight EHR foundation models, grouped by how they encode structured clinical events:

- Text-based EHR foundation models: ClinicalLongformer, MedBERT, MEME, and BioClinical ModernBERT.
- Structured EHR foundation models: CLMBR, MOTOR, Context Clues–GPT, and Context Clues–Mamba.

For all nine models, we froze the encoder and trained task-specific prediction heads on the extracted ICU stay representations. The main evaluation used five random seeds.

### Overall performance

DeepEHR achieved the highest mean performance in all six clinical task settings. It achieved an AUROC of 86.62% for in-hospital mortality, a linearly weighted Cohen’s κ of 0.3846 for remaining ICU length of stay, and a macro-AUROC of 67.99% for time to ICU readmission. Macro-AUROC reached 87.25% across 42 disease phenotypes, 78.48% across 3 procedure types, and 79.67% across 86 medication classes.

<img width="2092" height="1130" alt="97516ff0-ea19-4806-81c0-35c6062ec5aa" src="https://github.com/user-attachments/assets/647fb655-b32b-4cc9-a825-9000221fa322" />


### Performance on long clinical event sequences

We ranked ICU stays by clinical event count and evaluated 37 overlapping windows. DeepEHR ranked first in every window for mortality, remaining ICU length of stay, and medication prediction. Among the 10% of stays with the most events, it ranked first in five of the six settings.

<img width="1211" height="1070" alt="a0c1b37e-5438-4be6-990f-962ca97fff0f" src="https://github.com/user-attachments/assets/11ac8e52-8fcb-4fd3-a2d2-87ef2b0b575f" />

### Performance under rapid physiological changes

For each continuous observation type, we grouped ICU stays into five quintiles by the root mean square of successive differences (RMSSD) between consecutive hourly medians. Across the six settings, 27 distinct observation types met the inclusion criteria. After averaging over the eligible observation types in each setting, DeepEHR ranked first in all 30 comparisons, including all six settings in the quintile with the largest hourly changes.

<img width="1203" height="843" alt="35cfdf5e-3b94-4776-9d8b-625e239799b6" src="https://github.com/user-attachments/assets/10eccfd6-2fbd-4daf-acac-4327d8e71a9c" />

### Deployment resource requirements

DeepEHR used 5.45 million encoder parameters, compared with 108.31–149.01 million for the eight baselines. At the inference precision used for each model, DeepEHR occupied 10.42 MiB of GPU memory immediately after loading, compared with 359.54–564.77 MiB for the baselines.

<img width="2064" height="851" alt="bee880c1-2107-4210-bd43-83f0c648ecee" src="https://github.com/user-attachments/assets/6ede2274-aca5-4405-aa88-90bf67b89466" />

### Performance with limited labels

We trained prediction heads using 1%, 5%, 10%, 25%, and 50% of the labeled training pool shared by all nine models, averaging results over three random seeds. DeepEHR ranked first in 27 of 30 comparisons. With 10% of the labels, it outperformed every baseline trained with 50% of the labels for mortality, remaining ICU length of stay, ICU readmission, and disease phenotyping.

<img width="1319" height="913" alt="4bfa95a2-1b5b-4182-93ce-629f974a575a" src="https://github.com/user-attachments/assets/41e62f5e-f248-481b-b7cd-c71e8db8375a" />

### ICU stay representation visualization

Each point represents an ICU stay in a shared two-dimensional UMAP projection. Colors indicate the observed outcome class for mortality, remaining ICU length of stay, and readmission, or the prediction error for disease phenotyping, procedure prediction, and medication prediction.

<img width="1823" height="1152" alt="48cd893a-22c1-4f2f-9e3b-6f6f075cd7c4" src="https://github.com/user-attachments/assets/3625202b-f023-4e03-a90c-4607e9f2c2d9" />

For task definitions, data alignment, evaluation metrics, and executable downstream commands, see [DeepEHR_test/README.md](DeepEHR_test/README.md).

## Repository structure

```text
DeepEHR/
├── README.md                    # Project overview (this file)
├── requirements.txt             # Shared Python dependencies
├── figures/                     # Figures displayed in this README
├── HarmoICU/                    # Multi-database harmonization and dataset construction
│   └── README.md
├── DeepEHR/                     # DeepEHR model, pretraining and representation export
│   └── README.md
└── DeepEHR_test/                # Downstream training and evaluation
    └── README.md
```

| Component | What it provides | Detailed instructions |
|:--|:--|:--|
| HarmoICU | Source-database processing, clinical-event harmonization, label generation, and dataset packaging | [HarmoICU README](HarmoICU/README.md) |
| DeepEHR | Model implementation, input conversion, self-supervised pretraining, and embedding export | [Model and pretraining README](DeepEHR/README.md) |
| DeepEHR_test | Downstream prediction heads, metrics, evaluation and result checks | [Downstream evaluation README](DeepEHR_test/README.md) |

## Quick start

### 1. Clone and prepare the environment

```bash
git clone https://github.com/YXNTU/DeepEHR.git
cd DeepEHR
conda create -n DeepEHR python=3.10 -y
conda activate DeepEHR
pip install -r requirements.txt
```

> GPU note: Install a PyTorch build compatible with your CUDA driver and system using the [official PyTorch instructions](https://pytorch.org/get-started/locally/) before installing the remaining dependencies. The provided environment snapshot was developed with Python 3.10; a fresh-platform installation should be verified before large-scale experiments.

### 2. Prepare the harmonized dataset

Obtain any required source-database credentials and source files through the original data providers. Follow the [HarmoICU data preparation guide](HarmoICU/README.md) to organize raw data, run Stage 1 processing, construct Stage 2 events and labels, and package the 48-hour model inputs.

### 3. Pretrain DeepEHR and export ICU stay representations

Follow [DeepEHR/README.md](DeepEHR/README.md) to convert the harmonized input into the model-specific representation, verify its dependencies, run pretraining, and export ICU stay embeddings.

### 4. Reproduce downstream evaluation

Follow [DeepEHR_test/README.md](DeepEHR_test/README.md) to align exported embeddings by `SAMPLE_ID`, run the supported clinical task heads, and inspect saved predictions and metrics.

## Data Availability

- MIMIC-III: https://physionet.org/content/mimiciii/1.4/
- MIMIC-IV: https://physionet.org/content/mimiciv/
- eICU: https://physionet.org/content/eicu-crd/
- HiRID: https://physionet.org/content/hirid/1.1.1/
- SICdb: https://www.sicdb.com/
- EHRSHOT: https://som-shahlab.github.io/ehrshot-website/docs/intro/dataset/
- INSPIRE: https://physionet.org/content/inspire/
- NWICU: https://physionet.org/content/nwicu-northwestern-icu/0.1.0/


Pretrained Weights: The pretrained DeepEHR model weights used in this study are available on [Hugging Face](https://huggingface.co/YXNTU/DeepEHR).

## Citation
If you find DeepEHR helpful in your research, please cite our paper:

```bibtex
@article{yang2026ehr,
  title={{DeepEHR}: a lightweight {EHR} foundation model for decision support in {ICUs}},
  author={Yang, Xiao and Zhao, Xuejiao and Shen, Zhiqi},
  journal={arXiv preprint arXiv:2612.09222},
  year={2026}
}
```
