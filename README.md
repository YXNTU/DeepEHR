<div align="center">

<p align="center">
  <img width="650" alt="DeepEHR" src="https://github.com/user-attachments/assets/dcae4b40-643e-4267-8421-f6983413359c" />
</p>

### An EHR foundation model for clinical decision-making in intensive care

[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv)](https://arxiv.org/abs/2612.09222)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-DeepEHR-FFD21E?logo=huggingface)](https://huggingface.co/YXNTU/DeepEHR)
[![GitHub Stars](https://img.shields.io/github/stars/YXNTU/DeepEHR?logo=github)](https://github.com/YXNTU/DeepEHR)

[Overview](#overview) · [Framework](#framework) · [Results](#downstream-benchmark-results) · [Quick start](#quick-start) · [Repository structure](#repository-structure)

</div>

---

## Overview

**DeepEHR** is a ICU foundation model. It operates on structured clinical events, including physiological observations, medication administrations, procedures, and continuous interventions.

The project consists of three connected components:

1. **HarmoICU:** a multi-database processing pipeline that harmonizes heterogeneous ICU records into a common event representation.
2. **DeepEHR model and pretraining:** a dual-view encoder that models ICU records by event type and by event time, trained using a self-supervised observation-forecasting objective.
3. **Downstream evaluation:** a unified patient-representation benchmark spanning clinical outcomes, disease phenotyping, and intervention-related prediction.

The current HarmoICU dataset contains **420,830 ICU stays** from eight source databases, with approximately **348.7 million events** in the first 48 hours of ICU admission and 226 harmonized event types (107 observations, 97 medications, 16 discrete procedures, and 6 continuous interventions). The original source data are subject to their respective access conditions; this repository provides the processing and modeling code, not unrestricted copies of those clinical records.

## HarmoICU: harmonizing eight ICU databases

<img width="1965" height="675" alt="36211249-851c-47f7-a765-9f675424d170" src="https://github.com/user-attachments/assets/21a1b2c5-c8cd-44ef-acf4-27a7efabce96" />



The harmonized event categories are **OBS** (observations), **MED** (medication administrations), **PROC** (discrete procedures), and **CONT** (continuous treatments). For downstream prediction, the model uses events in the window **0 ≤ HOURS < 48**. 

For original data requirements, mapping policies, staged construction commands, and validation procedures, see **[HarmoICU/README.md](HarmoICU/README.md)**.

## Framework

<img width="1767" height="546" alt="image" src="https://github.com/user-attachments/assets/424aa3b5-eb8a-4c1b-8647-8ade446420ce" />

The two branches capture complementary structures:

- **Type-first view:** longitudinal changes within each clinical event type, followed by aggregation across event types.
- **Time-first view:** clinical events within short time windows, followed by aggregation across time windows.

The model produces a **768-dimensional patient representation** for downstream tasks. For implementation, training arguments, checkpoint management, and representation export, see **[DeepEHR/README.md](DeepEHR/README.md)**. 

### Pretraining dynamics

<img width="1940" height="579" alt="image" src="https://github.com/user-attachments/assets/75d069a7-e18c-4473-ae9f-3a7c03f5f777" />

## Downstream benchmark results

DeepEHR is systematically evaluated against three categories of baselines: deep learning models, clinical text-based models, and EHR foundation models, under a unified downstream evaluation framework.

### Clinical outcome prediction

<img width="1341" height="513" alt="image" src="https://github.com/user-attachments/assets/2559f2ad-ae5c-4d33-9d23-2ce4e9118645" />


### Disease phenotyping

<img width="957" height="484" alt="image" src="https://github.com/user-attachments/assets/8bbd025c-94c1-49ab-b36c-42015f804d0a" />


### Procedure and medication prediction

<img width="1230" height="617" alt="image" src="https://github.com/user-attachments/assets/1686ebe5-c164-4d37-843a-c5ed31286c5e" />


### Patient representation visualization

<img width="1313" height="800" alt="image" src="https://github.com/user-attachments/assets/fc9c9cdb-c691-4cd1-bf9d-eb8e54ea269e" />


For task definitions, data alignment, evaluation metrics, and executable downstream commands, see **[DeepEHR_test/README.md](DeepEHR_test/README.md)**.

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
| **HarmoICU** | Source-database processing, clinical-event harmonization, label generation, and dataset packaging | [HarmoICU README](HarmoICU/README.md) |
| **DeepEHR** | Model implementation, input conversion, self-supervised pretraining, and embedding export | [Model and pretraining README](DeepEHR/README.md) |
| **DeepEHR_test** | Patient-level downstream prediction heads, metrics, evaluation and result checks | [Downstream evaluation README](DeepEHR_test/README.md) |

## Quick start

### 1. Clone and prepare the environment

```bash
git clone https://github.com/YXNTU/DeepEHR.git
cd DeepEHR
conda create -n DeepEHR python=3.10 -y
conda activate DeepEHR
pip install -r requirements.txt
```

> **GPU note:** Install a PyTorch build compatible with your CUDA driver and system using the [official PyTorch instructions](https://pytorch.org/get-started/locally/) before installing the remaining dependencies. The provided environment snapshot was developed with Python 3.10; a fresh-platform installation should be verified before large-scale experiments.

### 2. Prepare the harmonized dataset

Obtain any required source-database credentials and source files through the original data providers. Follow the **[HarmoICU data preparation guide](HarmoICU/README.md)** to organize raw data, run Stage 1 processing, construct Stage 2 events and labels, and package the 48-hour model inputs.

### 3. Pretrain DeepEHR and export patient representations

Follow **[DeepEHR/README.md](DeepEHR/README.md)** to convert the harmonized input into the model-specific representation, verify its dependencies, run pretraining, and export patient embeddings. 

### 4. Reproduce downstream evaluation

Follow **[DeepEHR_test/README.md](DeepEHR_test/README.md)** to align exported embeddings by `SAMPLE_ID`, run the supported clinical task heads, and inspect saved predictions and metrics.

## Data Availability

- **MIMIC-III:** https://physionet.org/content/mimiciii/1.4/
- **MIMIC-IV:** https://physionet.org/content/mimiciv/
- **eICU:** https://physionet.org/content/eicu-crd/
- **HiRID:** https://physionet.org/content/hirid/1.1.1/
- **SICdb:** https://www.sicdb.com/
- **EHRSHOT:** https://som-shahlab.github.io/ehrshot-website/docs/intro/dataset/
- **INSPIRE:** https://physionet.org/content/inspire/
- **NWICU:** https://physionet.org/content/nwicu-northwestern-icu/0.1.0/


**Pretrained Weights:** The pretrained DeepEHR model weights used in this study are available on [Hugging Face](https://huggingface.co/YXNTU/DeepEHR) .

## Citation
## Citation
If you find EHRStruct helpful in your research, please cite our paper:

```bibtex
@misc{yang2026ehrfoundationmodelclinical,
      title={An EHR foundation model for clinical decision-making in intensive care}, 
      author={Xiao Yang and Xuejiao Zhao and Zhiqi Shen},
      year={2026},
      eprint={2612.09222},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.09222}, 
}


