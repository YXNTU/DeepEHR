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

<!-- 插图 1/9 · Fig. 6a | HarmoICU 构建流程。仅裁取方法图上方的 a 面板，包含八个数据库、临床事件映射和标准化流程。 -->
<!-- <img width="100%" alt="Clinical event mapping and standardization across eight EHR databases" src="figures/harmoicu.png" /> -->

HarmoICU brings together 420,830 ICU stays and 348.7 million clinical events from MIMIC-III, MIMIC-IV, eICU, HiRID, SICdb, EHRSHOT, INSPIRE, and NWICU. The shared dictionary defines 226 clinical event types across four categories: 107 clinical observations (OBS), 97 medications (MED), 16 discrete procedures (PROC), and 6 continuous treatments (CONT).

Each event has a type, a time relative to ICU admission, and a value. Model inputs cover the first 48 hours of each stay or the period up to ICU discharge, whichever is shorter. The predefined split contains 336,706 training stays and 84,124 test stays. Access to the underlying clinical records is governed by each data provider.

For original data requirements, mapping policies, staged construction commands, and validation procedures, see [HarmoICU/README.md](HarmoICU/README.md).

## Framework

<!-- 插图 2/9 · Fig. 6b–c | DeepEHR 双分支架构与自监督预训练。将方法图中部的 b 面板和下方的 c 面板合成一张图，去掉 a 面板。 -->
<!-- <img width="100%" alt="DeepEHR event-type and time-window branches and probabilistic forecasting objective" src="figures/deepehr_framework.png" /> -->

The two branches capture complementary structures in the same ICU record:

- **Event-type branch:** models the trajectory of each event type over time, then learns interactions across event types.
- **Time-window branch:** combines events within each one-hour window to characterize the local clinical state, then models how that state evolves across windows.

Position–time rotary attention (PTRA) encodes both chronological order and elapsed time. DeepEHR adds the two branch outputs element by element to produce a 768-dimensional ICU stay representation.

For implementation, training arguments, checkpoint management, and representation export, see [DeepEHR/README.md](DeepEHR/README.md).

### Pretraining dynamics

During self-supervised pretraining, DeepEHR encodes events before a randomly sampled cutoff. Given the type and time of a future observation, a three-component Gaussian mixture model predicts the distribution of its value. The training objective uses a censored negative log-likelihood and balances contributions across observation types and ICU stays.

<!-- 插图 3/9 · Extended Data Fig. 3 | 自监督预训练曲线。保留预训练损失、学习率和临床观测预测误差三个面板。 -->
<!-- <img width="100%" alt="Training and validation loss, learning rate, and observation forecasting error over 100 epochs" src="figures/pretraining_dynamics.png" /> -->

## Downstream benchmark results

We compared DeepEHR with eight EHR foundation models, grouped by how they encode structured clinical events:

- Text-based EHR foundation models: ClinicalLongformer, MedBERT, MEME, and BioClinical ModernBERT.
- Structured EHR foundation models: CLMBR, MOTOR, Context Clues–GPT, and Context Clues–Mamba.

For all nine models, we froze the encoder and trained task-specific prediction heads on the extracted ICU stay representations. The main evaluation used five random seeds.

### Overall performance

DeepEHR achieved the highest mean performance in all six clinical task settings. It achieved an AUROC of 86.62% for in-hospital mortality, a linearly weighted Cohen’s κ of 0.3846 for remaining ICU length of stay, and a macro-AUROC of 67.99% for time to ICU readmission. Macro-AUROC reached 87.25% across 42 disease phenotypes, 78.48% across 3 procedure types, and 79.67% across 86 medication classes.

<!-- 插图 4/9 · Fig. 1 | 总体预测性能。放入九个模型在六类临床任务上的完整对比图。 -->
<!-- <img width="100%" alt="Predictive performance of all nine models across six clinical task settings" src="figures/overall_performance.png" /> -->

### Performance on long clinical event sequences

We ranked ICU stays by clinical event count and evaluated 37 overlapping windows. DeepEHR ranked first in every window for mortality, remaining ICU length of stay, and medication prediction. Among the 10% of stays with the most events, it ranked first in five of the six settings.

<!-- 插图 5/9 · Fig. 2 | 不同临床事件数量下的预测性能。保留六个面板中各模型的滑动窗口曲线及下方的性能差值曲线。 -->
<!-- <img width="100%" alt="Performance by event count and the difference between DeepEHR and the strongest baseline in each window" src="figures/performance_by_event_count.png" /> -->

### Performance under rapid physiological changes

For each continuous observation type, we grouped ICU stays into five quintiles by the root mean square of successive differences (RMSSD) between consecutive hourly medians. Across the six settings, 27 distinct observation types met the inclusion criteria. After averaging over the eligible observation types in each setting, DeepEHR ranked first in all 30 comparisons, including all six settings in the quintile with the largest hourly changes.

<!-- 插图 6/9 · Fig. 3 | 不同生理变化速度下的预测性能。使用 Q1 至 Q5 五等分的新版图，展示 DeepEHR 与各组最佳基线在六类任务上的表现。 -->
<!-- <img width="100%" alt="Mean performance of DeepEHR and the strongest baseline across five quintiles of physiological change" src="figures/physiological_change.png" /> -->

### Deployment resource requirements

DeepEHR used 5.45 million encoder parameters, compared with 108.31–149.01 million for the eight baselines. At the inference precision used for each model, DeepEHR occupied 10.42 MiB of GPU memory immediately after loading, compared with 359.54–564.77 MiB for the baselines.

<!-- 插图 7/9 · Fig. 4 | 部署资源比较。保留编码器参数量和模型加载后 GPU 显存占用两个面板。 -->
<!-- <img width="100%" alt="Encoder parameter counts and GPU memory usage after loading for all nine models" src="figures/deployment_resources.png" /> -->

### Performance with limited labels

We trained prediction heads using 1%, 5%, 10%, 25%, and 50% of the labeled training pool shared by all nine models, averaging results over three random seeds. DeepEHR ranked first in 27 of 30 comparisons. With 10% of the labels, it outperformed every baseline trained with 50% of the labels for mortality, remaining ICU length of stay, ICU readmission, and disease phenotyping.

<!-- 插图 8/9 · Fig. 5 | 有限标注数据下的预测性能。放入九个模型在五种标注比例和六类任务上的排名图。 -->
<!-- <img width="100%" alt="Model rankings across five fractions of the common labeled training pool" src="figures/label_efficiency.png" /> -->

### ICU stay representation visualization

Each point represents an ICU stay in a shared two-dimensional UMAP projection. Colors indicate the observed outcome class for mortality, remaining ICU length of stay, and readmission, or the prediction error for disease phenotyping, procedure prediction, and medication prediction.

<!-- 插图 9/9 · Extended Data Fig. 1 | ICU 住院记录表示的 UMAP 可视化。保留按结局类别或预测误差着色的六个面板。 -->
<!-- <img width="100%" alt="The same UMAP projection of DeepEHR representations colored by outcome class or prediction error" src="figures/representation.png" /> -->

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
