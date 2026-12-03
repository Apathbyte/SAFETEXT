# SAFETEXT
### Uncovering Negative Transfer and Feature Reliability in Selective Text Classification Under Distribution Shift

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Research-Ongoing-blue)

## Overview
SAFETEXT is an empirical investigation of auxiliary failure estimation, negative transfer, and feature reliability in selective text classification under distribution shift.

Rather than focusing exclusively on classification accuracy, SAFETEXT investigates whether machine learning classifiers can reliably identify potentially incorrect predictions when evaluated on unfamiliar data. The framework examines whether supplementary document and classifier diagnostics improve selective reliability beyond conventional confidence margins.

The experimental findings demonstrate that additional failure information does not necessarily improve reliability and may introduce negative transfer when the evaluation distribution changes.

## Research Objectives
- Investigate whether source-trained auxiliary failure estimators improve confidence-based selective classification.
- Examine the transferability of auxiliary diagnostic features under distribution shift.
- Evaluate bounded residual corrections as a mechanism for mitigating auxiliary-induced ranking deterioration.
- Distinguish the effects of training-set size, temporal composition, and evaluation protocols.
- Investigate whether the observed behavior generalizes across classical and Transformer-based language models.

## Research Contributions
1. **Auxiliary-Induced Negative Transfer:** Empirical evidence that auxiliary failure estimation can improve historical benchmark performance while deteriorating selective reliability on newly acquired external data.
2. **Bounded Residual Ranking:** Evaluation of bounded corrections that restrict auxiliary modifications to existing classifier-confidence rankings and partially mitigate external deterioration.
3. **Feature Transferability:** Genuine feature-subset refitting and margin-conditioned statistical analysis to distinguish beneficial and harmful auxiliary diagnostics.
4. **Controlled Temporal Evaluation:** Matched training-size and class-composition experiments investigating the influence of temporal information on classification and selective reliability.
5. **Evaluation Integrity:** Duplicate-contamination screening, source-only model selection, frozen external evaluation, paired bootstrap analysis, and reproducibility checks.

## Datasets

| Dataset | Task | Classes |
|---|---|---:|
| Multi-Domain Sentiment: Books | Sentiment classification | 2 |
| Multi-Domain Sentiment: DVD | Sentiment classification | 2 |
| Multi-Domain Sentiment: Electronics | Sentiment classification | 2 |
| Multi-Domain Sentiment: Kitchen | Sentiment classification | 2 |
| 20 Newsgroups | Topic classification | 20 |
| Wild-Time HuffPost | News classification | 11 |
| CivilComments-WILDS | Toxicity classification | 2 |
| Amazon Reviews 2023 | External sentiment evaluation | 2 |

The initial standardized dataset inventory contains 538,746 records across four benchmark families. A separately acquired cohort of 10,000 Amazon reviews is used for external sentiment evaluation.

CivilComments is evaluated using a reconstructed experimental protocol rather than the original official leaderboard protocol.

## Experimental Framework

```mermaid
flowchart TD
    A[Dataset preparation] --> B[Source-fitted TF-IDF]
    B --> C[Logistic Regression]
    B --> D[Linear SVM]
    C --> E[Source-only error observations]
    D --> E
    E --> F[Confidence margin]
    E --> G[Auxiliary diagnostics]
    F --> H[Failure-risk ranking]
    G --> H
    H --> I[Frozen-method evaluation]
    I --> J[Statistical and explanatory analysis]
```

The framework includes source-only classifier development, cross-fitted and forward-time error observations, auxiliary failure estimation, bounded residual ranking, frozen external evaluation, genuine feature ablation, and controlled temporal analysis.

## Machine Learning Models

| Parameter | Logistic Regression | Linear SVM |
|---|---|---|
| Representation | TF-IDF | TF-IDF |
| Regularization | L2 | L2 |
| Candidate C values | 0.5, 2.0 | 0.5, 2.0 |
| Maximum iterations | 1200 | 4000 |
| Loss | Logistic | Squared hinge |
| Selection metric | Validation Macro-F1 | Validation Macro-F1 |
| Random seed | 42 | 42 |

The shared TF-IDF configuration includes a maximum of 60,000 features, unigrams and bigrams, a minimum document frequency of three, and sublinear term-frequency scaling.

## Auxiliary Diagnostic Features
- Classifier confidence margin
- Document character count
- Document word count
- TF-IDF nonzero feature count
- Out-of-vocabulary rate
- Classifier disagreement
- Zero-vector indicator

## Evaluation Metrics
- Accuracy
- Macro-F1
- Balanced accuracy
- Area Under the Risk-Coverage Curve (AURC)
- Excess AURC (E-AURC)
- Error-detection AUROC
- Error-detection AUPRC
- Selective risk at fixed coverage

## Experimental Results

### Base Classifier Performance

| Configuration | LR Macro-F1 | SVM Macro-F1 |
|---|---:|---:|
| Books | 0.7715 | 0.7730 |
| DVD | 0.7925 | 0.7939 |
| Electronics | 0.8217 | 0.8275 |
| Kitchen | 0.8496 | 0.8511 |
| 20 Newsgroups | 0.6724 | 0.6881 |
| HuffPost | 0.5444 | 0.5539 |
| CivilComments | 0.7365 | 0.7488 |
| Mean | 0.7412 | 0.7480 |

### Selective Classification Reliability

| Method | Historical AURC | External AURC |
|---|---:|---:|
| Raw margin | 0.092818 | **0.052116** |
| Learned auxiliary risk | 0.092426 | 0.053284 |
| Bounded residual ranking | **0.092298** | 0.052751 |
| Ambiguity-gated residual | 0.092348 | 0.052782 |

Lower AURC indicates better selective reliability. Historical results average 14 classifier-configuration comparisons, while external results average eight sentiment comparisons. Absolute AURC values across these cohorts are not directly comparable because the underlying error rates and evaluation configurations differ.

### Key Findings
- Bounded residual ranking improves upon raw confidence margin in 12 of 14 historical comparisons.
- The historical advantage does not persist on the external sentiment cohort.
- Bounded corrections partially mitigate auxiliary-induced deterioration but remain inferior to raw margin externally.
- Removing TF-IDF nonzero count eliminates approximately 83% of the full-feature estimator deterioration relative to raw margin.
- Classifier disagreement provides a small exploratory improvement in external failure ranking.
- Training-set size and temporal composition both influence classification and selective reliability.

The feature-level findings remain exploratory and do not establish causal feature importance.

## Ongoing Research
The current investigation is being extended to RoBERTa-base to evaluate whether auxiliary-induced negative transfer is specific to sparse lexical classifiers or generalizes to pretrained contextual language models.

The extension investigates:
- Matched comparisons between LR, Linear SVM, and RoBERTa.
- Cross-fitted neural failure observations.
- Architecture-specific uncertainty diagnostics.
- Genuine neural feature ablation.
- Independent external evaluation.
- Paired cross-architecture statistical analysis.

Neural auxiliary-estimation results are not yet established.

## Installation

Clone the repository:

```bash
git clone https://github.com/Apathbyte/SAFETEXT.git
cd SAFETEXT
```

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate the environment using Fish shell:

```fish
source .venv/bin/activate.fish
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Transformer experiments, a CUDA-compatible PyTorch installation and a supported NVIDIA GPU are recommended.

## Running the Experiments
The experimental notebooks were developed primarily for Kaggle.

1. Configure the required dataset inputs.
2. Execute the notebooks in their numerical order, respecting their upstream artifact dependencies.
3. Retain generated datasets, fitted models, manifests, and evaluation outputs required by subsequent notebooks.
4. Configure input and output paths when executing outside Kaggle.
5. Enable GPU acceleration for Transformer experiments.

The notebooks contain integrity checks, source-target partition validation, metric reconciliation, and experimental manifests.

## Reproducibility
SAFETEXT uses fixed random seeds, source-only hyperparameter selection, frozen classifiers, recorded dataset partitions, SHA-256 integrity verification, and paired statistical comparisons.

The repository provides the experimental notebook source. Datasets, trained weights, and intermediate experimental archives are not included. Reproducing the reported results requires the corresponding data sources and upstream artifacts.

The included Transformer notebook is a pilot configuration and does not reproduce the full multi-seed experiment without additional configuration.

The external evaluation protocol includes non-exposure declarations that must be completed truthfully. Re-evaluation of previously examined data does not constitute new independent confirmation.

## Authors
- **Bidhan Thapa** — Algoma University, Canada

## License
The original source code is distributed under the MIT License. Third-party datasets, pretrained models, and external resources remain subject to their respective licenses and usage restrictions.

## Acknowledgments
This research uses publicly available benchmark datasets and open-source scientific computing and machine learning libraries. We acknowledge the respective dataset creators and software contributors.
