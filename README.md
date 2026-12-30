# Breast ultrasound CNN audit: data leakage and generalisation

> **Research and portfolio project, not a diagnostic tool.**

**Status: work in progress.** Phases 1–4 of 7 are finished. The external data tests have not been done yet.

## Purpose

This project classifies breast lesions on ultrasound images as benign or malignant. A high score is not the goal. The goal is to measure two things:

1. How much the score rises when near-duplicates of the test images leak into the training data.
2. How much the score drops on patients from other countries.

A third question, planned for Phase 5, is whether the model uses information outside the lesion. Poor results will be reported too.

## Results so far (Phases 1–4)

All scores are **development performance** on BUSI, not performance on new patients. BUSI has no patient IDs, so images of one patient may be in both the training and the test data.

Scores are the mean AUROC over 5 test folds on the same 457 clean images. The 95% confidence intervals (CI) come from 2,000 group bootstrap samples. They do not include the variation between training runs, so they may be too narrow. There is no correction for multiple tests.

### Phase 1: data and split

The 647 raw benign and malignant BUSI images were reduced to 457 clean images (296 benign, 161 malignant) with a published list of problems. Folds are split by group. Images that are too similar to a test image are removed from the training data of that fold.

### Phase 2: baselines

| Baseline | AUROC (95% CI) |
|---|---|
| Image size only | 0.505 (0.417–0.586) |
| Texture features | 0.830 (0.766–0.880) |
| Frozen ResNet-18 + logistic regression | 0.886 (0.844–0.922) |

### Phase 3: fine-tuned CNNs

Each score uses the mean logit of 3 training seeds.

| Model | AUROC (95% CI) |
|---|---|
| ResNet-18 (main model) | 0.949 (0.913–0.975) |
| EfficientNet-B0 | 0.944 (0.913–0.966) |

ResNet-18 scored 0.063 higher than the frozen ResNet-18 (95% CI 0.036–0.092).

### Phase 4: does leakage raise the score?

Only the training data differ between these scenarios. A and B have the same number of training images per class.

| Scenario | Training data | AUROC (95% CI) |
|---|---|---|
| A | B with twins of the test images swapped in | 0.976 (0.960–0.990) |
| B | Raw images, without twins of the test images | 0.945 (0.913–0.969) |
| C | Clean images only (the Phase 3 model) | 0.949 (0.913–0.975) |

| Comparison | AUROC difference (95% CI) | Reading |
|---|---|---|
| **A − B, primary** | **0.031 (0.013 to 0.058)** | Leakage raised the score |
| B − C, secondary | -0.004 (-0.013 to 0.006) | No effect of cleaning was shown |

Scenario A adds every known twin of the test images on purpose. The size of the effect may differ for an ordinary random split.

## How the plan was locked

The hypotheses, metrics and decision rules are in [PRD.md](PRD.md).

- Tag `prd-v1`: version 1.0, locked before any model was trained.
- Tag `prd-v1.1`: version 1.1, after Phase 4 and before any Phase 5 training. It changes only details of hypothesis H3. The primary comparison and decision rule of H3 are unchanged.

Every decision is dated in [DECISIONS.md](DECISIONS.md). In Phases 3 and 4, the code and the weight checksums were committed before the test scores were computed. This repository became public after Phase 4, so the earlier dates come from the local git history and were not verified by a third party.

The two external datasets stay locked until the models, threshold and evaluation code are frozen. Each will be scored once.

## Repository

| Path | Content |
|---|---|
| `src/`, `configs/`, `tests/` | Code, settings and tests |
| `data/manifests/` | Image lists, folds and checksums, without images |
| `results/phase_N/` | Result tables and one report per phase |

The plan, decisions and reports are written in Indonesian. Images, masks and model weights are not included.

## Data sources

| Dataset | Role | Links |
|---|---|---|
| BUSI (Egypt) | Training and validation | [Paper](https://doi.org/10.1016/j.dib.2019.104863) |
| BUSI problem list | Cleaning | [Paper](https://doi.org/10.1016/j.dib.2023.109247), [file list](https://doi.org/10.17632/k8t3gnx9h6.1) |
| BrEaST (Poland) | External test, not used yet | [Paper](https://doi.org/10.1038/s41597-024-02984-z) |
| BUS-BRA (Brazil) | External test, not used yet | [Paper](https://doi.org/10.1002/mp.16812), [data](https://zenodo.org/records/8231412) |

Please get the images from the original sources and follow their licences.
