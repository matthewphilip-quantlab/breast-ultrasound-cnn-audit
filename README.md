# Breast ultrasound CNN audit: data leakage and generalisation

> **Research and portfolio project, not a diagnostic tool.**

**Status: work in progress.** Phases 1–5 of 7 are finished. For Phase 6, the models and the evaluation code are frozen (tag `freeze-v1`). The external data have not been opened for testing, so there are no external results yet.

## Purpose

This project classifies breast lesions on ultrasound images as benign or malignant. A high score is not the goal. The goal is to measure two things:

1. How much the score rises when near-duplicates of the test images leak into the training data.
2. How much the score drops on patients from other countries.

A third question, tested in Phase 5, is whether there is information about the class outside the lesion, and whether text and measurement lines change the model's output. Poor results are reported too.

## Results so far (Phases 1–5)

All scores are **development performance** on BUSI, not performance on new patients. BUSI has no patient IDs, so images of one patient may be in both the training and the test data.

Scores are the mean AUROC over 5 test folds. Phases 2–4 use the same 457 clean images, and Phase 5 uses parts of them. The 95% confidence intervals (CI) come from 2,000 group bootstrap samples. They do not include the variation between training runs, so they may be too narrow. There is no correction for multiple tests.

### Phase 1: data and split

The 647 raw benign and malignant BUSI images were reduced to 457 clean images (296 benign, 161 malignant) with a published list of problems. Folds are split by group. Images that are too similar to a test image are removed from the training data of that fold.

### Phase 2: baselines

| Baseline | AUROC (95% CI) |
|---|---|
| Image size only | 0.505 (0.417–0.586) |
| Texture features | 0.830 (0.766–0.880) |
| Frozen ResNet-18 + logistic regression | 0.886 (0.844–0.922) |

### Phase 3: fine-tuned CNNs

Here and in Phases 4 and 5, each score uses the mean logit of 3 training seeds.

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

### Phase 5: is there information outside the lesion, and do annotations matter?

**Image versions.** ResNet-18 was trained again for each version below, and tested on the same version. This uses the 364 clean images (261 benign, 103 malignant) whose lesion fits in the box. As a sensitivity test, the scores were also computed on the 259 of these images without original text or measurement lines.

| Version | Content | AUROC, 364 images (95% CI) | AUROC, 259 images without text (95% CI) |
|---|---|---|---|
| F | Whole image | 0.942 (0.901–0.969) | 0.963 (0.929–0.986) |
| K | Lesion covered by a grey box | 0.820 (0.776–0.859) | 0.851 (0.800–0.898) |
| K+ | Box, plus the column below it | 0.790 (0.747–0.826) | 0.807 (0.750–0.857) |
| M | Shape of the K box only, on black | 0.596 (0.531–0.658) | 0.620 (0.541–0.711) |
| M+ | Shape of the K+ box and column only, on black | 0.588 (0.524–0.645) | 0.618 (0.546–0.692) |

| Comparison | AUROC difference, 364 images (95% CI) | AUROC difference, 259 images without text (95% CI) |
|---|---|---|
| **K − M, primary** | **0.224 (0.161 to 0.285)** | 0.231 (0.141 to 0.306) |
| K+ − M+, secondary | 0.203 (0.146 to 0.261) | 0.188 (0.105 to 0.264) |

Reading: there is information about the class outside the lesion. The K+ − M+ result makes a shortcut more likely, but does not prove one.

**Synthetic annotations.** Text and measurement lines were drawn on the 332 test images without any. The Phase 3 ResNet-18 then scored each image with and without them. A negative change means a shift towards benign.

| Images | Mean logit change (95% CI) |
|---|---|
| **All 332, primary** | **-2.57 (-2.98 to -2.16)** |
| Benign (205) | -0.68 (-1.19 to -0.24) |
| Malignant (127) | -5.61 (-5.93 to -5.28) |

| At the Phase 3 threshold | Original images | With annotations | Change in percentage points (95% CI) |
|---|---|---|---|
| Sensitivity | 96.1% (122 of 127) | 74.0% (94 of 127) | -22.0 (-29.0 to -14.6) |
| Specificity | 87.3% (179 of 205) | 93.7% (192 of 205) | +6.3 (+2.9 to +10.3) |

Reading: the model is affected by these annotations. It missed 28 malignant images that it had classified correctly before.

**Limits of Phase 5**

- The image-version results cover only 364 of the 457 clean images. The 93 images with a larger lesion were left out.
- The results differ between folds. K − M ranges from 0.107 to 0.321, and K+ − M+ from 0.004 to 0.379. Each test fold has only 17–23 malignant images.
- Information outside the lesion can be clinically valid, for example in the surrounding tissue. The test does not show what the information is, so a shortcut is not proven.
- The annotations are synthetic. The lines were drawn from the lesion masks and may differ from real ones, so the effect of real annotations may differ too.

## How the plan was locked

The hypotheses, metrics and decision rules are in [PRD.md](PRD.md).

- Tag `prd-v1`: version 1.0, locked before any model was trained.
- Tag `prd-v1.1`: version 1.1, after Phase 4 and before any Phase 5 training. It changes only details of hypothesis H3. The primary comparison and decision rule of H3 are unchanged.

Every decision is dated in [DECISIONS.md](DECISIONS.md). In Phases 3, 4 and 5, the code and the weight checksums were committed before the test scores were computed. This repository became public after Phase 4, so the earlier dates come from the local git history and were not verified by a third party. The Phase 5 training, scoring and result commits were pushed together after scoring, so the same applies to their order.

### Freeze before the external test

- Tag `freeze-v1`: the models, threshold, recalibration, preprocessing and evaluation code are frozen. No model has seen or scored an external image.
- [FREEZE.json](FREEZE.json) lists the checksums of the 15 ResNet-18 weight files, all code and settings, the library versions, and the checksums of both external datasets.
- In Phase 1, only file counts, checksums, image sizes, formats and class counts were recorded from the external data. The one exception is a sheet of 50 random BUS-BRA images without labels, used to check for text and measurement lines.
- `src/evaluate_external.py` stops if anything differs from the tag or from `FREEZE.json`. It scores each dataset once and logs every attempt.
- The script was tested on made-up images only. On the BUSI test images it gives the same logits as Phase 3, within 0.00001.

## Repository

| Path | Content |
|---|---|
| `src/`, `configs/`, `tests/` | Code, settings and tests |
| `data/manifests/` | Image lists, folds and checksums, without images |
| `results/phase_N/` | Result tables and one report per phase |
| `FREEZE.json` | Checksums of everything fixed before the external test |

The plan, decisions and reports are written in Indonesian. Images, masks and model weights are not included.

## Data sources

| Dataset | Role | Links |
|---|---|---|
| BUSI (Egypt) | Training and validation | [Paper](https://doi.org/10.1016/j.dib.2019.104863) |
| BUSI problem list | Cleaning | [Paper](https://doi.org/10.1016/j.dib.2023.109247), [file list](https://doi.org/10.17632/k8t3gnx9h6.1) |
| BrEaST (Poland) | External test, not used yet | [Paper](https://doi.org/10.1038/s41597-024-02984-z) |
| BUS-BRA (Brazil) | External test, not used yet | [Paper](https://doi.org/10.1002/mp.16812), [data](https://zenodo.org/records/8231412) |

Please get the images from the original sources and follow their licences.
