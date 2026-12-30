# Breast ultrasound CNN audit: data leakage and generalisation

> **Research and portfolio project, not a diagnostic tool.**

**Status: work in progress.** Phases 1–6 of 7 are finished. Only the final report (Phase 7) is left.

## Main result

The model was developed on images from Egypt (BUSI) and then scored once on patients from Poland (BrEaST), with everything frozen beforehand.

| Test images | AUROC (95% CI) |
|---|---|
| BUSI, 332 images without text (development performance) | 0.972 (0.950–0.991) |
| BrEaST, 252 patients | 0.822 (0.771–0.867) |
| **Difference** | **0.151 (0.101 to 0.204)** |

- **Hypothesis H2, that the score drops on external data, is supported.** The lower limit of the CI is above 0.
- **Sensitivity fell below its 90% target.** The threshold was chosen for a sensitivity of at least 90% on BUSI. On BrEaST it gave 78.0% (95% CI 71.4–84.3%).
- The test does not show why the score dropped. See [Phase 6](#phase-6-does-the-score-drop-on-external-data).

## Purpose

This project classifies breast lesions on ultrasound images as benign or malignant. A high score is not the goal. The goal is to measure two things:

1. How much the score rises when near-duplicates of the test images leak into the training data.
2. How much the score drops on patients from other countries.

A third question, tested in Phase 5, is whether there is information about the class outside the lesion, and whether text and measurement lines change the model's output. Poor results are reported too.

## Results by phase

All scores in Phases 1–5 are **development performance** on BUSI, not performance on new patients. BUSI has no patient IDs, so images of one patient may be in both the training and the test data.

In Phases 2–5, scores are the mean AUROC over 5 test folds. Phases 2–4 use the same 457 clean images, and Phase 5 uses parts of them. In all phases, the 95% confidence intervals (CI) come from 2,000 bootstrap samples, of image groups in BUSI and of patients in the external data. They do not include the variation between training runs, so they may be too narrow. There is no correction for multiple tests.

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

### Phase 6: does the score drop on external data?

Each external dataset was scored once with the frozen Phase 3 ResNet-18 models. Nothing was trained or tuned on external data.

**Primary test of H2: BrEaST.** Both sides use the same kind of model: the mean logit of 3 seeds per fold, then the mean AUROC over the 5 folds. The result is the table under [Main result](#main-result). BrEaST has no text or measurement lines, so it is compared with the 332 BUSI images without them. The difference of 0.151 (0.101 to 0.204) combines differences in country, device, patients and labelling.

**Secondary: BUS-BRA.** This is an estimate only, without a decision. The difference is a **combined shift, including text and measurement lines**, which were found in 49 of 50 sampled BUS-BRA images.

| Test images | AUROC (95% CI) |
|---|---|
| BUSI, all 457 clean images | 0.949 (0.913–0.975) |
| BUS-BRA, 1,064 patients, one random image per patient, mean of 200 repeats | 0.756 (0.727–0.785) |
| Difference | 0.193 (0.146 to 0.234) |

**Main external performance: ensemble of all 15 models.** This is separate from H2. It must not be subtracted from the BUSI scores, because the ensemble was used only on external data. The recalibration was fitted on BUSI and applied unchanged. It does not change AUROC or AUPRC.

| Metric | BrEaST (95% CI) | BUS-BRA (95% CI) |
|---|---|---|
| Prevalence of malignant | 38.9% | 32.1% |
| AUROC | 0.841 (0.787–0.889) | 0.781 (0.748–0.813) |
| AUPRC | 0.749 (0.676–0.823) | 0.627 (0.575–0.683) |
| Brier score, before recalibration | 0.195 (0.158–0.236) | 0.209 (0.192–0.227) |
| Brier score, after | 0.166 (0.138–0.196) | 0.178 (0.165–0.192) |
| Calibration slope, before | 0.367 (0.278–0.488) | 0.354 (0.296–0.420) |
| Calibration slope, after | 0.768 (0.581–1.021) | 0.740 (0.619–0.878) |
| Calibration intercept, before | 1.360 (0.805–1.909) | 1.862 (1.625–2.095) |
| Calibration intercept, after | 0.367 (0.128–0.597) | 0.498 (0.391–0.600) |

The ideal slope is 1 and the ideal intercept is 0. After recalibration the estimates are closer to ideal, but the predicted probabilities of malignancy are still too low on average in both datasets.

**Sensitivity and specificity** at the BUSI threshold, as the mean over the 5 fold models:

| Dataset | Sensitivity (95% CI) | Specificity (95% CI) |
|---|---|---|
| BrEaST (98 malignant, 154 benign patients) | 78.0% (71.4–84.3%) | 72.1% (65.8–77.5%) |
| BUS-BRA (342 malignant, 722 benign patients) | 66.9% (62.8–70.9%) | 71.7% (68.8–74.6%) |

**Spread between folds.** On BrEaST, the AUROC of the 5 fold models ranges from 0.800 to 0.837. On BUS-BRA, the fold 4 model is much weaker than the others: AUROC 0.675 against 0.760–0.796, and sensitivity 46.2% against 70.3–74.5%. The cause was not investigated, because no new analysis was allowed after the scores were seen.

**Limits of Phase 6**

- The cause of the drop is not separated. Country, device, patients and labelling all differ, and in BUS-BRA also text and measurement lines.
- BUSI has no patient IDs. Its score may be too high, which would make the differences too large.
- BrEaST is small: 252 patients, 98 of them malignant.
- The CIs do not include the variation between training runs.

All tables, the spread between seeds and the BUS-BRA results per patient are in the [Phase 6 report](results/phase_6/REPORT.md) (in Indonesian) and in `results/phase_6/`.

## How the plan was locked

The hypotheses, metrics and decision rules are in [PRD.md](PRD.md).

- Tag `prd-v1`: version 1.0, locked before any model was trained.
- Tag `prd-v1.1`: version 1.1, after Phase 4 and before any Phase 5 training. It changes only details of hypothesis H3. The primary comparison and decision rule of H3 are unchanged.

Every decision is dated in [DECISIONS.md](DECISIONS.md). In Phases 3, 4 and 5, the code and the weight checksums were committed before the test scores were computed. This repository became public after Phase 4, so the earlier dates come from the local git history and were not verified by a third party. The Phase 5 training, scoring and result commits were pushed together after scoring, so the same applies to their order. For Phase 6, the tag `freeze-v1` was pushed before the external data were opened. The Phase 6 results were pushed together after both datasets had been scored.

### Freeze before the external test

- Tag `freeze-v1`: the models, threshold, recalibration, preprocessing and evaluation code were frozen before any model had seen or scored an external image. They have not changed since.
- [FREEZE.json](FREEZE.json) lists the checksums of the 15 ResNet-18 weight files, all code and settings, the library versions, and the checksums of both external datasets.
- In Phase 1, only file counts, checksums, image sizes, formats and class counts were recorded from the external data. The one exception is a sheet of 50 random BUS-BRA images without labels, used to check for text and measurement lines.
- `src/evaluate_external.py` stops if anything differs from the tag or from `FREEZE.json`. It scores each dataset once and logs every attempt in [attempts.csv](results/phase_6/attempts.csv). Each dataset has one attempt, which finished without an error. The log covers only this script and is a plain text file, so it is not proof on its own.
- Before the external test, the script was tested only on made-up images and on BUSI. On the BUSI test images it gives the same logits as Phase 3, within 0.00001.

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
| BrEaST (Poland) | External test, primary for H2 | [Paper](https://doi.org/10.1038/s41597-024-02984-z), [data](https://doi.org/10.7937/9WKK-Q141) |
| BUS-BRA (Brazil) | External test, secondary | [Paper](https://doi.org/10.1002/mp.16812), [data](https://zenodo.org/records/8231412) |

Please get the images from the original sources and follow their licences.

### Licence and citation of the external datasets

BrEaST and BUS-BRA are both licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files `results/phase_6/breast/predictions.csv` and `results/phase_6/busbra/predictions.csv` contain the image names, the patient IDs of the dataset and the benign or malignant labels from these datasets. Changes made here: the labels are coded as 0 (benign) and 1 (malignant), the 4 normal images of BrEaST are left out, and the logits of the 15 models are added. The files contain no images and no other clinical data.

- **BrEaST:** Pawłowska A, Ćwierz-Pieńkowska A, Domalik A, Jaguś D, Kasprzak P, Matkowski R, Fura Ł, Nowicki A, Żołek N. Curated benchmark dataset for ultrasound based breast lesion analysis. *Scientific Data* 11, 148 (2024). https://doi.org/10.1038/s41597-024-02984-z. Data: The Cancer Imaging Archive, https://doi.org/10.7937/9WKK-Q141
- **BUS-BRA:** Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems. *Medical Physics* 51(4), 3110–3123 (2024). https://doi.org/10.1002/mp.16812. Data: Zenodo, https://doi.org/10.5281/zenodo.8231412
