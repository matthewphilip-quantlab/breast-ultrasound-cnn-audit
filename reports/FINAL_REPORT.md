# Final report: data leakage and generalisation of a breast ultrasound CNN

**Author:** Philip Matthew. **Date:** 2 January 2027. **Status:** complete.

> **Research and portfolio project. Not for clinical use.**

Contents: [1. Summary](#1-summary) · [2. Questions and rules](#2-questions-and-decision-rules) · [3. Data](#3-data) · [4. Methods](#4-methods) · [5. Results](#5-results) · [6. Results that were not shown](#6-results-that-were-not-shown) · [7. Limits](#7-limits) · [8. Conclusion](#8-conclusion) · [9. Changes to the plan](#9-changes-to-the-plan) · [10. Plan and key decisions in English](#10-plan-and-key-decisions-in-english) · [11. How AI was used](#11-how-ai-was-used) · [12. Sources](#12-sources) · [Appendix](#appendix-where-each-number-comes-from)

## 1. Summary

This project trained a ResNet-18 to separate benign from malignant breast lesions on ultrasound images. A high score was not the goal. The goal was to measure how much a score can mislead.

| Question | Main result, AUROC difference (95% CI) | Decision under the locked rule |
|---|---|---|
| **H1.** Do near-duplicates of the test images in the training data raise the score? | 0.031 (0.013 to 0.058) | Supported |
| **H2.** Does the score drop on patients from another country? | 0.151 (0.101 to 0.204) | Supported |
| **H3.** Is there information about the class outside the lesion? | 0.224 (0.161 to 0.285) | Supported. The source of the information is unknown |

- **H1:** with the twins of the test images in training, the AUROC was 0.976 (0.960–0.990). Without them it was 0.945 (0.913–0.969).
- **H2:** the AUROC was 0.972 (0.950–0.991) on BUSI (Egypt) and 0.822 (0.771–0.867) on BrEaST (Poland). Sensitivity at the fixed threshold was 78.0% (71.4–84.3%) on BrEaST, although the threshold was chosen for at least 90% on BUSI.
- **H3:** with the lesion covered by a box, the AUROC was still 0.820 (0.776–0.859).
- **Text test:** synthetic text and measurement lines moved the model towards benign. On the same images, sensitivity went from 96.1% (122 of 127) to 74.0% (94 of 127).
- Several secondary results were **not shown**, for example the effect of cleaning the data. They are listed in [section 6](#6-results-that-were-not-shown).

All BUSI scores are **development performance**, not performance on new patients. BUSI has no patient IDs.

## 2. Questions and decision rules

Each hypothesis has one primary comparison. The rules were written before the matching results were seen. CI means a 95% confidence interval.

| Hypothesis | Primary comparison | Supported if |
|---|---|---|
| H1, leakage raises the score | AUROC of scenario A − scenario B | Lower limit of the CI is above 0 |
| H2, the score drops on external data | AUROC on BUSI without text − AUROC on BrEaST | Lower limit of the CI is above 0 |
| H3, there is information outside the lesion | AUROC of version K − version M | Lower limit of the CI is above 0 |

**"Not shown"** means that the CI includes 0. It does not mean that there is no difference. The study may be too small to see it.

There is no correction for multiple tests.

## 3. Data

| | BUSI (Egypt) | BrEaST (Poland) | BUS-BRA (Brazil) |
|---|---|---|---|
| Role | Training and development | External test, primary for H2 | External test, secondary |
| Used | 457 images: 296 benign, 161 malignant | 252 patients: 154 benign, 98 malignant | 1,064 patients (1,875 images): 722 benign, 342 malignant |
| Patient IDs | None | Yes, one image per patient | Yes |
| Source of the labels | Not described in its paper | 197 biopsy, 55 follow-up | Biopsy |
| Text or measurement lines | 125 of 457 images | None, already filtered out | In 49 of 50 sampled images |

**Cleaning of BUSI.** The 647 raw benign and malignant images were reduced to 457 with a published list of problems. Duplicates, images of the armpit, images with a needle and images with conflicting labels were removed.

**Twins.** A twin is a copy of an image, or another image that seems to show the same lesion. Besides the copies in the published list, 350 candidate pairs were found by image similarity. Philip checked 137 of them by eye. The other 213 pairs were treated as uncertain.

**Folds.** The raw images were split into 5 folds. A group is a block of 10 neighbouring file numbers of one class, and a group is never split over two folds. A purge list then removes images from the training data of a fold if they are:

- a certain or uncertain twin of a test image,
- linked to a test image through a chain of twins, or
- in the same class with a file number 1 or 2 away from a test image.

**External data.** In Phase 1 only file counts, checksums, image sizes, formats and class counts were recorded. The one exception was a sheet of 50 random BUS-BRA images without labels, used to look for text and lines. Philip then moved both datasets away until the test.

## 4. Methods

- **Input:** grayscale, 224 × 224 pixels, aspect ratio kept, black padding.
- **Baselines:** image size, texture features, and logistic regression on a frozen ResNet-18.
- **Main model:** ResNet-18, pretrained on ImageNet and fine-tuned on clean BUSI images. EfficientNet-B0 was the comparison.
- **Training:** AdamW, 30 epochs, no early stopping. One of 4 settings was chosen per fold with an inner 3-fold split of the training data. The test fold was never used to choose anything.
- **Models:** 5 folds × 3 seeds = 15 models. Scores use the mean logit of the 3 seeds.
- **Threshold:** the highest logit with a sensitivity of at least 90% on the BUSI test folds. It is -2.757, a probability of 0.060. It was fixed before the external test.
- **Metrics:** AUROC is the mean over the 5 folds. AUPRC is reported with the prevalence. Brier score, calibration slope and calibration intercept describe the probabilities.
- **Confidence intervals:** 2,000 bootstrap samples, of image groups in BUSI and of patients in the external data. Differences on the same images are paired. The CIs do not include the variation between training runs, so they may be too narrow.
- **Freeze:** models, threshold, recalibration and code were fixed in tag `freeze-v1`, which was pushed before the external data were opened. Each external dataset was scored once.

**Design of H1.** All scenarios are scored on the same 457 images with the same folds. Only the training data differ.

| Scenario | Training data |
|---|---|
| B | Raw images outside the test fold and outside the purge list |
| A | B plus every certain twin of the test images. The same number of other images of the same class is removed, so A and B have equal size |
| C | The clean images of B. This is the main model |
| C2 | C plus the images that were purged only because of an uncertain pair |

**Design of H3.** The model was trained again for each image version and tested on the same version. The box has the same size in every image: 128 pixels, or 32.7% of the canvas. The 93 images with a larger lesion were left out of all versions, so 364 images remain.

**Design of the text test.** Synthetic text and measurement lines were drawn on the 332 test images without any. The same image was then scored with and without them. Model C is the main model. Model T was trained only on images without text.

## 5. Results

### 5.1 Baselines and main model

AUROC on the 457 clean BUSI images:

| Model | AUROC (95% CI) |
|---|---|
| Image size only | 0.505 (0.417–0.586) |
| Presence of text or lines only | 0.548 (0.486–0.611) |
| Texture features | 0.830 (0.766–0.880) |
| Frozen ResNet-18 | 0.886 (0.844–0.922) |
| EfficientNet-B0 | 0.944 (0.913–0.966) |
| **ResNet-18, main model** | **0.949 (0.913–0.975)** |

- ResNet-18 scored higher than the frozen ResNet-18: 0.063 (0.036 to 0.092).
- A difference between EfficientNet-B0 and ResNet-18 was not shown: -0.006 (-0.022 to 0.011).
- On BUSI, the threshold gave a sensitivity of 90.1% (82.9–95.2%) and a specificity of 86.1% (81.0–90.8%). The threshold was chosen on these images, so these values are probably too good.
- The AUROC of ResNet-18 was 0.972 (0.950–0.991) on images without text and 0.852 (0.689–0.954) on images with text. The second value is exploratory and its CI is wide.
- The probabilities of ResNet-18 were too extreme: calibration slope 0.478 (0.387–0.641) and intercept 0.966 (0.032–1.858). The ideal values are 1 and 0. The Brier score was 0.085 (0.056–0.117) and the AUPRC 0.920 (0.870–0.966).
- Control: after shuffling the training labels 100 times, the mean AUROC of the frozen ResNet-18 was 0.502, close to chance.

### 5.2 H1: twins in the training data raised the score

![AUROC of scenarios A, B and C on the left, with the differences A minus B and B minus C on the right](figures/h1_leakage.svg)

| Scenario | AUROC (95% CI) |
|---|---|
| A, with twins of the test images | 0.976 (0.960–0.990) |
| B, without known twins | 0.945 (0.913–0.969) |
| C, clean images without known twins | 0.949 (0.913–0.975) |
| C2, C with uncertain pairs | 0.957 (0.932–0.977) |

| Comparison | AUROC difference (95% CI) | Reading |
|---|---|---|
| **A − B, primary** | **0.031 (0.013 to 0.058)** | Leakage raised the score. H1 is supported |
| B − C, secondary | -0.004 (-0.013 to 0.006) | An effect of cleaning was not shown |
| C2 − C, sensitivity test | 0.008 (-0.003 to 0.025) | A difference was not shown. This does not mean that uncertain pairs are safe |

**Where the increase appeared:**

| Test images | A (95% CI) | B (95% CI) | A − B (95% CI) |
|---|---|---|---|
| 135 with a twin in A | 1.000 (1.000–1.000) | 0.929 (0.862–0.979) | 0.071 (0.021 to 0.138) |
| 322 without a twin | 0.958 (0.934–0.976) | 0.949 (0.919–0.972) | 0.009 (-0.001 to 0.022) |

- The increase was seen on images with a twin. It was not shown on the other images.
- Scenario A ranked all 135 images with a twin without an error, so its bootstrap interval cannot show any uncertainty.
- An exploratory measure points the same way. The mean logit moved in the correct direction by 2.02 (1.34 to 2.79) on images with a twin, and by 0.10 (-0.09 to 0.30) on the others.
- A and B have the same number of images per class, but A has slightly fewer clean images, because most added twins are not clean images. Five test images also had a twin with the opposite label in A, which could make the effect look slightly smaller.
- Scenario A adds every certain twin on purpose. The effect of an ordinary random split may differ.

**Illustration only.** A random split of all 647 raw images gave a mean AUROC of 0.974. Its test images are different, so it must not be compared with A, B or C.

### 5.3 H2: the score dropped on external data

![AUROC on BUSI, BrEaST and BUS-BRA on the left, with the differences on the right](figures/h2_external.svg)

| Comparison | BUSI (95% CI) | External (95% CI) | Difference (95% CI) |
|---|---|---|---|
| **BrEaST, primary** | 0.972 (0.950–0.991) | 0.822 (0.771–0.867) | **0.151 (0.101 to 0.204)** |
| BUS-BRA, secondary | 0.949 (0.913–0.975) | 0.756 (0.727–0.785) | 0.193 (0.146 to 0.234) |

- **H2 is supported.** The BUSI side of the primary comparison uses the 332 images without text, because BrEaST has no text either.
- The difference combines country, device, patients and labelling. Their separate effects are unknown.
- The BUS-BRA result is an estimate without a decision. Its difference also includes text and measurement lines.
- For BUS-BRA, one random image per patient was used, repeated 200 times and averaged.

**Main external performance: ensemble of all 15 models.** This is separate from H2. It must not be subtracted from the BUSI scores, because the ensemble was used only on external data.

| Metric | BrEaST (95% CI) | BUS-BRA (95% CI) |
|---|---|---|
| Prevalence of malignant | 38.9% | 32.1% |
| AUROC | 0.841 (0.787–0.889) | 0.781 (0.748–0.813) |
| AUPRC | 0.749 (0.676–0.823) | 0.627 (0.575–0.683) |
| Brier score, before recalibration | 0.195 (0.158–0.236) | 0.209 (0.192–0.227) |
| Brier score, after | 0.166 (0.138–0.196) | 0.178 (0.165–0.192) |
| Calibration slope, before (ideal 1) | 0.367 (0.278–0.488) | 0.354 (0.296–0.420) |
| Calibration slope, after | 0.768 (0.581–1.021) | 0.740 (0.619–0.878) |
| Calibration intercept, before (ideal 0) | 1.360 (0.805–1.909) | 1.862 (1.625–2.095) |
| Calibration intercept, after | 0.367 (0.128–0.597) | 0.498 (0.391–0.600) |

The recalibration was fitted on BUSI and applied unchanged: probability = expit(0.102 + 0.478 × logit). It does not change AUROC or AUPRC. After it, the estimates were closer to ideal, but the predicted probabilities of malignancy were still too low on average in both datasets.

**Sensitivity and specificity** at the fixed BUSI threshold, as the mean of the 5 fold models:

| Dataset | Sensitivity (95% CI) | Specificity (95% CI) |
|---|---|---|
| BrEaST | 78.0% (71.4–84.3%) | 72.1% (65.8–77.5%) |
| BUS-BRA | 66.9% (62.8–70.9%) | 71.7% (68.8–74.6%) |

The whole CI of sensitivity was below 90% in both datasets.

**Spread between fold models.** On BrEaST, the AUROC ranged from 0.800 to 0.837. On BUS-BRA, the fold 4 model was much weaker: AUROC 0.675 and sensitivity 46.2%, while the other four ranged from 0.760 to 0.796 in AUROC. The cause was not investigated, because no new analysis was allowed after the scores were seen.

**Additional result.** When the logits of all images of a BUS-BRA patient were averaged, the ensemble had an AUROC of 0.801 (0.770–0.829). This is not comparable with BUSI, which is scored per image.

### 5.4 H3: there was information outside the lesion

![AUROC of the five image versions on the left, with the differences K minus M and K+ minus M+ on the right](figures/h3_outside_lesion.svg)

| Version | Content | AUROC, 364 images (95% CI) | AUROC, 259 images without text (95% CI) |
|---|---|---|---|
| F | Whole image | 0.942 (0.901–0.969) | 0.963 (0.929–0.986) |
| K | Lesion covered by a grey box | 0.820 (0.776–0.859) | 0.851 (0.800–0.898) |
| K+ | Box, plus the column below it | 0.790 (0.747–0.826) | 0.807 (0.750–0.857) |
| M | Shape of the K box only, on black | 0.596 (0.531–0.658) | 0.620 (0.541–0.711) |
| M+ | Shape of the K+ box and column only, on black | 0.588 (0.524–0.645) | 0.618 (0.546–0.692) |

| Comparison | 364 images (95% CI) | 259 images without text (95% CI) |
|---|---|---|
| **K − M, primary** | **0.224 (0.161 to 0.285)** | 0.231 (0.141 to 0.306) |
| K+ − M+, secondary | 0.203 (0.146 to 0.261) | 0.188 (0.105 to 0.264) |

- **H3 is supported.** There was information about the class outside the lesion.
- The K+ − M+ result makes a shortcut more likely, but does not establish one.
- The information can be medically valid, for example in the tissue around the lesion. It can also be a shortcut, for example device settings or the same patient in two folds. This test cannot separate them.
- The original text in BUSI is not the only source, because the difference remained on images without text.
- The differences varied between folds: K − M from 0.107 to 0.321, and K+ − M+ from 0.004 to 0.379. Each test fold has only 17–23 malignant images.

### 5.5 Text test: annotations changed the model's output

![Sensitivity and specificity of the main model on the same images before and after synthetic text and lines](figures/text_annotations.svg)

Mean change in the logit. A negative value is a shift towards benign.

| Images, text and lines together | Mean change, model C (95% CI) |
|---|---|
| **All 332, primary** | **-2.57 (-2.98 to -2.16)** |
| Benign (205) | -0.68 (-1.19 to -0.24) |
| Malignant (127) | -5.61 (-5.93 to -5.28) |

| Model C at the fixed threshold | Original images | With text and lines | Change in percentage points (95% CI) |
|---|---|---|---|
| Sensitivity | 96.1% (122 of 127) | 74.0% (94 of 127) | -22.0 (-29.0 to -14.6) |
| Specificity | 87.3% (179 of 205) | 93.7% (192 of 205) | +6.3 (+2.9 to +10.3) |

The main model is affected by these annotations. 28 malignant images that were correct before became wrong.

**Lines and text separately, and the comparison model T:**

| Model | Annotation | Mean logit change (95% CI) | AUROC change (95% CI) |
|---|---|---|---|
| C | Both | -2.57 (-2.98 to -2.16) | -0.033 (-0.052 to -0.016) |
| C | Lines only | -0.98 (-1.30 to -0.68) | -0.028 (-0.048 to -0.015) |
| C | Text only | -1.64 (-1.83 to -1.46) | -0.003 (-0.008 to 0.003) |
| T | Both | -0.92 (-1.24 to -0.60) | -0.035 (-0.060 to -0.019) |
| T | Lines only | -0.64 (-0.95 to -0.33) | -0.038 (-0.065 to -0.021) |
| T | Text only | -0.29 (-0.34 to -0.25) | 0.001 (-0.001 to 0.004) |

- Text alone moved model C much more than model T. This fits the idea that C linked text with benign images, because text is more common on benign BUSI images (31% against 21%). This is not established, because T also had fewer training images.
- Lines affected both models. T never saw lines in training, so their effect does not have to come from the training data.
- The annotations are synthetic. The effect of real annotations may differ.

## 6. Results that were not shown

In each row the CI includes 0. **This is not evidence that the difference is zero.**

| Comparison | AUROC difference (95% CI) | Role |
|---|---|---|
| B − C, effect of cleaning the data | -0.004 (-0.013 to 0.006) | Secondary |
| C2 − C, effect of uncertain pairs | 0.008 (-0.003 to 0.025) | Sensitivity test |
| A − B on the 322 images without a twin | 0.009 (-0.001 to 0.022) | Secondary |
| EfficientNet-B0 − ResNet-18 | -0.006 (-0.022 to 0.011) | Model comparison |
| ResNet-18 − frozen ResNet-18, 125 images with text | 0.068 (-0.005 to 0.145) | Exploratory |
| Text only, AUROC change of model C | -0.003 (-0.008 to 0.003) | Secondary |
| Text only, AUROC change of model T | 0.001 (-0.001 to 0.004) | Secondary |

Three more results are in the same group:

- The effect of lines only on the specificity of model C was not shown: -2.4 (-6.8 to +1.3) percentage points.
- A score above chance was not shown for image size only (0.505 (0.417–0.586)) or for the presence of text only (0.548 (0.486–0.611)). Chance is 0.5.
- The exploratory logit margin on images without a twin was 0.10 (-0.09 to 0.30).

**How to read B − C.** It combines two things: problem images are removed, and the training set becomes smaller. They were not separated.

**How to read text only.** The AUROC change was not shown, but the logits clearly shifted. AUROC only looks at the order of the images. At a fixed threshold a shift can still change decisions.

Other secondary metrics, such as AUPRC, Brier score and calibration for every comparison, are in the tables in [`results/`](../results/).

## 7. Limits

- **BUSI has no patient IDs.** Images of one patient may be in two folds. The BUSI scores may be too high, which would make the H2 difference too large. In a rough worst case from the plan, with 1.3 images per patient, 34% of the test images have a sibling in training, and a true AUROC of 0.85 could look like 0.93.
- **Some twins are probably not known.** The search found most known copies, but it can miss pairs. The longest chain of twins has 17 images, which may not all show one lesion. This could make the H1 effect look smaller.
- **The cause of the external drop is unknown.** Country, device, patients and labelling all differ. In BUS-BRA there are also text and lines.
- **BrEaST is small:** 252 patients, 98 of them malignant. 55 labels come from follow-up, not biopsy.
- **H3 covers only small and medium lesions.** Of the 457 clean images, 93 were left out, and malignant images were left out more often.
- **The CIs may be too narrow.** They do not include the variation between training runs, and each fold has few groups of malignant images.
- **Many comparisons were made** without a correction.
- **The training data are small,** and the source of the BUSI labels is not described.
- **No review by a radiologist or other clinical expert is recorded.** The twin pairs were judged by an AI model and by Philip.
- **The order of the work was not verified by a third party.** The repository became public after Phase 4, so earlier dates come from the local git history. The Phase 5 commits were pushed together after scoring, and so were the Phase 6 results. Tag `freeze-v1` was pushed before the external data were opened.

## 8. Conclusion

On these data, near-duplicates in the training set raised the AUROC, and the AUROC dropped clearly on patients from another country. Models trained with the lesion covered still scored well above the shape of the cover alone, so there was information outside the lesion. The main model also reacted to synthetic text and measurement lines. A high score on BUSI alone says little about how such a model would do elsewhere.

The model is **not for clinical use**.

## 9. Changes to the plan

The plan is [`PRD.md`](../PRD.md). Version 1.0 was locked before any model was trained (tag `prd-v1`). Version 1.1 followed after Phase 4 (tag `prd-v1.1`). Times are Melbourne time (AEDT).

### Before any model was trained

| When | Change | Reason | What had been seen |
|---|---|---|---|
| 28 Dec 2026, 20:35 | "Twin" also covers different images that seem to show the same lesion | Such images can also leak information | No results |
| 28 Dec, 21:48 | 150 more candidate pairs were added. This replaced the rule to prepare 100 more, and no third round was allowed | An audit found same-lesion pairs that were not in the first 200 | AI ratings of the first 200 pairs |
| 28 Dec, 22:10 | The plan was that Philip checks all remaining pairs if 2 or more sampled "different" pairs turn out to be the same. This happened in both rounds (17 of 30 and 12 of 20). Instead, all 213 unchecked pairs were treated as uncertain and purged | Safer against leakage, and no more manual checking | **Philip's answers on the pairs** |
| 28 Dec, 22:10 | Groups became blocks of 10 file numbers plus a purge list, instead of clusters of twins. Scenarios A, B and C were rewritten to match. The sensitivity test with a block split became scenario C2 | Uncertain pairs no longer have to merge groups | **Philip's answers on the pairs** |
| 28 Dec, 22:40 | Chains of twins were purged too. Clean images of the test fold are never added to A | The Phase 1 audit found 29 such rows still in the training data | Phase 1 tables |
| 28 Dec, 22:40 | **The primary dataset for H2 changed from BUS-BRA to BrEaST**, with the BUSI side limited to images without text | 49 of 50 sampled BUS-BRA images have text or lines, and BrEaST has none. The cost was lower power: 48 to 64% instead of 83 to 93% if the true difference is 0.07 | The sheet of 50 BUS-BRA images, no scores |
| 28 Dec, 23:32 | The plan was locked without waiting for expert input. Details of H3 could still change until Phase 5. No expert input is recorded in the log | Phase 1 had passed | No results |

### After some results were seen

| When | Change | Reason | What had been seen |
|---|---|---|---|
| 28 Dec, 23:40 | A bug in the calibration plot was fixed. Equal probabilities were split by file name, which contains the class | Bug. All scores stayed identical | **Phase 2 scores** |
| 29 Dec, 11:22 | An exploratory logit margin was added to H1 | The AUROC of C was already so high that perfect scores on the twin images would add only about 0.025 | **Phase 2 and 3 scores**, no Phase 4 scores |
| 29 Dec, after scoring | One extra calculation explained why A − B was larger than that estimate. It is in the Phase 4 report only and was not used for a conclusion | To explain an unexpected result | **Phase 4 scores** |
| 30 Dec, 21:52 | **H3 box size:** 80th instead of 95th percentile of the lesion size. The box colour, the background and the cut at the image edge were also fixed (version 1.1) | The larger box covered 65% of the canvas, above the limit of 50% in the plan. This was found from the lesion masks | **Phase 2–4 scores**, no Phase 5 training |
| 30 Dec, 22:03 | H3 was also computed on the 259 images without text. Proposed by Claude, approved by Philip | Original text was still visible in K and K+ | **Phase 2–4 scores**, no Phase 5 training |
| 30 Dec, 23:31 | Each Phase 5 test fold was predicted as one batch | A safety check stopped the first run, because rounding made the logits differ slightly from Phase 3 | **Phase 2–4 scores**, no Phase 5 scores |

The primary comparisons and decision rules of H1, H2 and H3 did not change after version 1.0.

**Details that the plan left open.** The training settings of Phase 3, the details of scenario A, the synthetic annotations and the external evaluation were each written down before their own results. Later phases were designed when the BUSI scores of earlier phases were already known. For example, the evaluation of the external data was fixed on 31 December, after all BUSI results but before any external image was scored.

**Corrections.** The text in the 50 BUS-BRA images was counted by Claude in a chat, not by Philip as first written. The number of images left out of H3 is 93, not about 91 as first estimated.

## 10. Plan and key decisions in English

The plan, the decision log and the phase reports are in Indonesian. This section summarises them.

**Plan ([`PRD.md`](../PRD.md)).** Measure two things: how much leakage raises the score, and how much the score drops in other countries. Poor results are reported too. The plan fixes the data, the cleaning, the three hypotheses, the decision rules, the metrics and the locking of the external data. Segmentation, the normal class, mixing datasets for training and clinical use are out of scope.

**Phases ([`PHASES.md`](../PHASES.md)).** Every phase stops with a report. The next one starts after Philip approves it.

| Phase | Content | Report (Indonesian) |
|---|---|---|
| 1 | Data, twins, folds | [Report](../results/phase_1/REPORT.md) |
| 2 | Baselines and evaluation code | [Report](../results/phase_2/REPORT.md) |
| 3 | Main model and threshold | [Report](../results/phase_3/REPORT.md) |
| 4 | H1 | [Report](../results/phase_4/REPORT.md) |
| 5 | H3 and text test | [Report](../results/phase_5/REPORT.md) |
| 6 | Freeze and H2 | [Report](../results/phase_6/REPORT.md) |
| 7 | Final report | This document |

**Key decisions ([`DECISIONS.md`](../DECISIONS.md)):**

- If Philip and Claude disagree on a pair, Philip's answer counts. Written before Philip started.
- All uncertain pairs are kept out of the training data.
- H2 uses the same kind of model on both sides. The ensemble is reported separately, because it would raise only the external score.
- A "not shown" result for H1 must not be written as "no leakage". The smallest difference that can be detected is about 0.02 to 0.05.
- Code and weight checksums are committed before the test scores are computed, from Phase 3 on.
- Each external dataset is scored once. After the predictions are saved, the script refuses a second run.
- After the external scores were seen, no new analysis was allowed.

## 11. How AI was used

AI did a large part of this work. The roles were:

| Who | Role |
|---|---|
| **Claude Code** (AI coding agent) | Wrote the code and tests, ran the training and evaluation, and wrote the phase reports and this report. Chose technical details that the instructions left open. Rated all 350 candidate pairs before Philip looked at them |
| **Claude in a chat** (AI assistant) | Helped design the study and audited the phases. Counted the text in the sheet of 50 BUS-BRA images |
| **Philip Matthew** | Brought the first design to the chat: the hypotheses H1, H2 and H3, the choice of BUSI and BrEaST, the baselines and the metrics. Made the decisions on the plan and its changes, and approved each phase. Checked 137 of the 350 candidate pairs by eye. Approved the example images of Phase 5. Kept the external data away and allowed their one-time use |

**What the decision log shows.** Up to the end of Phase 6, [`DECISIONS.md`](../DECISIONS.md) has 96 entries:

| Decided by | Entries |
|---|---|
| Philip | 40 |
| Claude, mostly technical details | 51 |
| Proposed by Claude, approved by Philip | 4 |
| Stated by the data source | 1 |

**Limits of this record:**

- The log does not list the design and audit work in the chat separately. It records those decisions under Philip's name. It mentions the chat only for the BUS-BRA count. The role of the chat is described here as Philip stated it.
- Philip brought the first design to the chat before this repository was created. This comes from Philip's own statement, not from `DECISIONS.md`.
- It has separate approval entries only for Phases 1, 5 and 6.
- Claude's ratings did not decide the status of any pair, but they decided which pairs Philip checked. Philip did not see them while checking, but knew that most pairs on the list had been rated as the same.
- Philip and Claude gave the same answer (same or different) on 75.4% of 134 compared pairs. The other 3 of the 137 checked pairs are not counted, as Philip decided ([`configs/data.yaml`](../configs/data.yaml)). This is not an accuracy.
- The code was written and tested by the same AI. The phase audits were done by Philip with an AI assistant, not by an independent person.

## 12. Sources

- **BUSI:** Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28, 104863 (2020). <https://doi.org/10.1016/j.dib.2019.104863>
- **Problems in BUSI:** Pawłowska A, Karwat P, Żołek N. Letter to the Editor. Re: "Dataset of breast ultrasound images". *Data in Brief* 48, 109247 (2023). <https://doi.org/10.1016/j.dib.2023.109247>. File list: <https://doi.org/10.17632/k8t3gnx9h6.1>
- **BrEaST:** Pawłowska A, Ćwierz-Pieńkowska A, Domalik A, et al. Curated benchmark dataset for ultrasound based breast lesion analysis. *Scientific Data* 11, 148 (2024). <https://doi.org/10.1038/s41597-024-02984-z>
- **BUS-BRA:** Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems. *Medical Physics* 51(4), 3110–3123 (2024). <https://doi.org/10.1002/mp.16812>

The details of the papers were checked with PubMed.

## Appendix: where each number comes from

`python reports/key_numbers.py` prints this table from the result files. [`tests/test_reports.py`](../tests/test_reports.py) checks it, and checks that the numbers in this report, the [model card](../MODEL_CARD.md) and the [README](../README.md) match it. Most rows are in `results/`. A few assumptions come from `PRD.md` or `DECISIONS.md`.

| Result | Value | File | Row |
|---|---|---|---|
| BUSI, raw benign and malignant images | 647 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=total, quantity=is_raw, column actual` |
| BUSI, clean images | 457 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=total, quantity=is_clean, column actual` |
| BUSI, clean benign images | 296 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=benign, quantity=clean, column actual` |
| BUSI, clean malignant images | 161 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=malignant, quantity=clean, column actual` |
| BUSI, clean benign images without text or lines | 205 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=benign, quantity=clean_no_annotation, column actual` |
| BUSI, clean malignant images without text or lines | 127 | [results/phase_1/count_check.csv](../results/phase_1/count_check.csv) | `label=malignant, quantity=clean_no_annotation, column actual` |
| BUSI, clean images without text or lines | 332 | [results/phase_5/summary.json](../results/phase_5/summary.json) | `path=, column n_annotated` |
| Candidate pairs checked by Philip | 137 | [data/manifests/pair_audit.csv](../data/manifests/pair_audit.csv) | `all rows` |
| Candidate pairs not checked by Philip | 213 | [results/phase_1/review_agreement.json](../results/phase_1/review_agreement.json) | `path=, column n_not_reviewed` |
| Test images with a twin in scenario A | 135 | [results/phase_4/decision.json](../results/phase_4/decision.json) | `path=, column test_images_with_twin` |
| Clean images used for H3 | 364 | [results/phase_5/summary.json](../results/phase_5/summary.json) | `path=, column n_kept` |
| Clean images left out of H3 | 93 | [results/phase_5/summary.json](../results/phase_5/summary.json) | `path=, column n_removed` |
| BrEaST, patients scored | 252 | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc, column n_patients` |
| BrEaST, prevalence of malignant | 38.9% | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc, column prevalence` |
| BUS-BRA, patients scored | 1,064 | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc, column n_patients` |
| BUS-BRA, prevalence of malignant | 32.1% | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc, column prevalence` |
| Same answer of Claude and Philip (same or different) | 75.4% | [results/phase_1/review_agreement.json](../results/phase_1/review_agreement.json) | `path=agreement.all, column percent_same_decision` |
| Image size only, AUROC | 0.505 (0.417–0.586) | [results/phase_2/metrics.csv](../results/phase_2/metrics.csv) | `baseline=image_size, subset=all_clean, metric=auroc` |
| Texture features, AUROC | 0.830 (0.766–0.880) | [results/phase_2/metrics.csv](../results/phase_2/metrics.csv) | `baseline=texture, subset=all_clean, metric=auroc` |
| Frozen ResNet-18, AUROC | 0.886 (0.844–0.922) | [results/phase_2/metrics.csv](../results/phase_2/metrics.csv) | `baseline=resnet18_frozen, subset=all_clean, metric=auroc` |
| Presence of text or lines only, AUROC | 0.548 (0.486–0.611) | [results/phase_2/metrics.csv](../results/phase_2/metrics.csv) | `baseline=has_annotation, subset=all_clean, metric=auroc` |
| Mean AUROC after shuffling the training labels 100 times | 0.502 | [results/phase_2/REPORT.md](../results/phase_2/REPORT.md) | `quote=0,502` |
| ResNet-18, AUROC, all clean images | 0.949 (0.913–0.975) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=all_clean, metric=auroc` |
| ResNet-18, AUROC, images without text | 0.972 (0.950–0.991) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=no_annotation, metric=auroc` |
| EfficientNet-B0, AUROC, all clean images | 0.944 (0.913–0.966) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=efficientnet_b0, subset=all_clean, metric=auroc` |
| ResNet-18, AUROC, images with text (exploratory) | 0.852 (0.689–0.954) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=with_annotation, metric=auroc` |
| ResNet-18, AUPRC, all clean images | 0.920 (0.870–0.966) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=all_clean, metric=auprc` |
| ResNet-18, Brier score, all clean images | 0.085 (0.056–0.117) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=all_clean, metric=brier` |
| ResNet-18, calibration slope, all clean images | 0.478 (0.387–0.641) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=all_clean, metric=calibration_slope` |
| ResNet-18, calibration intercept, all clean images | 0.966 (0.032–1.858) | [results/phase_3/metrics.csv](../results/phase_3/metrics.csv) | `model=resnet18, subset=all_clean, metric=calibration_intercept` |
| ResNet-18 − frozen ResNet-18, AUROC | 0.063 (0.036 to 0.092) | [results/phase_3/paired_differences.csv](../results/phase_3/paired_differences.csv) | `model_a=resnet18, model_b=resnet18_frozen, subset=all_clean, metric=auroc` |
| ResNet-18 − frozen ResNet-18, AUROC, images with text (exploratory) | 0.068 (-0.005 to 0.145) | [results/phase_3/paired_differences.csv](../results/phase_3/paired_differences.csv) | `model_a=resnet18, model_b=resnet18_frozen, subset=with_annotation, metric=auroc` |
| EfficientNet-B0 − ResNet-18, AUROC | -0.006 (-0.022 to 0.011) | [results/phase_3/paired_differences.csv](../results/phase_3/paired_differences.csv) | `model_a=efficientnet_b0, model_b=resnet18, subset=all_clean, metric=auroc` |
| Fixed threshold, logit | -2.757 | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=, column threshold_logit` |
| Fixed threshold, probability | 0.060 | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=, column threshold_probability` |
| Recalibration, intercept | 0.102 | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=recalibration, column intercept` |
| Recalibration, slope | 0.478 | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=recalibration, column slope` |
| BUSI, sensitivity, all clean images | 90.1% (82.9–95.2%) | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=operating_point.all_clean.sensitivity` |
| BUSI, specificity, all clean images | 86.1% (81.0–90.8%) | [results/phase_3/threshold.json](../results/phase_3/threshold.json) | `path=operating_point.all_clean.specificity` |
| Scenario A, AUROC | 0.976 (0.960–0.990) | [results/phase_4/metrics.csv](../results/phase_4/metrics.csv) | `scenario=A, metric=auroc` |
| Scenario B, AUROC | 0.945 (0.913–0.969) | [results/phase_4/metrics.csv](../results/phase_4/metrics.csv) | `scenario=B, metric=auroc` |
| Scenario C, AUROC | 0.949 (0.913–0.975) | [results/phase_4/metrics.csv](../results/phase_4/metrics.csv) | `scenario=C, metric=auroc` |
| Scenario C2, AUROC | 0.957 (0.932–0.977) | [results/phase_4/metrics.csv](../results/phase_4/metrics.csv) | `scenario=C2, metric=auroc` |
| A − B, AUROC | 0.031 (0.013 to 0.058) | [results/phase_4/paired_differences.csv](../results/phase_4/paired_differences.csv) | `scenario_a=A, scenario_b=B, metric=auroc` |
| B − C, AUROC | -0.004 (-0.013 to 0.006) | [results/phase_4/paired_differences.csv](../results/phase_4/paired_differences.csv) | `scenario_a=B, scenario_b=C, metric=auroc` |
| C2 − C, AUROC | 0.008 (-0.003 to 0.025) | [results/phase_4/paired_differences.csv](../results/phase_4/paired_differences.csv) | `scenario_a=C2, scenario_b=C, metric=auroc` |
| A, AUROC, test images with a twin | 1.000 (1.000–1.000) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=with_twin, quantity=auroc_a` |
| B, AUROC, test images with a twin | 0.929 (0.862–0.979) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=with_twin, quantity=auroc_b` |
| A − B, AUROC, test images with a twin | 0.071 (0.021 to 0.138) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=with_twin, quantity=difference` |
| A, AUROC, test images without a twin | 0.958 (0.934–0.976) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=without_twin, quantity=auroc_a` |
| B, AUROC, test images without a twin | 0.949 (0.919–0.972) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=without_twin, quantity=auroc_b` |
| A − B, AUROC, test images without a twin | 0.009 (-0.001 to 0.022) | [results/phase_4/twin_subsets.csv](../results/phase_4/twin_subsets.csv) | `images=without_twin, quantity=difference` |
| Mean logit margin A − B, test images with a twin (exploratory) | 2.02 (1.34 to 2.79) | [results/phase_4/margins.csv](../results/phase_4/margins.csv) | `images=with_twin, column mean_margin` |
| Mean logit margin A − B, test images without a twin (exploratory) | 0.10 (-0.09 to 0.30) | [results/phase_4/margins.csv](../results/phase_4/margins.csv) | `images=without_twin, column mean_margin` |
| Random split of the raw images, mean AUROC (illustration) | 0.974 | [results/phase_4/decision.json](../results/phase_4/decision.json) | `path=, column illustration_mean_auroc` |
| Largest possible AUROC gain in C from perfect scores on the twin images | 0.025 | [DECISIONS.md](../DECISIONS.md) | `quote=0,025` |
| Version F, AUROC, 364 images | 0.942 (0.901–0.969) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=F, subset=all_h3, metric=auroc` |
| Version F, AUROC, 259 images without text | 0.963 (0.929–0.986) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=F, subset=no_annotation, metric=auroc` |
| Version K, AUROC, 364 images | 0.820 (0.776–0.859) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=K, subset=all_h3, metric=auroc` |
| Version K, AUROC, 259 images without text | 0.851 (0.800–0.898) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=K, subset=no_annotation, metric=auroc` |
| Version K+, AUROC, 364 images | 0.790 (0.747–0.826) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=K+, subset=all_h3, metric=auroc` |
| Version K+, AUROC, 259 images without text | 0.807 (0.750–0.857) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=K+, subset=no_annotation, metric=auroc` |
| Version M, AUROC, 364 images | 0.596 (0.531–0.658) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=M, subset=all_h3, metric=auroc` |
| Version M, AUROC, 259 images without text | 0.620 (0.541–0.711) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=M, subset=no_annotation, metric=auroc` |
| Version M+, AUROC, 364 images | 0.588 (0.524–0.645) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=M+, subset=all_h3, metric=auroc` |
| Version M+, AUROC, 259 images without text | 0.618 (0.546–0.692) | [results/phase_5/h3_metrics.csv](../results/phase_5/h3_metrics.csv) | `version=M+, subset=no_annotation, metric=auroc` |
| K − M, AUROC, 364 images | 0.224 (0.161 to 0.285) | [results/phase_5/h3_differences.csv](../results/phase_5/h3_differences.csv) | `version_a=K, version_b=M, subset=all_h3, metric=auroc` |
| K − M, AUROC, 259 images without text | 0.231 (0.141 to 0.306) | [results/phase_5/h3_differences.csv](../results/phase_5/h3_differences.csv) | `version_a=K, version_b=M, subset=no_annotation, metric=auroc` |
| K+ − M+, AUROC, 364 images | 0.203 (0.146 to 0.261) | [results/phase_5/h3_differences.csv](../results/phase_5/h3_differences.csv) | `version_a=K+, version_b=M+, subset=all_h3, metric=auroc` |
| K+ − M+, AUROC, 259 images without text | 0.188 (0.105 to 0.264) | [results/phase_5/h3_differences.csv](../results/phase_5/h3_differences.csv) | `version_a=K+, version_b=M+, subset=no_annotation, metric=auroc` |
| Smallest K − M of one fold | 0.107 | [results/phase_5/REPORT.md](../results/phase_5/REPORT.md) | `quote=0,107` |
| Largest K − M of one fold | 0.321 | [results/phase_5/REPORT.md](../results/phase_5/REPORT.md) | `quote=0,321` |
| Smallest K+ − M+ of one fold | 0.004 | [results/phase_5/REPORT.md](../results/phase_5/REPORT.md) | `quote=0,004` |
| Largest K+ − M+ of one fold | 0.379 | [results/phase_5/REPORT.md](../results/phase_5/REPORT.md) | `quote=0,379` |
| Model C, mean logit change, text and lines, all images | -2.57 (-2.98 to -2.16) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=C, annotation=both, images=all, column mean_change` |
| Model C, mean logit change, text and lines, benign images | -0.68 (-1.19 to -0.24) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=C, annotation=both, images=benign, column mean_change` |
| Model C, mean logit change, text and lines, malignant images | -5.61 (-5.93 to -5.28) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=C, annotation=both, images=malignant, column mean_change` |
| Model C, mean logit change, lines only, all images | -0.98 (-1.30 to -0.68) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=C, annotation=lines, images=all, column mean_change` |
| Model C, mean logit change, text only, all images | -1.64 (-1.83 to -1.46) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=C, annotation=text, images=all, column mean_change` |
| Model T, mean logit change, text and lines, all images | -0.92 (-1.24 to -0.60) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=T, annotation=both, images=all, column mean_change` |
| Model T, mean logit change, lines only, all images | -0.64 (-0.95 to -0.33) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=T, annotation=lines, images=all, column mean_change` |
| Model T, mean logit change, text only, all images | -0.29 (-0.34 to -0.25) | [results/phase_5/text_logit_change.csv](../results/phase_5/text_logit_change.csv) | `model=T, annotation=text, images=all, column mean_change` |
| Model C, AUROC change, text and lines | -0.033 (-0.052 to -0.016) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=C, annotation=both, metric=auroc` |
| Model C, AUROC change, lines only | -0.028 (-0.048 to -0.015) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=C, annotation=lines, metric=auroc` |
| Model C, AUROC change, text only | -0.003 (-0.008 to 0.003) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=C, annotation=text, metric=auroc` |
| Model T, AUROC change, text and lines | -0.035 (-0.060 to -0.019) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=T, annotation=both, metric=auroc` |
| Model T, AUROC change, lines only | -0.038 (-0.065 to -0.021) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=T, annotation=lines, metric=auroc` |
| Model T, AUROC change, text only | 0.001 (-0.001 to 0.004) | [results/phase_5/text_metric_changes.csv](../results/phase_5/text_metric_changes.csv) | `model=T, annotation=text, metric=auroc` |
| Model C, sensitivity, original images | 96.1% (122 of 127) | [results/phase_5/text_operating_points.csv](../results/phase_5/text_operating_points.csv) | `model=C, annotation=original, metric=sensitivity` |
| Model C, sensitivity, text and lines | 74.0% (94 of 127) | [results/phase_5/text_operating_points.csv](../results/phase_5/text_operating_points.csv) | `model=C, annotation=both, metric=sensitivity` |
| Model C, change in sensitivity in percentage points, text and lines | -22.0 (-29.0 to -14.6) | [results/phase_5/text_operating_changes.csv](../results/phase_5/text_operating_changes.csv) | `model=C, annotation=both, metric=sensitivity, column difference` |
| Model C, specificity, original images | 87.3% (179 of 205) | [results/phase_5/text_operating_points.csv](../results/phase_5/text_operating_points.csv) | `model=C, annotation=original, metric=specificity` |
| Model C, specificity, text and lines | 93.7% (192 of 205) | [results/phase_5/text_operating_points.csv](../results/phase_5/text_operating_points.csv) | `model=C, annotation=both, metric=specificity` |
| Model C, change in specificity in percentage points, text and lines | +6.3 (+2.9 to +10.3) | [results/phase_5/text_operating_changes.csv](../results/phase_5/text_operating_changes.csv) | `model=C, annotation=both, metric=specificity, column difference` |
| Model C, change in specificity in percentage points, lines only | -2.4 (-6.8 to +1.3) | [results/phase_5/text_operating_changes.csv](../results/phase_5/text_operating_changes.csv) | `model=C, annotation=lines, metric=specificity, column difference` |
| Malignant images that became wrong with text and lines | 28 | [results/phase_5/text_operating_changes.csv](../results/phase_5/text_operating_changes.csv) | `model=C, annotation=both, metric=sensitivity, column n_became_wrong` |
| BUSI without text, AUROC, BUSI side of H2 | 0.972 (0.950–0.991) | [results/phase_6/breast/h2.csv](../results/phase_6/breast/h2.csv) | `quantity=auroc_busi_no_annotation` |
| BrEaST, AUROC, mean of the fold models | 0.822 (0.771–0.867) | [results/phase_6/breast/h2.csv](../results/phase_6/breast/h2.csv) | `quantity=auroc_breast` |
| BUSI − BrEaST, AUROC | 0.151 (0.101 to 0.204) | [results/phase_6/breast/h2.csv](../results/phase_6/breast/h2.csv) | `quantity=difference` |
| BrEaST, ensemble, AUROC | 0.841 (0.787–0.889) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc` |
| BrEaST, ensemble, AUPRC | 0.749 (0.676–0.823) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auprc` |
| BrEaST, ensemble, Brier score, before recalibration | 0.195 (0.158–0.236) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=brier` |
| BrEaST, ensemble, Brier score, after recalibration | 0.166 (0.138–0.196) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=brier` |
| BrEaST, ensemble, calibration slope, before recalibration | 0.367 (0.278–0.488) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=calibration_slope` |
| BrEaST, ensemble, calibration slope, after recalibration | 0.768 (0.581–1.021) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=calibration_slope` |
| BrEaST, ensemble, calibration intercept, before recalibration | 1.360 (0.805–1.909) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=calibration_intercept` |
| BrEaST, ensemble, calibration intercept, after recalibration | 0.367 (0.128–0.597) | [results/phase_6/breast/metrics.csv](../results/phase_6/breast/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=calibration_intercept` |
| BrEaST, sensitivity at the BUSI threshold | 78.0% (71.4–84.3%) | [results/phase_6/breast/operating_points.csv](../results/phase_6/breast/operating_points.csv) | `images=one_image_per_patient, model=per_fold_mean, metric=sensitivity` |
| BrEaST, specificity at the BUSI threshold | 72.1% (65.8–77.5%) | [results/phase_6/breast/operating_points.csv](../results/phase_6/breast/operating_points.csv) | `images=one_image_per_patient, model=per_fold_mean, metric=specificity` |
| BUSI, all clean images, AUROC, BUSI side of H2 | 0.949 (0.913–0.975) | [results/phase_6/busbra/h2.csv](../results/phase_6/busbra/h2.csv) | `quantity=auroc_busi_all_clean` |
| BUS-BRA, AUROC, mean of the fold models | 0.756 (0.727–0.785) | [results/phase_6/busbra/h2.csv](../results/phase_6/busbra/h2.csv) | `quantity=auroc_busbra` |
| BUSI − BUS-BRA, AUROC | 0.193 (0.146 to 0.234) | [results/phase_6/busbra/h2.csv](../results/phase_6/busbra/h2.csv) | `quantity=difference` |
| BUS-BRA, ensemble, AUROC | 0.781 (0.748–0.813) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auroc` |
| BUS-BRA, ensemble, AUPRC | 0.627 (0.575–0.683) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=auprc` |
| BUS-BRA, ensemble, Brier score, before recalibration | 0.209 (0.192–0.227) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=brier` |
| BUS-BRA, ensemble, Brier score, after recalibration | 0.178 (0.165–0.192) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=brier` |
| BUS-BRA, ensemble, calibration slope, before recalibration | 0.354 (0.296–0.420) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=calibration_slope` |
| BUS-BRA, ensemble, calibration slope, after recalibration | 0.740 (0.619–0.878) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=calibration_slope` |
| BUS-BRA, ensemble, calibration intercept, before recalibration | 1.862 (1.625–2.095) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=before, metric=calibration_intercept` |
| BUS-BRA, ensemble, calibration intercept, after recalibration | 0.498 (0.391–0.600) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=one_image_per_patient, model=ensemble_15, recalibration=after, metric=calibration_intercept` |
| BUS-BRA, sensitivity at the BUSI threshold | 66.9% (62.8–70.9%) | [results/phase_6/busbra/operating_points.csv](../results/phase_6/busbra/operating_points.csv) | `images=one_image_per_patient, model=per_fold_mean, metric=sensitivity` |
| BUS-BRA, specificity at the BUSI threshold | 71.7% (68.8–74.6%) | [results/phase_6/busbra/operating_points.csv](../results/phase_6/busbra/operating_points.csv) | `images=one_image_per_patient, model=per_fold_mean, metric=specificity` |
| BUS-BRA, ensemble, AUROC, mean of all images of a patient (additional) | 0.801 (0.770–0.829) | [results/phase_6/busbra/metrics.csv](../results/phase_6/busbra/metrics.csv) | `images=mean_of_patient_images, model=ensemble_15, recalibration=before, metric=auroc` |
| BrEaST, lowest AUROC of one fold model | 0.800 | [results/phase_6/breast/spread.csv](../results/phase_6/breast/spread.csv) | `unit=fold, value=4, column auroc` |
| BrEaST, highest AUROC of one fold model | 0.837 | [results/phase_6/breast/spread.csv](../results/phase_6/breast/spread.csv) | `unit=fold, value=3, column auroc` |
| BUS-BRA, AUROC of the fold 4 model | 0.675 | [results/phase_6/busbra/spread.csv](../results/phase_6/busbra/spread.csv) | `unit=fold, value=4, column auroc` |
| BUS-BRA, lowest AUROC of the other fold models | 0.760 | [results/phase_6/busbra/spread.csv](../results/phase_6/busbra/spread.csv) | `unit=fold, value=3, column auroc` |
| BUS-BRA, highest AUROC of one fold model | 0.796 | [results/phase_6/busbra/spread.csv](../results/phase_6/busbra/spread.csv) | `unit=fold, value=0, column auroc` |
| BUS-BRA, sensitivity of the fold 4 model | 46.2% | [results/phase_6/busbra/spread.csv](../results/phase_6/busbra/spread.csv) | `unit=fold, value=4, column sensitivity` |
| True difference assumed for the power of H2 | 0.07 | [PRD.md](../PRD.md) | `quote=0,07` |
| Assumed BUSI images per patient | 1.3 | [PRD.md](../PRD.md) | `quote=1,3` |
| Test images with a possible sibling in training, rough estimate | 34% | [PRD.md](../PRD.md) | `quote=34%` |
| Worst case, true AUROC | 0.85 | [PRD.md](../PRD.md) | `quote=0,85` |
| Worst case, AUROC that could be seen | 0.93 | [PRD.md](../PRD.md) | `quote=0,93` |
| Power of H2 with BrEaST | 48 to 64% | [PRD.md](../PRD.md) | `quote=48–64%` |
| Power of H2 with BUS-BRA | 83 to 93% | [PRD.md](../PRD.md) | `quote=83–93%` |
| Smallest H1 difference that can be detected, rough range | 0.02 to 0.05 | [PRD.md](../PRD.md) | `quote=0,02–0,05` |
| Benign BUSI images with text or lines | 31% | [PRD.md](../PRD.md) | `quote=31%` |
| Malignant BUSI images with text or lines | 21% | [PRD.md](../PRD.md) | `quote=21%` |
| H3 box, share of the canvas | 32.7% | [results/phase_5/summary.json](../results/phase_5/summary.json) | `path=, column box_share_of_canvas` |
