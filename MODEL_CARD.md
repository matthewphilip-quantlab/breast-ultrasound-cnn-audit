# Model card: ResNet-18 for benign and malignant breast lesions on ultrasound

> **Not for clinical use.** Do not use this model for any decision about a patient.

| | |
|---|---|
| Model | ResNet-18, pretrained on ImageNet, fine-tuned on BUSI. 15 models: 5 folds × 3 seeds |
| Input | One grayscale ultrasound image of a lesion, 224 × 224 pixels with black padding |
| Output | A logit for malignant. The external scores below use the mean logit of the 15 models |
| Author and date | Philip Matthew, December 2026, with AI tools (see the [report](reports/FINAL_REPORT.md#11-how-ai-was-used)) |
| Version | Git tag `freeze-v1`. Checksums are in [FREEZE.json](FREEZE.json). The weights are not in this repository |

## Intended use

- Research and teaching about data leakage, external testing and shortcuts.

## Must not be used for

- Diagnosis, screening, triage or any advice to patients.
- Images without a lesion. The model never saw the normal class.
- Ranking other models by comparing their scores with the BUSI scores below.

## Data

- **Training:** 457 clean BUSI images from Egypt, 296 benign and 161 malignant. BUSI has no patient IDs, and its paper does not describe the source of the labels.
- **External tests, each scored once:** BrEaST from Poland (252 patients) and BUS-BRA from Brazil (1,064 patients).

## Performance

Values are estimates with a 95% CI. BUSI is **development performance**, not performance on new patients.

| | BUSI, all clean images | BrEaST | BUS-BRA |
|---|---|---|---|
| AUROC, mean of the fold models | 0.949 (0.913–0.975) | 0.822 (0.771–0.867) | 0.756 (0.727–0.785) |
| AUROC, ensemble of 15 models | Not computed | 0.841 (0.787–0.889) | 0.781 (0.748–0.813) |
| Sensitivity, fold models | 90.1% (82.9–95.2%) | 78.0% (71.4–84.3%) | 66.9% (62.8–70.9%) |
| Specificity, fold models | 86.1% (81.0–90.8%) | 72.1% (65.8–77.5%) | 71.7% (68.8–74.6%) |

The threshold is a logit of -2.757. It was chosen on BUSI for a sensitivity of at least 90%, so the BUSI values are probably too good. It did not hold on external data. The primary external comparison uses BUSI images without text, with an AUROC of 0.972 (0.950–0.991). The drop to BrEaST was 0.151 (0.101 to 0.204).

## Calibration

Recalibration was fitted on BUSI: probability = expit(0.102 + 0.478 × logit).

| Ensemble | BrEaST | BUS-BRA |
|---|---|---|
| Slope before recalibration (ideal 1) | 0.367 (0.278–0.488) | 0.354 (0.296–0.420) |
| Slope after | 0.768 (0.581–1.021) | 0.740 (0.619–0.878) |
| Intercept before (ideal 0) | 1.360 (0.805–1.909) | 1.862 (1.625–2.095) |
| Intercept after | 0.367 (0.128–0.597) | 0.498 (0.391–0.600) |

The raw probabilities are too extreme. Even after recalibration, the probability of malignancy is too low on average in both datasets. Do not read the output as a risk.

## Known weaknesses

- **Other hospitals and devices:** the AUROC was clearly lower on both external datasets. The cause is unknown.
- **Text and measurement lines:** on the same images, synthetic ones lowered sensitivity from 96.1% (122 of 127) to 74.0% (94 of 127).
- **Information outside the lesion:** with the lesion covered, a retrained model still had an AUROC of 0.820 (0.776–0.859). This may be a shortcut.
- **Unstable between folds:** on BUS-BRA, one fold model had an AUROC of 0.675, while the others ranged from 0.760 to 0.796.
- **Not tested by patient group:** results by age, ethnicity or device were not studied.

Details, limits and sources of all numbers are in the [final report](reports/FINAL_REPORT.md).
