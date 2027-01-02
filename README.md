# Breast ultrasound CNN audit: data leakage and generalisation

> **Research and portfolio project. Not for clinical use.**

**Status: complete.** [Final report](reports/FINAL_REPORT.md) · [Model card](MODEL_CARD.md)

## Purpose

This project trains a CNN to separate benign from malignant breast lesions on ultrasound images. A high score is not the goal. The goal is to measure how much such a score can mislead: through near-duplicate images in the training data, through a change of country, and through information outside the lesion.

The plan was locked before any model was trained. Poor results and results that were not shown are reported too.

## Three main findings

Values are AUROC differences with a 95% confidence interval (CI).

1. **Leakage raised the score by 0.031 (0.013 to 0.058).** Near-duplicates of the test images were swapped into the training data, while the number of training images and the test images stayed the same.
2. **The score dropped by 0.151 (0.101 to 0.204) on patients from another country.** The AUROC was 0.972 (0.950–0.991) on BUSI (Egypt) and 0.822 (0.771–0.867) on BrEaST (Poland). Sensitivity was 78.0% (71.4–84.3%), below the target of 90%.
3. **There was information about the class outside the lesion.** With the lesion covered, the AUROC was 0.820 (0.776–0.859). That is 0.224 (0.161 to 0.285) higher than with the shape of the cover alone. The source of this information is unknown.

In an extra test, synthetic text and measurement lines lowered the sensitivity on the same images from 96.1% (122 of 127) to 74.0% (94 of 127).

![AUROC on BUSI, BrEaST and BUS-BRA on the left, with the differences on the right](reports/figures/h2_external.svg)

![AUROC of scenarios A, B and C on the left, with the differences A minus B and B minus C on the right](reports/figures/h1_leakage.svg)

An effect of cleaning the data (B − C) was not shown: -0.004 (-0.013 to 0.006). This is not evidence that the difference is zero.

## Limits

- BUSI scores are **development performance**. BUSI has no patient IDs, so images of one patient may be in both training and test data.
- The cause of the drop on external data is unknown. Country, device, patients and labelling all differ.
- BrEaST is small: 252 patients.
- The CIs do not include the variation between training runs, and there is no correction for multiple tests.
- No review by a clinical expert is recorded.

More limits, all secondary results, the changes to the plan and the use of AI are in the [final report](reports/FINAL_REPORT.md).

## How to run

Python 3.13 was used, on a Mac with its GPU for training.

```bash
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Without any images,** draw the figures and check the numbers in the documents:

```bash
.venv/bin/python reports/make_figures.py
.venv/bin/python -m pytest tests/test_reports.py
```

**With the images,** put BUSI in `data/raw/busi/` and the [problem list](https://doi.org/10.17632/k8t3gnx9h6.1) in `data/raw/busi_issues/`. The exact paths are in [configs/data.yaml](configs/data.yaml). The steps of each phase are at the top of the scripts in `src/`, for example `src/train_cnn.py` and `src/evaluate_cnn.py`. They write to `results/`, so use a copy of the repository. The full test suite also needs the images. Tests that need the trained weights are skipped if the weights are missing.

The external evaluation (`src/evaluate_external.py`) refuses to run again, because each external dataset was scored once.

## Repository

| Path | Content |
|---|---|
| [reports/](reports/) | Final report, figures and the list of traced numbers |
| [MODEL_CARD.md](MODEL_CARD.md) | Use, limits and performance of the model |
| [src/](src/), [configs/](configs/), [tests/](tests/) | Code, settings and tests |
| [data/manifests/](data/manifests/) | Image lists, folds and checksums, without images |
| [results/](results/) | Result tables and one report per phase |
| [PRD.md](PRD.md), [PHASES.md](PHASES.md), [DECISIONS.md](DECISIONS.md) | Plan, phases and dated decisions |
| [FREEZE.json](FREEZE.json) | Checksums of everything fixed before the external test |

The plan, decisions and phase reports are in Indonesian. The final report has an [English summary](reports/FINAL_REPORT.md#10-plan-and-key-decisions-in-english). Images, masks and model weights are not included.

## Licence

The [MIT licence](LICENSE) covers **only the code** in this repository. The datasets keep their original licences. Please get the images from the original sources.

BrEaST and BUS-BRA are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files [BrEaST predictions](results/phase_6/breast/predictions.csv) and [BUS-BRA predictions](results/phase_6/busbra/predictions.csv) contain image names, the patient IDs of the dataset and labels from these datasets. Changes made here: labels are coded as 0 (benign) and 1 (malignant), the 4 normal images of BrEaST are left out, and the logits of the 15 models are added. The files contain no images and no other clinical data.

## Citation

**This project:** Matthew P. *Breast ultrasound CNN audit: data leakage and generalisation* (2027). <https://github.com/matthewphilip-quantlab/breast-ultrasound-cnn-audit>

**Datasets:**

- **BUSI:** Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. Dataset of breast ultrasound images. *Data in Brief* 28, 104863 (2020). <https://doi.org/10.1016/j.dib.2019.104863>
- **BUSI problem list:** Pawłowska A, Karwat P, Żołek N. Letter to the Editor. Re: "Dataset of breast ultrasound images". *Data in Brief* 48, 109247 (2023). <https://doi.org/10.1016/j.dib.2023.109247>
- **BrEaST:** Pawłowska A, Ćwierz-Pieńkowska A, Domalik A, Jaguś D, Kasprzak P, Matkowski R, Fura Ł, Nowicki A, Żołek N. Curated benchmark dataset for ultrasound based breast lesion analysis. *Scientific Data* 11, 148 (2024). <https://doi.org/10.1038/s41597-024-02984-z>. Data: The Cancer Imaging Archive, <https://doi.org/10.7937/9WKK-Q141>
- **BUS-BRA:** Gómez-Flores W, Gregorio-Calas MJ, Pereira WCA. BUS-BRA: A breast ultrasound dataset for assessing computer-aided diagnosis systems. *Medical Physics* 51(4), 3110–3123 (2024). <https://doi.org/10.1002/mp.16812>. Data: Zenodo, <https://doi.org/10.5281/zenodo.8231412>
