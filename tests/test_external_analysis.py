"""Tests of the Phase 6 analysis on made-up predictions, with independent calculations."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import src.evaluate_external as external
from src.data.common import ROOT, load_config
from src.evaluation import calibration_curve
from src.train_cnn import load_settings

FOLDS, SEEDS = range(5), range(3)
COLUMNS = [external.logit_column(k, s) for k in FOLDS for s in SEEDS]


@pytest.fixture(scope="module")
def settings():
    ev = {**load_config("configs/baselines.yaml")["evaluation"], "n_bootstrap": 150}
    ext = load_config("configs/external.yaml")
    ext["one_image_per_patient"]["n_repeats"] = 20
    return load_settings(), ext, ev


def make_table(max_images, n_patients=90, seed=0):
    """Return predictions of 15 models, with 1 to max_images images per patient."""
    rng, rows = np.random.default_rng(seed), []
    for p in range(n_patients):
        for i in range(rng.integers(1, max_images + 1)):
            rows.append((f"p{p:03d}_{i}", f"p{p:03d}", int(p % 3 == 0)))
    table = pd.DataFrame(rows, columns=["image_id", "patient_id", "y"])
    common = 1.5 * table["y"].to_numpy() - 1 + rng.normal(size=len(table))
    logits = common[:, None] + 0.5 * rng.normal(size=(len(table), 15))
    return pd.concat([table, pd.DataFrame(logits, columns=COLUMNS)], axis=1)


def slow_auroc(y, score):
    """Count the pairs one by one."""
    pairs = [(a > b) + 0.5 * (a == b) for a in score[y == 1] for b in score[y == 0]]
    return sum(pairs) / len(pairs)


def expand(weights):
    """Return the image rows of one sample, with repeats."""
    return np.repeat(np.arange(len(weights)), weights.astype(int))


@pytest.mark.parametrize("max_images", [1, 3])
def test_samples_take_one_image_per_patient_and_keep_the_classes(max_images):
    table = make_table(max_images)
    repeats, boot = external.image_weights(table, 30, 200, 0, 1)
    assert len(repeats) == (30 if max_images > 1 else 1) and len(boot) == 200
    patient, y = table["patient_id"].to_numpy(), table["y"].to_numpy()
    n = table.drop_duplicates("patient_id")["y"].value_counts()
    for w in repeats:
        assert pd.Series(w).groupby(patient).sum().eq(1).all() and set(w) <= {0, 1}
    for w in boot:
        assert (w == w.astype(int)).all()
        assert pd.Series(w > 0).groupby(patient).sum().max() == 1  # one image per drawn patient
        assert w[y == 1].sum() == n[1] and w[y == 0].sum() == n[0]
    if max_images > 1:
        # Every image of a patient has the same chance.
        many = external.image_weights(table, 4000, 1, 0, 1)[0].mean(axis=0)
        size = table.groupby("patient_id")["image_id"].transform("size")
        assert np.abs(many - 1 / size).max() < 0.05


def test_datasets_are_resampled_separately_and_patient_means_use_the_same_patients():
    table = make_table(1)
    ext = load_config("configs/external.yaml")
    streams = [d["bootstrap_stream"] for d in ext["datasets"].values()]
    a, b = (external.image_weights(table, 1, 50, 0, s)[1] for s in streams)
    assert not np.array_equal(a, b)
    assert np.array_equal(a, external.image_weights(table, 1, 50, 0, streams[0])[1])
    table = make_table(3)
    patients = external.patient_means(table, COLUMNS)
    images = external.image_weights(table, 1, 50, 0, 2)[1]
    collapsed = pd.DataFrame(images.T).groupby(table["patient_id"].to_numpy()).sum().to_numpy().T
    assert np.array_equal(collapsed, external.image_weights(patients, 1, 50, 0, 2)[1])


@pytest.mark.parametrize("name, max_images", [("breast", 1), ("busbra", 2)])
def test_the_whole_analysis_equals_a_separate_calculation(name, max_images, settings, tmp_path):
    cfg, ext, ev = settings
    table = make_table(max_images)
    external.analyse(name, table, cfg, ext, ev, tmp_path)
    y, spec = table["y"].to_numpy(), ext["datasets"][name]
    repeats, boot = external.image_weights(
        table, 20, 150, ext["one_image_per_patient"]["seed"], spec["bootstrap_stream"])
    fold_logits = [table[[external.logit_column(k, s) for s in SEEDS]].mean(axis=1).to_numpy()
                   for k in FOLDS]
    ensemble = table[COLUMNS].mean(axis=1).to_numpy()

    def samples(weights, function):
        return np.array([function(expand(w)) for w in weights])

    def mean_auroc(rows):
        return np.mean([roc_auc_score(y[rows], z[rows]) for z in fold_logits])

    rows = expand(repeats[0])
    assert slow_auroc(y[rows], ensemble[rows]) == pytest.approx(
        roc_auc_score(y[rows], ensemble[rows]), abs=1e-12)

    # H2, with the BUSI side also calculated from the committed Phase 3 predictions
    busi = pd.read_csv(ROOT / "results/phase_3/oof/resnet18.csv")
    if spec["busi_images"] == "no_annotation":
        busi = busi[~busi["has_annotation"]]
    assert len(busi) == {"breast": 332, "busbra": 457}[name]
    value = np.mean([roc_auc_score(p["y"], p["logit"]) for _, p in busi.groupby("fold")])
    h2 = pd.read_csv(tmp_path / "h2.csv").set_index("quantity")
    point = samples(repeats, mean_auroc).mean()
    assert h2.loc[f"auroc_{name}", "estimate"] == pytest.approx(point, abs=1e-12)
    assert h2.loc["difference", "estimate"] == pytest.approx(value - point, abs=1e-12)
    busi_boot = external.busi_auroc(cfg, spec["busi_images"], ev)[1]
    expected = np.quantile(busi_boot - samples(boot, mean_auroc), [0.025, 0.975])
    assert h2.loc["difference", ["ci_low", "ci_high"]].tolist() == pytest.approx(expected, abs=1e-12)
    decision = json.loads((tmp_path / "decision.json").read_text())
    assert decision["estimate"] == h2.loc["difference", "estimate"]
    assert decision["decision"] == (external.h2_decision(*expected) if name == "breast" else None)

    # The main performance is the ensemble, before and after the BUSI recalibration
    fit = json.loads((ROOT / "results/phase_3/threshold.json").read_text())
    a, b, threshold = *fit["recalibration"].values(), fit["threshold_logit"]
    metrics = pd.read_csv(tmp_path / "metrics.csv").set_index(
        ["images", "model", "recalibration", "metric"])["estimate"]
    main = metrics["one_image_per_patient", "ensemble_15"]
    for state, z in (("before", ensemble), ("after", a + b * ensemble)):
        def check(metric, function):
            assert main[state, metric] == pytest.approx(samples(repeats, function).mean(), abs=1e-6)
        check("auroc", lambda r: roc_auc_score(y[r], z[r]))
        check("auprc", lambda r: average_precision_score(y[r], z[r]))
        check("brier", lambda r: brier_score_loss(y[r], expit(z[r])))
        check("calibration_slope", lambda r: LogisticRegression(alpha=0, tol=1e-10).fit(
            z[r][:, None], y[r]).coef_[0, 0])
    assert main["after", "calibration_slope"] == pytest.approx(
        main["before", "calibration_slope"] / b)

    # Sensitivity and specificity at the fixed threshold, mean of the five fold models
    points = pd.read_csv(tmp_path / "operating_points.csv").set_index(["images", "metric"])
    for metric, label in (("sensitivity", 1), ("specificity", 0)):
        def share(r):
            r = r[y[r] == label]
            return np.mean([((z[r] >= threshold) == bool(label)).mean() for z in fold_logits])
        row = points.loc[("one_image_per_patient", metric)]
        assert row["estimate"] == pytest.approx(samples(repeats, share).mean(), abs=1e-12)
        assert [row["ci_low"], row["ci_high"]] == pytest.approx(
            np.quantile(samples(boot, share), [0.025, 0.975]), abs=1e-12)

    # Extra result of BUS-BRA: the mean logit of all images of a patient
    assert ("mean_of_patient_images" in metrics.index.levels[0]) == (max_images > 1)
    if max_images > 1:
        groups = table.assign(z=ensemble).groupby("patient_id")
        expected = roc_auc_score(groups["y"].first(), groups["z"].mean())
        assert metrics["mean_of_patient_images", "ensemble_15", "before", "auroc"] == (
            pytest.approx(expected, abs=1e-12))

    # The spread between folds and between seeds has the same means
    spread = pd.read_csv(tmp_path / "spread.csv").set_index(["unit", "value"])
    by_fold = spread.loc["fold"].drop("sd")
    assert by_fold["auroc"].mean() == pytest.approx(point, abs=1e-12)
    assert by_fold["auroc_difference"].mean() == pytest.approx(value - point, abs=1e-12)
    assert spread.loc[("fold", "sd"), "auroc"] == pytest.approx(by_fold["auroc"].std())
    one = samples(repeats, lambda r: np.mean([roc_auc_score(
        y[r], table[external.logit_column(k, 1)].to_numpy()[r]) for k in FOLDS])).mean()
    assert spread.loc[("seed", "1"), "auroc"] == pytest.approx(one, abs=1e-12)
    checks = json.loads((tmp_path / "sklearn_check.json").read_text())
    assert max(v for c in checks.values() for v in c.values()) < 1e-12


@pytest.mark.parametrize("subset", ["no_annotation", "all_clean"])
def test_the_busi_side_equals_phase_3(subset, settings):
    cfg, ev = settings[0], load_config("configs/baselines.yaml")["evaluation"]
    fold, boot, by_seed = external.busi_auroc(cfg, subset, ev)
    table = pd.read_csv(ROOT / "results/phase_3/metrics.csv")
    row = table[(table["model"] == "resnet18") & (table["subset"] == subset)]
    row = row.set_index("metric").loc["auroc"]
    assert fold.mean() == pytest.approx(row["estimate"], abs=1e-12)
    assert np.quantile(boot, [0.025, 0.975]) == pytest.approx([row["ci_low"], row["ci_high"]])
    seeds = pd.read_csv(ROOT / "results/phase_3/auroc_by_seed.csv")
    seeds = seeds[(seeds["model"] == "resnet18") & (seeds["subset"] == subset)]
    for s, expected in seeds.groupby("seed")["auroc"].mean().items():
        assert by_seed[s].mean() == pytest.approx(expected, abs=1e-12)


def test_h2_decision_follows_the_prd_table():
    assert external.h2_decision(0.01, 0.10) == "H2 supported"
    assert external.h2_decision(-0.01, 0.10) == "not shown"
    assert external.h2_decision(0.0, 0.10) == "not shown"
    assert external.h2_decision(-0.10, -0.01) == "opposite of H2"


def test_calibration_curve_equals_phase_3_when_every_image_counts_once():
    table = make_table(1)
    p = expit(table[COLUMNS[0]].to_numpy())
    ours = external.weighted_curve(table["y"].to_numpy(), p, np.ones(len(table)), 10)
    pd.testing.assert_frame_equal(ours, calibration_curve(table.assign(probability=p), 10))


def test_an_undefined_calibration_slope_is_counted_and_does_not_stop_the_run():
    y, logit = np.array([0, 0, 0, 1, 1, 1]), np.array([-3.0, -1.0, 0.5, 0.0, 2.0, 3.0])
    weights = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 2, 1]])  # the second one is separable
    values = external.slope_or_nan(y, logit, weights)
    assert np.isfinite(values[0]) and np.isnan(values[1])
    row = external.summarise(values[:1, None], values[:, None], 0.95)
    assert row["n_undefined_samples"] == 1 and row["ci_low"] == row["ci_high"] == values[0]
