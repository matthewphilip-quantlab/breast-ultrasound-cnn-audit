"""Tests for the metrics and the group bootstrap, on made-up predictions."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation import (
    METRICS,
    all_metrics,
    auprc,
    auroc,
    bootstrap_weights,
    brier,
    calibration_curve,
    calibration_intercept,
    calibration_slope,
    evaluate,
    paired_difference,
)


def make_table(seed=0, signal=1.0, n_groups=60):
    """Return predictions for 5 folds, with groups of 1 to 9 images of one class."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        fold, y = g % 5, int(g % 3 == 0)
        for _ in range(rng.integers(1, 10)):
            rows.append((f"g{g:02d}", fold, y, signal * y - 0.8 + rng.normal()))
    table = pd.DataFrame(rows, columns=["group_id", "fold", "y", "logit"])
    table.insert(0, "image_id", [f"i{i:04d}" for i in range(len(table))])
    table["probability"] = expit(table["logit"])
    return table


@pytest.mark.parametrize("decimals", [0, 1, 8])  # few decimals give many ties
def test_metrics_equal_scikit_learn_with_and_without_weights(decimals):
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200)
    score = np.round(y + rng.normal(size=200), decimals)
    weights = rng.integers(0, 4, (3, 200))
    p = expit(score)
    assert auroc(y, score)[0] == pytest.approx(roc_auc_score(y, score), abs=1e-12)
    assert auprc(y, score)[0] == pytest.approx(average_precision_score(y, score), abs=1e-12)
    assert brier(y, p)[0] == pytest.approx(brier_score_loss(y, p), abs=1e-12)
    for i, w in enumerate(weights):
        # A count of 2 must equal listing the image twice.
        yy, ss = np.repeat(y, w), np.repeat(score, w)
        assert auroc(y, score, weights)[i] == pytest.approx(roc_auc_score(yy, ss), abs=1e-12)
        expected = average_precision_score(yy, ss)
        assert auprc(y, score, weights)[i] == pytest.approx(expected, abs=1e-12)
        assert brier(y, p, weights)[i] == pytest.approx(brier_score_loss(yy, expit(ss)), abs=1e-12)


def test_calibration_slope_and_intercept():
    rng = np.random.default_rng(2)
    logit = rng.normal(size=4000)
    y = (rng.random(4000) < expit(0.5 * logit)).astype(int)
    reference = LogisticRegression(alpha=0, tol=1e-10, max_iter=1000).fit(logit[:, None], y)
    assert calibration_slope(y, logit)[0] == pytest.approx(reference.coef_[0, 0], abs=1e-4)
    c = calibration_intercept(y, logit)[0]
    assert expit(logit + c).mean() == pytest.approx(y.mean(), abs=1e-9)


def test_auroc_is_the_mean_over_folds():
    table = make_table()
    folds = [roc_auc_score(p["y"], p["logit"]) for _, p in table.groupby("fold")]
    assert all_metrics(table)["auroc"][0] == pytest.approx(np.mean(folds), abs=1e-12)


def test_bootstrap_draws_whole_groups_within_fold_and_class():
    table = make_table()
    weights = bootstrap_weights(table, 200, seed=0)
    groups = table["group_id"].to_numpy()
    for name in np.unique(groups):
        part = weights[:, groups == name]
        assert (part == part[:, [0]]).all()
    first = table.drop_duplicates("group_id")
    for _, stratum in first.groupby(["fold", "y"]):
        assert (weights[:, stratum.index].sum(axis=1) == len(stratum)).all()
    assert np.array_equal(weights, bootstrap_weights(table, 200, seed=0))
    assert not np.array_equal(weights, bootstrap_weights(table, 200, seed=1))


def test_bootstrap_rejects_a_group_in_two_folds():
    table = make_table()
    table.loc[0, "fold"] = 3
    with pytest.raises(ValueError):
        bootstrap_weights(table, 10, seed=0)


def test_evaluate_does_not_depend_on_the_row_order():
    table = make_table()
    result = evaluate(table, 300, seed=0)
    assert result.equals(evaluate(table.sample(frac=1, random_state=0), 300, seed=0))
    assert list(result["metric"]) == list(METRICS)
    assert (result["ci_low"] <= result["estimate"]).all()
    assert (result["estimate"] <= result["ci_high"]).all()


def test_paired_difference():
    a, b = make_table(), make_table()
    same = paired_difference(a, b, 100, seed=0)
    assert (same[["estimate", "ci_low", "ci_high"]] == 0).all(axis=None)
    rng = np.random.default_rng(3)
    b["logit"] += rng.normal(scale=0.3, size=len(b))
    b["probability"] = expit(b["logit"])
    result = paired_difference(a, b, 1000, seed=0).set_index("metric")
    ci_a, ci_b = (evaluate(t, 1000, seed=0).set_index("metric") for t in (a, b))
    expected = ci_a.at["auroc", "estimate"] - ci_b.at["auroc", "estimate"]
    assert result.at["auroc", "estimate"] == pytest.approx(expected, abs=1e-12)
    # Highly correlated models: the paired interval is much narrower than either CI.
    width = result["ci_high"] - result["ci_low"]
    assert width["auroc"] < 0.5 * (ci_a["ci_high"] - ci_a["ci_low"])["auroc"]
    with pytest.raises(ValueError):
        paired_difference(a, b.iloc[1:], 10, seed=0)


def test_constant_predictions():
    table = make_table()
    table["logit"], table["probability"] = 0.0, 0.5
    metrics = all_metrics(table)
    assert metrics["auroc"][0] == 0.5 and metrics["brier"][0] == 0.25
    prevalence = np.mean([p["y"].mean() for _, p in table.groupby("fold")])
    assert metrics["auprc"][0] == pytest.approx(prevalence)
    assert np.isnan(metrics["calibration_slope"][0])


def test_calibration_curve_uses_every_image_once():
    table = make_table()
    curve = calibration_curve(table, 10)
    assert curve["n_images"].sum() == len(table)
    assert np.average(curve["observed_malignant"], weights=curve["n_images"]) == pytest.approx(
        table["y"].mean()
    )


def test_calibration_curve_keeps_equal_probabilities_together():
    table = pd.DataFrame({"probability": [0.3] * 6 + [0.6] * 4, "y": [0, 0, 0, 1, 1, 1, 0, 1, 1, 1]})
    curve = calibration_curve(table, 10)
    assert curve["n_images"].tolist() == [6, 4]
    assert np.allclose(curve["mean_predicted"], [0.3, 0.6])
    assert np.allclose(curve["observed_malignant"], [0.5, 0.75])
