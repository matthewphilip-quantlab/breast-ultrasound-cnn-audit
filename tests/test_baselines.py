"""Tests that the baselines learn from the training images only.

They use the real folds with made-up features, so no real score is computed.
"""

import numpy as np
import pytest

from src.baselines import out_of_fold
from src.data.common import load_config
from src.data.folds import load_folds


@pytest.fixture(scope="module")
def params():
    return load_config("configs/baselines.yaml")["classifier"]


@pytest.fixture(scope="module")
def loaded(cfg):
    return load_folds(cfg)


@pytest.fixture(scope="module")
def features(loaded):
    y = loaded[0]["y"].to_numpy()
    x = np.random.default_rng(0).normal(size=(len(y), 6))
    x[:, 0] += y
    return x


def test_prevalence_uses_the_training_share(loaded, params):
    images, folds = loaded
    table, _ = out_of_fold(images, folds, None, params)
    y = images.set_index("image_id")["y"]
    for k, (train, _) in folds.items():
        assert np.allclose(table.loc[table["fold"] == k, "probability"], y[train].mean())


def test_scaler_c_and_weights_ignore_test_and_purged_images(loaded, features, params):
    images, folds = loaded
    _, models = out_of_fold(images, folds, features, params)
    for k, (train, _) in folds.items():
        used = images["image_id"].isin(train).to_numpy()
        changed, relabelled = features.copy(), images.copy()
        changed[~used] = 1e6
        relabelled.loc[~used, "y"] = 1 - relabelled.loc[~used, "y"]
        _, others = out_of_fold(relabelled, folds, changed, params)
        other = others[k]
        assert other.best_params_ == models[k].best_params_
        for a, b in zip(models[k].best_estimator_, other.best_estimator_):
            for name in ("mean_", "scale_", "coef_", "intercept_"):
                if hasattr(a, name):
                    assert np.array_equal(getattr(a, name), getattr(b, name))
        assert np.allclose(models[k].best_estimator_[0].mean_, features[used].mean(axis=0))


def test_inner_folds_do_not_share_groups(loaded, features, params):
    images, folds = loaded
    _, models = out_of_fold(images, folds, features, params)
    groups = images.set_index("image_id")["group_id"]
    y = images.set_index("image_id")["y"]
    for k, (train, _) in folds.items():
        g, labels = groups[train].to_numpy(), y[train].to_numpy()
        for fit, validate in models[k].cv.split(train, labels, g):
            assert not set(g[fit]) & set(g[validate])
            assert set(labels[fit]) == set(labels[validate]) == {0, 1}


def test_predictions_are_identical_when_repeated(loaded, features, params):
    images, folds = loaded
    first, _ = out_of_fold(images, folds, features, params)
    again, _ = out_of_fold(images, folds, features, params)
    assert first.equals(again)


def test_label_shuffle_changes_only_training_labels(loaded, features, params):
    images, folds = loaded
    before = images.copy()
    table, _ = out_of_fold(
        images, folds, features, params, shuffle_rng=np.random.default_rng(0)
    )
    assert images.equals(before)
    assert table["y"].equals(images["y"])
    normal, _ = out_of_fold(images, folds, features, params)
    assert not np.allclose(table["logit"], normal["logit"])
