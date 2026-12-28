"""Tests that the committed Phase 2 results can be reproduced from the images."""

import json

import numpy as np
import pandas as pd
import pytest

from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.features import build_features
from src.run_baselines import BASELINES, compare_with_sklearn, predict_all, subsets, write_csv


@pytest.fixture(scope="module")
def bcfg():
    return load_config("configs/baselines.yaml")


def test_predictions_are_identical_when_recomputed_from_the_images(tmp_path, cfg, bcfg):
    images, folds = load_folds(cfg)
    features = build_features(images, bcfg)
    for name, table in predict_all(images, folds, features, bcfg["classifier"]).items():
        write_csv(table, tmp_path / f"{name}.csv")
        saved = ROOT / bcfg["results"] / "oof" / f"{name}.csv"
        assert (tmp_path / f"{name}.csv").read_bytes() == saved.read_bytes(), name


def test_saved_predictions_equal_scikit_learn(bcfg):
    out = ROOT / bcfg["results"]
    metrics = pd.read_csv(out / "metrics.csv").set_index(["baseline", "subset", "metric"])
    for name in BASELINES:
        table = pd.read_csv(out / "oof" / f"{name}.csv")
        assert len(table) == 457
        for subset, part in subsets(table).items():
            assert len(part) == {"all_clean": 457, "no_annotation": 332}[subset]
            assert max(compare_with_sklearn(part).values()) < 1e-12
            folds = pd.read_csv(out / "metrics_per_fold.csv")
            folds = folds[(folds["baseline"] == name) & (folds["subset"] == subset)]
            estimate = metrics.at[(name, subset, "auroc"), "estimate"]
            assert np.isclose(folds["auroc"].mean(), estimate, atol=1e-12)


def test_run_record_matches_the_current_inputs(cfg, bcfg):
    record = json.loads((ROOT / bcfg["results"] / "run_info.json").read_text())
    assert record["config"] == bcfg
    for key in ("splits", "purge", "manifest"):
        assert record["sha256"][key] == sha256_file(ROOT / cfg["paths"][key])


def test_label_shuffle_control_is_near_chance(bcfg):
    shuffled = pd.read_csv(ROOT / bcfg["results"] / "label_shuffle.csv")
    low, high = bcfg["label_shuffle"]["accepted_mean_auroc"]
    assert len(shuffled) == bcfg["label_shuffle"]["n_shuffles"]
    assert low <= shuffled["auroc"].mean() <= high
