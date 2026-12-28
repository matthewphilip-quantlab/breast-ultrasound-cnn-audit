"""Tests that the committed Phase 3 results are complete and consistent."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.evaluate_cnn import cnn_subsets, highest_threshold, mean_logit, predict_tests
from src.run_baselines import compare_with_sklearn
from src.train_cnn import choose, final_jobs, ids_hash, load_settings

SIZES = {"all_clean": 457, "no_annotation": 332, "with_annotation": 125}


@pytest.fixture(scope="module")
def settings():
    return load_settings()


@pytest.fixture(scope="module")
def out(settings):
    return ROOT / settings["results"]


@pytest.fixture(scope="module")
def loaded(cfg):
    return load_folds(cfg)


@pytest.fixture(scope="module")
def weights(out):
    return pd.read_csv(out / "weights.csv")


def test_chosen_configurations_follow_from_the_inner_scores(out, settings, loaded):
    inner = pd.read_csv(out / "inner_auroc.csv")
    chosen = pd.read_csv(out / "chosen_config.csv")
    assert len(inner) == 2 * 5 * 4 * 3
    assert len(chosen) == 10
    for row in chosen.itertuples():
        part = inner[(inner["architecture"] == row.architecture) & (inner["fold"] == row.fold)]
        lr, scope, mean = choose(part, settings["selection"])
        assert (lr, scope) == (row.learning_rate, row.scope)
        assert mean == pytest.approx(row.mean_inner_auroc)
        train_ids = loaded[1][row.fold][0]
        assert set(part["images_sha256"]) == {ids_hash(train_ids)}
        assert (part["n_fit"] + part["n_validation"] == len(train_ids)).all()


def test_every_final_model_used_the_allowed_images_and_chosen_settings(
    out, settings, loaded, weights
):
    folds = loaded[1]
    chosen = pd.read_csv(out / "chosen_config.csv").set_index(["architecture", "fold"])
    assert weights["job"].tolist() == [j[0] for j in final_jobs(settings, folds)]
    assert weights["sha256"].is_unique
    for row in weights.itertuples():
        assert row.images_sha256 == ids_hash(folds[row.fold][0])
        assert row.n_train == len(folds[row.fold][0])
        best = chosen.loc[(row.architecture, row.fold)]
        assert (row.learning_rate, row.scope) == (best["learning_rate"], best["scope"])


def test_mean_logits_metrics_and_threshold_follow_from_the_predictions(out, settings):
    metrics = pd.read_csv(out / "metrics.csv").set_index(["model", "subset", "metric"])
    for arch in settings["architectures"]:
        seeds = [pd.read_csv(out / "oof" / f"{arch}_seed{s}.csv")
                 for s in settings["final"]["seeds"]]
        table = pd.read_csv(out / "oof" / f"{arch}.csv")
        assert np.allclose(table["logit"], mean_logit(seeds)["logit"], atol=1e-12)
        per_fold = pd.read_csv(out / "metrics_per_fold.csv")
        for subset, part in cnn_subsets(table).items():
            assert len(part) == SIZES[subset]
            assert max(compare_with_sklearn(part).values()) < 1e-12
            rows = per_fold[(per_fold["model"] == arch) & (per_fold["subset"] == subset)]
            assert np.isclose(rows["auroc"].mean(), metrics.at[(arch, subset, "auroc"), "estimate"])
    rule = settings["threshold"]
    record = json.loads((out / "threshold.json").read_text())
    main = pd.read_csv(out / "oof" / f"{rule['architecture']}.csv")
    threshold = highest_threshold(
        main["y"].to_numpy(), main["logit"].to_numpy(), rule["min_sensitivity"]
    )
    assert threshold == pytest.approx(record["threshold_logit"], abs=1e-12)
    assert record["operating_point"]["all_clean"]["sensitivity"]["estimate"] >= 0.9


def test_run_record_matches_the_current_inputs(cfg, out, settings):
    record = json.loads((out / "run_info.json").read_text())
    assert record["config"] == settings
    assert record["evaluation"] == load_config("configs/baselines.yaml")["evaluation"]
    for key in ("splits", "purge", "manifest"):
        assert record["sha256"][key] == sha256_file(ROOT / cfg["paths"][key])


def test_weight_checksums_were_committed_before_the_scores(out):
    def first_commit(name):
        command = ["git", "log", "--diff-filter=A", "--format=%H", "--", str(out / name)]
        return subprocess.check_output(command, cwd=ROOT, text=True).split()

    weights, metrics = first_commit("weights.csv"), first_commit("metrics.csv")
    assert weights
    if metrics:  # not committed yet while the results are being prepared
        assert weights[-1] != metrics[-1]
        command = ["git", "merge-base", "--is-ancestor", weights[-1], metrics[-1]]
        assert subprocess.run(command, cwd=ROOT).returncode == 0


def test_predictions_are_identical_when_recomputed_from_the_weights(
    out, settings, loaded, weights
):
    folder = ROOT / settings["models"]
    if not all((folder / f"{job}.pt").exists() for job in weights["job"]):
        pytest.skip("The model weights are only on Philip's computer")
    for shuffled, rows in weights.groupby("shuffled_labels"):
        for (arch, seed), table in predict_tests(rows, *loaded, settings).items():
            name = "shuffled_labels" if shuffled else f"{arch}_seed{seed}"
            saved = pd.read_csv(out / "oof" / f"{name}.csv")
            assert np.allclose(table["logit"], saved["logit"], rtol=0, atol=1e-9), name
