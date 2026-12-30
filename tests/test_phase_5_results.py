"""Tests that the committed Phase 5 results are complete and consistent."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

import src.evaluate_h3 as evaluate_h3
import src.train_h3 as train_h3
from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.evaluate_cnn import mean_logit
from src.evaluation import per_fold
from src.train_cnn import ids_hash
from src.train_h1 import read_chosen

SEEDS = (0, 1, 2)
KEYS = ["image_id", "group_id", "fold", "y"]


@pytest.fixture(scope="module")
def settings():
    return train_h3.load_settings_h3()


@pytest.fixture(scope="module")
def out(settings):
    return ROOT / settings[0]["results"]


@pytest.fixture(scope="module")
def data(settings):
    return train_h3.load_data(settings[0])


@pytest.fixture(scope="module")
def weights(out):
    return pd.read_csv(out / "weights.csv")


@pytest.fixture(scope="module")
def h3_tables(settings, out):
    return {(n, s): pd.read_csv(out / "oof" / f"{train_h3.file_name(n)}_seed{s}.csv")
            for n in settings[0]["training"]["versions"] for s in SEEDS}


@pytest.fixture(scope="module")
def text_tables(out, cfg):
    """{(model, annotation, seed): table}; C on the original images comes from Phase 3."""
    images = load_folds(cfg)[0]
    keep = images.loc[~images["has_annotation"], "image_id"]
    tables = {}
    for s in SEEDS:
        c = pd.read_csv(ROOT / f"results/phase_3/oof/resnet18_seed{s}.csv")
        tables["C", "original", s] = c[c["image_id"].isin(keep)].reset_index(drop=True)
        for model in ("C", "T"):
            for kind in evaluate_h3.KINDS:
                if (model, kind) != ("C", "original"):
                    path = out / "oof" / f"text_{model}_{kind}_seed{s}.csv"
                    tables[model, kind, s] = pd.read_csv(path)
    return tables


def test_every_model_used_the_planned_images_and_settings(settings, data, weights):
    h3, cfg = settings
    chosen = read_chosen(cfg)
    assert weights["job"].tolist() == [j[0] for j in train_h3.jobs(h3)]
    assert weights["sha256"].is_unique and weights["fingerprint"].nunique() == 1
    for row in weights.itertuples():
        train = train_h3.job_images(row.model, row.fold, h3, data)
        assert row.images_sha256 == ids_hash(train["image_id"])
        assert (row.n_train, row.n_malignant) == (len(train), train["y"].sum())
        expected = chosen.loc[("resnet18", row.fold)]
        assert (row.learning_rate, row.scope) == (expected["learning_rate"], expected["scope"])
    check = json.loads((ROOT / h3["results"] / "checks.json").read_text())
    again = weights.set_index("job")["tensors_sha256"]["K_fold0_seed0"]
    assert set(check["tensors_sha256"]) == {again}


def test_all_versions_were_scored_on_the_same_test_images(h3_tables, data):
    expected = data[2][KEYS]
    assert len(expected) == 364
    for table in h3_tables.values():
        assert table[KEYS].equals(expected)


def test_the_text_test_used_the_same_images_in_every_version(text_tables, cfg):
    images = load_folds(cfg)[0]
    expected = images.loc[~images["has_annotation"], KEYS].reset_index(drop=True)
    assert len(expected) == 332
    for table in text_tables.values():
        assert table[KEYS].equals(expected)


def test_the_h3_numbers_follow_from_the_predictions(out, h3_tables, settings):
    mean = {n: mean_logit([h3_tables[n, s] for s in SEEDS])
            for n in settings[0]["training"]["versions"]}
    metrics = pd.read_csv(out / "h3_metrics.csv").set_index(["version", "subset", "metric"])
    for name, table in mean.items():
        clean = table[~table["has_annotation"]]
        assert len(clean) == 259
        for subset, part in (("all_h3", table), ("no_annotation", clean)):
            value = metrics.at[(name, subset, "auroc"), "estimate"]
            assert np.isclose(value, per_fold(part, "auroc").mean())
    record = json.loads((out / "decision.json").read_text())["h3"]
    rows = pd.read_csv(out / "h3_differences.csv")
    rows = rows[rows["metric"] == "auroc"].set_index(["version_a", "version_b", "subset"])
    for a, b, role in (("K", "M", "primary"), ("K+", "M+", "secondary")):
        for subset in ("all_h3", "no_annotation"):
            values = [metrics.at[(n, subset, "auroc"), "estimate"] for n in (a, b)]
            assert np.isclose(rows.at[(a, b, subset), "estimate"], values[0] - values[1])
        row = rows.loc[(a, b, "all_h3")]
        assert row["role"] == role
        assert record[role] == {k: row[k] for k in ("estimate", "ci_low", "ci_high")}
    assert record["decision"] == evaluate_h3.h3_decision(
        record["primary"]["ci_low"], record["primary"]["ci_high"], record["secondary"]["ci_low"])


def test_the_text_numbers_follow_from_the_predictions(out, text_tables):
    changes = pd.read_csv(out / "text_logit_change.csv")
    changes = changes.set_index(["model", "annotation", "images"])["mean_change"]
    points = pd.read_csv(out / "text_operating_points.csv")
    points = points.set_index(["model", "annotation", "metric"])["estimate"]
    threshold = json.loads((ROOT / "results/phase_3/threshold.json").read_text())["threshold_logit"]
    record = json.loads((out / "decision.json").read_text())
    assert record["threshold_logit"] == threshold
    for model in ("C", "T"):
        mean = {k: mean_logit([text_tables[model, k, s] for s in SEEDS])
                for k in evaluate_h3.KINDS}
        y = mean["original"]["y"] == 1
        for kind, table in mean.items():
            positive = table["logit"] >= threshold
            assert np.isclose(points[model, kind, "sensitivity"], positive[y].mean())
            assert np.isclose(points[model, kind, "specificity"], (~positive)[~y].mean())
            if kind != "original":
                d = table["logit"] - mean["original"]["logit"]
                for name, keep in (("all", y | ~y), ("benign", ~y), ("malignant", y)):
                    assert np.isclose(changes[model, kind, name], d[keep].mean())
        row = record["text"][model]
        assert row["mean_change"] == changes[model, "both", "all"]
        assert row["decision"] == evaluate_h3.text_decision(row["ci_low"], row["ci_high"])


def test_run_record_matches_the_current_inputs(cfg, out, settings):
    record = json.loads((out / "run_info.json").read_text())
    assert record["config"] == settings[0] and record["training_config"] == settings[1]
    assert record["evaluation"] == load_config("configs/baselines.yaml")["evaluation"]
    assert record["largest_difference_of_c_from_phase_3"] <= 1e-9
    for key in ("splits", "purge", "manifest"):
        assert record["sha256"][key] == sha256_file(ROOT / cfg["paths"][key])


def test_code_and_checksums_were_committed_before_the_scores(out):
    def first_commit(path):
        command = ["git", "log", "--diff-filter=A", "--format=%H", "--", str(path)]
        return subprocess.check_output(command, cwd=ROOT, text=True).split()

    def is_ancestor(a, b):
        command = ["git", "merge-base", "--is-ancestor", a, b]
        return a != b and subprocess.run(command, cwd=ROOT).returncode == 0

    code, checksums = first_commit(ROOT / "src/evaluate_h3.py"), first_commit(out / "weights.csv")
    scores = first_commit(out / "h3_metrics.csv")
    assert is_ancestor(code[-1], checksums[-1])
    if scores:  # not committed yet while the results are being prepared
        assert is_ancestor(checksums[-1], scores[-1])


def weights_are_here(h3, weights):
    return all((ROOT / h3["models"] / f"{job}.pt").exists() for job in weights["job"])


def test_h3_predictions_are_identical_when_recomputed(settings, weights, data, h3_tables):
    if not weights_are_here(settings[0], weights):
        pytest.skip("The model weights are only on Philip's computer")
    for key, table in evaluate_h3.predict_h3(*settings, data[2]).items():
        assert np.allclose(table["logit"], h3_tables[key]["logit"], rtol=0, atol=1e-9)


def test_text_predictions_are_identical_when_recomputed(settings, weights, text_tables):
    """This also predicts model C on the original images, which must equal Phase 3."""
    if not weights_are_here(settings[0], weights):
        pytest.skip("The model weights are only on Philip's computer")
    images = evaluate_h3.text_images(settings[0])
    tables, largest = evaluate_h3.predict_text(*settings, images)
    assert largest <= 1e-9
    for key, table in tables.items():
        assert np.allclose(table["logit"], text_tables[key]["logit"], rtol=0, atol=1e-9)
