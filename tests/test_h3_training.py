"""Tests of Phase 5 training and analysis. No real Phase 5 score is computed here."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import src.cnn as cnn
import src.evaluate_h3 as evaluate_h3
import src.train_h3 as train_h3
import src.versions as versions_module
from src.data.common import ROOT, load_config
from src.evaluate_cnn import with_logit
from src.preprocess import load_gray

FOLDS, SEEDS = range(5), (0, 1, 2)
NAMES = ("F", "K", "K+", "M", "M+")


@pytest.fixture(scope="module")
def settings():
    return train_h3.load_settings_h3()


@pytest.fixture(scope="module")
def data(settings):
    return train_h3.load_data(settings[0])


@pytest.fixture(scope="module")
def annotations(settings):
    return evaluate_h3.text_images(settings[0])


@pytest.fixture(scope="module")
def tables(cfg):
    """The split and purge tables, read without the code under test."""
    return [pd.read_csv(ROOT / cfg["paths"][k], keep_default_na=False) for k in ("splits", "purge")]


def test_jobs_and_settings_are_those_of_phase_3(settings):
    h3, cfg = settings
    jobs = train_h3.jobs(h3)
    assert len(jobs) == len({j[0] for j in jobs}) == 6 * 5 * 3
    assert tuple(h3["training"]["versions"]) == NAMES and tuple(h3["training"]["seeds"]) == SEEDS
    record = json.loads((ROOT / "results/phase_3/run_info.json").read_text())["config"]
    assert {**cfg, "models": record["models"]} == record  # only the weight folder differs


def test_parts_share_the_jobs_and_only_the_full_run_writes_the_table(settings, monkeypatch):
    done, written = [], []
    monkeypatch.setattr(train_h3, "run_job", lambda job, *a, **k: done.append(job) or {"job": job})
    monkeypatch.setattr(train_h3, "write_csv", lambda table, path: written.append(len(table)))
    for i in (1, 2, 3):
        train_h3.stage_train(*settings, None, None, part=(i, 3))
    assert sorted(done) == sorted(j[0] for j in train_h3.jobs(settings[0])) and not written
    train_h3.stage_train(*settings, None, None)
    assert written == [90]


def test_training_images_exclude_the_test_fold_and_the_purge_list(settings, data, tables):
    h3, (splits, purge) = settings[0], tables
    kept = set(pd.read_csv(ROOT / "results/phase_5/versions.csv")["image_id"])
    assert len(kept) == 364
    for k in FOLDS:
        purged = set(purge.loc[purge["fold"] == k, "image_id"])
        rows = splits[splits["is_clean"] & (splits["fold"] != k)]
        scenario_c = set(rows["image_id"]) - purged
        test_fold = set(splits.loc[splits["fold"] == k, "image_id"])
        used = {n: train_h3.job_images(n, k, h3, data) for n in (*NAMES, "T")}
        for table in used.values():
            assert table["image_id"].is_unique and table["y"].nunique() == 2
            assert not set(table["image_id"]) & (test_fold | purged)
        for name in NAMES:
            assert set(used[name]["image_id"]) == scenario_c & kept
        without_text = set(rows.loc[~rows["has_annotation"], "image_id"])
        assert set(used["T"]["image_id"]) == scenario_c & without_text


def test_versions_are_made_before_augmentation_with_one_content_mask(settings, data):
    grey = settings[0]["box"]["grey"]
    train = train_h3.job_images("K", 4, settings[0], data).head(20)
    plain, plain_masks = cnn.load_training_pixels(train["path"].tolist(), 224)
    for name in NAMES:
        pixels, masks = train_h3.version_pixels(train, name, 224, grey)
        assert torch.equal(masks, plain_masks) and pixels.dtype == plain.dtype
        if name == "F":
            assert torch.equal(pixels, plain)
            continue
        for i, row in enumerate(train.itertuples()):
            box = pixels[i, 0, row.box_top:row.box_bottom, row.box_left:row.box_right]
            assert (box == np.float32(grey) / 255).all()


@pytest.mark.parametrize("name", ["K+", "T"])
def test_training_opens_only_its_own_images(settings, data, monkeypatch, name):
    h3, cfg = settings
    opened = set()

    def recording_load(path):
        opened.add(str(path.relative_to(ROOT)))
        return load_gray(path)

    monkeypatch.setattr(cnn, "load_gray", recording_load)
    monkeypatch.setattr(versions_module, "load_gray", recording_load)
    small = {**cfg, "training": {**cfg["training"], "device": "cpu", "epochs": 1}}
    chosen = train_h3.read_chosen(cfg)
    _, record = train_h3.train_job(name, 4, 1, h3, small, data, chosen)
    table = train_h3.job_images(name, 4, h3, data)
    assert opened == set(table["path"]) and record["n_train"] == len(table)
    assert (record["learning_rate"], record["scope"]) == (3e-4, "last_block")


def test_evaluation_inputs_of_the_plain_images_are_those_of_phase_3(settings, data, annotations):
    h3, cfg = settings
    few = data[2].head(10)
    expected = cnn.load_evaluation_inputs(few["path"].tolist(), cfg["preprocess"])
    assert torch.equal(evaluate_h3.version_inputs(few, "F", h3, cfg["preprocess"]), expected)
    few = annotations.head(10)
    inputs = evaluate_h3.annotated_inputs(few, h3, cfg["preprocess"])
    expected = cnn.load_evaluation_inputs(few["path"].tolist(), cfg["preprocess"])
    assert torch.equal(inputs["original"], expected)
    for kind in ("lines", "text", "both"):
        assert (inputs[kind] != expected).flatten(1).any(dim=1).all()


def test_every_image_gets_the_model_of_its_own_test_fold(settings, data, monkeypatch):
    """Each fold is also predicted as one batch, so no small last batch is left."""
    table = data[2]

    def fake(fold, x, batch_size):
        assert batch_size == len(x)
        return x[:, 0].numpy() + fold

    weights = pd.DataFrame({"seed": 0, "fold": list(FOLDS)})
    monkeypatch.setattr(evaluate_h3, "load_model", lambda row, cfg: row.fold)
    monkeypatch.setattr(evaluate_h3, "predict_inputs", fake)
    inputs = {"a": torch.arange(len(table), dtype=torch.float64)[:, None]}
    result = evaluate_h3.predict_folds(weights, table, inputs, settings[1])[0]["a"]
    assert np.array_equal(result["logit"], np.arange(len(table)) + table["fold"])
    assert result["image_id"].equals(table["image_id"])


def test_decision_tables():
    decide = evaluate_h3.h3_decision
    assert decide(0.01, 0.1, 0.01).endswith("stronger but not proven")
    assert decide(0.01, 0.1, -0.01) == "information outside the lesion"
    assert decide(0.0, 0.1, 0.01) == decide(-0.01, 0.1, 0.01) == "not shown"
    assert decide(-0.1, -0.01, 0.01).startswith("opposite")
    assert evaluate_h3.text_decision(-0.1, 0.1) == "not shown"
    assert evaluate_h3.text_decision(0.1, 0.2) == "affected by annotations"
    assert evaluate_h3.text_decision(-0.2, -0.1) == "affected by annotations"


@pytest.fixture(scope="module")
def made_up():
    """A function that gives a table with random logits on real test images."""
    rng = np.random.default_rng(0)

    def make(images, signal=1.5):
        base = images[evaluate_h3.BASE].reset_index(drop=True)
        return with_logit(base, rng.normal(size=len(base)) + signal * base["y"].to_numpy() - 0.7)

    return make


def test_logit_change_by_class_and_operating_change(annotations, made_up):
    original = made_up(annotations)
    shift = np.where(original["y"] == 1, -0.5, 0.25)
    changed = with_logit(original, original["logit"].to_numpy() + shift)
    result = evaluate_h3.change_summary(evaluate_h3.logit_change(changed, original), (100, 0, 0.95))
    result = result.set_index("images")
    assert result.loc["malignant", "mean_change"] == pytest.approx(-0.5)
    assert result.loc["benign", ["ci_low", "ci_high"]].tolist() == pytest.approx([0.25, 0.25])
    assert result.loc["all", "mean_change"] == pytest.approx((205 * 0.25 - 127 * 0.5) / 332)
    points = evaluate_h3.operating_change(changed, original, 0.0, (100, 0, 0.95)).set_index("metric")
    y = original["y"] == 1
    lost = ((original["logit"] >= 0) & (changed["logit"] < 0))[y].sum()
    assert points.loc["sensitivity", "n_became_wrong"] == lost > 0
    assert points.loc["sensitivity", "difference"] == pytest.approx(-lost / 127)
    assert points.loc["specificity", "difference"] < 0


def test_result_files_from_made_up_predictions(settings, data, annotations, made_up, tmp_path):
    """Run the whole report code on random logits, before any real score exists."""
    h3 = settings[0]
    h3_tables = {(n, s): made_up(data[2]) for n in NAMES for s in SEEDS}
    text_tables = {(m, k, s): made_up(annotations)
                   for m in ("C", "T") for k in evaluate_h3.KINDS for s in SEEDS}
    ev = {**load_config("configs/baselines.yaml")["evaluation"], "n_bootstrap": 50}
    summary = evaluate_h3.write_results(h3_tables, text_tables, h3, ev, -2.0, tmp_path)
    metrics = pd.read_csv(tmp_path / "h3_metrics.csv").set_index(["version", "subset", "metric"])
    value = metrics["estimate"]
    assert summary["h3"]["primary"]["estimate"] == pytest.approx(
        value["K", "all_h3", "auroc"] - value["M", "all_h3", "auroc"])
    assert summary["h3"]["secondary"]["estimate"] == pytest.approx(
        value["K+", "all_h3", "auroc"] - value["M+", "all_h3", "auroc"])
    assert summary["largest_difference_from_sklearn"] < 1e-12
    differences = pd.read_csv(tmp_path / "h3_differences.csv")
    assert set(differences["role"]) == {"primary", "secondary", "sensitivity"}
    change = pd.read_csv(tmp_path / "text_logit_change.csv")
    assert len(change) == 3 * 3 * 3
    assert change.groupby("images")["n_images"].first().to_dict() == {
        "all": 332, "benign": 205, "malignant": 127}
    expected = np.mean([text_tables["C", "both", s]["logit"] - text_tables["C", "original", s]["logit"]
                        for s in SEEDS])
    assert summary["text"]["C"]["mean_change"] == pytest.approx(expected)
