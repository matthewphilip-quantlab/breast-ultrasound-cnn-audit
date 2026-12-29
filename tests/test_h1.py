"""Tests of the H1 scenarios and their analysis. No real Phase 4 score is computed here."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import src.cnn as cnn
import src.evaluate_h1 as evaluate_h1
import src.train_h1 as train_h1
from src.data.common import ROOT, load_config
from src.data.folds import load_folds
from src.data.scenarios import (
    illustration_table,
    images_with_added_twin,
    load_raw,
    scenario_a_changes,
)
from src.evaluate_cnn import with_logit
from src.preprocess import load_gray

FOLDS, SEEDS = range(5), (0, 1, 2)


@pytest.fixture(scope="module")
def data(cfg):
    return load_raw(cfg)


@pytest.fixture(scope="module")
def settings():
    return train_h1.load_h1_settings()


@pytest.fixture(scope="module")
def ids(data, settings):
    """{(scenario, fold, seed): training images}, as given to the training code."""
    return {(s, k, seed): train_h1.job_images(s, k, seed, settings[0], data)
            for _, s, k, seed in train_h1.jobs(settings[0])}


@pytest.fixture(scope="module")
def report(settings):
    return pd.read_csv(ROOT / settings[0]["scenario_a"]["report"]).set_index("fold")


def names(table):
    assert table["image_id"].is_unique
    return set(table["image_id"])


def linked_by_certain_pairs(start, pairs):
    """Follow certain pairs without the code under test."""
    certain = pairs.loc[pairs["pair_status"] == "pasti", ["image_id_a", "image_id_b"]].values
    seen, size = {start}, 0
    while len(seen) > size:
        size = len(seen)
        for a, b in certain:
            if a in seen or b in seen:
                seen |= {a, b}
    return seen - {start}


def test_jobs_and_settings(settings, data):
    h1, cfg = settings
    jobs = train_h1.jobs(h1)
    assert len(jobs) == len({j[0] for j in jobs}) == 4 * 5 * 3
    assert h1["architecture"] == "resnet18" and tuple(h1["seeds"]) == SEEDS
    record = json.loads((ROOT / "results/phase_3/run_info.json").read_text())["config"]
    assert {**cfg, "models": record["models"]} == record  # only the weight folder differs
    chosen = pd.read_csv(ROOT / "results/phase_3/chosen_config.csv")
    chosen = chosen[chosen["architecture"] == "resnet18"].set_index("fold")
    table = train_h1.read_chosen(cfg)
    for k in FOLDS:
        expected = (chosen.at[k, "learning_rate"], chosen.at[k, "scope"])
        for scenario in ("A", "B", "C2"):
            assert train_h1.job_settings(scenario, k, h1, table) == expected
        assert train_h1.job_settings("illustration", k, h1, table) == (3e-4, "all")


def test_a_and_b_have_equal_counts_per_fold_seed_and_class(ids):
    for k in FOLDS:
        for seed in SEEDS:
            a, b = ids["A", k, seed], ids["B", k, seed]
            assert len(a) == len(b)
            assert a["y"].value_counts().to_dict() == b["y"].value_counts().to_dict()


def test_a_has_no_clean_test_image_and_b_no_purged_image(ids, data):
    raw, purge, _ = data
    for (scenario, k, _), table in ids.items():
        if scenario == "illustration":
            continue
        clean_test = names(raw[raw["is_clean"] & (raw["fold"] == k)])
        assert not names(table) & clean_test
        if scenario == "B":
            assert not names(table) & set(purge.loc[purge["fold"] == k, "image_id"])
            assert k not in set(table["fold"])


def test_twins_of_a_match_the_phase_1_report(ids, data, report):
    raw, _, pairs = data
    has_twin = images_with_added_twin(raw, pairs)
    for k in FOLDS:
        test = names(raw[raw["is_clean"] & (raw["fold"] == k)])
        twins = set().union(*(linked_by_certain_pairs(t, pairs) for t in test)) - test
        row = report.loc[k]
        for seed in SEEDS:
            a, b = ids["A", k, seed], ids["B", k, seed]
            added = a[~a["image_id"].isin(b["image_id"])]
            assert names(added) == twins
            assert len(added) == row["twins_added"]
            assert (added["y"] == 0).sum() == row["twins_benign"]
            assert (added["y"] == 1).sum() == row["twins_malignant"]
            assert (added["fold"] == k).sum() == row["twins_from_test_fold"]
        assert len(has_twin & test) == row["test_images_with_twin"]
    assert len(has_twin) == 135


def test_images_removed_from_a_are_random_and_not_twins(ids, data):
    raw, purge, pairs = data
    changes = scenario_a_changes(raw, purge, pairs, SEEDS, 0)
    for k in FOLDS:
        test = names(raw[raw["is_clean"] & (raw["fold"] == k)])
        twins = set().union(*(linked_by_certain_pairs(t, pairs) for t in test))
        removed = []
        for seed in SEEDS:
            a, b = names(ids["A", k, seed]), names(ids["B", k, seed])
            assert not (b - a) & twins
            removed.append(b - a)
            rows = changes[(changes["fold"] == k) & (changes["seed"] == seed)]
            assert set(rows.loc[rows["change"] == "removed", "image_id"]) == b - a
            assert set(rows.loc[rows["change"] == "added", "image_id"]) == a - b
        assert removed[0] != removed[1] != removed[2] != removed[0]


def test_c_equals_phase_3_and_c2_adds_only_uncertain_pairs(ids, data, cfg):
    raw, purge, _ = data
    _, folds = load_folds(cfg)
    for k in FOLDS:
        c = set(folds[k][0])
        b = ids["B", k, 0]
        assert names(b[b["is_clean"]]) == c
        rows = purge[purge["fold"] == k]
        only_uncertain = set(rows.loc[rows["reason"] == "pair_ragu", "image_id"])
        c2 = names(ids["C2", k, 0])
        assert c2 - c == only_uncertain & names(raw[raw["is_clean"]])
        assert c < c2


def test_illustration_is_a_split_per_image(data, settings):
    raw = data[0]
    table = illustration_table(raw, settings[0]["illustration"])
    assert len(table) == 647 and table["image_id"].equals(raw["image_id"])
    sizes = table.groupby("fold")["y"].agg(["size", "sum"])
    assert len(sizes) == 5
    assert (sizes.max() - sizes.min() <= 1).all()
    assert (table.groupby("group_id")["fold"].nunique() > 1).any()


def test_training_opens_only_the_images_of_its_scenario(ids, data, settings, monkeypatch):
    """Record every opened image of one short scenario A training."""
    h1, cfg = settings
    opened = set()

    def recording_load(path):
        opened.add(str(path.relative_to(ROOT)))
        return load_gray(path)

    monkeypatch.setattr(cnn, "load_gray", recording_load)
    small = {**cfg, "training": {**cfg["training"], "device": "cpu", "epochs": 1}}
    _, record = train_h1.train_job("A", 4, 1, h1, small, data, train_h1.read_chosen(cfg))
    table = ids["A", 4, 1]
    assert opened == set(table["path"])
    assert record["n_train"] == len(table) and record["scope"] == "last_block"
    assert record["n_benign"] + record["n_malignant"] == record["n_train"]


def test_h1_decision_table():
    decide = evaluate_h1.h1_decision
    assert decide(0.001, 0.02, 135, 20) == "H1 supported"
    assert decide(-0.001, 0.02, 135, 20) == "not shown"
    assert decide(0.0, 0.02, 135, 20) == "not shown"
    assert decide(-0.02, -0.001, 135, 20) == "opposite of H1"
    assert decide(0.001, 0.02, 19, 20) == "descriptive only"


@pytest.fixture(scope="module")
def made_up(cfg):
    """A function that gives a table with random logits on the real test images."""
    images = load_folds(cfg)[0]
    base = images[["image_id", "group_id", "fold", "has_annotation", "y"]]
    rng = np.random.default_rng(0)
    return lambda signal=1.5: with_logit(
        base, rng.normal(size=len(base)) + signal * base["y"].to_numpy() - 0.7
    )


def test_pooled_difference_equals_scikit_learn(made_up):
    a, b = made_up(), made_up(1.0)
    result = evaluate_h1.pooled_difference(a, b.sample(frac=1, random_state=0), (200, 0, 0.95))
    result = result.set_index("quantity")
    expected = [roc_auc_score(t["y"], t["logit"]) for t in (a, b)]
    assert result.at["auroc_a", "estimate"] == pytest.approx(expected[0])
    assert result.at["difference", "estimate"] == pytest.approx(expected[0] - expected[1])
    assert result.at["difference", "ci_low"] < result.at["difference", "ci_high"]
    with pytest.raises(ValueError, match="same images"):
        evaluate_h1.pooled_difference(a, b.iloc[1:], (10, 0, 0.95))


def test_margin_is_positive_when_a_is_more_correct(made_up):
    b = made_up()
    twins = set(b["image_id"].iloc[::3])
    sign = np.where(b["y"] == 1, 1.0, -1.0)
    shift = np.where(b["image_id"].isin(twins), 0.5, -0.25)
    a = with_logit(b, b["logit"].to_numpy() + sign * shift)
    result = evaluate_h1.margin_summary(a, b, twins, (100, 0, 0.95)).set_index("images")
    for name, value in (("with_twin", 0.5), ("without_twin", -0.25), ("difference", 0.75)):
        assert result.loc[name, ["mean_margin", "ci_low", "ci_high"]].tolist() == pytest.approx(
            [value] * 3
        )


def test_result_files_from_made_up_predictions(made_up, data, settings, tmp_path):
    """Run the whole report code on random logits, before any real score exists."""
    raw, _, pairs = data
    h1 = settings[0]
    tables = {(s, seed): made_up() for s in evaluate_h1.SCENARIOS for seed in SEEDS}
    split = illustration_table(raw, h1["illustration"])
    base = split[["image_id", "group_id", "fold", "has_annotation", "y"]]
    rng = np.random.default_rng(1)
    random_split = {s: with_logit(base, rng.normal(size=647) + base["y"].to_numpy()) for s in SEEDS}
    ev = {**load_config("configs/baselines.yaml")["evaluation"], "n_bootstrap": 50}
    summary = evaluate_h1.write_results(
        tables, random_split, images_with_added_twin(raw, pairs), h1, ev, tmp_path
    )
    metrics = pd.read_csv(tmp_path / "metrics.csv").set_index(["scenario", "metric"])["estimate"]
    assert summary["estimate"] == pytest.approx(metrics["A", "auroc"] - metrics["B", "auroc"])
    assert summary["test_images_with_twin"] == 135
    sizes = pd.read_csv(tmp_path / "twin_subsets.csv").groupby("images")["n_images"].first()
    assert sizes.to_dict() == {"with_twin": 135, "without_twin": 322}
    assert summary["largest_difference_from_sklearn"] < 1e-12
    first = tables["A", 0]["image_id"]
    for scenario in ("A", "B", "C2"):
        assert pd.read_csv(tmp_path / "oof" / f"{scenario}.csv")["image_id"].equals(first)
