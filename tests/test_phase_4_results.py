"""Tests that the committed Phase 4 results are complete and consistent."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.data.scenarios import images_with_added_twin, load_raw
from src.evaluate_cnn import mean_logit
from src.evaluate_h1 import SCENARIOS, h1_decision, margins, predict_scenarios
from src.evaluation import auroc, per_fold
from src.train_cnn import ids_hash
from src.train_h1 import job_images, job_settings, jobs, load_h1_settings, read_chosen

SEEDS = (0, 1, 2)


@pytest.fixture(scope="module")
def settings():
    return load_h1_settings()


@pytest.fixture(scope="module")
def out(settings):
    return ROOT / settings[0]["results"]


@pytest.fixture(scope="module")
def data(cfg):
    return load_raw(cfg)


@pytest.fixture(scope="module")
def weights(out):
    return pd.read_csv(out / "weights.csv")


@pytest.fixture(scope="module")
def tables(out):
    """{scenario: [table of each seed]}, with C from Phase 3."""
    folder = {s: (out / "oof", s) for s in SCENARIOS}
    folder["C"] = (ROOT / "results/phase_3/oof", "resnet18")
    return {s: [pd.read_csv(d / f"{name}_seed{seed}.csv") for seed in SEEDS]
            for s, (d, name) in folder.items()}


def test_every_model_used_the_planned_images_and_settings(settings, data, weights):
    h1, cfg = settings
    chosen = read_chosen(cfg)
    assert weights["job"].tolist() == [j[0] for j in jobs(h1)]
    assert weights["sha256"].is_unique and weights["fingerprint"].nunique() == 1
    for row in weights.itertuples():
        train = job_images(row.scenario, row.fold, row.seed, h1, data)
        assert row.images_sha256 == ids_hash(train["image_id"])
        assert (row.n_train, row.n_malignant) == (len(train), train["y"].sum())
        assert (row.learning_rate, row.scope) == job_settings(row.scenario, row.fold, h1, chosen)


def test_a_and_b_were_trained_on_equal_counts(weights):
    columns = ["n_train", "n_benign", "n_malignant", "learning_rate", "scope"]
    a, b = (weights[weights["scenario"] == s].set_index(["fold", "seed"])[columns] for s in "AB")
    assert len(a) == 15 and a.equals(b)
    report = pd.read_csv(ROOT / "results/phase_1/fold_report.csv").set_index("fold")
    for (fold, _), row in b.iterrows():
        assert row["n_train"] == report.at[fold, "train_raw_after"]


def test_all_scenarios_were_scored_on_the_same_test_images(tables, cfg):
    images = load_folds(cfg)[0]
    keys = ["image_id", "group_id", "fold", "y"]
    for seeds in tables.values():
        for table in seeds:
            assert len(table) == 457 and table[keys].equals(images[keys])


def test_the_reported_numbers_follow_from_the_predictions(out, tables, data, settings):
    raw, _, pairs = data
    mean = {s: mean_logit(t) for s, t in tables.items()}
    metrics = pd.read_csv(out / "metrics.csv").set_index(["scenario", "metric"])["estimate"]
    for scenario, table in mean.items():
        assert np.isclose(metrics[scenario, "auroc"], per_fold(table, "auroc").mean())
    phase_3 = pd.read_csv(ROOT / "results/phase_3/metrics.csv")
    phase_3 = phase_3.set_index(["model", "subset", "metric"])["estimate"]
    assert np.isclose(metrics["C", "auroc"], phase_3["resnet18", "all_clean", "auroc"])

    record = json.loads((out / "decision.json").read_text())
    differences = pd.read_csv(out / "paired_differences.csv")
    assert differences.groupby("role")["scenario_a"].first().to_dict() == {
        "primary": "A", "secondary": "B", "sensitivity": "C2"
    }
    row = differences[(differences["role"] == "primary") & (differences["metric"] == "auroc")]
    row = row.iloc[0]
    assert np.isclose(row["estimate"], metrics["A", "auroc"] - metrics["B", "auroc"])
    assert (row["estimate"], row["ci_low"], row["ci_high"]) == (
        record["estimate"], record["ci_low"], record["ci_high"]
    )
    twins = images_with_added_twin(raw, pairs)
    assert record["test_images_with_twin"] == len(twins) == 135
    limit = settings[0]["decision"]["min_test_images_with_twin"]
    assert record["decision"] == h1_decision(row["ci_low"], row["ci_high"], len(twins), limit)

    subsets = pd.read_csv(out / "twin_subsets.csv").set_index(["images", "quantity"])
    margin = pd.read_csv(out / "margins.csv").set_index("images")["mean_margin"]
    table = margins(mean["A"], mean["B"])
    for name, keep in (("with_twin", True), ("without_twin", False)):
        rows = table["image_id"].isin(twins) == keep
        assert np.isclose(margin[name], table.loc[rows, "margin"].mean())
        for quantity, s in (("auroc_a", "A"), ("auroc_b", "B")):
            part = mean[s][mean[s]["image_id"].isin(twins) == keep]
            value = auroc(part["y"].to_numpy(), part["logit"].to_numpy())[0]
            assert np.isclose(subsets.at[(name, quantity), "estimate"], value)
            assert subsets.at[(name, quantity), "n_images"] == {True: 135, False: 322}[keep]
    assert np.isclose(margin["difference"], margin["with_twin"] - margin["without_twin"])


def test_run_record_matches_the_current_inputs(cfg, out, settings):
    record = json.loads((out / "run_info.json").read_text())
    assert record["config"] == settings[0] and record["training_config"] == settings[1]
    assert record["evaluation"] == load_config("configs/baselines.yaml")["evaluation"]
    for key in ("splits", "purge", "manifest", "pair_candidates"):
        assert record["sha256"][key] == sha256_file(ROOT / cfg["paths"][key])


def test_code_and_checksums_were_committed_before_the_scores(out):
    def first_commit(path):
        command = ["git", "log", "--diff-filter=A", "--format=%H", "--", str(path)]
        return subprocess.check_output(command, cwd=ROOT, text=True).split()

    def is_ancestor(a, b):
        command = ["git", "merge-base", "--is-ancestor", a, b]
        return a != b and subprocess.run(command, cwd=ROOT).returncode == 0

    code, checksums = first_commit(ROOT / "src/evaluate_h1.py"), first_commit(out / "weights.csv")
    scores = first_commit(out / "metrics.csv")
    assert is_ancestor(code[-1], checksums[-1])
    if scores:  # not committed yet while the results are being prepared
        assert is_ancestor(checksums[-1], scores[-1])


def test_predictions_are_identical_when_recomputed_from_the_weights(
    out, settings, weights, tables, cfg
):
    h1, model_cfg = settings
    phase_3 = {**model_cfg, "models": load_config("configs/cnn.yaml")["models"]}
    if not all((ROOT / h1["models"] / f"{job}.pt").exists() for job in weights["job"]):
        pytest.skip("The model weights are only on Philip's computer")
    again, random_split, largest = predict_scenarios(h1, model_cfg, phase_3, cfg)
    assert largest <= 1e-9
    for (scenario, seed), table in again.items():
        assert np.allclose(table["logit"], tables[scenario][seed]["logit"], rtol=0, atol=1e-9)
    for seed, table in random_split.items():
        saved = pd.read_csv(out / "oof" / f"illustration_seed{seed}.csv")
        assert np.allclose(table["logit"], saved["logit"], rtol=0, atol=1e-9)
