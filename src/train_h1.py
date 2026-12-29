"""Phase 4 training for H1: scenarios A, B and C2, and the random-split illustration.

No stage in this file predicts an image; that is done only by src.evaluate_h1.
The training code and settings are those of Phase 3. Finished trainings are
kept, so an interrupted run continues where it stopped.

Run in this order:
    python -m src.train_h1 check
    python -m src.train_h1 train
"""

import argparse
import hashlib
import json
import time

import pandas as pd

from src.cnn import steps_per_epoch
from src.data.common import ROOT, load_config, sha256_file
from src.data.scenarios import (
    illustration_table,
    load_raw,
    scenario_a_changes,
    scenario_images,
)
from src.run_baselines import git_commit, write_csv
from src.train_cnn import TRAINING_INPUTS, fit, ids_hash, load_settings, run_job

ILLUSTRATION = "illustration"
H1_INPUTS = ("src/train_h1.py", "src/data/scenarios.py", "src/data/make_splits.py",
             "configs/h1.yaml", "results/phase_3/chosen_config.csv")


def load_h1_settings():
    """Return (Phase 4 settings, Phase 3 settings with the Phase 4 model folder)."""
    h1, cnn = load_config("configs/h1.yaml"), load_settings()
    return h1, {**cnn, "models": h1["models"]}


def fingerprint():
    """Return one hash of the training code, configuration and data tables."""
    paths = load_config()["paths"]
    tables = [paths[k] for k in ("splits", "purge", "manifest", "pair_candidates")]
    files = [*TRAINING_INPUTS, *H1_INPUTS, *tables]
    return hashlib.sha256("".join(sha256_file(ROOT / f) for f in files).encode()).hexdigest()


def tensors_hash(model):
    """Return a hash of all weights and BatchNorm statistics of a model."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode() + value.cpu().numpy().tobytes())
    return digest.hexdigest()


def job_settings(scenario, fold, h1, chosen):
    """Return (learning rate, scope). Scenarios use the Phase 3 choice of the fold."""
    if scenario == ILLUSTRATION:
        return h1[ILLUSTRATION]["learning_rate"], h1[ILLUSTRATION]["scope"]
    row = chosen.loc[(h1["architecture"], fold)]
    return float(row["learning_rate"]), row["scope"]


def job_images(scenario, fold, seed, h1, data):
    """Return the training images of one job."""
    raw, purge, pairs = data
    if scenario == ILLUSTRATION:
        table = illustration_table(raw, h1[ILLUSTRATION])
        return table[table["fold"] != fold].reset_index(drop=True)
    return scenario_images(scenario, raw, purge, pairs, fold, seed,
                           h1["scenario_a"]["removal_seed"])


def jobs(h1, folds=range(5)):
    """Return (job name, scenario, fold, seed) of every training."""
    return [
        (f"{scenario}_fold{k}_seed{s}", scenario, k, s)
        for scenario in [*h1["trained_scenarios"], ILLUSTRATION]
        for k in folds for s in h1["seeds"]
    ]


def read_chosen(cnn_cfg):
    """Return the configurations chosen in Phase 3."""
    table = pd.read_csv(ROOT / cnn_cfg["results"] / "chosen_config.csv")
    return table.set_index(["architecture", "fold"])


def train_job(scenario, fold, seed, h1, cfg, data, chosen):
    """Train one model and return (model, record)."""
    train = job_images(scenario, fold, seed, h1, data)
    lr, scope = job_settings(scenario, fold, h1, chosen)
    model, history = fit(train, train["y"], h1["architecture"], lr, scope, seed, cfg)
    return model, {
        "architecture": h1["architecture"], "scenario": scenario, "fold": fold, "seed": seed,
        "learning_rate": lr, "scope": scope, "n_train": len(train),
        "n_benign": int((train["y"] == 0).sum()), "n_malignant": int(train["y"].sum()),
        "n_clean": int(train["is_clean"].sum()), "images_sha256": ids_hash(train["image_id"]),
        "first_loss": history[0], "final_loss": history[-1],
        "tensors_sha256": tensors_hash(model),
    }


def stage_check(h1, cfg, data, chosen):
    """Train one model twice, compare the weights and estimate the total time."""
    p, hashes, seconds = h1["check"], [], []
    for _ in range(2):
        start = time.perf_counter()
        _, record = train_job(p["scenario"], p["fold"], p["seed"], h1, cfg, data, chosen)
        seconds.append(time.perf_counter() - start)
        hashes.append(record["tensors_sha256"])
    steps = [steps_per_epoch(len(job_images(s, k, seed, h1, data)), cfg["training"])
             for _, s, k, seed in jobs(h1)]
    per_step = max(seconds) / steps_per_epoch(record["n_train"], cfg["training"])
    result = {
        "commit": git_commit(), **{k: p[k] for k in ("scenario", "fold", "seed")},
        "seconds": [round(s, 1) for s in seconds], "n_trainings": len(steps),
        # Upper estimate: as if every model trained the whole network.
        "estimated_hours": sum(steps) * per_step / 3600, "max_hours": p["max_hours"],
        "tensors_sha256": hashes, "same_weights": len(set(hashes)) == 1,
    }
    (ROOT / h1["results"] / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["estimated_hours"] > p["max_hours"]:
        raise SystemExit("The training would take too long. Stop and report.")


def stage_train(h1, cfg, data, chosen):
    """Train every model and write the image lists and the weight checksums."""
    raw, purge, pairs = data
    out, mark, rows = ROOT / h1["results"], fingerprint(), []
    changes = scenario_a_changes(raw, purge, pairs, h1["seeds"], h1["scenario_a"]["removal_seed"])
    write_csv(changes, out / "scenario_a_changes.csv")
    split = illustration_table(raw, h1[ILLUSTRATION])
    write_csv(split[["image_id", "label", "fold"]], out / "illustration_folds.csv")
    for name, scenario, k, seed in jobs(h1):

        def work():
            return train_job(scenario, k, seed, h1, cfg, data, chosen)

        rows.append(run_job(name, cfg, mark, work, save_weights=True))
    write_csv(pd.DataFrame(rows), out / "weights.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "train"])
    stage = parser.parse_args().stage
    git_commit()  # stops if code, configuration or data tables are not committed
    h1, cfg = load_h1_settings()
    (ROOT / h1["results"]).mkdir(parents=True, exist_ok=True)
    {"check": stage_check, "train": stage_train}[stage](h1, cfg, load_raw(), read_chosen(cfg))


if __name__ == "__main__":
    main()
