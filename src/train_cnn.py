"""Phase 3 training: checks, configuration choice and final models.

No stage in this file predicts or scores a test fold; that is done only by
src.evaluate_cnn. Finished trainings are kept, so an interrupted stage
continues where it stopped.

Run in this order:
    python -m src.train_cnn check
    python -m src.train_cnn select
    python -m src.train_cnn final
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.cnn import predict, steps_per_epoch, train_model
from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.evaluation import auroc
from src.run_baselines import git_commit, write_csv

# A finished training is reused only if none of these files changed.
TRAINING_INPUTS = (
    "src/cnn.py", "src/train_cnn.py", "src/preprocess.py", "src/data/folds.py",
    "src/data/common.py", "configs/cnn.yaml", "configs/baselines.yaml", "requirements.txt",
)


def load_settings():
    """Return the Phase 3 configuration with the shared Phase 2 preprocessing."""
    cfg = load_config("configs/cnn.yaml")
    cfg["preprocess"] = load_config("configs/baselines.yaml")["preprocess"]
    return cfg


def fingerprint():
    """Return one hash of the training code, configuration and data tables."""
    paths = load_config()["paths"]
    files = [*TRAINING_INPUTS, paths["splits"], paths["purge"], paths["manifest"]]
    return hashlib.sha256("".join(sha256_file(ROOT / f) for f in files).encode()).hexdigest()


def ids_hash(image_ids):
    """Return a hash of a set of image IDs."""
    return hashlib.sha256("\n".join(sorted(image_ids)).encode()).hexdigest()


def training_images(images, folds, fold):
    """Return the scenario C training images of one outer fold, and nothing else."""
    return images[images["image_id"].isin(folds[fold][0])].reset_index(drop=True)


def candidates(selection):
    """Return the configurations in tie-break order: smallest rate, then last block."""
    scopes = sorted(selection["scopes"], key=("last_block", "all").index)
    return [(lr, scope) for lr in sorted(selection["learning_rates"]) for scope in scopes]


def choose(inner, selection):
    """Return (learning rate, scope, mean AUROC) with the best mean inner AUROC."""
    mean = inner.groupby(["learning_rate", "scope"])["auroc"].mean().round(12)
    best = max(candidates(selection), key=lambda c: mean[c])  # max keeps the first of a tie
    return *best, float(mean[best])


def inner_splits(train, selection):
    """Return the inner (fit, validation) rows, grouped and stratified by class."""
    splitter = StratifiedGroupKFold(
        selection["inner_folds"], shuffle=True, random_state=selection["inner_seed"]
    )
    return list(splitter.split(train, train["y"], train["group_id"]))


def fit(train, y, arch, learning_rate, scope, seed, cfg):
    """Train one model with the fixed Phase 3 settings."""
    return train_model(
        train["path"].tolist(), y, arch, cfg["architectures"][arch], learning_rate, scope, seed,
        cfg["training"], cfg["preprocess"], cfg["augmentation"],
    )


def run_job(name, cfg, mark, work, save_weights):
    """Run work() once and keep its record. A finished job is read from disk.

    work() returns (model, record). The record is written last, so a job that
    was interrupted is repeated from the start.
    """
    folder = ROOT / cfg["models"]
    folder.mkdir(parents=True, exist_ok=True)
    record_path, weight_path = folder / f"{name}.json", folder / f"{name}.pt"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["fingerprint"] != mark:
            raise SystemExit(f"{record_path} was made with other code or data. Move it away first.")
        if save_weights and sha256_file(weight_path) != record["sha256"]:
            raise SystemExit(f"{weight_path} does not match its checksum")
        return record
    start = time.perf_counter()
    model, record = work()
    record = {"job": name, "fingerprint": mark, **record}
    if save_weights:
        temporary = weight_path.with_suffix(".tmp")
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, temporary)
        os.replace(temporary, weight_path)
        record["sha256"] = sha256_file(weight_path)
    record["seconds"] = round(time.perf_counter() - start, 1)
    temporary = record_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, record_path)
    print(f"{name}: {record['seconds']} s", flush=True)
    return record


def select_fold(train, arch, fold, cfg, mark):
    """Return the inner AUROC of every configuration, from the training images only."""
    selection, rows = cfg["selection"], []
    for i, (fit_rows, validation_rows) in enumerate(inner_splits(train, selection)):
        part, held_out = train.iloc[fit_rows], train.iloc[validation_rows]
        for lr, scope in candidates(selection):

            def work():
                model, history = fit(
                    part, part["y"], arch, lr, scope, selection["training_seed"], cfg
                )
                logit = predict(model, held_out["path"].tolist(), cfg["preprocess"])
                return model, {
                    "auroc": float(auroc(held_out["y"].to_numpy(), logit)[0]),
                    "final_loss": history[-1],
                    "n_fit": len(part),
                    "n_validation": len(held_out),
                    "images_sha256": ids_hash(train["image_id"]),
                }

            name = f"inner_{arch}_fold{fold}_lr{lr:g}_{scope}_inner{i}"
            record = run_job(name, cfg, mark, work, save_weights=False)
            keys = {"architecture": arch, "fold": fold, "learning_rate": lr, "scope": scope}
            rows.append({**keys, "inner_fold": i, **{k: v for k, v in record.items()
                                                      if k not in ("job", "fingerprint")}})
    return pd.DataFrame(rows)


def stage_select(cfg, images, folds):
    """Choose one configuration per architecture and outer fold."""
    out, mark = ROOT / cfg["results"], fingerprint()
    inner, chosen = [], []
    for arch in cfg["architectures"]:
        for k in folds:
            table = select_fold(training_images(images, folds, k), arch, k, cfg, mark)
            lr, scope, mean = choose(table, cfg["selection"])
            inner.append(table)
            chosen.append({"architecture": arch, "fold": k, "learning_rate": lr, "scope": scope,
                           "mean_inner_auroc": mean})
    write_csv(pd.concat(inner, ignore_index=True), out / "inner_auroc.csv")
    write_csv(pd.DataFrame(chosen), out / "chosen_config.csv")
    print(pd.DataFrame(chosen).to_string(index=False))


def final_jobs(cfg, folds):
    """Return (job name, architecture, fold, seed, shuffled) of every final training."""
    jobs = [
        (f"{arch}_fold{k}_seed{s}", arch, k, s, False)
        for arch in cfg["architectures"] for k in folds for s in cfg["final"]["seeds"]
    ]
    control = cfg["label_shuffle"]
    arch, seed = control["architecture"], control["seed"]
    return jobs + [(f"shuffled_{arch}_fold{k}_seed{seed}", arch, k, seed, True) for k in folds]


def shuffled_labels(y, seed, fold):
    """Return the training labels in random order, as in the Phase 2 control."""
    return np.random.default_rng([seed, fold]).permutation(np.asarray(y))


def stage_final(cfg, images, folds):
    """Train the final models and the label shuffle control with the chosen settings."""
    out, mark = ROOT / cfg["results"], fingerprint()
    chosen = pd.read_csv(out / "chosen_config.csv").set_index(["architecture", "fold"])
    rows = []
    for name, arch, k, seed, shuffled in final_jobs(cfg, folds):
        train = training_images(images, folds, k)
        lr, scope = float(chosen.at[(arch, k), "learning_rate"]), chosen.at[(arch, k), "scope"]
        y = shuffled_labels(train["y"], seed, k) if shuffled else train["y"]

        def work():
            model, history = fit(train, y, arch, lr, scope, seed, cfg)
            return model, {
                "architecture": arch, "fold": k, "seed": seed, "shuffled_labels": shuffled,
                "learning_rate": lr, "scope": scope, "n_train": len(train),
                "images_sha256": ids_hash(train["image_id"]), "first_loss": history[0],
                "final_loss": history[-1],
            }

        rows.append(run_job(name, cfg, mark, work, save_weights=True))
    write_csv(pd.DataFrame(rows), out / "weights.csv")


def check_memorise(train, cfg):
    """Train each model on a few images without augmentation and return the losses."""
    p = cfg["checks"]["memorise"]
    few = train.groupby("y").head(p["n_images"] // 2)
    training = {**cfg["training"], "batch_size": p["batch_size"], "epochs": p["epochs"]}
    result = {}
    for arch, arch_cfg in cfg["architectures"].items():
        for scope in cfg["selection"]["scopes"]:
            model, history = train_model(
                few["path"].tolist(), few["y"], arch, arch_cfg, p["learning_rate"], scope, 0,
                training, cfg["preprocess"], None,
            )
            logit = predict(model, few["path"].tolist(), cfg["preprocess"])
            sign = 2 * few["y"].to_numpy() - 1
            loss = float(np.logaddexp(0, -sign * logit).mean())
            result[f"{arch}_{scope}"] = {"loss_first_epoch": history[0],
                                         "loss_after_training": loss,
                                         "passed": loss < p["max_loss"]}
    return result


def check_repeat(train, cfg):
    """Train twice with one seed and compare the logits of held-out training images."""
    p, result = cfg["checks"]["repeat"], {}
    fit_rows, held_rows = inner_splits(train, cfg["selection"])[0]
    part, held_out = train.iloc[fit_rows], train.iloc[held_rows]
    for arch in cfg["architectures"]:
        logits, seconds = [], []
        for _ in range(2):
            start = time.perf_counter()
            model, _ = fit(part, part["y"], arch, p["learning_rate"], p["scope"], p["seed"], cfg)
            logits.append(predict(model, held_out["path"].tolist(), cfg["preprocess"]))
            seconds.append(time.perf_counter() - start)
        result[arch] = {
            "largest_logit_difference": float(np.abs(logits[0] - logits[1]).max()),
            "largest_absolute_logit": float(np.abs(logits[0]).max()),
            "n_fit": len(part), "n_held_out": len(held_out),
            "seconds": [round(s, 1) for s in seconds],
            "seconds_per_step": max(seconds)
            / (steps_per_epoch(len(part), cfg["training"]) * cfg["training"]["epochs"]),
        }
    return result


def estimate_hours(images, folds, seconds_per_step, cfg):
    """Return an upper estimate of all trainings, as if every scope were `all`."""
    epochs, steps = cfg["training"]["epochs"], {a: 0 for a in cfg["architectures"]}
    for k in folds:
        train = training_images(images, folds, k)
        for arch in steps:
            for fit_rows, _ in inner_splits(train, cfg["selection"]):
                steps[arch] += (steps_per_epoch(len(fit_rows), cfg["training"])
                                * len(candidates(cfg["selection"])))
        for _, arch, fold, _, _ in final_jobs(cfg, folds):
            if fold == k:
                steps[arch] += steps_per_epoch(len(train), cfg["training"])
    return sum(steps[a] * epochs * seconds_per_step[a] for a in steps) / 3600


def stage_check(cfg, images, folds):
    """Run the checks before full training. Only training images of one fold are used."""
    train = training_images(images, folds, cfg["checks"]["fold"])
    result = {"commit": git_commit(), "memorise": check_memorise(train, cfg),
              "repeat": check_repeat(train, cfg)}
    speed = {arch: r["seconds_per_step"] for arch, r in result["repeat"].items()}
    result["estimated_hours"] = estimate_hours(images, folds, speed, cfg)
    result["passed"] = (all(m["passed"] for m in result["memorise"].values())
                        and result["estimated_hours"] <= cfg["checks"]["max_hours"])
    (ROOT / cfg["results"] / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("A check failed. Stop and report.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "select", "final"])
    stage = parser.parse_args().stage
    git_commit()  # stops if code, configuration or data tables are not committed
    cfg = load_settings()
    (ROOT / cfg["results"]).mkdir(parents=True, exist_ok=True)
    images, folds = load_folds()
    {"check": stage_check, "select": stage_select, "final": stage_final}[stage](cfg, images, folds)


if __name__ == "__main__":
    main()
