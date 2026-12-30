"""Phase 5 training: one model per image version (H3) and the text-free model T.

No stage in this file predicts an image; that is done only by src.evaluate_h3.
The training code and settings are those of Phase 3. The cover is drawn before
augmentation. Finished trainings are kept, so an interrupted run continues.

Run in this order:
    python -m src.train_h3 check
    python -m src.train_h3 train --part 1/3    (optional, 2/3 and 3/3 at the same time)
    python -m src.train_h3 train
"""

import argparse
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch

from src.cnn import load_training_pixels, steps_per_epoch, train_model
from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.prepare_h3 import load_h3_settings, load_images, measure, version_table
from src.run_baselines import git_commit, write_csv
from src.train_cnn import (
    TRAINING_INPUTS,
    fit,
    ids_hash,
    load_settings,
    run_job,
    training_images,
)
from src.train_h1 import read_chosen, tensors_hash
from src.versions import load_versions

H3_INPUTS = ("src/train_h3.py", "src/versions.py", "src/prepare_h3.py", "configs/h3.yaml",
             "results/phase_3/chosen_config.csv", "results/phase_5/versions.csv")


def load_settings_h3():
    """Return (Phase 5 settings, Phase 3 settings with the Phase 5 model folder)."""
    h3 = load_h3_settings()
    return h3, {**load_settings(), "models": h3["models"]}


def fingerprint():
    """Return one hash of the training code, configuration and data tables."""
    paths = load_config()["paths"]
    files = [*TRAINING_INPUTS, *H3_INPUTS, *(paths[k] for k in ("splits", "purge", "manifest"))]
    return hashlib.sha256("".join(sha256_file(ROOT / f) for f in files).encode()).hexdigest()


def load_data(h3):
    """Return (clean images, folds, version table), after checking the committed boxes."""
    images, folds = load_folds()
    versions = version_table(measure(load_images(), h3["input_size"]), h3)
    saved = pd.read_csv(ROOT / h3["results"] / "versions.csv")
    columns = ["image_id", *(c for c in saved if c.startswith("box_"))]
    if not saved[columns].equals(versions[columns]):
        raise SystemExit("The boxes differ from the committed versions.csv")
    return images, folds, versions


def job_images(name, fold, h3, data):
    """Return the training images of one model: scenario C, limited to its own set."""
    images, folds, versions = data
    if name == h3["training"]["text_free_model"]:
        train = training_images(images, folds, fold)
        return train[~train["has_annotation"]].reset_index(drop=True)
    return training_images(versions, folds, fold)


def file_name(name):
    """Return a name without a plus sign, for files."""
    return name.replace("+", "plus")


def jobs(h3):
    """Return (job name, model name, fold, seed) of every training."""
    p = h3["training"]
    return [(f"{file_name(name)}_fold{k}_seed{s}", name, k, s)
            for name in [*p["versions"], p["text_free_model"]]
            for k in range(5) for s in p["seeds"]]


def version_pixels(train, version, size, grey):
    """Return (pixels in 0-1, content mask) of one version, before augmentation.

    The content mask is that of the whole image, so augmentation is the same
    for every version.
    """
    _, masks = load_training_pixels(train["path"].tolist(), size)
    pixels = np.stack([load_versions(r, size, grey)[version] for r in train.itertuples()])
    return torch.from_numpy(pixels.astype(np.float32))[:, None] / 255, masks


def train_job(name, fold, seed, h3, cfg, data, chosen):
    """Train one model and return (model, record)."""
    train, arch = job_images(name, fold, h3, data), h3["training"]["architecture"]
    row = chosen.loc[(arch, fold)]
    lr, scope = float(row["learning_rate"]), row["scope"]
    if name == h3["training"]["text_free_model"]:
        model, history = fit(train, train["y"], arch, lr, scope, seed, cfg)
    else:
        model, history = train_model(
            train["path"].tolist(), train["y"], arch, cfg["architectures"][arch], lr, scope, seed,
            cfg["training"], cfg["preprocess"], cfg["augmentation"],
            load_pixels=lambda _, size: version_pixels(train, name, size, h3["box"]["grey"]),
        )
    return model, {
        "architecture": arch, "model": name, "fold": fold, "seed": seed, "learning_rate": lr,
        "scope": scope, "n_train": len(train), "n_benign": int((train["y"] == 0).sum()),
        "n_malignant": int(train["y"].sum()), "images_sha256": ids_hash(train["image_id"]),
        "first_loss": history[0], "final_loss": history[-1],
        "tensors_sha256": tensors_hash(model),
    }


def same_as_phase_3(fold, seed, cfg, data):
    """Train scenario C again and return whether the weights equal those of Phase 3."""
    images, folds, _ = data
    phase_3 = load_settings()
    row = read_chosen(cfg).loc[("resnet18", fold)]
    train = training_images(images, folds, fold)
    model, _ = fit(train, train["y"], "resnet18", float(row["learning_rate"]), row["scope"], seed,
                   cfg)
    path = ROOT / phase_3["models"] / f"resnet18_fold{fold}_seed{seed}.pt"
    saved = torch.load(path, weights_only=True)
    return all(torch.equal(v.cpu(), saved[k]) for k, v in model.state_dict().items())


def stage_check(h3, cfg, data, chosen):
    """Train one model twice, compare the weights and estimate the total time."""
    p, hashes, seconds = h3["check"], [], []
    for _ in range(2):
        start = time.perf_counter()
        _, record = train_job(p["version"], p["fold"], p["seed"], h3, cfg, data, chosen)
        seconds.append(time.perf_counter() - start)
        hashes.append(record["tensors_sha256"])
    steps = [steps_per_epoch(len(job_images(name, k, h3, data)), cfg["training"])
             for _, name, k, _ in jobs(h3)]
    per_step = max(seconds) / steps_per_epoch(record["n_train"], cfg["training"])
    result = {
        "commit": git_commit(), **{k: p[k] for k in ("version", "fold", "seed")},
        "seconds": [round(s, 1) for s in seconds], "n_trainings": len(steps),
        # Upper estimate: as if every model trained the whole network.
        "estimated_hours": sum(steps) * per_step / 3600, "max_hours": p["max_hours"],
        "tensors_sha256": hashes, "same_weights": len(set(hashes)) == 1,
        "scenario_c_same_weights_as_phase_3": same_as_phase_3(p["fold"], p["seed"], cfg, data),
    }
    (ROOT / h3["results"] / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if result["estimated_hours"] > p["max_hours"]:
        raise SystemExit("The training would take too long. Stop and report.")


def stage_train(h3, cfg, data, chosen, part=(1, 1)):
    """Train every model and write the weight checksums.

    part=(i, n) trains only every n-th model and writes no table, so that n
    processes can share the work. Each training depends only on its own seed.
    """
    (i, n), mark, rows = part, fingerprint(), []
    for job, name, k, seed in jobs(h3)[i - 1 :: n]:

        def work():
            return train_job(name, k, seed, h3, cfg, data, chosen)

        rows.append(run_job(job, cfg, mark, work, save_weights=True))
    if n == 1:
        write_csv(pd.DataFrame(rows), ROOT / h3["results"] / "weights.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "train"])
    parser.add_argument("--part", default="1/1", help="i/n: train only this share")
    args = parser.parse_args()
    git_commit()  # stops if code, configuration or data tables are not committed
    h3, cfg = load_settings_h3()
    inputs = (h3, cfg, load_data(h3), read_chosen(cfg))
    if args.stage == "check":
        stage_check(*inputs)
    else:
        stage_train(*inputs, part=tuple(int(v) for v in args.part.split("/")))


if __name__ == "__main__":
    main()
