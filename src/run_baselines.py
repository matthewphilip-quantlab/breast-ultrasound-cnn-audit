"""Run all Phase 2 baselines, their evaluation and the label shuffle control.

Refuses to run if code, configuration or data tables differ from the commit,
so that the recorded commit hash describes the results.

Run: python -m src.run_baselines
"""

import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torchvision.models import ResNet18_Weights

from src.baselines import out_of_fold
from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.evaluation import (
    all_metrics,
    calibration_curve,
    evaluate,
    fold_table,
    paired_difference,
    per_fold,
    plot_calibration,
)
from src.features import N_JOBS, build_features

BASELINES = ("prevalence", "image_size", "texture", "resnet18_frozen", "has_annotation")
TITLES = {
    "image_size": "Image size only",
    "texture": "Texture",
    "resnet18_frozen": "Frozen ResNet-18",
    "has_annotation": "Annotation present (context)",
}
LIBRARIES = ("numpy", "pandas", "pillow", "scikit-image", "scikit-learn", "scipy", "torch",
             "torchvision")


def git_commit():
    """Return the commit hash, or stop if tracked inputs were changed."""
    inputs = ["src", "configs", "data/manifests", "requirements.txt"]
    command = ["git", "status", "--porcelain", "--", *inputs]
    if subprocess.check_output(command, cwd=ROOT, text=True).strip():
        raise SystemExit("Commit the code, configuration and data tables first.")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def subsets(table):
    """Return the two evaluation sets: all clean images and those without text."""
    return {"all_clean": table, "no_annotation": table[~table["has_annotation"]]}


def predict_all(images, folds, features, params):
    """Return {baseline: out-of-fold prediction table}."""
    return {
        name: out_of_fold(images, folds, features.get(name), params)[0] for name in BASELINES
    }


def compare_with_sklearn(table):
    """Return the largest absolute differences from the scikit-learn metrics."""
    parts = [p for _, p in table.groupby("fold")]
    expected = {
        "auroc": np.mean([roc_auc_score(p["y"], p["logit"]) for p in parts]),
        "auprc": np.mean([average_precision_score(p["y"], p["logit"]) for p in parts]),
        "brier": brier_score_loss(table["y"], table["probability"]),
    }
    ours = all_metrics(table)
    return {m: abs(float(ours[m][0] - value)) for m, value in expected.items()}


def shuffle_control(images, folds, x, params, n_shuffles, seed):
    """Return the mean AUROC over folds for each shuffle of the training labels."""

    def one(i):
        # Each shuffle has its own seed, so the order of the workers has no effect.
        rng = np.random.default_rng([seed, i])
        table, _ = out_of_fold(images, folds, x, params, shuffle_rng=rng)
        return {"shuffle": i, "auroc": per_fold(table, "auroc").mean()}

    return pd.DataFrame(Parallel(n_jobs=N_JOBS)(delayed(one)(i) for i in range(n_shuffles)))


def write_csv(table, path):
    """Write a table with full float precision and fixed line endings."""
    table.to_csv(path, index=False, lineterminator="\n")


def main():
    """Write predictions, metrics, controls and the run record."""
    commit = git_commit()
    data_cfg, cfg = load_config(), load_config("configs/baselines.yaml")
    out = ROOT / cfg["results"]
    (out / "oof").mkdir(parents=True, exist_ok=True)
    images, folds = load_folds(data_cfg)
    features = build_features(images, cfg)
    predictions = predict_all(images, folds, features, cfg["classifier"])

    ev = cfg["evaluation"]
    boot = (ev["n_bootstrap"], ev["bootstrap_seed"], ev["confidence"])
    metrics, per_fold_rows, curves, checks, differences = [], [], [], [], []
    for name, table in predictions.items():
        write_csv(table, out / "oof" / f"{name}.csv")
        for subset, part in subsets(table).items():
            key = {"baseline": name, "subset": subset}
            metrics.append(evaluate(part, *boot).assign(**key))
            per_fold_rows.append(fold_table(part).assign(**key))
            checks.append({**key, **compare_with_sklearn(part)})
            if name in TITLES:
                curves.append(calibration_curve(part, ev["calibration_bins"]).assign(**key))
            if name != "resnet18_frozen":
                reference = subsets(predictions["resnet18_frozen"])[subset]
                row = {"model_a": "resnet18_frozen", "model_b": name, "subset": subset}
                differences.append(paired_difference(reference, part, *boot).assign(**row))

    def stack(tables, keys):
        table = pd.concat(tables, ignore_index=True)
        return table[keys + [c for c in table if c not in keys]]

    keys = ["baseline", "subset"]
    metrics, curves = stack(metrics, keys), stack(curves, keys)
    write_csv(metrics, out / "metrics.csv")
    write_csv(stack(per_fold_rows, keys), out / "metrics_per_fold.csv")
    write_csv(stack(differences, ["model_a", "model_b", "subset"]), out / "paired_differences.csv")
    write_csv(curves, out / "calibration_curves.csv")
    write_csv(pd.DataFrame(checks), out / "sklearn_check.csv")
    chosen = {n: t.groupby("fold")["c"].first() for n, t in predictions.items() if n in TITLES}
    write_csv(pd.DataFrame(chosen).reset_index(), out / "chosen_c.csv")
    shown = curves[curves["subset"] == "all_clean"]
    plot_calibration(
        {title: shown[shown["baseline"] == n] for n, title in TITLES.items()},
        out / "calibration.png",
    )

    control = cfg["label_shuffle"]
    shuffled = shuffle_control(
        images, folds, features[control["baseline"]], cfg["classifier"],
        control["n_shuffles"], control["seed"],
    )
    write_csv(shuffled, out / "label_shuffle.csv")
    mean = float(shuffled["auroc"].mean())
    low, high = control["accepted_mean_auroc"]
    size = metrics[(metrics["baseline"] == "image_size") & (metrics["metric"] == "auroc")]
    size_auroc = float(size.set_index("subset").at["all_clean", "estimate"])
    summary = {
        "label_shuffle_mean_auroc": mean,
        "label_shuffle_sd": float(shuffled["auroc"].std()),
        "label_shuffle_min_max": [float(shuffled["auroc"].min()), float(shuffled["auroc"].max())],
        "label_shuffle_passed": low <= mean <= high,
        "largest_difference_from_sklearn": max(c[m] for c in checks
                                               for m in ("auroc", "auprc", "brier")),
        "image_size_auroc": size_auroc,
        "image_size_above_limit": size_auroc > cfg["size_shortcut_auroc"],
    }
    (out / "controls.json").write_text(json.dumps(summary, indent=2) + "\n")

    weights = ResNet18_Weights[cfg["preprocess"]["weights"]]
    weight_file = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[1]
    paths = data_cfg["paths"]
    record = {
        "commit": commit,
        "config": cfg,
        "sha256": {
            **{k: sha256_file(ROOT / paths[k]) for k in ("splits", "purge", "manifest")},
            "resnet18_weights": sha256_file(weight_file),
        },
        "n_features": {name: x.shape[1] for name, x in features.items()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "device": "cpu",
        "libraries": {name: version(name) for name in LIBRARIES},
    }
    (out / "run_info.json").write_text(json.dumps(record, indent=2) + "\n")
    print(metrics.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
