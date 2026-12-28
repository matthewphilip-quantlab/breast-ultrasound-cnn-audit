"""Phase 3 evaluation: the only file that predicts and scores the test folds.

Every weight file must match its committed checksum in weights.csv, so the
models were fixed before their scores existed. Predictions run on the CPU.

Run: python -m src.evaluate_cnn
"""

import json
import platform
import subprocess
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from src.cnn import build_model, predict
from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.evaluation import (
    bootstrap_weights,
    calibration_curve,
    calibration_intercept,
    calibration_slope,
    evaluate,
    fold_table,
    paired_difference,
    per_fold,
    plot_calibration,
)
from src.run_baselines import LIBRARIES, compare_with_sklearn, git_commit, subsets, write_csv
from src.train_cnn import load_settings

TITLES = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0"}


def require_committed(path):
    """Stop unless the file is tracked by git and unchanged."""
    status = subprocess.check_output(["git", "status", "--porcelain", "--", str(path)],
                                     cwd=ROOT, text=True)
    tracked = subprocess.check_output(["git", "ls-files", "--", str(path)], cwd=ROOT, text=True)
    if status.strip() or not tracked.strip():
        raise SystemExit(f"Commit {path} before scoring the test folds.")


def cnn_subsets(table):
    """Return all clean images, those without text and those with text."""
    return {**subsets(table), "with_annotation": table[table["has_annotation"]]}


def load_model(row, cfg):
    """Return the saved model of one row of weights.csv, after checking its checksum."""
    path = ROOT / cfg["models"] / f"{row.job}.pt"
    if sha256_file(path) != row.sha256:
        raise SystemExit(f"{path} does not match its committed checksum")
    model = build_model(row.architecture, cfg["architectures"][row.architecture])
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def predict_tests(weights, images, folds, cfg):
    """Return {(architecture, seed): out-of-fold table} for the given weight rows."""
    tables = {}
    base = images[["image_id", "group_id", "fold", "has_annotation", "y"]]
    path_of = images.set_index("image_id")["path"]
    for (arch, seed), rows in weights.groupby(["architecture", "seed"]):
        if sorted(rows["fold"]) != sorted(folds):
            raise ValueError(f"{arch} seed {seed} does not have one model per fold")
        logit = pd.Series(np.nan, index=images["image_id"])
        for row in rows.itertuples():
            test_ids = folds[row.fold][1]
            logit[test_ids] = predict(
                load_model(row, cfg), path_of[test_ids].tolist(), cfg["preprocess"]
            )
        tables[(arch, seed)] = with_logit(base, logit.to_numpy())
    return tables


def with_logit(table, logit):
    """Return the table with this logit and its probability."""
    if np.isnan(logit).any():
        raise ValueError("Some clean images were not predicted")
    return table.assign(logit=logit, probability=expit(logit))


def mean_logit(tables):
    """Return one table with the mean logit of several seeds per image."""
    first = tables[0]
    if any(not t["image_id"].equals(first["image_id"]) for t in tables):
        raise ValueError("The seeds were not evaluated on the same images")
    return with_logit(first, np.mean([t["logit"].to_numpy() for t in tables], axis=0))


def highest_threshold(y, logit, min_sensitivity):
    """Return the highest observed logit t so that `logit >= t` is sensitive enough."""
    values = np.unique(logit)[::-1]
    sensitivity = np.array([(logit[y == 1] >= t).mean() for t in values])
    return float(values[np.argmax(sensitivity >= min_sensitivity)])


def operating_point(table, threshold, boot):
    """Return sensitivity and specificity at a fixed threshold, with intervals."""
    n_bootstrap, seed, confidence = boot
    table = table.sort_values("image_id", ignore_index=True)
    weights = bootstrap_weights(table, n_bootstrap, seed)
    y, positive = table["y"].to_numpy(), table["logit"].to_numpy() >= threshold
    tail = (1 - confidence) / 2
    result = {}
    for name, rows, correct in (("sensitivity", y == 1, positive), ("specificity", y == 0, ~positive)):
        samples = weights[:, rows] @ correct[rows] / weights[:, rows].sum(axis=1)
        low, high = np.quantile(samples, [tail, 1 - tail])
        result[name] = {"estimate": float(correct[rows].mean()), "ci_low": float(low),
                        "ci_high": float(high), "n_correct": int(correct[rows].sum()),
                        "n_images": int(rows.sum())}
    return result


def recalibration(table):
    """Return a and b of P(malignant) = expit(a + b * logit), fitted by maximum likelihood."""
    y, logit = table["y"].to_numpy(), table["logit"].to_numpy()
    slope = calibration_slope(y, logit)[0]
    # With the slope at its joint optimum, this is the joint optimum of the intercept.
    return {"intercept": float(calibration_intercept(y, slope * logit)[0]), "slope": float(slope)}


def write_results(seed_tables, control_table, frozen, cfg, ev, out):
    """Compute and write every score from the prediction tables. Returns the summary."""
    (out / "oof").mkdir(parents=True, exist_ok=True)
    boot = (ev["n_bootstrap"], ev["bootstrap_seed"], ev["confidence"])
    mean = {
        arch: mean_logit([seed_tables[(arch, s)] for s in cfg["final"]["seeds"]])
        for arch in cfg["architectures"]
    }
    for (arch, seed), table in seed_tables.items():
        write_csv(table, out / "oof" / f"{arch}_seed{seed}.csv")
    write_csv(control_table, out / "oof" / "shuffled_labels.csv")

    metrics, folds, curves, checks, differences, by_seed = [], [], [], [], [], []
    for arch, table in mean.items():
        write_csv(table, out / "oof" / f"{arch}.csv")
        for subset, part in cnn_subsets(table).items():
            key = {"model": arch, "subset": subset}
            metrics.append(evaluate(part, *boot).assign(**key))
            folds.append(fold_table(part).assign(**key))
            curves.append(calibration_curve(part, ev["calibration_bins"]).assign(**key))
            checks.append({**key, **compare_with_sklearn(part)})
            for seed in cfg["final"]["seeds"]:
                seed_part = cnn_subsets(seed_tables[(arch, seed)])[subset]
                values = per_fold(seed_part, "auroc")[0]
                by_seed += [{**key, "seed": seed, "fold": k, "auroc": v}
                            for k, v in zip(sorted(part["fold"].unique()), values)]
    for a, table_a, b, table_b in (
        ("resnet18", mean["resnet18"], "resnet18_frozen", frozen),
        ("efficientnet_b0", mean["efficientnet_b0"], "resnet18", mean["resnet18"]),
    ):
        for subset, part in cnn_subsets(table_a).items():
            row = {"model_a": a, "model_b": b, "subset": subset}
            other = cnn_subsets(table_b)[subset]
            differences.append(paired_difference(part, other, *boot).assign(**row))

    def stack(tables, keys):
        table = pd.concat(tables, ignore_index=True)
        return table[keys + [c for c in table if c not in keys]]

    keys = ["model", "subset"]
    curves, by_seed = stack(curves, keys), pd.DataFrame(by_seed)
    write_csv(stack(metrics, keys), out / "metrics.csv")
    write_csv(stack(folds, keys), out / "metrics_per_fold.csv")
    write_csv(by_seed, out / "auroc_by_seed.csv")
    write_csv(stack(differences, ["model_a", "model_b", "subset"]), out / "paired_differences.csv")
    write_csv(curves, out / "calibration_curves.csv")
    write_csv(pd.DataFrame(checks), out / "sklearn_check.csv")
    shown = curves[curves["subset"] == "all_clean"]
    plot_calibration({t: shown[shown["model"] == a] for a, t in TITLES.items()},
                     out / "calibration.png")

    rule = cfg["threshold"]
    main_table = mean[rule["architecture"]]
    y, logit = main_table["y"].to_numpy(), main_table["logit"].to_numpy()
    threshold = highest_threshold(y, logit, rule["min_sensitivity"])
    record = {
        "architecture": rule["architecture"],
        "rule": f"malignant if logit >= threshold; highest threshold with sensitivity >= "
                f"{rule['min_sensitivity']} on the out-of-fold logits (mean of the seeds)",
        "threshold_logit": threshold,
        "threshold_probability": float(expit(threshold)),
        "operating_point": {s: operating_point(t, threshold, boot)
                            for s, t in cnn_subsets(main_table).items()},
        "recalibration": recalibration(main_table),
    }
    (out / "threshold.json").write_text(json.dumps(record, indent=2) + "\n")

    control_folds = per_fold(control_table, "auroc")[0]
    write_csv(pd.DataFrame({"fold": sorted(control_table["fold"].unique()),
                            "auroc": control_folds}), out / "label_shuffle.csv")
    low, high = cfg["label_shuffle"]["accepted_mean_auroc"]
    per_seed = by_seed.groupby(["model", "subset", "seed"])["auroc"].mean().unstack("seed")
    summary = {
        "label_shuffle_mean_auroc": float(control_folds.mean()),
        "label_shuffle_passed": bool(low <= control_folds.mean() <= high),
        "largest_difference_from_sklearn": max(c[m] for c in checks
                                               for m in ("auroc", "auprc", "brier")),
        "auroc_per_seed": {
            f"{arch}/{subset}": {**{str(s): float(v) for s, v in row.items()},
                                 "sd": float(row.std())}
            for (arch, subset), row in per_seed.iterrows()
        },
    }
    (out / "controls.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    """Predict the test folds with the committed models and write all results."""
    commit = git_commit()
    cfg, data_cfg = load_settings(), load_config()
    baseline_cfg = load_config("configs/baselines.yaml")
    out = ROOT / cfg["results"]
    for name in ("chosen_config.csv", "weights.csv"):
        require_committed(out / name)
    images, folds = load_folds(data_cfg)
    weights = pd.read_csv(out / "weights.csv")
    shuffled = weights["shuffled_labels"]
    seed_tables = predict_tests(weights[~shuffled], images, folds, cfg)
    (control_table,) = predict_tests(weights[shuffled], images, folds, cfg).values()
    frozen = pd.read_csv(ROOT / baseline_cfg["results"] / "oof" / "resnet18_frozen.csv")
    summary = write_results(
        seed_tables, control_table, frozen, cfg, baseline_cfg["evaluation"], out
    )
    paths = data_cfg["paths"]
    record = {
        "commit": commit,
        "config": cfg,
        "evaluation": baseline_cfg["evaluation"],
        "sha256": {k: sha256_file(ROOT / paths[k]) for k in ("splits", "purge", "manifest")},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "training_device": cfg["training"]["device"],
        "prediction_device": "cpu",
        "libraries": {name: version(name) for name in LIBRARIES},
    }
    (out / "run_info.json").write_text(json.dumps(record, indent=2) + "\n")
    metrics = pd.read_csv(out / "metrics.csv")
    print(metrics.round(4).to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
