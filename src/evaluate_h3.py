"""Phase 5 evaluation: the only file that predicts and scores Phase 5 models.

H3: each version model is tested on its own version of the same images.
Text test: model C (Phase 3) and model T are tested on the images without real
annotations, before and after synthetic annotations are drawn on them.

Every weight file must match its committed checksum. Model C on the original
images must equal the committed Phase 3 logits.

Run: python -m src.evaluate_h3
"""

import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.annotations import ANNOTATIONS
from src.cnn import predict_inputs
from src.data.common import ROOT, load_config, sha256_file
from src.evaluate_cnn import load_model, mean_logit, operating_point, require_committed, with_logit
from src.evaluate_h1 import aligned, interval
from src.evaluation import bootstrap_weights, evaluate, fold_table, paired_difference, per_fold
from src.prepare_h3 import annotated_images, annotation_table, load_images, measure
from src.preprocess import to_model_input
from src.run_baselines import LIBRARIES, compare_with_sklearn, git_commit, subsets, write_csv
from src.train_cnn import load_settings
from src.train_h3 import file_name, load_data, load_settings_h3
from src.versions import load_versions

BASE = ["image_id", "group_id", "fold", "has_annotation", "y"]
KINDS = ("original", *ANNOTATIONS)
CLASSES = {"all": (0, 1), "benign": (0,), "malignant": (1,)}


def h3_decision(primary_low, primary_high, secondary_low):
    """Apply the H3 decision table of the PRD to K - M and K+ - M+."""
    if primary_low > 0:
        if secondary_low > 0:
            return "information outside the lesion; shortcut suspicion stronger but not proven"
        return "information outside the lesion"
    if primary_high < 0:
        return "opposite direction, not covered by the PRD table"
    return "not shown"


def text_decision(low, high):
    """Apply the PRD rule: an interval of the mean logit change without 0 is an effect."""
    return "affected by annotations" if low > 0 or high < 0 else "not shown"


# Predictions


def version_inputs(versions, name, h3, preprocess):
    """Return the model inputs of one version, one per row of the version table."""
    size, grey = h3["input_size"], h3["box"]["grey"]
    return torch.stack([
        to_model_input(Image.fromarray(load_versions(r, size, grey)[name]), size,
                       preprocess["weights"]) for r in versions.itertuples()
    ])


def annotated_inputs(annotations, h3, preprocess):
    """Return {kind: model inputs} of the original and the annotated images."""
    rows = [{k: to_model_input(im, h3["input_size"], preprocess["weights"])
             for k, im in annotated_images(r, h3["annotations"]).items()}
            for r in annotations.itertuples()]
    return {k: torch.stack([r[k] for r in rows]) for k in KINDS}


def predict_folds(weights, table, inputs, cfg):
    """Return {seed: {key: prediction table}}; every image gets the model of its test fold.

    A fold is predicted as one batch. A last batch of only a few images rounds
    differently on the CPU, which moved some logits by about 2e-6 from Phase 3.
    """
    result, fold = {}, table["fold"].to_numpy()
    for seed, rows in weights.groupby("seed"):
        if sorted(rows["fold"]) != sorted(set(fold)):
            raise ValueError(f"Seed {seed} does not have one model per fold")
        logit = {k: np.full(len(table), np.nan) for k in inputs}
        for row in rows.itertuples():
            model, test = load_model(row, cfg), np.flatnonzero(fold == row.fold)
            for k, x in inputs.items():
                logit[k][test] = predict_inputs(model, x[test], len(test))
        result[int(seed)] = {k: with_logit(table[BASE], v) for k, v in logit.items()}
    return result


def phase_3_weights(cfg):
    """Return the rows of the 15 Phase 3 ResNet-18 models (model C)."""
    table = pd.read_csv(ROOT / cfg["results"] / "weights.csv")
    return table[(table["architecture"] == "resnet18") & ~table["shuffled_labels"]]


def predict_h3(h3, cfg, versions):
    """Return {(version, seed): prediction table}."""
    weights, tables = pd.read_csv(ROOT / h3["results"] / "weights.csv"), {}
    for name in h3["training"]["versions"]:
        inputs = {name: version_inputs(versions, name, h3, cfg["preprocess"])}
        rows = weights[weights["model"] == name]
        for seed, by_key in predict_folds(rows, versions, inputs, cfg).items():
            tables[(name, seed)] = by_key[name]
    return tables


def predict_text(h3, cfg, annotations):
    """Return ({(model, kind, seed): table}, largest difference of model C from Phase 3)."""
    phase_3, t = load_settings(), h3["training"]["text_free_model"]
    own = pd.read_csv(ROOT / h3["results"] / "weights.csv")
    inputs = annotated_inputs(annotations, h3, cfg["preprocess"])
    tables, largest = {}, 0.0
    for name, rows, settings in (("C", phase_3_weights(phase_3), phase_3),
                                 (t, own[own["model"] == t], cfg)):
        for seed, by_kind in predict_folds(rows, annotations, inputs, settings).items():
            tables |= {(name, kind, seed): table for kind, table in by_kind.items()}
            if name == "C":
                path = ROOT / phase_3["results"] / "oof" / f"resnet18_seed{seed}.csv"
                saved = pd.read_csv(path).set_index("image_id")["logit"]
                original = by_kind["original"].set_index("image_id")["logit"]
                largest = max(largest, float((original - saved[original.index]).abs().max()))
    if not largest <= 1e-9:
        raise SystemExit(f"Model C differs from Phase 3 by up to {largest}")
    return tables, largest


# Analysis


def logit_change(table_a, table_b):
    """Return the table with change = logit(a) - logit(b) per image."""
    a, b = aligned(table_a, table_b)
    return a.assign(change=a["logit"].to_numpy() - b["logit"].to_numpy())


def change_summary(table, boot):
    """Return the mean change of all, benign and malignant images with intervals."""
    n_bootstrap, seed, confidence = boot
    weights, rows = bootstrap_weights(table, n_bootstrap, seed), []
    change, y = table["change"].to_numpy(), table["y"].to_numpy()
    for name, classes in CLASSES.items():
        keep = np.isin(y, classes)
        d, w = change[keep], weights[:, keep]
        rows.append({"images": name, "mean_change": float(d.mean()),
                     **interval(w @ d / w.sum(axis=1), confidence), "sd_images": float(d.std(ddof=1)),
                     "n_increased": int((d > 0).sum()), "n_images": len(d)})
    return pd.DataFrame(rows)


def change_spread(table):
    """Return the mean change per fold for all, benign and malignant images."""
    return pd.DataFrame([
        {"images": name, "fold": k, "mean_change": part.loc[part["y"].isin(c), "change"].mean()}
        for name, c in CLASSES.items() for k, part in table.groupby("fold")
    ])


def operating_change(table_a, table_b, threshold, boot):
    """Return sensitivity(a) - sensitivity(b), and the same for specificity, paired."""
    n_bootstrap, seed, confidence = boot
    a, b = aligned(table_a, table_b)
    weights, y, rows = bootstrap_weights(a, n_bootstrap, seed), a["y"].to_numpy(), []
    for name, label in (("sensitivity", 1), ("specificity", 0)):
        keep = y == label
        correct = [(t["logit"].to_numpy()[keep] >= threshold) == bool(label) for t in (a, b)]
        d, w = correct[0].astype(float) - correct[1], weights[:, keep]
        rows.append({"metric": name, "difference": float(d.mean()),
                     **interval(w @ d / w.sum(axis=1), confidence),
                     "n_became_correct": int((d > 0).sum()), "n_became_wrong": int((d < 0).sum())})
    return pd.DataFrame(rows)


def stack(tables, keys):
    """Join tables and put the key columns first."""
    table = pd.concat(tables, ignore_index=True)
    return table[keys + [c for c in table if c not in keys]]


def write_h3(seed_tables, h3, boot, out):
    """Write every H3 result from {(version, seed): table}. Returns (summary, checks)."""
    names, seeds = h3["training"]["versions"], h3["training"]["seeds"]
    mean = {n: mean_logit([seed_tables[(n, s)] for s in seeds]) for n in names}
    metrics, folds, by_seed, checks = [], [], [], []
    for (name, seed), table in seed_tables.items():
        write_csv(table, out / "oof" / f"{file_name(name)}_seed{seed}.csv")
    for name, table in mean.items():
        write_csv(table, out / "oof" / f"{file_name(name)}.csv")
        for subset, part in h3_subsets(table).items():
            key = {"version": name, "subset": subset}
            metrics.append(evaluate(part, *boot).assign(**key))
            folds.append(fold_table(part).assign(**key))
            checks.append({"model": name, "images": subset, **compare_with_sklearn(part)})
            for seed in seeds:
                values = per_fold(h3_subsets(seed_tables[(name, seed)])[subset], "auroc")[0]
                by_seed += [{**key, "seed": seed, "fold": k, "auroc": v}
                            for k, v in zip(sorted(part["fold"].unique()), values)]
    differences, seed_differences = [], []
    for a, b, role in h3["analysis"]["comparisons"]:
        for subset in h3_subsets(mean[a]):
            key = {"version_a": a, "version_b": b, "subset": subset,
                   "role": role if subset == "all_h3" else "sensitivity"}
            parts = [h3_subsets(mean[n])[subset] for n in (a, b)]
            differences.append(paired_difference(*parts, *boot).assign(**key))
            for seed in seeds:
                parts = [h3_subsets(seed_tables[(n, seed)])[subset] for n in (a, b)]
                row = paired_difference(*parts, *boot)
                seed_differences.append(row[row["metric"] == "auroc"].assign(**key, seed=seed))
    keys = ["version_a", "version_b", "subset", "role"]
    differences = stack(differences, keys)
    write_csv(stack(metrics, ["version", "subset"]), out / "h3_metrics.csv")
    write_csv(stack(folds, ["version", "subset"]), out / "h3_metrics_per_fold.csv")
    write_csv(pd.DataFrame(by_seed), out / "h3_auroc_by_seed.csv")
    write_csv(differences, out / "h3_differences.csv")
    write_csv(stack(seed_differences, [*keys, "seed"]), out / "h3_differences_by_seed.csv")

    auroc_rows = differences[differences["metric"] == "auroc"].set_index("role")
    summary = {role: {k: float(auroc_rows.loc[role, k]) for k in ("estimate", "ci_low", "ci_high")}
               for role in ("primary", "secondary")}
    summary["decision"] = h3_decision(summary["primary"]["ci_low"], summary["primary"]["ci_high"],
                                      summary["secondary"]["ci_low"])
    return summary, checks


def h3_subsets(table):
    """Return the 364 H3 images and those of them without real annotations."""
    parts = subsets(table)
    return {"all_h3": parts["all_clean"], "no_annotation": parts["no_annotation"]}


def write_text(seed_tables, h3, threshold, boot, out):
    """Write every text result from {(model, kind, seed): table}. Returns (summary, checks)."""
    seeds, models = h3["training"]["seeds"], ("C", h3["training"]["text_free_model"])
    mean = {(m, k): mean_logit([seed_tables[(m, k, s)] for s in seeds])
            for m in models for k in KINDS}
    changes, spread, metrics, folds, differences, points, point_changes, checks = (
        [] for _ in range(8))
    for (model, kind, seed), table in seed_tables.items():
        if (model, kind) != ("C", "original"):  # already in results/phase_3
            write_csv(table, out / "oof" / f"text_{model}_{kind}_seed{seed}.csv")
    for (model, kind), table in mean.items():
        key = {"model": model, "annotation": kind}
        write_csv(table, out / "oof" / f"text_{model}_{kind}.csv")
        metrics.append(evaluate(table, *boot).assign(**key))
        folds.append(fold_table(table).assign(**key))
        checks.append({"model": model, "images": kind, **compare_with_sklearn(table)})
        points += [{**key, "metric": m, **v}
                   for m, v in operating_point(table, threshold, boot).items()]
        if kind == "original":
            continue
        original = mean[(model, "original")]
        change = logit_change(table, original)
        changes.append(change_summary(change, boot).assign(**key))
        spread.append(change_spread(change).assign(**key, seed="mean"))
        for seed in seeds:
            by_seed = logit_change(*(seed_tables[(model, k, seed)] for k in (kind, "original")))
            spread.append(change_spread(by_seed).assign(**key, seed=seed))
        differences.append(paired_difference(table, original, *boot).assign(**key))
        point_changes.append(operating_change(table, original, threshold, boot).assign(**key))
    for kind in ANNOTATIONS:  # does model C change more than the text-free model?
        c, t = (logit_change(mean[(m, kind)], mean[(m, "original")]) for m in models)
        both = c.assign(change=c["change"] - t["change"])
        changes.append(change_summary(both, boot).assign(model=" - ".join(models), annotation=kind))
    keys = ["model", "annotation"]
    changes = stack(changes, keys)
    write_csv(changes, out / "text_logit_change.csv")
    write_csv(stack(spread, [*keys, "seed"]), out / "text_logit_change_spread.csv")
    write_csv(stack(metrics, keys), out / "text_metrics.csv")
    write_csv(stack(folds, keys), out / "text_metrics_per_fold.csv")
    write_csv(stack(differences, keys), out / "text_metric_changes.csv")
    write_csv(pd.DataFrame(points), out / "text_operating_points.csv")
    write_csv(stack(point_changes, keys), out / "text_operating_changes.csv")

    main_kind = h3["analysis"]["text_primary"]
    summary = {"annotation": main_kind}
    rows = changes[(changes["annotation"] == main_kind) & (changes["images"] == "all")]
    for model in models:
        row = rows.set_index("model").loc[model]
        summary[model] = {k: float(row[k]) for k in ("mean_change", "ci_low", "ci_high")}
        summary[model]["decision"] = text_decision(row["ci_low"], row["ci_high"])
    return summary, checks


def write_results(h3_tables, text_tables, h3, ev, threshold, out):
    """Compute and write every score from the prediction tables. Returns the summary."""
    (out / "oof").mkdir(parents=True, exist_ok=True)
    boot = (ev["n_bootstrap"], ev["bootstrap_seed"], ev["confidence"])
    h3_summary, h3_checks = write_h3(h3_tables, h3, boot, out)
    text_summary, text_checks = write_text(text_tables, h3, threshold, boot, out)
    checks = pd.DataFrame(h3_checks + text_checks)
    write_csv(checks, out / "sklearn_check.csv")
    summary = {
        "h3": h3_summary, "text": text_summary, "threshold_logit": threshold,
        "largest_difference_from_sklearn": float(checks[["auroc", "auprc", "brier"]].max().max()),
    }
    (out / "decision.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def text_images(h3):
    """Return the images without real annotations, after checking the committed texts."""
    table = annotation_table(measure(load_images(), h3["input_size"]), h3["annotations"])
    saved = pd.read_csv(ROOT / h3["results"] / "annotations.csv")
    if not saved.equals(table[list(saved)]):
        raise SystemExit("The synthetic annotations differ from the committed annotations.csv")
    return table


def main():
    """Predict the test images with the committed models and write all results."""
    commit = git_commit()
    h3, cfg = load_settings_h3()
    data_cfg, ev = load_config(), load_config("configs/baselines.yaml")["evaluation"]
    out, threshold_path = ROOT / h3["results"], ROOT / h3["analysis"]["threshold"]
    for path in (out / "checks.json", out / "weights.csv", threshold_path,
                 ROOT / cfg["results"] / "weights.csv"):
        require_committed(path)
    if (out / "h3_metrics.csv").exists():
        raise SystemExit("The Phase 5 scores already exist. Move them away to compute them again.")
    threshold = json.loads(threshold_path.read_text())["threshold_logit"]
    h3_tables = predict_h3(h3, cfg, load_data(h3)[2])
    text_tables, largest = predict_text(h3, cfg, text_images(h3))
    summary = write_results(h3_tables, text_tables, h3, ev, threshold, out)
    paths = data_cfg["paths"]
    record = {
        "commit": commit, "config": h3, "training_config": cfg, "evaluation": ev,
        "sha256": {k: sha256_file(ROOT / paths[k]) for k in ("splits", "purge", "manifest")},
        "largest_difference_of_c_from_phase_3": largest,
        "python": platform.python_version(), "platform": platform.platform(),
        "training_device": cfg["training"]["device"], "prediction_device": "cpu",
        "libraries": {name: version(name) for name in LIBRARIES},
    }
    (out / "run_info.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
