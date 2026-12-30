"""Phase 6 evaluation: the only file that predicts and scores the external datasets.

Each dataset is scored once. Before any external file is opened, the code,
settings, weights and threshold must equal FREEZE.json and the tag. Then every
external file must match its Phase 1 checksum. Predictions are saved before any
metric is computed, and a dataset with saved predictions is refused.

Every attempt is written to attempts.csv, including the ones that stop.

Run: python -m src.evaluate_external breast
     python -m src.evaluate_external busbra
     python -m src.evaluate_external busi-check   (no external data, no limit)
"""

import argparse
import csv
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.cnn import load_evaluation_inputs, predict_inputs
from src.data.common import ROOT, load_config, sha256_file
from src.data.external import external_root
from src.data.folds import load_folds
from src.data.record_external import BREAST_IMAGE, checksums, data_files
from src.evaluate_cnn import load_model
from src.evaluate_h1 import interval
from src.evaluation import (
    METRICS,
    auprc,
    auroc,
    bootstrap_weights,
    brier,
    calibration_intercept,
    calibration_slope,
    per_fold,
    plot_calibration,
)
from src.freeze import check_freeze, git, library_versions, model_rows
from src.run_baselines import subsets, write_csv
from src.train_cnn import load_settings

CLASSES = {"benign": 0, "malignant": 1}


class EvaluationStopped(RuntimeError):
    """Raised when the evaluation must not continue."""


# One attempt per dataset


def log_attempt(out, name, event, detail=""):
    """Add one line to the attempt log."""
    out.mkdir(parents=True, exist_ok=True)
    path, commit = out / "attempts.csv", git("rev-parse", "HEAD").stdout.strip()
    is_new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if is_new:
            writer.writerow(["time_utc", "dataset", "commit", "event", "detail"])
        time = datetime.now(timezone.utc).isoformat(timespec="seconds")
        writer.writerow([time, name, commit, event, str(detail).replace(str(ROOT), ".")])


def require_not_scored(out, name):
    """Stop if predictions of this dataset exist or were ever saved."""
    log, saved = out / "attempts.csv", False
    if log.exists():
        rows = pd.read_csv(log, keep_default_na=False)
        saved = ((rows["dataset"] == name) & (rows["event"] == "predictions_saved")).any()
    if saved or (out / name / "predictions.csv").exists():
        raise EvaluationStopped(f"{name} was already scored. Each dataset is scored once.")


# External data


def require_same_files(base, manifest):
    """Stop unless the folder has exactly the files and checksums of the manifest."""
    found, expected = checksums(data_files(base), base)[0], manifest["file_sha256"]
    missing, extra = expected.keys() - found.keys(), found.keys() - expected.keys()
    changed = [f for f in expected.keys() & found.keys() if expected[f] != found[f]]
    if missing or extra or changed:
        examples = ", ".join(sorted([*missing, *extra, *changed])[:3])
        raise EvaluationStopped(
            f"External files differ from the manifest: {len(missing)} missing, {len(extra)} extra, "
            f"{len(changed)} changed (for example {examples})")


def require_equal(what, actual, expected):
    """Stop if a count or list differs from the manifest."""
    if actual != expected:
        raise EvaluationStopped(f"{what}: found {actual}, the manifest has {expected}")


def load_external(name, ext, data_cfg):
    """Return (image_id, patient_id, y, path) of all benign and malignant images.

    Everything is compared with the Phase 1 manifest before a pixel is decoded.
    """
    paths, spec, is_breast = data_cfg["paths"], data_cfg["external"][name], name == "breast"
    base = external_root(data_cfg, name)
    manifest_path = ROOT / paths["external_manifest"].format(name=name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require_same_files(base, manifest)

    if is_breast:
        raw = pd.read_excel(ROOT / paths["breast_clinical"])
    else:
        raw = pd.read_csv(ROOT / paths["busbra_table"])
    columns = manifest["clinical_columns" if is_breast else "table_columns"]
    n_rows = manifest["n_clinical_rows" if is_breast else "n_table_rows"]
    require_equal("Table columns", [str(c) for c in raw.columns], columns)
    require_equal("Table rows", len(raw), n_rows)

    image_id = raw[ext["datasets"][name]["image_column"]].astype(str).str.strip()
    image_id = image_id.str.removesuffix(".png")
    folder = paths[f"{name}_images"]
    table = pd.DataFrame({
        "image_id": image_id,
        "patient_id": raw[manifest["patient_id_column"]].astype(str).str.strip(),
        "label": raw[spec["class_column"]].astype(str).str.strip().str.lower(),
        "path": folder + "/" + image_id + ".png",
    })
    prefix = (ROOT / folder).relative_to(base).as_posix() + "/"
    names = [f.removeprefix(prefix) for f in manifest["file_sha256"] if f.startswith(prefix)]
    if is_breast:  # masks are in the same folder
        names = [f for f in names if BREAST_IMAGE.fullmatch(f)]
    require_equal("Image files", len(names), manifest["n_images"])
    if sorted(table["image_id"] + ".png") != sorted(names):
        raise EvaluationStopped("The image names in the table do not match the image files")

    require_equal("Images per class", table["label"].value_counts().to_dict(),
                  manifest["classes" if is_breast else "classes_per_image"])
    require_equal("Patients", table["patient_id"].nunique(),
                  manifest["n_unique_case_ids" if is_breast else "n_patients"])
    if (table.groupby("patient_id")["label"].nunique() > 1).any():
        raise EvaluationStopped("A patient has two labels")
    if not is_breast:
        patients = table.drop_duplicates("patient_id")["label"].value_counts().to_dict()
        require_equal("Patients per class", patients, manifest["classes_per_patient"])

    table = table[table["label"].isin(CLASSES)]  # leaves out the normal images of BrEaST
    table = table.assign(y=table["label"].map(CLASSES)).drop(columns="label")
    return table.sort_values(["patient_id", "image_id"], ignore_index=True)


# Predictions


def logit_column(fold, seed):
    """Return the column name of one model."""
    return f"logit_fold{fold}_seed{seed}"


def predict_models(paths, cfg, ext):
    """Return one logit column per frozen model, with the preprocessing of Phase 3."""
    x = load_evaluation_inputs(paths, cfg["preprocess"])
    return pd.DataFrame({
        logit_column(row.fold, row.seed):
            predict_inputs(load_model(row, cfg), x, ext["model"]["batch_size"])
        for row in model_rows(cfg, ext).itertuples()
    })


def save_predictions(table, path):
    """Write the predictions in one step, so that an incomplete file cannot remain."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    write_csv(table, part)
    os.replace(part, path)


def busi_check(cfg, ext, data_cfg):
    """Predict the BUSI test images on this path and compare them with Phase 3."""
    images = load_folds(data_cfg)[0]
    logits, largest = predict_models(images["path"].tolist(), cfg, ext), {}
    for seed in ext["model"]["seeds"]:
        saved = pd.read_csv(ROOT / cfg["results"] / "oof" / f"resnet18_seed{seed}.csv")
        if not saved["image_id"].equals(images["image_id"]):
            raise EvaluationStopped("The Phase 3 predictions have other images")
        own = [logits.at[i, logit_column(k, seed)] for i, k in enumerate(images["fold"])]
        largest[str(seed)] = float(np.abs(np.array(own) - saved["logit"]).max())
    limit = ext["busi_check"]["max_difference"]
    return {"n_images": len(images), "largest_difference_per_seed": largest, "limit": limit,
            "passed": max(largest.values()) <= limit}


# Samples of patients and images


def image_weights(table, n_repeats, n_bootstrap, seed, stream):
    """Return (repeat weights, bootstrap weights), each samples x images.

    A repeat takes one random image of every patient. A bootstrap sample draws
    patients with replacement within each class and takes one random image of
    each. A patient drawn twice counts twice, with the same image. With one
    image per patient all repeats are equal, so one is enough.
    """
    codes, _ = pd.factorize(table["patient_id"])
    if (np.diff(codes) < 0).any():
        raise ValueError("The table must be sorted by patient")
    first, n_images = np.unique(codes, return_index=True, return_counts=True)[1:]
    y = table["y"].to_numpy()[first]
    patient_rng, image_rng, repeat_rng = (np.random.default_rng([seed, stream, i])
                                          for i in range(3))
    counts = np.zeros((n_bootstrap, len(first)))
    for label in (0, 1):
        rows = np.flatnonzero(y == label)
        counts[:, rows] = patient_rng.multinomial(
            len(rows), np.full(len(rows), 1 / len(rows)), n_bootstrap)

    def one_image(patient_counts, rng):
        chosen = first + (rng.random(patient_counts.shape) * n_images).astype(int)
        weights = np.zeros((len(patient_counts), len(table)))
        np.put_along_axis(weights, chosen, patient_counts, axis=1)
        return weights

    repeats = np.ones((n_repeats if n_images.max() > 1 else 1, len(first)))
    return one_image(repeats, repeat_rng), one_image(counts, image_rng)


def patient_means(table, columns):
    """Return one row per patient with the mean logit of all images of the patient."""
    return table.groupby("patient_id", as_index=False).agg(
        {"y": "first", **{c: "mean" for c in columns}})


# Metrics. Logits are images x models, results are samples x models.


def slope_or_nan(y, logit, weights):
    """Return the calibration slope per sample, or NaN where it does not exist."""
    with np.errstate(all="ignore"):
        try:
            return calibration_slope(y, logit, weights)
        except RuntimeError:
            values = np.full(len(weights), np.nan)
            for i, w in enumerate(weights):
                try:
                    values[i] = calibration_slope(y, logit, w)[0]
                except RuntimeError:
                    pass  # for example when the sample separates the classes completely
            return values


def model_metrics(y, logits, weights, recalibration=None):
    """Return {metric: samples x models}, for the plain or the recalibrated logits."""
    a, b = (recalibration["intercept"], recalibration["slope"]) if recalibration else (0.0, 1.0)
    result = {m: [] for m in METRICS}
    for logit in (a + b * logits).T:
        result["auroc"].append(auroc(y, logit, weights))
        result["auprc"].append(auprc(y, logit, weights))
        result["brier"].append(brier(y, expit(logit), weights))
        result["calibration_slope"].append(slope_or_nan(y, logit, weights))
        result["calibration_intercept"].append(calibration_intercept(y, logit, weights))
    return {m: np.column_stack(v) for m, v in result.items()}


def operating_metrics(y, logits, weights, threshold):
    """Return {sensitivity, specificity}: samples x models, malignant if logit >= threshold."""
    positive, result = logits >= threshold, {}
    for name, rows, correct in (("sensitivity", y == 1, positive), ("specificity", y == 0, ~positive)):
        w = weights[:, rows]
        result[name] = w @ correct[rows] / w.sum(axis=1, keepdims=True)
    return result


def summarise(repeats, boot, confidence):
    """Return the estimate and interval of the mean over models."""
    values = boot.mean(axis=1)
    defined = values[~np.isnan(values)]
    limits = interval(defined, confidence) if len(defined) else {"ci_low": np.nan, "ci_high": np.nan}
    return {"estimate": float(repeats.mean()), **limits,
            "n_undefined_samples": len(values) - len(defined)}


def h2_decision(ci_low, ci_high):
    """Apply the H2 decision table of the PRD."""
    if ci_low > 0:
        return "H2 supported"
    if ci_high < 0:
        return "opposite of H2"
    return "not shown"


def busi_auroc(cfg, subset, ev):
    """Return (per fold, bootstrap mean over folds, {seed: per fold}) on the BUSI test images."""
    folder = ROOT / cfg["results"] / "oof"

    def load(name):
        table = pd.read_csv(folder / f"{name}.csv").sort_values("image_id", ignore_index=True)
        return subsets(table)[subset].reset_index(drop=True)

    table = load("resnet18")
    weights = bootstrap_weights(table, ev["n_bootstrap"], ev["bootstrap_seed"])
    by_seed = {s: per_fold(load(f"resnet18_seed{s}"), "auroc")[0] for s in cfg["final"]["seeds"]}
    return per_fold(table, "auroc")[0], per_fold(table, "auroc", weights).mean(axis=1), by_seed


def weighted_curve(y, probability, weight, n_bins):
    """Return the calibration curve with bins as in Phase 3 and a weight per image."""
    rank = pd.Series(probability).rank(method="min").astype(int) - 1
    table = pd.DataFrame({"weight": weight, "p": weight * probability, "y": weight * y})
    sums = table.groupby(rank * n_bins // len(y)).agg(["size", "sum"])
    total = sums["weight", "sum"]
    curve = pd.DataFrame({"n_images": sums["weight", "size"], "mean_predicted": sums["p", "sum"] / total,
                          "observed_malignant": sums["y", "sum"] / total}).reset_index(drop=True)
    return curve.rename_axis("bin").reset_index()


def compare_with_sklearn(y, logits, weights, ours):
    """Return the largest difference from scikit-learn over all samples and models."""
    largest = dict.fromkeys(("auroc", "auprc", "brier"), 0.0)
    for i, w in enumerate(weights):
        for j, logit in enumerate(logits.T):
            values = {"auroc": roc_auc_score(y, logit, sample_weight=w),
                      "auprc": average_precision_score(y, logit, sample_weight=w),
                      "brier": brier_score_loss(y, expit(logit), sample_weight=w)}
            for m, v in values.items():
                largest[m] = max(largest[m], float(abs(ours[m][i, j] - v)))
    return largest


# Analysis


def analyse(name, table, cfg, ext, ev, out):
    """Compute and write every result of one dataset from its predictions."""
    spec, folds, seeds = ext["datasets"][name], ext["model"]["folds"], ext["model"]["seeds"]
    record = json.loads((ROOT / ext["model"]["threshold"]).read_text(encoding="utf-8"))
    confidence, repeat = ev["confidence"], ext["one_image_per_patient"]
    columns = [logit_column(k, s) for k in folds for s in seeds]
    one_each = table["patient_id"].is_unique

    def views(data):
        """Return (mean of the seeds per fold, ensemble, {seed: one model per fold})."""
        cube = data[columns].to_numpy().reshape(len(data), len(folds), len(seeds))
        return (cube.mean(axis=2), cube.mean(axis=(1, 2))[:, None],
                {s: cube[:, :, i] for i, s in enumerate(seeds)})

    def samples(data):
        return image_weights(data, repeat["n_repeats"], ev["n_bootstrap"], repeat["seed"],
                             spec["bootstrap_stream"])

    y, (per_fold_models, ensemble, by_seed) = table["y"].to_numpy(), views(table)
    repeats, boot = samples(table)

    # H2: the same kind of model on both sides, the datasets are resampled separately.
    busi, busi_boot, busi_seeds = busi_auroc(cfg, spec["busi_images"], ev)
    external, external_boot = (
        np.column_stack([auroc(y, m, w) for m in per_fold_models.T]) for w in (repeats, boot))
    difference = {"estimate": float(busi.mean() - external.mean()),
                  **interval(busi_boot - external_boot.mean(axis=1), confidence)}
    h2 = [{"quantity": f"auroc_busi_{spec['busi_images']}", "estimate": float(busi.mean()),
           **interval(busi_boot, confidence)},
          {"quantity": f"auroc_{name}", "estimate": float(external.mean()),
           **interval(external_boot.mean(axis=1), confidence)},
          {"quantity": "difference", **difference}]
    write_csv(pd.DataFrame(h2), out / "h2.csv")
    decision = {"dataset": name, "role": spec["role"], "label": spec["label"], **difference,
                "decision": h2_decision(difference["ci_low"], difference["ci_high"])
                if spec["role"] == "primary" else None}
    (out / "decision.json").write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")

    # Metrics before and after the BUSI recalibration, and the fixed threshold.
    sets = {"one_image_per_patient": (y, per_fold_models, ensemble, repeats, boot)}
    if not one_each:
        patients = patient_means(table, columns)
        sets["mean_of_patient_images"] = (patients["y"].to_numpy(), *views(patients)[:2],
                                          *samples(patients))
    metrics, points, checks = [], [], {}
    for images, (yy, fold_models, mean_model, r, b) in sets.items():
        for model, logits in (("ensemble_15", mean_model), ("per_fold_mean", fold_models)):
            for state, recalibration in (("before", None), ("after", record["recalibration"])):
                values = [model_metrics(yy, logits, w, recalibration) for w in (r, b)]
                metrics += [{"images": images, "model": model, "recalibration": state, "metric": m,
                             **summarise(values[0][m], values[1][m], confidence)} for m in METRICS]
                if state == "before":
                    checks[f"{images}/{model}"] = compare_with_sklearn(yy, logits, r, values[0])
        values = [operating_metrics(yy, fold_models, w, record["threshold_logit"]) for w in (r, b)]
        points += [{"images": images, "model": "per_fold_mean", "metric": m,
                    **summarise(values[0][m], values[1][m], confidence)} for m in values[0]]
    n_patients, n_malignant = (int(v) for v in table.groupby("patient_id")["y"].first().agg(
        ["size", "sum"]))
    counts = {"n_images": len(table), "n_patients": n_patients,
              "prevalence": n_malignant / n_patients}
    write_csv(pd.DataFrame(metrics).assign(**counts), out / "metrics.csv")
    write_csv(pd.DataFrame(points).assign(**counts), out / "operating_points.csv")
    write_csv(spread_table(y, per_fold_models, by_seed, repeats, record["threshold_logit"],
                           busi, busi_seeds), out / "spread.csv")

    # Calibration curve of the ensemble. Each patient has a total weight of 1.
    weight = 1 / table.groupby("patient_id")["image_id"].transform("size").to_numpy()
    fit, logit = record["recalibration"], ensemble[:, 0]
    curves = {state: weighted_curve(y, expit(z), weight, ev["calibration_bins"])
              for state, z in (("before", logit), ("after", fit["intercept"] + fit["slope"] * logit))}
    write_csv(pd.concat([c.assign(recalibration=s) for s, c in curves.items()]),
              out / "calibration_curves.csv")
    plot_calibration({f"{s.capitalize()} recalibration": c for s, c in curves.items()},
                     out / "calibration.png")
    (out / "sklearn_check.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    return decision


def spread_table(y, per_fold_models, by_seed, repeats, threshold, busi, busi_seeds):
    """Return every metric per fold (mean of the seeds) and per seed (mean of the folds)."""

    def values(logits, reference):
        result = {**model_metrics(y, logits, repeats),
                  **operating_metrics(y, logits, repeats, threshold)}
        result = {m: v.mean(axis=0) for m, v in result.items()}
        return {**result, "auroc_busi": reference, "auroc_difference": reference - result["auroc"]}

    by_fold = pd.DataFrame(values(per_fold_models, busi))
    by_seed = pd.DataFrame({s: {m: v.mean() for m, v in values(x, busi_seeds[s]).items()}
                            for s, x in by_seed.items()}).T
    rows = []
    for unit, part in (("fold", by_fold), ("seed", by_seed)):
        part = pd.concat([part, part.std().rename("sd").to_frame().T])
        rows.append(part.rename_axis("value").reset_index().assign(unit=unit))
    table = pd.concat(rows, ignore_index=True)
    return table[["unit", "value", *by_fold.columns]]


def score(name, cfg, ext, data_cfg, out):
    """Check everything, predict once, save the predictions, then analyse them."""
    require_not_scored(out, name)
    commit = check_freeze(cfg, ext, data_cfg)
    table = load_external(name, ext, data_cfg)
    log_attempt(out, name, "checks_passed", f"{len(table)} images")
    logits = predict_models(table["path"].tolist(), cfg, ext)
    if not np.isfinite(logits.to_numpy()).all():
        raise EvaluationStopped("A logit is not finite")
    table = pd.concat([table.drop(columns="path"), logits], axis=1)
    folder = out / name
    save_predictions(table, folder / "predictions.csv")
    log_attempt(out, name, "predictions_saved")
    ev = load_config("configs/baselines.yaml")["evaluation"]
    decision = analyse(name, table, cfg, ext, ev, folder)
    record = {
        "tag": ext["tag"], "tag_commit": commit, "commit": git("rev-parse", "HEAD").stdout.strip(),
        "freeze_sha256": sha256_file(ROOT / data_cfg["paths"]["freeze"]),
        "predictions_sha256": sha256_file(folder / "predictions.csv"),
        "python": platform.python_version(), "platform": platform.platform(),
        "prediction_device": "cpu", "libraries": library_versions(),
    }
    (folder / "run_info.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    log_attempt(out, name, "finished")
    return decision


def main():
    """Score one external dataset, or repeat the BUSI check."""
    data_cfg, ext, cfg = load_config(), load_config("configs/external.yaml"), load_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=[*ext["datasets"], "busi-check"])
    name, out = parser.parse_args().dataset, ROOT / ext["results"]
    if name == "busi-check":
        result = busi_check(cfg, ext, data_cfg)
        out.mkdir(parents=True, exist_ok=True)
        (out / "busi_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else "The logits differ from Phase 3")
    log_attempt(out, name, "started")
    try:
        decision = score(name, cfg, ext, data_cfg, out)
    except BaseException as error:
        log_attempt(out, name, "stopped", f"{type(error).__name__}: {error}")
        raise
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
