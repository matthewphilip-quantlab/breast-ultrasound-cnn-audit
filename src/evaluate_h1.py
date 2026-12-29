"""Phase 4 evaluation of H1: the only file that predicts and scores Phase 4 models.

Every weight file must match its committed checksum. Scenario C is predicted
again from the Phase 3 weights and must equal the committed Phase 3 logits.

Run: python -m src.evaluate_h1
"""

import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from src.data.common import ROOT, load_config, sha256_file
from src.data.folds import load_folds
from src.data.scenarios import illustration_table, images_with_added_twin, load_raw
from src.evaluate_cnn import mean_logit, predict_tests, require_committed
from src.evaluation import (
    auroc,
    bootstrap_weights,
    evaluate,
    fold_table,
    paired_difference,
    per_fold,
)
from src.run_baselines import LIBRARIES, compare_with_sklearn, git_commit, write_csv
from src.train_h1 import ILLUSTRATION, load_h1_settings

SCENARIOS = ("A", "B", "C", "C2")
COMPARISONS = (("A", "B", "primary"), ("B", "C", "secondary"), ("C2", "C", "sensitivity"))


def interval(samples, confidence):
    """Return the percentile interval as {ci_low, ci_high}."""
    tail = (1 - confidence) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return {"ci_low": float(low), "ci_high": float(high)}


def h1_decision(ci_low, ci_high, n_with_twin, min_with_twin):
    """Apply the H1 decision table of the PRD."""
    if n_with_twin < min_with_twin:
        return "descriptive only"
    if ci_low > 0:
        return "H1 supported"
    if ci_high < 0:
        return "opposite of H1"
    return "not shown"


def aligned(table_a, table_b):
    """Return both tables in image order, after checking that the images are the same."""
    a, b = (t.sort_values("image_id", ignore_index=True) for t in (table_a, table_b))
    keys = ["image_id", "group_id", "fold", "y"]
    if not a[keys].equals(b[keys]):
        raise ValueError("The two models were not evaluated on the same images")
    return a, b


def pooled_difference(table_a, table_b, boot):
    """Return the AUROC of a, of b and a - b on the logits pooled over the folds."""
    n_bootstrap, seed, confidence = boot
    a, b = aligned(table_a, table_b)
    weights, y = bootstrap_weights(a, n_bootstrap, seed), a["y"].to_numpy()
    point = [auroc(y, t["logit"].to_numpy())[0] for t in (a, b)]
    samples = [auroc(y, t["logit"].to_numpy(), weights) for t in (a, b)]
    values = {"auroc_a": (point[0], samples[0]), "auroc_b": (point[1], samples[1]),
              "difference": (point[0] - point[1], samples[0] - samples[1])}
    counts = {"n_images": len(y), "n_benign": int((y == 0).sum()), "n_malignant": int(y.sum())}
    return pd.DataFrame([{"quantity": q, "estimate": float(p), **interval(s, confidence), **counts}
                         for q, (p, s) in values.items()])


def margins(table_a, table_b):
    """Return logit(a) - logit(b) per image, with the sign turned for benign images.

    A positive margin means that model a is further on the correct side.
    """
    a, b = aligned(table_a, table_b)
    sign = 2 * a["y"].to_numpy() - 1
    return a.assign(margin=sign * (a["logit"].to_numpy() - b["logit"].to_numpy()))


def margin_summary(table_a, table_b, twin_ids, boot):
    """Return the mean margin with a twin, without one, and their difference."""
    n_bootstrap, seed, confidence = boot
    table = margins(table_a, table_b)
    weights = bootstrap_weights(table, n_bootstrap, seed)
    margin, twin = table["margin"].to_numpy(), table["image_id"].isin(twin_ids).to_numpy()

    def means(w):
        return [w[:, rows] @ margin[rows] / w[:, rows].sum(axis=1) for rows in (twin, ~twin)]

    (p1, p0), (s1, s0) = means(np.ones((1, len(table)))), means(weights)
    rows = (("with_twin", p1, s1, twin.sum()), ("without_twin", p0, s0, (~twin).sum()),
            ("difference", p1 - p0, s1 - s0, len(table)))
    return pd.DataFrame([{"images": name, "mean_margin": float(p[0]), **interval(s, confidence),
                          "n_images": int(n)} for name, p, s, n in rows])


def write_results(seed_tables, illustration, twin_ids, h1, ev, out):
    """Compute and write every score from the prediction tables. Returns the summary.

    seed_tables: {(scenario, seed): table}. illustration: {seed: table}.
    """
    (out / "oof").mkdir(parents=True, exist_ok=True)
    boot, seeds = (ev["n_bootstrap"], ev["bootstrap_seed"], ev["confidence"]), h1["seeds"]
    mean = {s: mean_logit([seed_tables[(s, seed)] for seed in seeds]) for s in SCENARIOS}
    for (scenario, seed), table in seed_tables.items():
        if scenario != "C":  # the logits of C are already in results/phase_3
            write_csv(table, out / "oof" / f"{scenario}_seed{seed}.csv")
    metrics, folds, checks, by_seed = [], [], [], []
    for scenario, table in mean.items():
        if scenario != "C":
            write_csv(table, out / "oof" / f"{scenario}.csv")
        metrics.append(evaluate(table, *boot).assign(scenario=scenario))
        folds.append(fold_table(table).assign(scenario=scenario))
        checks.append({"scenario": scenario, **compare_with_sklearn(table)})
        for seed in seeds:
            part = seed_tables[(scenario, seed)]
            values = per_fold(part, "auroc")[0]
            by_seed += [{"scenario": scenario, "seed": seed, "fold": k, "auroc": v}
                        for k, v in zip(sorted(part["fold"].unique()), values)]
    differences, seed_differences, subsets = [], [], []
    for a, b, role in COMPARISONS:
        key = {"scenario_a": a, "scenario_b": b, "role": role}
        differences.append(paired_difference(mean[a], mean[b], *boot).assign(**key))
        for seed in seeds:
            row = paired_difference(seed_tables[(a, seed)], seed_tables[(b, seed)], *boot)
            seed_differences.append(row[row["metric"] == "auroc"].assign(**key, seed=seed))
    for name, keep in (("with_twin", True), ("without_twin", False)):
        a, b = (mean[s][mean[s]["image_id"].isin(twin_ids) == keep] for s in ("A", "B"))
        subsets.append(pooled_difference(a, b, boot).assign(images=name))

    def stack(tables, keys):
        table = pd.concat(tables, ignore_index=True)
        return table[keys + [c for c in table if c not in keys]]

    keys = ["scenario_a", "scenario_b", "role"]
    differences = stack(differences, keys)
    write_csv(stack(metrics, ["scenario"]), out / "metrics.csv")
    write_csv(stack(folds, ["scenario"]), out / "metrics_per_fold.csv")
    write_csv(pd.DataFrame(by_seed), out / "auroc_by_seed.csv")
    write_csv(differences, out / "paired_differences.csv")
    write_csv(stack(seed_differences, [*keys, "seed"]), out / "paired_differences_by_seed.csv")
    write_csv(stack(subsets, ["images"]), out / "twin_subsets.csv")
    write_csv(margin_summary(mean["A"], mean["B"], twin_ids, boot), out / "margins.csv")

    mean_illustration = mean_logit([illustration[s] for s in seeds])
    rows = []
    for name, table in [("mean", mean_illustration), *illustration.items()]:
        rows.append(fold_table(table).assign(seed=name))
        write_csv(table, out / "oof" / (f"{ILLUSTRATION}.csv" if name == "mean"
                                        else f"{ILLUSTRATION}_seed{name}.csv"))
    checks.append({"scenario": ILLUSTRATION, **compare_with_sklearn(mean_illustration)})
    rows = stack(rows, ["seed"])
    write_csv(rows, out / "illustration.csv")
    write_csv(pd.DataFrame(checks), out / "sklearn_check.csv")

    main_row = differences[(differences["role"] == "primary") & (differences["metric"] == "auroc")]
    estimate, low, high = main_row[["estimate", "ci_low", "ci_high"]].iloc[0].astype(float)
    summary = {
        "comparison": "AUROC(A) - AUROC(B), 457 images, mean over folds, mean logit of the seeds",
        "estimate": estimate, "ci_low": low, "ci_high": high,
        "test_images_with_twin": len(twin_ids),
        "decision": h1_decision(low, high, len(twin_ids),
                                h1["decision"]["min_test_images_with_twin"]),
        "illustration_mean_auroc": float(rows.loc[rows["seed"] == "mean", "auroc"].mean()),
        "largest_difference_from_sklearn": max(c[m] for c in checks
                                               for m in ("auroc", "auprc", "brier")),
    }
    (out / "decision.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def predict_scenarios(h1, cfg, phase_3, data_cfg):
    """Return (scenario tables, illustration tables, largest difference of C from Phase 3)."""
    images, folds = load_folds(data_cfg)
    raw = load_raw(data_cfg)[0]
    weights = pd.read_csv(ROOT / h1["results"] / "weights.csv")
    arch, tables = h1["architecture"], {}
    for scenario in h1["trained_scenarios"]:
        rows = weights[weights["scenario"] == scenario]
        for (_, seed), table in predict_tests(rows, images, folds, cfg).items():
            tables[(scenario, seed)] = table
    old = pd.read_csv(ROOT / phase_3["results"] / "weights.csv")
    old = old[(old["architecture"] == arch) & ~old["shuffled_labels"]]
    largest = 0.0
    for (_, seed), table in predict_tests(old, images, folds, phase_3).items():
        path = ROOT / phase_3["results"] / "oof" / f"{arch}_seed{seed}.csv"
        saved = pd.read_csv(path)
        if not saved["image_id"].equals(table["image_id"]):
            raise SystemExit("The Phase 3 predictions are for other images")
        largest = max(largest, float((saved["logit"] - table["logit"]).abs().max()))
        tables[("C", seed)] = saved
    if largest > 1e-9:
        raise SystemExit(f"Scenario C differs from Phase 3 by up to {largest}")
    split = illustration_table(raw, h1[ILLUSTRATION])
    split_folds = {
        k: (split.loc[split["fold"] != k, "image_id"].tolist(),
            split.loc[split["fold"] == k, "image_id"].tolist()) for k in folds
    }
    rows = weights[weights["scenario"] == ILLUSTRATION]
    random_split = {
        seed: table for (_, seed), table in predict_tests(rows, split, split_folds, cfg).items()
    }
    return tables, random_split, largest


def main():
    """Predict the test images with the committed models and write all results."""
    commit = git_commit()
    h1, cfg = load_h1_settings()
    phase_3 = {**cfg, "models": load_config("configs/cnn.yaml")["models"]}
    data_cfg, ev = load_config(), load_config("configs/baselines.yaml")["evaluation"]
    out = ROOT / h1["results"]
    for name in ("checks.json", "weights.csv", "scenario_a_changes.csv", "illustration_folds.csv"):
        require_committed(out / name)
    require_committed(ROOT / phase_3["results"] / "weights.csv")
    if (out / "metrics.csv").exists():
        raise SystemExit("The Phase 4 scores already exist. Move them away to compute them again.")
    raw, _, pairs = load_raw(data_cfg)
    tables, random_split, largest = predict_scenarios(h1, cfg, phase_3, data_cfg)
    summary = write_results(
        tables, random_split, images_with_added_twin(raw, pairs), h1, ev, out
    )
    paths = data_cfg["paths"]
    record = {
        "commit": commit, "config": h1, "training_config": cfg, "evaluation": ev,
        "sha256": {k: sha256_file(ROOT / paths[k])
                   for k in ("splits", "purge", "manifest", "pair_candidates")},
        "largest_difference_of_c_from_phase_3": largest,
        "python": platform.python_version(), "platform": platform.platform(),
        "training_device": cfg["training"]["device"], "prediction_device": "cpu",
        "libraries": {name: version(name) for name in LIBRARIES},
    }
    (out / "run_info.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
