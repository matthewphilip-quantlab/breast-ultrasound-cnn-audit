"""Build groups.csv, splits.csv and purge.csv for the 647 raw BUSI images.

Copy set: images that the issue list or an equal checksum marks as one image.
Its representative is the clean image or, without one, the lowest file number.
Group: class and block of file numbers of the representative.
Purge: images outside a test fold that may not be used to train for that fold.

Run: python -m src.data.make_splits
"""

import json

import networkx as nx
import numpy as np
import pandas as pd

from src.data.common import ROOT, load_config
from src.data.merge_reviews import CERTAIN, UNCERTAIN

STRATA = ["label", "is_clean", "has_annotation"]
ADJACENT = "adjacent_number"
DIRECT, CHAIN = f"pair_{CERTAIN}", f"pair_{CERTAIN}_chain"
REASONS = (DIRECT, CHAIN, f"pair_{UNCERTAIN}", ADJACENT)


def representatives(raw, pairs):
    """Return {image_id: image_id of the representative of its copy set}."""
    info = raw.set_index("image_id")
    copies = pairs[pairs["source"].str.contains("issue_list|sha256")]
    graph = nx.Graph()
    graph.add_nodes_from(info.index)
    graph.add_edges_from(zip(copies["image_id_a"], copies["image_id_b"]))
    result = {}
    for copy_set in nx.connected_components(graph):
        clean = [i for i in copy_set if info.at[i, "is_clean"]]
        if len(clean) > 1:
            raise ValueError(f"Copy set with several clean images: {sorted(copy_set)}")
        keep = clean or sorted(copy_set, key=lambda i: (info.at[i, "file_number"], i))
        result.update(dict.fromkeys(copy_set, keep[0]))
    return result


def make_groups(raw, pairs, block_size):
    """Return one row per image with its representative and group."""
    info = raw.set_index("image_id")
    table = raw[["image_id"]].copy()
    table["representative_id"] = table["image_id"].map(representatives(raw, pairs))
    label = table["representative_id"].map(info["label"])
    block = (table["representative_id"].map(info["file_number"]) - 1) // block_size
    table["group_id"] = label + "_block_" + block.map("{:02d}".format)
    return table[["image_id", "group_id", "representative_id"]]


def assign_folds(groups, strata, n_folds, seed):
    """Assign whole groups to folds, greedily balancing the strata.

    Groups are shuffled, then placed from the most to the least uneven one.
    Each goes to the fold that keeps the share of every stratum most even.
    """
    counts = pd.crosstab(groups, strata)
    order = np.random.default_rng(seed).permutation(len(counts))
    spread = counts.to_numpy().std(axis=1)[order]
    order = order[np.argsort(-spread, kind="stable")]
    totals = counts.to_numpy().sum(axis=0)
    placed = np.zeros((n_folds, counts.shape[1]))
    fold_of = {}
    for g in order:
        size = counts.to_numpy()[g]
        options = []
        for fold in range(n_folds):
            trial = placed.copy()
            trial[fold] += size
            unevenness = round(float((trial / totals).std(axis=0).mean()), 12)
            options.append((unevenness, placed[fold].sum(), fold))
        best = min(options)[2]
        placed[best] += size
        fold_of[counts.index[g]] = best
    return groups.map(fold_of)


def fold_balance(splits):
    """Return size, malignant share and annotation share of the clean images."""
    clean = splits[splits["is_clean"]]
    return pd.DataFrame(
        {
            "clean_images": clean.groupby("fold").size(),
            "malignant_share": (clean["label"] == "malignant").groupby(clean["fold"]).mean(),
            "annotation_share": clean["has_annotation"].groupby(clean["fold"]).mean(),
        }
    )


def is_balanced(splits, params):
    """Check the limits of every fold."""
    table = fold_balance(splits)
    return len(table) == params["n_folds"] and all(
        table[column].between(*params[column]).all() for column in table
    )


def make_splits(raw, groups, params):
    """Return (split table, seed) for the first accepted seed, or stop."""
    table = raw.merge(groups, on="image_id", validate="one_to_one")
    strata = table[STRATA].astype(str).agg("|".join, axis=1)
    first, last = params["seeds"]
    for seed in range(first, last + 1):
        table["fold"] = assign_folds(table["group_id"], strata, params["n_folds"], seed)
        if is_balanced(table, params):
            columns = ["image_id", "group_id", *STRATA, "fold"]
            return table[columns].sort_values("image_id", ignore_index=True), seed
    raise SystemExit(f"No seed from {first} to {last} meets the balance limits. Stopping.")


def certain_twins(image_ids, pairs):
    """Return {image_id: set of images linked by certain pairs, also in a chain}."""
    certain = pairs[pairs["pair_status"] == CERTAIN]
    graph = nx.Graph()
    graph.add_nodes_from(image_ids)
    graph.add_edges_from(zip(certain["image_id_a"], certain["image_id_b"]))
    return {i: part - {i} for part in nx.connected_components(graph) for i in part}


def make_purge(raw, groups, splits, pairs, max_gap):
    """List images outside each test fold that are too close to its test images.

    Pairs are compared between copy sets, so a pair of one copy counts for all
    copies. Test images are the clean images of the fold. The chain reason is
    given only to images without a direct certain pair with any test image.
    """
    info = raw.set_index("image_id")
    rep = groups.set_index("image_id")["representative_id"]
    members = groups.groupby("representative_id")["image_id"].apply(list)
    fold = splits.set_index("image_id")["fold"]
    near = {}  # {test representative: {(representative, reason)}}

    def link(a, b, reason):
        near.setdefault(a, set()).add((b, reason))
        near.setdefault(b, set()).add((a, reason))

    for status in (CERTAIN, UNCERTAIN):
        part = pairs[pairs["pair_status"] == status]
        for a, b in zip(part["image_id_a"].map(rep), part["image_id_b"].map(rep)):
            if a != b:
                link(a, b, f"pair_{status}")
    by_place = {(info.at[r, "label"], info.at[r, "file_number"]): r for r in members.index}
    for (label, number), r in by_place.items():
        for gap in range(1, max_gap + 1):
            if (label, number + gap) in by_place:
                link(r, by_place[label, number + gap], ADJACENT)

    found = {}
    for test in info.index[info["is_clean"]]:
        for other, reason in near.get(test, ()):
            for image_id in members[other]:
                if fold[image_id] != fold[test]:
                    found.setdefault((int(fold[test]), image_id), set()).add(reason)
    twins = certain_twins(info.index, pairs)
    for test in info.index[info["is_clean"]]:
        for image_id in twins[test]:
            if fold[image_id] != fold[test]:
                reasons = found.setdefault((int(fold[test]), image_id), set())
                if DIRECT not in reasons:
                    reasons.add(CHAIN)
    rows = [
        (k, image_id, "+".join(r for r in REASONS if r in reasons))
        for (k, image_id), reasons in sorted(found.items())
    ]
    return pd.DataFrame(rows, columns=["fold", "image_id", "reason"])


def fold_report(splits, purge):
    """Return the table per fold: test images, and training data before and after."""
    clean = splits["is_clean"]
    rows = []
    for k in sorted(splits["fold"].unique()):
        test = splits[clean & (splits["fold"] == k)]
        train = splits["fold"] != k
        kept = train & ~splits["image_id"].isin(purge.loc[purge["fold"] == k, "image_id"])
        rows.append(
            {
                "fold": k,
                "raw_in_fold": int((~train).sum()),
                "test_images": len(test),
                "test_benign": int((test["label"] == "benign").sum()),
                "test_malignant": int((test["label"] == "malignant").sum()),
                "test_with_annotation": int(test["has_annotation"].sum()),
                "train_raw_before": int(train.sum()),
                "train_raw_after": int(kept.sum()),
                "train_clean_before": int((train & clean).sum()),
                "train_clean_after": int((kept & clean).sum()),
                "train_clean_after_malignant": int(
                    (kept & clean & (splits["label"] == "malignant")).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def twin_summary(raw, groups, splits, pairs):
    """Count clean images with a certain twin and certain pairs with two labels."""
    info = raw.set_index("image_id")
    fold = splits.set_index("image_id")["fold"]
    certain = pairs[pairs["pair_status"] == CERTAIN]
    a, b = certain["image_id_a"], certain["image_id_b"]
    clean = set(info.index[info["is_clean"]])
    reviewed = certain["reviewed_by"] != ""
    twins = {
        name: len(clean & (set(a[mask]) | set(b[mask])))
        for name, mask in (("all", a == a), ("philip_only", reviewed), ("known_copies", ~reviewed))
    }
    label_a, label_b = a.map(info["label"]), b.map(info["label"])
    mixed = certain[label_a != label_b]
    both_clean = a.isin(clean) & b.isin(clean)
    sizes = groups["group_id"].value_counts()
    return {
        "n_groups": len(sizes),
        "largest_group": {"group_id": sizes.index[0], "n_images": int(sizes.iloc[0])},
        "largest_group_share": round(float(sizes.iloc[0] / len(groups)), 4),
        "group_size_counts": {
            str(k): int(v) for k, v in sizes.value_counts().sort_index().items()
        },
        "clean_images_with_certain_twin": twins,
        "certain_pairs_both_clean": int(both_clean.sum()),
        "certain_pairs_both_clean_in_one_fold": int(
            (both_clean & (a.map(fold) == b.map(fold))).sum()
        ),
        "certain_pairs_with_two_labels": mixed[
            ["pair_id", "image_id_a", "image_id_b", "source"]
        ].to_dict("records"),
    }


def scenario_a_twins(splits, pairs):
    """Return {fold: images that scenario A adds to the training data}.

    These are the certain twins of the test images, also in a chain, without
    the clean images of the test fold itself.
    """
    twins = certain_twins(splits["image_id"], pairs)
    result = {}
    for k in sorted(splits["fold"].unique()):
        test = set(splits.loc[splits["is_clean"] & (splits["fold"] == k), "image_id"])
        result[int(k)] = set().union(*(twins[t] for t in test)) - test
    return result


def scenario_a_report(splits, pairs):
    """Count the added twins per fold and the test images that have one."""
    twins = certain_twins(splits["image_id"], pairs)
    fold = splits.set_index("image_id")["fold"]
    label = splits.set_index("image_id")["label"]
    rows = []
    for k, added in scenario_a_twins(splits, pairs).items():
        test = splits.loc[splits["is_clean"] & (splits["fold"] == k), "image_id"]
        n_test_twins = [len(twins[t] & added) for t in test]
        rows.append(
            {
                "fold": k,
                "twins_added": len(added),
                "twins_benign": sum(label[i] == "benign" for i in added),
                "twins_malignant": sum(label[i] == "malignant" for i in added),
                "twins_from_test_fold": sum(fold[i] == k for i in added),
                "twins_from_other_folds": sum(fold[i] != k for i in added),
                "test_images": len(test),
                "test_images_with_twin": sum(n > 0 for n in n_test_twins),
                "test_images_with_twin_left_out": sum(
                    bool(twins[t]) and n == 0 for t, n in zip(test, n_test_twins)
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    """Write the three tables and the summaries, unless a stop rule applies."""
    cfg = load_config()
    paths, params = cfg["paths"], cfg["split"]
    raw = pd.read_csv(ROOT / paths["manifest"], keep_default_na=False)
    raw = raw[raw["is_raw"]].sort_values("image_id", ignore_index=True)
    pairs = pd.read_csv(ROOT / paths["pair_candidates"], keep_default_na=False)

    groups = make_groups(raw, pairs, params["block_size"])
    splits, seed = make_splits(raw, groups, params)
    purge = make_purge(raw, groups, splits, pairs, cfg["purge"]["max_file_gap"])
    report = fold_report(splits, purge)
    summary = {"split_seed": seed, **twin_summary(raw, groups, splits, pairs)}
    scenario_a = scenario_a_report(splits, pairs)
    twins = certain_twins(splits["image_id"], pairs)
    summary["largest_chain_of_certain_pairs"] = max(len(t) for t in twins.values()) + 1
    summary["purge_rows_by_reason"] = purge["reason"].value_counts().to_dict()
    print(fold_balance(splits).round(4).to_string())
    print(report.to_string(index=False))
    print(scenario_a.to_string(index=False))
    print(json.dumps(summary, indent=2))
    if report["train_clean_after"].min() < cfg["purge"]["min_clean_train"]:
        raise SystemExit("Too few clean training images are left. Nothing was written.")

    for key, table in (("groups", groups), ("splits", splits), ("purge", purge)):
        table.to_csv(ROOT / paths[key], index=False, lineterminator="\n")
    out = ROOT / paths["results"]
    report.to_csv(out / "fold_report.csv", index=False, lineterminator="\n")
    scenario_a.to_csv(out / "scenario_a_report.csv", index=False, lineterminator="\n")
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
