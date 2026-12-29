"""Training images of the H1 scenarios (PRD section 3).

B:  all raw images outside the test fold and outside its purge list.
A:  B plus the certain twins of the test images, minus as many random images
    of the same class. The clean images of the test fold are never added.
C:  the clean images of B, as in Phase 3.
C2: C plus the clean images that were purged only because of an uncertain pair.

The test images are the same in every scenario: the clean images of the fold.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data.common import ROOT, load_config
from src.data.make_splits import certain_twins, scenario_a_twins

ONLY_UNCERTAIN = "pair_ragu"


def load_raw(cfg=None):
    """Return (table of the 647 raw images, purge list, candidate pairs)."""
    paths = (cfg or load_config())["paths"]
    splits, purge, manifest, pairs = (
        pd.read_csv(ROOT / paths[key], keep_default_na=False)
        for key in ("splits", "purge", "manifest", "pair_candidates")
    )
    raw = splits.merge(manifest[["image_id", "path"]], on="image_id", validate="one_to_one")
    raw["y"] = (raw["label"] == "malignant").astype(int)
    return raw.sort_values("image_id", ignore_index=True), purge, pairs


def purged_ids(purge, fold, ignored_reason=None):
    """Return the purged images of one fold, without those that have only this reason."""
    rows = purge[(purge["fold"] == fold) & (purge["reason"] != ignored_reason)]
    return set(rows["image_id"])


def outside_fold(raw, fold, excluded):
    """Return the raw images outside the test fold that are not excluded."""
    return raw[(raw["fold"] != fold) & ~raw["image_id"].isin(excluded)]


def swap_twins(base, raw, twins, seed):
    """Return (scenario A table, added IDs, removed IDs).

    The removed images are drawn per class from B, so that A and B have the
    same number of images of each class.
    """
    added = raw[raw["image_id"].isin(twins)]
    if set(added["image_id"]) != set(twins) or set(base["image_id"]) & set(twins):
        raise ValueError("A twin is unknown or already in scenario B")
    rng, removed = np.random.default_rng(seed), []
    for y, part in added.groupby("y", sort=True):
        pool = base.loc[base["y"] == y, "image_id"].to_numpy()
        removed += rng.choice(pool, size=len(part), replace=False).tolist()
    table = pd.concat([base[~base["image_id"].isin(removed)], added])
    return table, sorted(twins), sorted(removed)


def scenario_images(name, raw, purge, pairs, fold, seed, removal_seed):
    """Return the training images of one scenario, fold and training seed."""
    base = outside_fold(raw, fold, purged_ids(purge, fold))
    if name == "A":
        twins = scenario_a_twins(raw, pairs)[fold]
        base = swap_twins(base, raw, twins, [removal_seed, fold, seed])[0]
    elif name == "C":
        base = base[base["is_clean"]]
    elif name == "C2":
        base = outside_fold(raw, fold, purged_ids(purge, fold, ONLY_UNCERTAIN))
        base = base[base["is_clean"]]
    elif name != "B":
        raise ValueError(f"Unknown scenario: {name}")
    return base.sort_values("image_id", ignore_index=True)


def scenario_a_changes(raw, purge, pairs, seeds, removal_seed):
    """Return one row per image that scenario A adds to or removes from B."""
    rows = []
    for fold, twins in scenario_a_twins(raw, pairs).items():
        base = outside_fold(raw, fold, purged_ids(purge, fold))
        for seed in seeds:
            _, added, removed = swap_twins(base, raw, twins, [removal_seed, fold, seed])
            rows += [(fold, seed, "added", i) for i in added]
            rows += [(fold, seed, "removed", i) for i in removed]
    return pd.DataFrame(rows, columns=["fold", "seed", "change", "image_id"])


def images_with_added_twin(raw, pairs):
    """Return the clean test images for which scenario A trains on a certain twin."""
    twins, added = certain_twins(raw["image_id"], pairs), scenario_a_twins(raw, pairs)
    clean = raw[raw["is_clean"]]
    return {i for i, k in zip(clean["image_id"], clean["fold"]) if twins[i] & added[k]}


def illustration_table(raw, params):
    """Return the raw images with a random fold per image, stratified by class only."""
    splitter = StratifiedKFold(params["n_folds"], shuffle=True, random_state=params["split_seed"])
    table = raw.assign(fold=-1)
    for k, (_, test) in enumerate(splitter.split(table, table["y"])):
        table.loc[test, "fold"] = k
    return table
