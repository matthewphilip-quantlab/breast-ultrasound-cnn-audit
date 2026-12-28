"""The only source of training and test images per outer fold."""

import pandas as pd

from src.data.common import ROOT, load_config


def fold_ids(splits, purge, fold):
    """Return (train_ids, test_ids) of one outer fold for scenario C.

    Train: clean images outside the test fold and outside its purge list.
    Test: clean images of the fold.
    """
    clean = splits["is_clean"]
    in_fold = splits["fold"] == fold
    purged = splits["image_id"].isin(purge.loc[purge["fold"] == fold, "image_id"])
    train = splits.loc[clean & ~in_fold & ~purged, "image_id"]
    test = splits.loc[clean & in_fold, "image_id"]
    return train.tolist(), test.tolist()


def load_folds(cfg=None):
    """Return (clean image table, {fold: (train_ids, test_ids)})."""
    paths = (cfg or load_config())["paths"]
    splits = pd.read_csv(ROOT / paths["splits"], keep_default_na=False)
    purge = pd.read_csv(ROOT / paths["purge"], keep_default_na=False)
    manifest = pd.read_csv(ROOT / paths["manifest"], keep_default_na=False)
    folds = {int(k): fold_ids(splits, purge, k) for k in sorted(splits["fold"].unique())}
    images = splits[splits["is_clean"]].merge(
        manifest[["image_id", "path", "width", "height"]], on="image_id", validate="one_to_one"
    )
    images["y"] = (images["label"] == "malignant").astype(int)
    return images.sort_values("image_id", ignore_index=True), folds
