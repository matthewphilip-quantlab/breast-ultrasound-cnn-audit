"""Tests for the training and test images per fold."""

import pandas as pd
import pytest

from src.data.common import ROOT
from src.data.folds import fold_ids, load_folds


@pytest.fixture(scope="module")
def loaded(cfg):
    return load_folds(cfg)


def test_test_folds_are_the_457_clean_images_once_each(loaded):
    images, folds = loaded
    tested = [i for _, test in folds.values() for i in test]
    assert len(tested) == len(set(tested)) == 457
    assert set(tested) == set(images["image_id"])
    assert (~images["has_annotation"]).sum() == 332


def test_no_test_or_purged_image_is_in_the_training_data(cfg, loaded):
    images, folds = loaded
    purge = pd.read_csv(ROOT / cfg["paths"]["purge"])
    group = images.set_index("image_id")["group_id"]
    for k, (train, test) in folds.items():
        assert train and test
        assert not set(train) & set(test)
        assert not set(train) & set(purge.loc[purge["fold"] == k, "image_id"])
        assert not set(group[train]) & set(group[test])
        assert set(train) <= set(images["image_id"])


def test_training_sizes_match_the_phase_1_report(loaded):
    report = pd.read_csv(ROOT / "results/phase_1/fold_report.csv").set_index("fold")
    for k, (train, test) in loaded[1].items():
        assert len(train) == report.at[k, "train_clean_after"]
        assert len(test) == report.at[k, "test_images"]


def test_fold_ids_on_a_small_example():
    splits = pd.DataFrame(
        {
            "image_id": ["a", "b", "c", "d", "e"],
            "is_clean": [True, True, True, False, False],
            "fold": [0, 1, 1, 1, 0],
        }
    )
    purge = pd.DataFrame({"fold": [0, 1], "image_id": ["b", "a"]})
    assert fold_ids(splits, purge, 0) == (["c"], ["a"])
    assert fold_ids(splits, purge, 1) == ([], ["b", "c"])
