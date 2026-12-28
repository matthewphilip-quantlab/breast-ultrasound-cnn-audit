"""Tests for twin pair candidates and the review form."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.common import ROOT
from src.data.find_pairs import load_gray, pad_to_square, rank_pairs


@pytest.fixture(scope="module")
def pairs(cfg):
    return pd.read_csv(ROOT / cfg["paths"]["pair_candidates"], keep_default_na=False)


@pytest.fixture(scope="module")
def review(cfg):
    return pd.read_csv(ROOT / cfg["paths"]["pair_review"], keep_default_na=False)


def test_pairs_are_unique_and_raw(pairs, manifest):
    raw = set(manifest.loc[manifest["is_raw"], "image_id"])
    assert pairs["pair_id"].is_unique
    assert not pairs.duplicated(["image_id_a", "image_id_b"]).any()
    assert (pairs["image_id_a"] < pairs["image_id_b"]).all()
    assert set(pairs["image_id_a"]) | set(pairs["image_id_b"]) <= raw


def test_known_pairs_are_same_copies(pairs):
    known = pairs["source"].str.contains("issue_list|sha256")
    assert (pairs.loc[known, "decision"] == "same").all()
    assert (pairs.loc[known, "pair_type"] == "copy").all()
    assert set(pairs["pair_type"]) <= {"", "copy", "lesion", "unsure"}


def test_review_form_is_blind_and_complete(cfg, pairs, review):
    assert list(review.columns) == ["pair_id", "decision", "note"]
    known = pairs["source"].str.contains("issue_list|sha256")
    assert list(review["pair_id"]) == list(pairs.loc[~known, "pair_id"])
    assert len(review) == cfg["pairs"]["n_review"]
    assert set(review["decision"]) <= {"", "same", "different"}
    assert set(review["note"]) <= {"", "copy", "lesion", "unsure"}


def test_ranking_puts_identical_images_first():
    bits = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], dtype=bool)
    features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    top = rank_pairs(np.array(["x", "y", "z"]), bits, features).iloc[0]
    assert (top["image_id_a"], top["image_id_b"]) == ("x", "z")
    assert (top["hash_distance"], top["cosine"]) == (0, 1.0)


def test_transparency_is_composited_on_black(tmp_path):
    path = tmp_path / "t.png"
    Image.new("RGBA", (4, 4), (255, 255, 255, 0)).save(path)
    assert np.asarray(load_gray(path)).max() == 0


def test_padding_keeps_aspect_ratio():
    out = np.asarray(pad_to_square(Image.new("L", (200, 100), 255), 100))
    assert out.shape == (100, 100)
    assert (out[:, 50] > 0).sum() == 50
