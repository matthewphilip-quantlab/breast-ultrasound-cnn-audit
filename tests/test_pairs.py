"""Tests for twin pair candidates and the review form."""

import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.common import ROOT
from src.data.find_pairs import WAVE2_SOURCES, load_gray, main, pad_to_square, rank_pairs
from src.data.find_pairs_wave2 import append_rows, pixel_correlation, select_pairs

# SHA-256 of "pair_id,image_id_a,image_id_b,source" for P0001-P0395, from commit e43fbba.
WAVE1_ROWS_SHA256 = "9248a9115348011991e255106cc5022ac0c517f93c8d41ef8ddeac2c3c15f916"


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
    wave2 = cfg["pairs_wave2"]
    n_wave2 = wave2["n_top"] + wave2["n_adjacent"]
    assert len(review) == cfg["pairs"]["n_review"] + n_wave2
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


def test_wave1_rows_are_unchanged(pairs):
    rows = pairs.iloc[:395][["pair_id", "image_id_a", "image_id_b", "source"]]
    text = rows.to_csv(index=False, header=False, lineterminator="\n")
    assert hashlib.sha256(text.encode()).hexdigest() == WAVE1_ROWS_SHA256
    assert list(pairs["pair_id"]) == [f"P{i:04d}" for i in range(1, len(pairs) + 1)]


def test_wave2_can_be_reproduced_from_the_images(cfg, pairs, manifest):
    params = cfg["pairs_wave2"]
    raw = manifest[manifest["is_raw"]].sort_values("image_id", ignore_index=True)
    images = [load_gray(ROOT / p) for p in raw["path"]]
    old, wave2 = pairs.iloc[:395], pairs.iloc[395:]
    listed = set(zip(old["image_id_a"], old["image_id_b"]))
    correlation = pixel_correlation(images, params["thumbnail_size"])
    expected = select_pairs(raw, correlation, listed, params)
    columns = ["image_id_a", "image_id_b", "source"]
    assert set(wave2[columns].itertuples(index=False, name=None)) == set(
        expected[columns].itertuples(index=False, name=None)
    )
    assert expected["source"].value_counts().to_dict() == {
        WAVE2_SOURCES[0]: params["n_top"],
        WAVE2_SOURCES[1]: params["n_adjacent"],
    }


def test_wave2_selection_rules():
    manifest = pd.DataFrame(
        {
            "image_id": ["b1", "b2", "b9", "m1"],
            "label": ["benign", "benign", "benign", "malignant"],
            "file_number": [1, 2, 9, 1],
        }
    )
    correlation = np.zeros((4, 4))
    correlation[0, 1], correlation[0, 2], correlation[0, 3] = 0.1, 0.9, 0.8
    params = {"n_top": 1, "n_adjacent": 5, "max_file_gap": 2}
    chosen = select_pairs(manifest, correlation, {("b1", "b9")}, params)
    # The listed pair is skipped. b1-m1 has the same number but another class.
    assert list(zip(chosen["image_id_a"], chosen["image_id_b"], chosen["source"])) == [
        ("b1", "m1", WAVE2_SOURCES[0]),
        ("b1", "b2", WAVE2_SOURCES[1]),
    ]


def test_correlation_ignores_brightness_and_contrast():
    a = np.random.default_rng(0).integers(0, 100, (32, 32), dtype=np.uint8)
    images = [Image.fromarray(x) for x in (a, a * 2 + 10, 255 - a)]
    correlation = pixel_correlation(images, 32)
    assert correlation[0, 1] == pytest.approx(1) and correlation[0, 2] == pytest.approx(-1)


def test_append_keeps_existing_bytes(tmp_path):
    path = tmp_path / "t.csv"
    path.write_bytes(b"x,y\n1,0.10\n")
    append_rows(path, pd.DataFrame({"y": [3], "x": [2]}))
    assert path.read_bytes() == b"x,y\n1,0.10\n2,3\n"


def test_wave1_search_refuses_to_overwrite_wave2(cfg):
    path = ROOT / cfg["paths"]["pair_candidates"]
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="Refusing"):
        main()
    assert path.read_bytes() == before
