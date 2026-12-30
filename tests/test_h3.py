"""Tests of the H3 image versions and the synthetic annotations. Nothing is trained."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import src.prepare_h3 as prepare_h3
from src.annotations import ANNOTATIONS, annotate, choose_text, lengths
from src.cnn import load_evaluation_inputs
from src.data.common import ROOT
from src.preprocess import load_gray, pad_to_square, to_model_input
from src.versions import (
    VERSIONS,
    bounding_box,
    content_box,
    cover_box,
    load_mask,
    load_versions,
    make_version,
    with_column,
)

SIDE, GREY = 128, 114


@pytest.fixture(scope="module")
def settings():
    return prepare_h3.load_h3_settings()


@pytest.fixture(scope="module")
def measured(settings):
    return prepare_h3.measure(prepare_h3.load_images(), settings["input_size"])


@pytest.fixture(scope="module")
def table(measured, settings):
    return prepare_h3.version_table(measured, settings)


@pytest.fixture(scope="module")
def built(table, settings):
    """{image_id: {version: array}} for every kept image."""
    return {r.image_id: load_versions(r, settings["input_size"], GREY) for r in table.itertuples()}


@pytest.fixture(scope="module")
def annotated(measured, settings):
    return prepare_h3.annotation_table(measured, settings["annotations"])


def test_box_size_follows_the_prd(measured, settings):
    assert (settings["box"]["side"], settings["box"]["grey"]) == (SIDE, GREY)
    assert len(measured) == 457
    assert 127 < np.percentile(measured["lesion_side"], 80) <= SIDE
    assert SIDE**2 / 224**2 < 0.5
    wrong = {**settings, "box": {**settings["box"], "side_percentile": 95}}
    with pytest.raises(SystemExit, match="Stopping"):
        prepare_h3.version_table(measured, wrong)


def test_box_has_the_same_size_in_every_image_until_it_is_cut(table):
    """The uncut square is 128 x 128 and every missing part is outside the content."""
    for row in table.itertuples():
        lesion, box = prepare_h3.edges(row, "lesion"), prepare_h3.edges(row, "box")
        content = content_box(row.width, row.height, 224)
        for i in (0, 1):
            start = (lesion[i] + lesion[i + 2] - SIDE) // 2
            assert box[i] == max(start, content[i])
            assert box[i + 2] == min(start + SIDE, content[i + 2])
            if box[i + 2] - box[i] < SIDE:
                assert box[i] == content[i] or box[i + 2] == content[i + 2]


def test_lesion_is_fully_covered(table, built):
    for row in table.itertuples():
        mask = Image.fromarray((load_mask(row.mask_paths) * 255).astype(np.uint8))
        lesion = np.asarray(pad_to_square(mask, 224)) > 0
        assert lesion.any()
        for version in ("K", "K+", "M", "M+"):
            assert (built[row.image_id][version][lesion] == GREY).all(), (row.image_id, version)


def test_versions_change_only_the_covered_part(table, built):
    for row in table.itertuples():
        v = built[row.image_id]
        assert np.array_equal(v["F"], np.asarray(pad_to_square(load_gray(ROOT / row.path), 224)))
        box = prepare_h3.edges(row, "box")
        content = content_box(row.width, row.height, 224)
        for cover, shape, (left, top, right, bottom) in (
            ("K", "M", box), ("K+", "M+", with_column(box, content))
        ):
            inside = np.zeros((224, 224), dtype=bool)
            inside[top:bottom, left:right] = True
            assert np.array_equal(v[cover][~inside], v["F"][~inside])
            assert np.array_equal(v[shape], np.where(inside, GREY, 0))
            assert (v[cover][inside] == GREY).all()
        assert (v["F"][: content[1]] == 0).all() and (v["F"][:, : content[0]] == 0).all()


def test_m_versions_do_not_depend_on_the_image(table):
    """Other pixels give the same M and M+, so no original pixel can be left in them."""
    rng = np.random.default_rng(0)
    for row in table.head(50).itertuples():
        box, content = prepare_h3.edges(row, "box"), content_box(row.width, row.height, 224)
        noise = [rng.integers(0, 256, (224, 224), dtype=np.uint8) for _ in range(2)]
        for version in ("M", "M+"):
            a, b = (make_version(x, version, box, content, GREY) for x in noise)
            assert np.array_equal(a, b)
            assert set(np.unique(a)) == {0, GREY}


def test_all_versions_have_the_same_images(table, built, measured):
    assert table["image_id"].is_unique and len(table) == 364
    assert list(built) == table["image_id"].tolist()
    assert all(tuple(v) == VERSIONS for v in built.values())
    removed = measured[~measured["image_id"].isin(table["image_id"])]
    lesion = removed[["lesion_right", "lesion_bottom"]].to_numpy() - removed[
        ["lesion_left", "lesion_top"]].to_numpy()
    assert (lesion.max(axis=1) > SIDE).all()
    assert table.groupby("fold")["y"].nunique().tolist() == [2] * 5


def test_f_is_the_phase_3_input(table, built, settings):
    row = next(table.itertuples())
    phase_3 = {"input_size": 224, "weights": "IMAGENET1K_V1"}
    tensor = to_model_input(Image.fromarray(built[row.image_id]["F"]), 224, "IMAGENET1K_V1")
    assert (load_evaluation_inputs([row.path], phase_3)[0] == tensor).all()


def test_too_large_or_edge_lesions():
    content = (0, 20, 224, 200)
    with pytest.raises(ValueError, match="larger"):
        cover_box((10, 30, 139, 60), content, SIDE)
    assert cover_box((10, 30, 138, 60), content, SIDE) == (10, 20, 138, 109)
    assert cover_box((214, 190, 224, 200), content, SIDE) == (155, 131, 224, 200)


def test_several_masks_are_joined(measured):
    several = measured[measured["mask_paths"].str.contains(";")]
    assert len(several) == 15
    row = next(several.itertuples())
    parts = [bounding_box(load_mask(p)) for p in row.mask_paths.split(";")]
    joined = bounding_box(load_mask(row.mask_paths))
    assert joined == (*np.min(parts, axis=0)[:2], *np.max(parts, axis=0)[2:])


# Synthetic annotations


def test_annotations_are_only_for_images_without_text(annotated, measured):
    assert len(annotated) == 332 and not annotated["has_annotation"].any()
    assert set(annotated["image_id"]) == set(measured.loc[~measured["has_annotation"], "image_id"])


def test_annotations_add_only_light_or_dark_marks(annotated, settings):
    params = settings["annotations"]
    for row in annotated.iloc[::8].itertuples():
        images = prepare_h3.annotated_images(row, params)
        plain = np.asarray(images["original"])
        assert np.array_equal(plain, np.asarray(load_gray(ROOT / row.path)))
        changed = {k: np.asarray(images[k]) != plain for k in ANNOTATIONS}
        assert changed["lines"].any() and changed["text"].any()
        assert changed["both"].mean() < 0.05
        # `both` holds exactly the marks of the other two versions.
        assert not (changed["both"] & ~(changed["lines"] | changed["text"])).any()
        top = np.flatnonzero(changed["text"].any(axis=1))[0]
        assert top >= 0.7 * row.height
        lesion = prepare_h3.edges(row, "original")
        arm = lengths((row.width, row.height), params)["marker_size"] + 3
        x = np.flatnonzero(changed["lines"].any(axis=0))
        y = np.flatnonzero(changed["lines"].any(axis=1))
        assert abs(x[0] - lesion[0]) <= arm and abs(x[-1] - lesion[2]) <= arm
        assert abs(y[0] - lesion[1]) <= arm and abs(y[-1] - lesion[3]) <= arm


def test_text_is_fixed_and_does_not_use_the_class(annotated, measured, settings):
    params = settings["annotations"]
    again = prepare_h3.annotation_table(measured.assign(label="x", y=0), params)
    columns = ["image_id", "text", "text_left", "text_top"]
    assert again[columns].equals(annotated[columns])
    sides = annotated["text"].str.split()
    assert set(sides.str[0]) == {"RT", "LT"} and set(sides.str[1]) == set(params["places"])
    box = (10, 10, 50, 50)
    assert choose_text((500, 400), box, 3, params) == choose_text((500, 400), box, 3, params)


def test_unknown_names_are_rejected(settings):
    with pytest.raises(ValueError):
        make_version(np.zeros((224, 224), np.uint8), "X", (0, 0, 1, 1), (0, 0, 224, 224), GREY)
    with pytest.raises(ValueError):
        annotate(Image.new("L", (50, 50)), "X", (0, 0, 9, 9), "", 0, 0, settings["annotations"])


def test_written_tables_match_the_code(table, annotated, settings):
    out = ROOT / settings["results"]
    saved = pd.read_csv(out / "versions.csv")
    boxes = ["image_id", *(f"box_{e}" for e in prepare_h3.EDGES)]
    assert saved[boxes].equals(table[boxes])
    text = pd.read_csv(out / "annotations.csv")
    columns = ["image_id", "text", "text_left", "text_top"]
    assert text[columns].equals(annotated[columns])
    counts = pd.read_csv(out / "counts.csv")
    assert (counts["n_clean"].sum(), counts["n_kept"].sum()) == (457, len(table))
