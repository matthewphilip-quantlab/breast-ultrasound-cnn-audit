"""Tests for the external data records. These read only the JSON records."""

import json

import pandas as pd
from PIL import Image

from src.data.busbra_overlay_sheet import draw_overlay_sheet
from src.data.common import ROOT
from src.data.record_external import patient_labels


def load_record(cfg, name):
    path = ROOT / cfg["paths"]["external_manifest"].format(name=name)
    return json.loads(path.read_text(encoding="utf-8"))


def test_breast_matches_expected_counts(cfg):
    record = load_record(cfg, "breast")
    assert record["matches_expected"]
    assert record["n_images"] == record["n_unique_case_ids"] == 256


def test_busbra_matches_expected_counts(cfg):
    record = load_record(cfg, "busbra")
    assert record["matches_expected"]
    assert record["patients_with_two_labels"] == []
    assert record["image_names_match_table"] and record["mask_names_match_images"]


def test_patient_with_two_labels_is_reported():
    table = pd.DataFrame({"Case": [1, 1, 2, 2], "Pathology": ["a", "b", "a", "a"]})
    assert patient_labels(table, "Case", "Pathology") == ({"a": 1}, [1])


def test_overlay_sheet_layout(tmp_path):
    paths = []
    for k, colour in enumerate(["red", "lime", "blue"]):
        paths.append(tmp_path / f"{k}.png")
        Image.new("RGB", (40, 20), colour).save(paths[-1])
    sheet = draw_overlay_sheet(paths, columns=2, cell=(100, 80))
    assert sheet.size == (230, 240)
    centres = [(60, 70), (170, 70), (60, 190)]
    assert [sheet.getpixel(c) for c in centres] == [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
