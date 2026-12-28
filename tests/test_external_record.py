"""Tests for the external data records. These read only the JSON records."""

import json

from src.data.common import ROOT


def load_record(cfg, name):
    path = ROOT / cfg["paths"]["external_manifest"].format(name=name)
    return json.loads(path.read_text(encoding="utf-8"))


def test_breast_matches_expected_counts(cfg):
    record = load_record(cfg, "breast")
    assert record["matches_expected"]
    assert record["n_images"] == record["n_unique_case_ids"] == 256


def test_busbra_status_is_explicit(cfg):
    assert load_record(cfg, "busbra")["status"] in {"not_available", "recorded"}
