"""Tests for the BUSI issue list and manifest."""

import subprocess

import pytest

from src.data.build_manifest import build_manifest, issue_flags
from src.data.common import ROOT, sha256_file
from src.data.issue_list import IssueRow, read_issue_list
from src.data.verify_manifest import count_table, sets_without_clean_image

OBJECTIONS = {"axilla": "axilla", "needle": "needle", "multiclass": "label_conflict"}


def test_counts_match_prd(cfg, manifest):
    counts = count_table(manifest, cfg["expected"])
    assert (counts["difference"] == 0).all(), counts.to_string()


def test_image_ids_unique(manifest):
    assert len(manifest) == 780
    assert manifest["image_id"].is_unique


def test_files_exist_with_matching_checksum(manifest):
    for row in manifest.itertuples():
        assert sha256_file(ROOT / row.path) == row.sha256, row.image_id


def test_every_image_has_a_mask(manifest):
    assert (manifest["n_masks"] >= 1).all()
    for paths in manifest["mask_paths"]:
        assert all((ROOT / p).is_file() for p in paths.split(";"))


def test_raw_and_clean_flags(manifest):
    assert (manifest["is_raw"] == (manifest["label"] != "normal")).all()
    expected = manifest["is_raw"] & (manifest["removal_reason"] == "")
    assert (manifest["is_clean"] == expected).all()


def test_each_copy_set_keeps_at_most_one_clean_image(cfg, manifest):
    rows = read_issue_list(ROOT / cfg["paths"]["busi_issue_list"])
    clean = set(manifest.loc[manifest["is_clean"], "image_id"])
    assert all(len(clean & set(r.image_ids)) <= 1 for r in rows)
    _, empty = sets_without_clean_image(rows, manifest)
    assert all(r.objection for r in empty)


def test_objection_has_priority_over_duplicate():
    rows = [
        IssueRow(("benign_0001", "benign_0002"), "", ("text",)),
        IssueRow(("benign_0003", "benign_0004"), "axilla", ()),
    ]
    flags = issue_flags(rows, OBJECTIONS)
    assert [flags[f"benign_000{i}"]["removal_reason"] for i in range(1, 5)] == [
        "", "duplicate", "axilla", "axilla",
    ]
    assert flags["benign_0004"]["is_duplicate"] and flags["benign_0002"]["has_annotation"]


def test_image_listed_twice_is_rejected():
    rows = [IssueRow(("benign_0001",), "", ()), IssueRow(("benign_0001",), "", ())]
    with pytest.raises(ValueError):
        issue_flags(rows, OBJECTIONS)


def test_rebuild_is_identical(cfg, manifest):
    rebuilt = build_manifest(cfg).to_csv(index=False, lineterminator="\n")
    assert rebuilt == (ROOT / cfg["paths"]["manifest"]).read_text()


def test_no_images_or_data_in_git():
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    banned = (".png", ".jpg", ".zip", ".xlsx", ".pt", ".pth", ".npy")
    assert not [p for p in tracked if p.endswith(banned)]
    assert not [p for p in tracked if p.startswith(("data/raw/", "data/external/"))]
