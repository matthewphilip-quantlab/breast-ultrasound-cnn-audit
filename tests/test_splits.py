"""Tests for the merged answers, groups, splits, purge list and external lock."""

import pandas as pd
import pytest

from src.data import busbra_overlay_sheet, record_external
from src.data.common import ROOT
from src.data.external import ExternalDataLocked, external_root
from src.data.make_splits import (
    fold_balance,
    fold_report,
    is_balanced,
    make_groups,
    make_purge,
    make_splits,
    scenario_a_report,
    scenario_a_twins,
)
from src.data.merge_reviews import merge_answers

KNOWN = "issue_list|sha256"


def read(cfg, key, **kwargs):
    return pd.read_csv(ROOT / cfg["paths"][key], keep_default_na=False, **kwargs)


@pytest.fixture(scope="module")
def raw(manifest):
    return manifest[manifest["is_raw"]].sort_values("image_id", ignore_index=True)


@pytest.fixture(scope="module")
def pairs(cfg):
    return read(cfg, "pair_candidates")


@pytest.fixture(scope="module")
def groups(cfg):
    return read(cfg, "groups")


@pytest.fixture(scope="module")
def splits(cfg):
    return read(cfg, "splits")


@pytest.fixture(scope="module")
def purge(cfg):
    return read(cfg, "purge")


def linked_by_certain_pairs(start, pairs):
    """Follow certain pairs from one image until no new image is found."""
    certain = pairs.loc[pairs["pair_status"] == "pasti", ["image_id_a", "image_id_b"]].values
    seen, size = {start}, 0
    while len(seen) > size:
        size = len(seen)
        for a, b in certain:
            if a in seen or b in seen:
                seen |= {a, b}
    return seen - {start}


def training_ids(splits, purge, fold):
    """Return the raw images that may train the model of one test fold."""
    outside = set(splits.loc[splits["fold"] != fold, "image_id"])
    return outside - set(purge.loc[purge["fold"] == fold, "image_id"])


# Merged answers


def test_answers_match_the_review_form(cfg, pairs):
    form = read(cfg, "pair_review").set_index("pair_id")
    table = pairs.set_index("pair_id").loc[form.index]
    assert (table["decision"] == form["decision"]).all()
    assert (table["pair_type"] == form["note"]).all()
    assert (table["reviewed_by"] == (form["decision"] != "").map({True: "philip", False: ""})).all()
    audit = read(cfg, "pair_audit")
    assert set(audit["pair_id"]) == set(form.index[form["decision"] != ""])


def test_pair_status_follows_the_rules(pairs):
    for row in pairs.itertuples():
        if "issue_list" in row.source or "sha256" in row.source:
            expected = "pasti"
        elif row.decision == "different":
            expected = "beda"
        else:
            expected = "pasti" if row.pair_type in ("copy", "lesion") else "ragu"
        assert row.pair_status == expected, row.pair_id


def test_merging_again_changes_nothing(cfg):
    table = merge_answers(read(cfg, "pair_candidates", dtype=str), read(cfg, "pair_review"))
    path = ROOT / cfg["paths"]["pair_candidates"]
    assert table.to_csv(index=False, lineterminator="\n") == path.read_text()


# Groups and splits


def test_each_raw_image_has_one_fold(cfg, splits, groups, raw):
    assert list(splits["image_id"]) == list(groups["image_id"]) == list(raw["image_id"])
    assert splits["image_id"].is_unique and len(splits) == cfg["expected"]["total_raw"]
    assert set(splits["fold"]) == set(range(cfg["split"]["n_folds"]))
    assert set(splits["label"]) == {"benign", "malignant"}
    assert splits["is_clean"].sum() == cfg["expected"]["total_clean"]
    for column in ("label", "is_clean", "has_annotation"):
        assert (splits[column] == raw[column]).all()
    assert (splits["group_id"] == groups["group_id"]).all()


def test_no_group_is_in_two_folds(splits):
    assert (splits.groupby("group_id")["fold"].nunique() == 1).all()


def test_groups_follow_the_representative(groups, pairs, raw):
    info, table = raw.set_index("image_id"), groups.set_index("image_id")
    for row in table.itertuples():
        rep = info.loc[row.representative_id]
        assert row.group_id == f"{rep['label']}_block_{(rep['file_number'] - 1) // 10:02d}"
    copies = pairs[pairs["source"].str.contains(KNOWN)]
    rep = table["representative_id"]
    assert (copies["image_id_a"].map(rep) == copies["image_id_b"].map(rep)).all()
    for rep_id, members in groups.groupby("representative_id")["image_id"]:
        clean = [i for i in members if info.at[i, "is_clean"]]
        lowest = min(info.at[i, "file_number"] for i in members)
        assert clean == [rep_id] or (not clean and info.at[rep_id, "file_number"] == lowest)


def test_split_is_balanced_and_uses_the_first_accepted_seed(cfg, splits, raw, groups):
    table = fold_balance(splits)
    assert table["clean_images"].between(82, 101).all()
    assert table["malignant_share"].between(0.32, 0.38).all()
    assert table["annotation_share"].between(0.22, 0.33).all()
    _, seed = make_splits(raw, groups, cfg["split"])
    if seed:
        with pytest.raises(SystemExit, match="Stopping"):
            make_splits(raw, groups, {**cfg["split"], "seeds": [0, seed - 1]})


def test_unbalanced_split_is_rejected(cfg, splits):
    moved = splits.assign(fold=splits["fold"].replace(1, 0))
    assert is_balanced(splits, cfg["split"]) and not is_balanced(moved, cfg["split"])


# Purge


@pytest.mark.parametrize("status", ["pasti", "ragu"])
def test_no_pair_between_test_images_and_training_data(splits, purge, pairs, status):
    fold = splits.set_index("image_id")["fold"]
    clean = set(splits.loc[splits["is_clean"], "image_id"])
    copies = {i: {i} for i in fold.index}
    for a, b in pairs.loc[pairs["source"].str.contains(KNOWN), ["image_id_a", "image_id_b"]].values:
        copies[a].add(b)
        copies[b].add(a)
    train = {k: training_ids(splits, purge, k) for k in range(5)}
    chosen = pairs[pairs["pair_status"] == status]
    assert len(chosen) > 0
    for row in chosen.itertuples():
        for one, other in ((row.image_id_a, row.image_id_b), (row.image_id_b, row.image_id_a)):
            for test in copies[one] & clean:
                assert not (copies[one] | copies[other]) & train[fold[test]], row.pair_id


def test_no_chain_of_certain_pairs_between_test_images_and_training_data(splits, purge, pairs):
    train = {k: training_ids(splits, purge, k) for k in range(5)}
    for row in splits[splits["is_clean"]].itertuples():
        assert not linked_by_certain_pairs(row.image_id, pairs) & train[row.fold], row.image_id


def test_chain_reason_is_kept_apart_from_direct_and_uncertain_pairs(purge):
    reasons = purge["reason"].str.split("+")
    assert reasons.map(lambda r: "pair_pasti_chain" in r).any()
    assert not reasons.map(lambda r: {"pair_pasti", "pair_pasti_chain"} <= set(r)).any()


def test_no_close_file_numbers_between_test_images_and_training_data(splits, purge, groups, raw):
    info = raw.set_index("image_id")
    rep = groups.set_index("image_id")["representative_id"]
    label, number = rep.map(info["label"]), rep.map(info["file_number"])
    for k in range(5):
        train = sorted(training_ids(splits, purge, k))
        for test in splits.loc[splits["is_clean"] & (splits["fold"] == k), "image_id"]:
            close = (label[train] == label[test]) & ((number[train] - number[test]).abs() <= 2)
            assert not close.any(), test


def test_purge_lists_only_images_outside_the_test_fold(splits, purge):
    fold = splits.set_index("image_id")["fold"]
    assert list(purge.columns) == ["fold", "image_id", "reason"]
    assert not purge.duplicated(["fold", "image_id"]).any()
    assert (purge["image_id"].map(fold) != purge["fold"]).all()


def test_enough_clean_training_images(cfg, splits, purge):
    report = fold_report(splits, purge)
    assert (report["train_clean_after"] >= cfg["purge"]["min_clean_train"]).all()
    for row in report.itertuples():
        assert row.train_raw_after == len(training_ids(splits, purge, row.fold))
    saved = pd.read_csv(ROOT / cfg["paths"]["results"] / "fold_report.csv")
    pd.testing.assert_frame_equal(saved, report, check_dtype=False)


def test_purge_rules_on_a_small_example():
    names = ["b01", "b02", "b05", "b09", "b20", "b30", "m01"]
    raw = pd.DataFrame(
        {
            "image_id": names,
            "label": ["benign"] * 6 + ["malignant"],
            "file_number": [1, 2, 5, 9, 20, 30, 1],
            "is_clean": [True, True, True, False, True, True, True],
        }
    )
    rows = [
        ("b05", "b09", "issue_list", "pasti"),  # b09 is a copy of b05
        ("b01", "b09", "phash", "ragu"),  # so b01 is also paired with b05
        ("b01", "b20", "phash", "pasti"),
        ("b01", "b30", "phash", "beda"),
    ]
    pairs = pd.DataFrame(rows, columns=["image_id_a", "image_id_b", "source", "pair_status"])
    groups = make_groups(raw, pairs, 1)
    splits = pd.DataFrame({"image_id": names, "fold": [0, 1, 1, 1, 1, 1, 1]})
    purge = make_purge(raw, groups, splits, pairs, 2)
    assert purge[purge["fold"] == 0].values.tolist() == [
        [0, "b02", "adjacent_number"],
        [0, "b05", "pair_ragu"],
        [0, "b09", "pair_ragu"],
        [0, "b20", "pair_pasti"],
    ]
    assert purge.loc[purge["fold"] == 1, "image_id"].tolist() == ["b01"]


def test_chain_and_scenario_a_on_a_small_example():
    names = ["b01", "b11", "b21", "b31", "b41", "b51"]
    raw = pd.DataFrame(
        {
            "image_id": names,
            "label": "benign",
            "file_number": [1, 11, 21, 31, 41, 51],
            "is_clean": [True, True, True, False, True, True],
        }
    )
    rows = [
        ("b01", "b11", "phash", "pasti"),
        ("b11", "b21", "phash", "pasti"),
        ("b21", "b31", "issue_list", "pasti"),  # b31 is a copy of b21
        ("b01", "b21", "phash", "ragu"),
        ("b21", "b41", "phash", "beda"),
    ]
    pairs = pd.DataFrame(rows, columns=["image_id_a", "image_id_b", "source", "pair_status"])
    groups = make_groups(raw, pairs, 1)
    splits = raw[["image_id", "label", "is_clean"]].assign(fold=[0, 1, 1, 1, 1, 0])
    purge = make_purge(raw, groups, splits, pairs, 2)
    assert purge[purge["fold"] == 0].values.tolist() == [
        [0, "b11", "pair_pasti"],
        [0, "b21", "pair_pasti_chain+pair_ragu"],
        [0, "b31", "pair_pasti_chain+pair_ragu"],
    ]
    # b11 and b21 are clean images of test fold 1, so scenario A leaves them out.
    assert scenario_a_twins(splits, pairs) == {0: {"b11", "b21", "b31"}, 1: {"b01", "b31"}}
    report = scenario_a_report(splits, pairs)
    assert report["test_images_with_twin"].tolist() == [1, 2]


def test_scenario_a_adds_all_twins_but_no_test_image(cfg, splits, purge, pairs):
    clean = set(splits.loc[splits["is_clean"], "image_id"])
    label = splits.set_index("image_id")["label"]
    report = scenario_a_report(splits, pairs)
    for k, added in scenario_a_twins(splits, pairs).items():
        test = clean & set(splits.loc[splits["fold"] == k, "image_id"])
        expected = set().union(*(linked_by_certain_pairs(t, pairs) for t in test)) - test
        train = training_ids(splits, purge, k)
        assert added == expected and not added & (test | train)
        # Scenario B has enough images of each class to give up the same number.
        for name in ("benign", "malignant"):
            assert sum(label[i] == name for i in added) < sum(label[i] == name for i in train)
    saved = pd.read_csv(ROOT / cfg["paths"]["results"] / "scenario_a_report.csv")
    pd.testing.assert_frame_equal(saved, report, check_dtype=False)


def test_rebuild_is_identical(cfg, raw, pairs):
    groups = make_groups(raw, pairs, cfg["split"]["block_size"])
    splits, _ = make_splits(raw, groups, cfg["split"])
    purge = make_purge(raw, groups, splits, pairs, cfg["purge"]["max_file_gap"])
    for key, table in (("groups", groups), ("splits", splits), ("purge", purge)):
        path = ROOT / cfg["paths"][key]
        assert table.to_csv(index=False, lineterminator="\n") == path.read_text(), key


# External data lock


@pytest.mark.parametrize("name", ["breast", "busbra"])
def test_external_reader_needs_the_freeze_file(cfg, name, tmp_path):
    with pytest.raises(ExternalDataLocked):
        external_root(cfg, name, tmp_path)
    (tmp_path / "FREEZE.json").write_text("{}")
    assert external_root(cfg, name, tmp_path) == tmp_path / cfg["paths"][f"{name}_root"]


def test_phase_1_scripts_are_locked_too(cfg, monkeypatch):
    # FREEZE.json exists since Phase 6, so the scripts look for a file that does not.
    cfg = {**cfg, "paths": {**cfg["paths"], "freeze": "no_such_freeze_file.json"}}
    monkeypatch.setattr(busbra_overlay_sheet, "load_config", lambda: cfg)
    for call in (
        lambda: record_external.record_breast(cfg),
        lambda: record_external.record_busbra(cfg),
        busbra_overlay_sheet.main,
    ):
        with pytest.raises(ExternalDataLocked):
            call()
