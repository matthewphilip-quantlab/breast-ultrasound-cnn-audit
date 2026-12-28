"""Tests for the blind AI rating and the audit list."""

import pandas as pd
import pytest

from src.data.ai_review import choose_audit_pairs, combine_passes, pass_codes, read_ratings
from src.data.common import ROOT
from src.data.review_pairs import CHOICES


@pytest.fixture(scope="module")
def ai(cfg):
    return pd.read_csv(ROOT / cfg["paths"]["pair_review_ai"], keep_default_na=False)


@pytest.fixture(scope="module")
def pair_ids(cfg):
    form = pd.read_csv(ROOT / cfg["paths"]["pair_review"], keep_default_na=False)
    return sorted(form["pair_id"])


def test_ai_file_matches_the_ratings(cfg, ai, pair_ids):
    assert list(ai.columns) == ["pair_id", "decision", "note", "reason"]
    assert list(ai["pair_id"]) == pair_ids
    assert set(zip(ai["decision"], ai["note"])) <= set(CHOICES.values())
    first, repeat = (read_ratings(cfg, name, pair_ids) for name in ("first", "repeat"))
    table, _ = combine_passes(first, repeat)
    expected = [CHOICES[c] for c in table.loc[pair_ids, "choice"]]
    assert list(zip(ai["decision"], ai["note"])) == expected


def test_audit_list_has_all_same_pairs_and_no_answers(cfg, ai):
    audit = pd.read_csv(ROOT / cfg["paths"]["pair_audit"])
    assert list(audit.columns) == ["pair_id"] and audit["pair_id"].is_unique
    chosen = ai[ai["pair_id"].isin(audit["pair_id"])]
    assert (chosen["decision"] == "same").sum() == (ai["decision"] == "same").sum()
    n_different = cfg["ai_review"]["n_audit_different"]
    assert (chosen["decision"] == "different").sum() == n_different
    assert list(audit["pair_id"]) == choose_audit_pairs(ai, cfg["ai_review"])


def test_codes_are_reproducible_and_cover_every_pair(cfg, pair_ids):
    codes = pass_codes(pair_ids, cfg["ai_review"], "first")
    assert codes == pass_codes(pair_ids, cfg["ai_review"], "first")
    assert sorted(codes.values()) == pair_ids and list(codes.values()) != pair_ids
    assert len(pass_codes(pair_ids, cfg["ai_review"], "repeat")) == cfg["ai_review"]["n_repeat"]


def test_inconsistent_answers_become_unsure():
    first = pd.DataFrame(
        {"choice": ["copy", "different", "lesion"], "reason": ["x", "y", "z"]},
        index=["P1", "P2", "P3"],
    )
    repeat = pd.DataFrame({"choice": ["lesion", "different"], "reason": "r"}, index=["P1", "P2"])
    table, summary = combine_passes(first, repeat)
    assert table["choice"].to_dict() == {"P1": "unsure", "P2": "different", "P3": "lesion"}
    assert (summary["n_consistent_choice"], summary["n_consistent_decision"]) == (1, 2)
