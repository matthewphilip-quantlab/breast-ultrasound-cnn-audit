"""Tests for the blind AI rating and the audit list."""

import pandas as pd
import pytest

from src.data.ai_review import (
    PASSES,
    WAVES,
    choose_audit_pairs,
    combine_passes,
    combined_audit_pairs,
    pass_codes,
    read_ratings,
    wave_pair_ids,
)
from src.data.common import ROOT
from src.data.review_pairs import CHOICES


def read_ai(cfg, wave):
    return pd.read_csv(ROOT / cfg["paths"][WAVES[wave][2]], keep_default_na=False)


@pytest.mark.parametrize("wave", WAVES)
def test_ai_file_matches_the_ratings(cfg, wave):
    ai, pair_ids = read_ai(cfg, wave), wave_pair_ids(cfg, wave)
    assert list(ai.columns) == ["pair_id", "decision", "note", "reason"]
    assert list(ai["pair_id"]) == pair_ids
    first, repeat = (read_ratings(cfg, name, pair_ids, wave) for name in PASSES)
    table, _ = combine_passes(first, repeat)
    expected = [CHOICES[c] for c in table.loc[pair_ids, "choice"]]
    assert list(zip(ai["decision"], ai["note"])) == expected


@pytest.mark.parametrize("wave", WAVES)
def test_audit_has_all_same_pairs_and_the_different_sample(cfg, wave):
    ai, params = read_ai(cfg, wave), cfg[WAVES[wave][0]]
    audit = pd.read_csv(ROOT / cfg["paths"]["pair_audit"])
    chosen = ai[ai["pair_id"].isin(audit["pair_id"])]
    assert (chosen["decision"] == "same").sum() == (ai["decision"] == "same").sum()
    assert (chosen["decision"] == "different").sum() == params["n_audit_different"]
    assert set(chosen["pair_id"]) == set(choose_audit_pairs(ai, params))


def test_audit_list_is_mixed_and_holds_no_answers(cfg):
    audit = pd.read_csv(ROOT / cfg["paths"]["pair_audit"])
    assert list(audit.columns) == ["pair_id"] and audit["pair_id"].is_unique
    assert list(audit["pair_id"]) == combined_audit_pairs(cfg)
    in_wave2 = audit["pair_id"].isin(wave_pair_ids(cfg, 2))
    assert in_wave2.head(40).any() and not in_wave2.head(40).all()


@pytest.mark.parametrize("wave", WAVES)
def test_codes_are_reproducible_and_cover_every_pair(cfg, wave):
    pair_ids, params = wave_pair_ids(cfg, wave), cfg[WAVES[wave][0]]
    codes = pass_codes(pair_ids, params, "first", wave)
    assert codes == pass_codes(pair_ids, params, "first", wave)
    assert sorted(codes.values()) == pair_ids and list(codes.values()) != pair_ids
    assert len(pass_codes(pair_ids, params, "repeat", wave)) == params["n_repeat"]


def test_inconsistent_answers_become_unsure():
    first = pd.DataFrame(
        {"choice": ["copy", "different", "lesion"], "reason": ["x", "y", "z"]},
        index=["P1", "P2", "P3"],
    )
    repeat = pd.DataFrame({"choice": ["lesion", "different"], "reason": "r"}, index=["P1", "P2"])
    table, summary = combine_passes(first, repeat)
    assert table["choice"].to_dict() == {"P1": "unsure", "P2": "different", "P3": "lesion"}
    assert (summary["n_consistent_choice"], summary["n_consistent_decision"]) == (1, 2)
