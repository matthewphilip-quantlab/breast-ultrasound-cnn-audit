"""Copy Philip's pair answers into the candidate table and compare them with the AI.

pair_status values, as defined by Philip in DECISIONS.md:
  pasti (certain)   issue list, equal checksum, or Philip answered copy or lesion
  ragu (uncertain)  Philip answered unsure, or did not review the pair
  beda (different)  Philip answered different

Run: python -m src.data.merge_reviews
"""

import json

import pandas as pd

from src.data.common import ROOT, load_config
from src.data.review_pairs import CHOICES

CERTAIN, UNCERTAIN, DIFFERENT = "pasti", "ragu", "beda"
STATUS = {"copy": CERTAIN, "lesion": CERTAIN, "unsure": UNCERTAIN, "different": DIFFERENT}
REVIEWER = "philip"


def choice_of(table):
    """Turn the decision and note columns into copy, lesion, unsure or different."""
    names = {answer: choice for choice, answer in CHOICES.items()}
    return pd.Series([names[k] for k in zip(table["decision"], table["note"])], table.index)


def merge_answers(candidates, review):
    """Return the candidate table with answers, reviewed_by and pair_status."""
    table = candidates.copy()
    known = table["source"].str.contains("issue_list|sha256")
    if set(table.loc[~known, "pair_id"]) != set(review["pair_id"]):
        raise ValueError("The review form and the candidate table list different pairs")
    done = review[review["decision"] != ""].set_index("pair_id")
    choices = choice_of(done)
    reviewed = table["pair_id"].isin(done.index)
    ids = table.loc[reviewed, "pair_id"]
    table.loc[reviewed, "decision"] = ids.map(done["decision"])
    table.loc[reviewed, "pair_type"] = ids.map(done["note"])
    table["reviewed_by"] = reviewed.map({True: REVIEWER, False: ""})
    table["pair_status"] = UNCERTAIN
    table.loc[known, "pair_status"] = CERTAIN
    table.loc[reviewed, "pair_status"] = ids.map(choices.map(STATUS))
    return table


def compare_answers(review, ai_by_wave, excluded):
    """Return a cross table per wave and the agreement without excluded pairs."""
    done = review[review["decision"] != ""]
    done = done.assign(philip=choice_of(done))[["pair_id", "philip"]]
    ai = pd.concat([t.assign(ai=choice_of(t), wave=w) for w, t in ai_by_wave.items()])
    both = done.merge(ai[["pair_id", "wave", "ai"]], on="pair_id", validate="one_to_one")
    order = list(CHOICES)
    counts = both.groupby(["wave", "ai", "philip"]).size().unstack(fill_value=0)
    index = pd.MultiIndex.from_product([list(ai_by_wave), order], names=["wave", "ai"])
    counts = counts.reindex(index=index, columns=order, fill_value=0).reset_index()

    used = both[~both["pair_id"].isin(excluded)]
    waves = [(f"wave_{w}", used[used["wave"] == w]) for w in ai_by_wave] + [("all", used)]
    agreement = {}
    for name, part in waves:
        same_choice = part["ai"] == part["philip"]
        same_decision = (part["ai"] == "different") == (part["philip"] == "different")
        agreement[name] = {
            "n_pairs": len(part),
            "n_same_decision": int(same_decision.sum()),
            "percent_same_decision": round(100 * float(same_decision.mean()), 1),
            "n_same_choice": int(same_choice.sum()),
            "percent_same_choice": round(100 * float(same_choice.mean()), 1),
        }
    sample = both[both["ai"] == "different"]
    missed = {
        f"wave_{w}": {
            "n_sampled": int((sample["wave"] == w).sum()),
            "n_same_by_philip": int(
                ((sample["wave"] == w) & (sample["philip"] != "different")).sum()
            ),
        }
        for w in ai_by_wave
    }
    return counts, {
        "excluded_from_agreement": list(excluded),
        "agreement": agreement,
        "different_sample": missed,
    }


def main():
    """Update pair_candidates.csv and write the comparison tables."""
    cfg = load_config()
    paths, out = cfg["paths"], ROOT / cfg["paths"]["results"]

    def read(key):
        return pd.read_csv(ROOT / paths[key], keep_default_na=False)

    review = read("pair_review")
    # cosine stays text, so its digits are written back unchanged
    candidates = pd.read_csv(ROOT / paths["pair_candidates"], keep_default_na=False, dtype=str)
    table = merge_answers(candidates, review)
    table.to_csv(ROOT / paths["pair_candidates"], index=False, lineterminator="\n")

    ai = {1: read("pair_review_ai"), 2: read("pair_review_ai_wave2")}
    counts, summary = compare_answers(review, ai, cfg["pair_status"]["excluded_from_agreement"])
    counts.to_csv(out / "review_agreement.csv", index=False, lineterminator="\n")
    summary["pair_status"] = table["pair_status"].value_counts().to_dict()
    summary["n_not_reviewed"] = int((review["decision"] == "").sum())
    (out / "review_agreement.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(counts.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
