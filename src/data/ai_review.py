"""Blind first rating of the candidate pairs by Claude, then Philip's audit list.

Pairs are shown under random codes, because pair IDs follow the similarity
ranking. Codes are translated to pair IDs only after a pass is complete.
Ratings are typed in by the rater after looking at each image. No score or
script takes part in a decision.

Wave 1 is the original 200 pairs, wave 2 the 150 added by find_pairs_wave2.py.

Run: python -m src.data.ai_review images 1|2 first|repeat
     python -m src.data.ai_review combine 1|2
     python -m src.data.ai_review audit
"""

import json
import random
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.data.common import ROOT, load_config
from src.data.find_pairs import WAVE2_SOURCES
from src.data.review_pairs import CHOICES, ReviewStore

PASSES = ("first", "repeat")
# Config section, rating folder, output file and code letters of each wave.
WAVES = {
    1: ("ai_review", "ai_ratings", "pair_review_ai", {"first": "A", "repeat": "B"}),
    2: (
        "ai_review_wave2",
        "ai_ratings_wave2",
        "pair_review_ai_wave2",
        {"first": "C", "repeat": "D"},
    ),
}


def wave_pair_ids(cfg, wave):
    """Return the sorted IDs of the pairs to review in one wave."""
    form = pd.read_csv(ROOT / cfg["paths"]["pair_review"], keep_default_na=False)
    table = pd.read_csv(ROOT / cfg["paths"]["pair_candidates"], keep_default_na=False)
    wave2 = set(table.loc[table["source"].isin(WAVE2_SOURCES), "pair_id"])
    return sorted(p for p in form["pair_id"] if (p in wave2) == (wave == 2))


def pass_codes(pair_ids, params, name, wave=1):
    """Return {code: pair_id} for one pass, in a random order with a fixed seed."""
    if name == "first":
        order = random.Random(params["first_pass_seed"]).sample(pair_ids, len(pair_ids))
    else:
        order = random.Random(params["repeat_seed"]).sample(pair_ids, params["n_repeat"])
    return {f"{WAVES[wave][3][name]}{i:03d}": p for i, p in enumerate(order, 1)}


def draw_pairs(cfg, wave, name):
    """Draw one image per pair, labelled with its code only."""
    paths, params = cfg["paths"], cfg[WAVES[wave][0]]
    pair_ids = wave_pair_ids(cfg, wave)
    files = (ROOT / paths[k] for k in ("pair_review", "pair_candidates", "manifest"))
    store = ReviewStore(*files, pair_ids)
    out = ROOT / paths["ai_images"]
    out.mkdir(parents=True, exist_ok=True)
    width, height = params["cell"]
    font = ImageFont.load_default(size=20)
    codes = pass_codes(pair_ids, params, name, wave)
    for code, pair_id in codes.items():
        sheet = Image.new("RGB", (2 * width + 10, height + 28), "white")
        ImageDraw.Draw(sheet).text((6, 2), code, fill="black", font=font)
        # The repeat pass swaps the sides, so the picture is not the same again.
        sides = ("left", "right") if name == "first" else ("right", "left")
        for k, side in enumerate(sides):
            with Image.open(store.images[pair_id][side]) as im:
                cell = ImageOps.pad(im.convert("RGB"), (width, height), color="black")
            sheet.paste(cell, (k * (width + 10), 28))
        sheet.save(out / f"{code}.png")
    print(f"Drew {len(codes)} pairs in {out.relative_to(ROOT)}")


def read_ratings(cfg, name, pair_ids, wave=1):
    """Read one pass of ratings (code, choice, reason) and add the pair IDs."""
    path = ROOT / cfg["paths"][WAVES[wave][1]] / f"ratings_{name}.csv"
    ratings = pd.read_csv(path, keep_default_na=False)
    codes = pass_codes(pair_ids, cfg[WAVES[wave][0]], name, wave)
    if sorted(ratings["code"]) != sorted(codes):
        raise ValueError(f"{path.name} must rate every code exactly once")
    if not ratings["choice"].isin(CHOICES).all() or (ratings["reason"] == "").any():
        raise ValueError(f"{path.name} has an invalid choice or an empty reason")
    return ratings.assign(pair_id=ratings["code"].map(codes)).set_index("pair_id")


def combine_passes(first, repeat):
    """Turn inconsistent answers into unsure and return (table, summary)."""
    table = first[["choice", "reason"]].copy()
    first_choice = first.loc[repeat.index, "choice"]
    changed = repeat.index[repeat["choice"] != first_choice]
    for pair_id in changed:
        table.loc[pair_id, "choice"] = "unsure"
        table.loc[pair_id, "reason"] = (
            f"Inconsistent: first {first_choice[pair_id]}, repeat {repeat.loc[pair_id, 'choice']}. "
            + first.loc[pair_id, "reason"]
        )
    decision_kept = [
        CHOICES[a][0] == CHOICES[b][0] for a, b in zip(first_choice, repeat["choice"])
    ]
    summary = {
        "n_pairs": len(first),
        "first_pass_counts": first["choice"].value_counts().to_dict(),
        "n_repeat": len(repeat),
        "n_consistent_choice": len(repeat) - len(changed),
        "n_consistent_decision": sum(decision_kept),
        "repeat_changes": (first_choice + " -> " + repeat["choice"])[changed]
        .value_counts()
        .to_dict(),
        "final_counts": table["choice"].value_counts().to_dict(),
    }
    return table, summary


def write_ai_review(cfg, wave):
    """Write the final AI answers of one wave and the consistency summary."""
    section, folder, output, _ = WAVES[wave]
    pair_ids = wave_pair_ids(cfg, wave)
    passes = [read_ratings(cfg, name, pair_ids, wave) for name in PASSES]
    table, summary = combine_passes(*passes)
    table = table.loc[pair_ids].reset_index()
    table.insert(1, "decision", [CHOICES[c][0] for c in table["choice"]])
    table.insert(2, "note", [CHOICES[c][1] for c in table["choice"]])
    table.drop(columns="choice").to_csv(
        ROOT / cfg["paths"][output], index=False, lineterminator="\n"
    )
    summary["seeds"] = {k: v for k, v in cfg[section].items() if k.endswith("seed")}
    out = ROOT / cfg["paths"][folder] / "summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def choose_audit_pairs(ai, params):
    """Return all "same" pairs plus random "different" pairs, in random order."""
    rng = random.Random(params["audit_seed"])
    same = sorted(ai.loc[ai["decision"] == "same", "pair_id"])
    different = sorted(ai.loc[ai["decision"] == "different", "pair_id"])
    chosen = same + rng.sample(different, min(params["n_audit_different"], len(different)))
    rng.shuffle(chosen)
    return chosen


def combined_audit_pairs(cfg):
    """Return the audit pairs of both waves, mixed in one random order."""
    chosen = []
    for section, _, output, _ in WAVES.values():
        ai = pd.read_csv(ROOT / cfg["paths"][output], keep_default_na=False)
        chosen += choose_audit_pairs(ai, cfg[section])
    random.Random(cfg["ai_review_wave2"]["audit_seed"]).shuffle(chosen)
    return chosen


def write_audit_list(cfg):
    """Write the pairs Philip has to check. The file holds pair IDs only."""
    chosen = combined_audit_pairs(cfg)
    out = ROOT / cfg["paths"]["pair_audit"]
    pd.DataFrame({"pair_id": chosen}).to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {len(chosen)} pairs to {out.relative_to(ROOT)}")


def main(args):
    """Run one step."""
    cfg = load_config()
    step, wave = args[:1], int(args[1]) if args[1:2] in (["1"], ["2"]) else None
    if step == ["images"] and wave and args[2:] in (["first"], ["repeat"]):
        draw_pairs(cfg, wave, args[2])
    elif step == ["combine"] and wave and len(args) == 2:
        write_ai_review(cfg, wave)
    elif args == ["audit"]:
        write_audit_list(cfg)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
