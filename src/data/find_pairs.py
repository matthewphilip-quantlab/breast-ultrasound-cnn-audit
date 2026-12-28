"""List known and candidate twin pairs among the 647 raw BUSI images.

Labels are never used to find or rank pairs. Pair sheets show only pair IDs.

Run: python -m src.data.find_pairs
"""

import json
from itertools import combinations

import imagehash
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision.models import ResNet18_Weights, resnet18

from src.data.common import ROOT, load_config
from src.data.issue_list import read_issue_list

WAVE2_SOURCES = ("pixel_correlation", "adjacent_file")  # added by find_pairs_wave2.py


def load_gray(path):
    """Load an image as grayscale, with transparency composited on black."""
    with Image.open(path) as im:
        if "A" in im.getbands() or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
        return im.convert("L")


def pad_to_square(im, size):
    """Resize with the aspect ratio kept and pad with black to size x size."""
    return ImageOps.pad(im, (size, size), method=Image.Resampling.BILINEAR, color=0)


def phash_bits(images, hash_size):
    """Return one row of perceptual hash bits per image."""
    return np.stack([imagehash.phash(im, hash_size=hash_size).hash.ravel() for im in images])


def embed(images, weights_name, input_size, batch_size):
    """Return L2-normalised features of a frozen ImageNet ResNet-18 (CPU)."""
    weights = ResNet18_Weights[weights_name]
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    norm = weights.transforms()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (norm.mean, norm.std))
    x = np.stack([np.asarray(pad_to_square(im, input_size)) for im in images])
    x = torch.from_numpy(x.astype(np.float32) / 255).unsqueeze(1)
    with torch.inference_mode():
        parts = [model((b.expand(-1, 3, -1, -1) - mean) / std) for b in x.split(batch_size)]
    features = torch.cat(parts).double().numpy()
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def known_pairs(rows, manifest):
    """Return {(id_a, id_b): sources} from the issue list and equal checksums."""
    raw = set(manifest["image_id"])
    pairs = {}
    for row in rows:
        for pair in combinations(sorted(raw & set(row.image_ids)), 2):
            pairs.setdefault(pair, []).append("issue_list")
    for _, ids in manifest.groupby("sha256")["image_id"]:
        for pair in combinations(sorted(ids), 2):
            pairs.setdefault(pair, []).append("sha256")
    return pairs


def rank_pairs(ids, bits, features):
    """Score all pairs. A pair's score is its better rank of the two measures."""
    a, b = np.triu_indices(len(ids), k=1)
    signs = bits.astype(np.int32) * 2 - 1
    distance = (bits.shape[1] - (signs @ signs.T)[a, b]) // 2
    cosine = np.round((features @ features.T)[a, b], 6)
    table = pd.DataFrame({"a": a, "b": b, "hash_distance": distance, "cosine": cosine})
    table["image_id_a"], table["image_id_b"] = ids[a], ids[b]
    table["rank_hash"] = table["hash_distance"].rank(method="min")
    table["rank_cosine"] = table["cosine"].rank(method="min", ascending=False)
    table["score"] = table[["rank_hash", "rank_cosine"]].min(axis=1)
    order = ["score", "rank_cosine", "rank_hash", "a", "b"]
    return table.sort_values(order, ignore_index=True)


def draw_sheets(review, paths, cfg, out_dir):
    """Draw pairs side by side, labelled with the pair ID only."""
    width, height = cfg["sheet_cell"]
    per_sheet, header, gap = cfg["pairs_per_sheet"], 34, 10
    font = ImageFont.load_default(size=22)
    # IDs sort by class name, so a random side avoids hinting at the label.
    swap = np.random.default_rng(cfg["display_seed"]).random(len(review)) < 0.5
    out_dir.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(review), per_sheet):
        chunk = review.iloc[start : start + per_sheet]
        sheet = Image.new("L", (2 * width + 3 * gap, len(chunk) * (height + header + gap)), 255)
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(chunk.itertuples()):
            top = k * (height + header + gap)
            draw.text((gap, top + 4), row.pair_id, fill=0, font=font)
            pair = [row.image_id_a, row.image_id_b]
            for side, image_id in enumerate(pair[::-1] if swap[start + k] else pair):
                cell = ImageOps.pad(load_gray(ROOT / paths[image_id]), (width, height), color=0)
                sheet.paste(cell, (gap + side * (width + gap), top + header))
        sheet.save(out_dir / f"sheet_{start // per_sheet + 1:02d}.png")


def main():
    """Write pair candidates, the review form, the sheets and a summary."""
    cfg = load_config()
    paths, params = cfg["paths"], cfg["pairs"]
    review_path = ROOT / paths["pair_review"]
    if review_path.exists():
        done = pd.read_csv(review_path, keep_default_na=False)
        if (done[["decision", "note"]] != "").any(axis=None):
            raise SystemExit("pair_review.csv already has answers. Refusing to overwrite it.")
    candidates_path = ROOT / paths["pair_candidates"]
    if candidates_path.exists():
        sources = pd.read_csv(candidates_path, keep_default_na=False)["source"]
        if sources.isin(WAVE2_SOURCES).any():
            raise SystemExit("pair_candidates.csv holds wave 2. Refusing to overwrite it.")

    manifest = pd.read_csv(ROOT / paths["manifest"], keep_default_na=False)
    manifest = manifest[manifest["is_raw"]].sort_values("image_id", ignore_index=True)
    ids = manifest["image_id"].to_numpy()
    images = [load_gray(ROOT / p) for p in manifest["path"]]
    bits = phash_bits(images, params["phash_size"])
    features = embed(
        images, params["embedding_weights"], params["input_size"], params["batch_size"]
    )

    table = rank_pairs(ids, bits, features)
    known = known_pairs(read_issue_list(ROOT / paths["busi_issue_list"]), manifest)
    keys = list(zip(table["image_id_a"], table["image_id_b"]))
    table["source"] = ["+".join(known.get(k, [])) for k in keys]
    is_known = table["source"] != ""

    known_table = table[is_known].sort_values(["image_id_a", "image_id_b"]).copy()
    known_table["decision"] = "same"
    known_table["pair_type"] = "copy"
    review = table[~is_known].head(params["n_review"]).copy()
    review["source"] = np.select(
        [review["rank_hash"] < review["rank_cosine"], review["rank_hash"] > review["rank_cosine"]],
        ["phash", "embedding"],
        default="phash+embedding",
    )
    review["decision"] = ""
    review["pair_type"] = ""  # copied later from the note column of the review form
    pairs = pd.concat([known_table, review], ignore_index=True)
    pairs.insert(0, "pair_id", [f"P{i:04d}" for i in range(1, len(pairs) + 1)])
    columns = ["pair_id", "image_id_a", "image_id_b", "source", "hash_distance", "cosine"]
    columns += ["decision", "pair_type"]
    pairs[columns].to_csv(ROOT / paths["pair_candidates"], index=False, lineterminator="\n")

    review = pairs[pairs["decision"] == ""]
    review[["pair_id", "decision"]].assign(note="").to_csv(
        review_path, index=False, lineterminator="\n"
    )
    draw_sheets(review, dict(zip(ids, manifest["path"])), params, ROOT / paths["pair_sheets"])

    last_score = review["score"].max()
    quantiles = [0, 0.1, 0.5, 0.9, 1]
    summary = {
        "n_images": len(ids),
        "n_pairs_total": len(table),
        "known_pairs_by_source": known_table["source"].value_counts().to_dict(),
        "review_pairs_by_source": review["source"].value_counts().to_dict(),
        "known_pairs_scoring_at_least_as_similar_as_last_review_pair": int(
            (known_table["score"] <= last_score).sum()
        ),
        "quantiles": quantiles,
        "known_hash_distance": known_table["hash_distance"].quantile(quantiles).tolist(),
        "known_cosine": known_table["cosine"].quantile(quantiles).tolist(),
        "review_hash_distance": review["hash_distance"].quantile(quantiles).tolist(),
        "review_cosine": review["cosine"].quantile(quantiles).tolist(),
        "display_seed": params["display_seed"],
    }
    out = ROOT / paths["results"] / "pair_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
