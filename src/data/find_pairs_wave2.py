"""Append the second wave of twin pair candidates, ranked by pixel correlation.

Wave 1 (find_pairs.py) missed some images of the same lesion. This script adds
new rows after the existing ones and never rewrites them. Labels are used only
to find neighbouring files of the same class, as Philip decided. They are not
used to rank pairs, and are not shown to a reviewer.

Run: python -m src.data.find_pairs_wave2
"""

import random

import numpy as np
import pandas as pd
from PIL import Image

from src.data.common import ROOT, load_config
from src.data.find_pairs import WAVE2_SOURCES, embed, load_gray, phash_bits


def pixel_correlation(images, size):
    """Return the Pearson correlation matrix of size x size thumbnails."""
    small = [im.resize((size, size), Image.Resampling.BILINEAR) for im in images]
    x = np.stack([np.asarray(im, dtype=np.float64).ravel() for im in small])
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def select_pairs(manifest, correlation, listed, params):
    """Return the new pairs: the top of all pairs, then the top of close files."""
    ids = manifest["image_id"].to_numpy()
    a, b = np.triu_indices(len(ids), k=1)
    table = pd.DataFrame({"a": a, "b": b, "image_id_a": ids[a], "image_id_b": ids[b]})
    table["correlation"] = np.round(correlation[a, b], 6)
    label, number = manifest["label"].to_numpy(), manifest["file_number"].to_numpy()
    gap = np.abs(number[a] - number[b])
    table["close"] = (label[a] == label[b]) & (gap <= params["max_file_gap"])
    keys = pd.Series(list(zip(table["image_id_a"], table["image_id_b"])))
    table = table[~keys.isin(listed)]
    table = table.sort_values(["correlation", "a", "b"], ascending=[False, True, True])
    top = table.head(params["n_top"]).assign(source=WAVE2_SOURCES[0])
    rest = table.drop(top.index)
    adjacent = rest[rest["close"]].head(params["n_adjacent"]).assign(source=WAVE2_SOURCES[1])
    return pd.concat([top, adjacent], ignore_index=True)


def append_rows(path, rows):
    """Add rows to a CSV without touching the bytes already in it."""
    text = path.read_bytes()
    if not text.endswith(b"\n"):
        raise ValueError(f"{path.name} does not end with a newline")
    header = text.decode("utf-8").split("\n", 1)[0].split(",")
    added = rows[header].to_csv(index=False, header=False, lineterminator="\n")
    path.write_bytes(text + added.encode("utf-8"))


def main():
    """Append the new pairs to the candidates and to the review form."""
    cfg = load_config()
    paths, params = cfg["paths"], cfg["pairs_wave2"]
    old = pd.read_csv(ROOT / paths["pair_candidates"], keep_default_na=False)
    if old["source"].isin(WAVE2_SOURCES).any():
        raise SystemExit("Wave 2 is already in pair_candidates.csv.")

    manifest = pd.read_csv(ROOT / paths["manifest"], keep_default_na=False)
    manifest = manifest[manifest["is_raw"]].sort_values("image_id", ignore_index=True)
    images = [load_gray(ROOT / p) for p in manifest["path"]]
    listed = set(zip(old["image_id_a"], old["image_id_b"]))
    correlation = pixel_correlation(images, params["thumbnail_size"])
    new = select_pairs(manifest, correlation, listed, params)

    # The wave 1 measures are filled in too, so the table stays complete.
    first = cfg["pairs"]
    bits = phash_bits(images, first["phash_size"])
    features = embed(images, first["embedding_weights"], first["input_size"], first["batch_size"])
    a, b = new["a"].to_numpy(), new["b"].to_numpy()
    new["hash_distance"] = (bits[a] != bits[b]).sum(axis=1)
    new["cosine"] = np.round((features[a] * features[b]).sum(axis=1), 6)

    start = int(old["pair_id"].str[1:].astype(int).max()) + 1
    numbers = list(range(start, start + len(new)))
    random.Random(params["id_seed"]).shuffle(numbers)
    new["pair_id"] = [f"P{i:04d}" for i in numbers]
    new = new.sort_values("pair_id").assign(decision="", pair_type="", note="")

    append_rows(ROOT / paths["pair_candidates"], new)
    append_rows(ROOT / paths["pair_review"], new)
    new[["pair_id", "source", "correlation"]].to_csv(
        ROOT / paths["pair_scores_wave2"], index=False, lineterminator="\n"
    )
    print(new["source"].value_counts().to_string())
    print(new.groupby("source")["correlation"].agg(["min", "median", "max"]).to_string())


if __name__ == "__main__":
    main()
