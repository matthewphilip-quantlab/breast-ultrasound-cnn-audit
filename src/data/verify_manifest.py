"""Compare the BUSI manifest with the PRD counts and check file integrity.

Run: python -m src.data.verify_manifest
Exits with status 1 if any count differs from the PRD.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image

from src.data.common import ROOT, load_config
from src.data.issue_list import read_issue_list


def count_table(manifest, expected):
    """Return expected, actual and difference for every count in the PRD."""
    rows = []

    def add(label, quantity, want, mask):
        rows.append((label, quantity, want, int(mask.sum()), int(mask.sum()) - want))

    for label in ("benign", "malignant", "normal"):
        in_class = manifest["label"] == label
        for quantity, want in expected[label].items():
            if quantity == "original":
                mask = in_class
            elif quantity == "clean":
                mask = in_class & manifest["is_clean"]
            elif quantity == "clean_no_annotation":
                mask = in_class & manifest["is_clean"] & ~manifest["has_annotation"]
            else:
                mask = in_class & (manifest["removal_reason"] == quantity)
            add(label, quantity, want, mask)
    add("total", "is_raw", expected["total_raw"], manifest["is_raw"])
    add("total", "is_clean", expected["total_clean"], manifest["is_clean"])
    return pd.DataFrame(rows, columns=["label", "quantity", "expected", "actual", "difference"])


def sets_without_clean_image(rows, manifest):
    """Return copy sets of raw images, and those that keep no clean image."""
    clean = set(manifest.loc[manifest["is_clean"], "image_id"])
    raw = set(manifest.loc[manifest["is_raw"], "image_id"])
    sets = [r for r in rows if len(r.image_ids) > 1 and raw & set(r.image_ids)]
    return sets, [r for r in sets if not clean & set(r.image_ids)]


def check_files(row):
    """Decode one image and its masks and return a list of problems."""
    problems = []
    for path in [row.path, *filter(None, row.mask_paths.split(";"))]:
        try:
            with Image.open(ROOT / path) as im:
                im.load()
                if im.size != (row.width, row.height):
                    problems.append(("mask_size_mismatch", row.image_id, path, str(im.size)))
        except Exception as error:  # any decoding failure counts as a corrupt file
            problems.append(("corrupt_file", row.image_id, path, repr(error)))
    if row.n_masks == 0:
        problems.append(("no_mask", row.image_id, row.path, ""))
    return problems


def main():
    """Write the count table and the integrity report."""
    cfg = load_config()
    out = ROOT / cfg["paths"]["results"]
    manifest = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)

    counts = count_table(manifest, cfg["expected"])
    counts.to_csv(out / "count_check.csv", index=False, lineterminator="\n")
    print(counts.to_string(index=False))

    rows = read_issue_list(ROOT / cfg["paths"]["busi_issue_list"])
    sets, empty = sets_without_clean_image(rows, manifest)
    with ThreadPoolExecutor(4) as pool:
        problems = [p for found in pool.map(check_files, manifest.itertuples()) for p in found]
    columns = ["problem", "image_id", "path", "detail"]
    pd.DataFrame(problems, columns=columns).to_csv(
        out / "file_problems.csv", index=False, lineterminator="\n"
    )
    summary = {
        "copy_sets_with_raw_images": len(sets),
        "copy_sets_without_clean_image": len(empty),
        "copy_sets_without_clean_image_by_objection": pd.Series(
            [r.objection or "none" for r in empty], dtype=str
        ).value_counts().to_dict(),
        "sets_without_clean_image": [list(r.image_ids) for r in empty],
        "file_problems": pd.Series([p[0] for p in problems], dtype=str).value_counts().to_dict(),
        "image_modes": manifest["mode"].value_counts().to_dict(),
        "images_with_multiple_masks": int((manifest["n_masks"] > 1).sum()),
        "width_range_all_780": [int(manifest["width"].min()), int(manifest["width"].max())],
        "height_range_all_780": [int(manifest["height"].min()), int(manifest["height"].max())],
    }
    (out / "manifest_checks.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "sets_without_clean_image"}, indent=2))
    sys.exit(int((counts["difference"] != 0).any()))


if __name__ == "__main__":
    main()
