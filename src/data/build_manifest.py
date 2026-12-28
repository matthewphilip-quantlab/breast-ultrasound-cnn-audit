"""Build data/manifests/manifest_busi.csv, one row per BUSI image.

Run: python -m src.data.build_manifest
"""

import re

import pandas as pd
from PIL import Image

from src.data.common import ROOT, load_config, sha256_file
from src.data.issue_list import make_image_id, read_issue_list

IMAGE_PATTERN = re.compile(r"(benign|malignant|normal) \((\d+)\)\.png")
MASK_PATTERN = re.compile(r"(benign|malignant|normal) \((\d+)\)_mask(?:_(\d+))?\.png")


def issue_flags(rows, objections):
    """Map each image ID to its flags and its single removal reason.

    An objection removes every occurrence in the row and takes priority over
    duplicate. Otherwise the first listed occurrence is kept and the others
    are removed as duplicates.
    """
    flags = {}
    for row in rows:
        reason = objections[row.objection] if row.objection else ""
        for position, image_id in enumerate(row.image_ids):
            if image_id in flags:
                raise ValueError(f"{image_id} is listed twice")
            is_copy = position > 0
            flags[image_id] = {
                "is_duplicate": is_copy,
                "is_axilla": reason == "axilla",
                "is_needle": reason == "needle",
                "is_label_conflict": reason == "label_conflict",
                "removal_reason": reason or ("duplicate" if is_copy else ""),
                "has_annotation": bool(row.annotations),
            }
    return flags


def scan_images(busi_root, classes):
    """Find images and their masks, and fail on unexpected file names."""
    images, masks = {}, {}
    for label in classes:
        for path in sorted((busi_root / label).iterdir()):
            if path.name == ".DS_Store":
                continue
            image, mask = IMAGE_PATTERN.fullmatch(path.name), MASK_PATTERN.fullmatch(path.name)
            match = image or mask
            if match is None or match[1] != label:
                raise ValueError(f"Unexpected file: {path}")
            image_id = make_image_id(label, match[2])
            if image:
                images[image_id] = (label, int(match[2]), path)
            else:
                masks.setdefault(image_id, []).append((int(match[3] or 0), path))
    orphans = set(masks) - set(images)
    if orphans:
        raise ValueError(f"Masks without an image: {sorted(orphans)}")
    return images, {k: [p for _, p in sorted(v)] for k, v in masks.items()}


def build_manifest(cfg):
    """Return the manifest as a DataFrame."""
    busi = cfg["busi"]
    images, masks = scan_images(ROOT / cfg["paths"]["busi_root"], busi["classes"])
    flags = issue_flags(read_issue_list(ROOT / cfg["paths"]["busi_issue_list"]), busi["objections"])
    if set(flags) != set(images):
        raise ValueError(f"Issue list and folder differ: {sorted(set(flags) ^ set(images))}")

    records = []
    for image_id, (label, number, path) in sorted(images.items()):
        with Image.open(path) as im:
            width, height, mode = *im.size, im.mode
        mask_paths = [p.relative_to(ROOT).as_posix() for p in masks.get(image_id, [])]
        is_raw = label in busi["raw_classes"]
        records.append(
            {
                "image_id": image_id,
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(path),
                "label": label,
                "file_number": number,
                "width": width,
                "height": height,
                "mode": mode,
                "mask_paths": ";".join(mask_paths),
                "n_masks": len(mask_paths),
                **flags[image_id],
                "is_raw": is_raw,
                "is_clean": is_raw and not flags[image_id]["removal_reason"],
            }
        )
    return pd.DataFrame(records)


def main():
    """Write the manifest."""
    cfg = load_config()
    out = ROOT / cfg["paths"]["manifest"]
    manifest = build_manifest(cfg)
    manifest.to_csv(out, index=False, lineterminator="\n")
    print(f"Wrote {len(manifest)} rows to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
