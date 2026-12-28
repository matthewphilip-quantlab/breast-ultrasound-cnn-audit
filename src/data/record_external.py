"""Record locked external datasets: counts, checksums, sizes and formats only.

Pixels are never decoded and no feature is computed. Image headers are read
for size and mode. Nothing here links a file to its label.

The records were made in Phase 1. Running this again needs FREEZE.json.

Run: python -m src.data.record_external [breast] [busbra]
"""

import hashlib
import json
import re
import sys
from collections import Counter

import pandas as pd
from PIL import Image

from src.data.common import ROOT, load_config, sha256_file
from src.data.external import external_root

BREAST_IMAGE = re.compile(r"case\d+\.png")
BREAST_MASK = re.compile(r"case\d+_(tumor|other\d*)\.png")


def data_files(folder):
    """List files below a folder, ignoring macOS metadata."""
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.name != ".DS_Store")


def checksums(files, base):
    """Return per-file checksums and one checksum over the sorted list."""
    per_file = {p.relative_to(base).as_posix(): sha256_file(p) for p in files}
    joined = "".join(f"{digest}  {name}\n" for name, digest in sorted(per_file.items()))
    return per_file, hashlib.sha256(joined.encode()).hexdigest()


def header_summary(paths):
    """Summarise size and format from file headers without decoding pixels."""
    widths, heights, modes, formats, alpha = [], [], Counter(), Counter(), 0
    for path in paths:
        with Image.open(path) as im:
            widths.append(im.width)
            heights.append(im.height)
            modes[im.mode] += 1
            formats[im.format] += 1
            alpha += "A" in im.getbands() or "transparency" in im.info
    return {
        "width_range": [min(widths), max(widths)],
        "height_range": [min(heights), max(heights)],
        "formats": dict(formats),
        "modes": dict(modes),
        "n_with_transparency": alpha,
    }


def record_breast(cfg):
    """Record BrEaST. Each case has one image and belongs to one patient."""
    paths, spec = cfg["paths"], cfg["external"]["breast"]
    base = external_root(cfg, "breast")
    image_files = data_files(ROOT / paths["breast_images"])
    images = [p for p in image_files if BREAST_IMAGE.fullmatch(p.name)]
    masks = [p for p in image_files if BREAST_MASK.fullmatch(p.name)]
    clinical = pd.read_excel(ROOT / paths["breast_clinical"])
    id_column, class_column = spec["patient_id_column"], spec["class_column"]
    classes = clinical[class_column].str.strip().str.lower().value_counts().to_dict()
    per_file, combined = checksums(data_files(base), base)
    actual = {"images": len(images), **classes}
    return {
        "dataset": "BrEaST",
        "status": "recorded",
        "n_images": len(images),
        "n_masks": len(masks),
        "other_files_in_image_folder": [
            p.name for p in image_files if p not in set(images) | set(masks)
        ],
        "n_clinical_rows": len(clinical),
        "n_unique_case_ids": int(clinical[id_column].nunique()),
        "patient_id_column": id_column,
        "classes": classes,
        "expected": spec["expected"],
        "matches_expected": actual == spec["expected"],
        "clinical_columns": [str(c) for c in clinical.columns],
        "image_headers": header_summary(images),
        "combined_sha256": combined,
        "file_sha256": per_file,
    }


def patient_labels(table, patient_column, class_column):
    """Count patients per class, and list patients that have two labels."""
    n_labels = table.groupby(patient_column)[class_column].nunique()
    mixed = sorted(n_labels[n_labels > 1].index.tolist())
    single = table[~table[patient_column].isin(mixed)].drop_duplicates(patient_column)
    return single[class_column].value_counts().to_dict(), mixed


def record_busbra(cfg):
    """Record BUS-BRA, or its absence."""
    paths, spec = cfg["paths"], cfg["external"]["busbra"]
    base = external_root(cfg, "busbra")
    files = data_files(base)
    if not files:
        return {"dataset": "BUS-BRA", "status": "not_available"}
    images = data_files(ROOT / paths["busbra_images"])
    masks = data_files(ROOT / paths["busbra_masks"])
    table = pd.read_csv(ROOT / paths["busbra_table"])
    patient_column, class_column = spec["patient_id_column"], spec["class_column"]
    per_patient, mixed = patient_labels(table, patient_column, class_column)
    images_per_patient = table[patient_column].value_counts()
    per_file, combined = checksums(files, base)
    actual = {
        "images": len(images),
        "patients": int(table[patient_column].nunique()),
        "benign_patients": per_patient.get("benign", 0),
        "malignant_patients": per_patient.get("malignant", 0),
    }
    table_ids = set(table[spec["image_id_column"]])
    return {
        "dataset": "BUS-BRA",
        "status": "recorded",
        "n_images": len(images),
        "n_masks": len(masks),
        "n_table_rows": len(table),
        "image_names_match_table": {p.stem for p in images} == table_ids,
        "mask_names_match_images": {p.stem.replace("mask", "bus", 1) for p in masks}
        == {p.stem for p in images},
        "n_patients": actual["patients"],
        "patient_id_column": patient_column,
        "patients_by_n_images": {
            str(k): int(v) for k, v in images_per_patient.value_counts().sort_index().items()
        },
        "patients_with_two_labels": mixed,
        "classes_per_patient": per_patient,
        "classes_per_image": table[class_column].value_counts().to_dict(),
        "expected": spec["expected"],
        "matches_expected": actual == spec["expected"] and not mixed,
        "table_columns": [str(c) for c in table.columns],
        "image_headers": header_summary(images),
        "combined_sha256": combined,
        "file_sha256": per_file,
    }


def main(names):
    """Write one JSON file per requested dataset (default: all)."""
    cfg = load_config()
    recorders = {"breast": record_breast, "busbra": record_busbra}
    for name in names or recorders:
        result = recorders[name](cfg)
        out = ROOT / cfg["paths"]["external_manifest"].format(name=name)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "file_sha256"}, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
