"""Phase 5 part A: tables and example sheets of the image versions. Trains nothing.

Run: python -m src.prepare_h3
"""

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.annotations import ANNOTATIONS, annotate, choose_text
from src.data.common import ROOT, load_config
from src.data.folds import load_folds
from src.features import N_JOBS
from src.preprocess import load_gray
from src.run_baselines import write_csv
from src.versions import (
    VERSIONS,
    area,
    bounding_box,
    box_side,
    content_box,
    cover_box,
    load_mask,
    load_versions,
    resized_box,
    scaled_side,
    with_column,
)

EDGES = ("left", "top", "right", "bottom")


def load_h3_settings():
    """Return the Phase 5 configuration with the shared input size."""
    cfg = load_config("configs/h3.yaml")
    cfg["input_size"] = load_config("configs/baselines.yaml")["preprocess"]["input_size"]
    return cfg


def load_images():
    """Return the 457 clean images with their mask paths."""
    images = load_folds()[0]
    manifest = pd.read_csv(ROOT / load_config()["paths"]["manifest"], keep_default_na=False)
    return images.merge(manifest[["image_id", "mask_paths"]], on="image_id", validate="one_to_one")


def measure(images, size):
    """Return the lesion box at both resolutions and the longest side per image."""

    def one(row):
        mask = load_mask(row.mask_paths)
        if mask.shape != (row.height, row.width):
            raise ValueError(f"{row.image_id}: mask and image have different sizes")
        return (scaled_side(mask, size), *bounding_box(mask), *resized_box(mask, size))

    columns = ["lesion_side", *(f"original_{e}" for e in EDGES), *(f"lesion_{e}" for e in EDGES)]
    rows = Parallel(n_jobs=N_JOBS)(delayed(one)(r) for r in images.itertuples())
    return pd.concat([images, pd.DataFrame(rows, columns=columns)], axis=1)


def edges(row, name):
    """Return one box of a table row as a tuple of integers."""
    return tuple(int(getattr(row, f"{name}_{e}")) for e in EDGES)


def version_table(measured, cfg):
    """Return the images whose lesion fits in the box, with the box and covered shares.

    An image is kept only if the box covers every input pixel that contains
    any part of the lesion.
    """
    params, size = cfg["box"], cfg["input_size"]
    side = box_side(measured["lesion_side"], params["side_percentile"])
    if side != params["side"]:
        raise SystemExit(f"The masks give a box of {side} pixels, not {params['side']}. Stopping.")
    if side**2 / size**2 > params["max_canvas_share"]:
        raise SystemExit("The box covers too much of the canvas. Stopping.")
    width = measured["lesion_right"] - measured["lesion_left"]
    height = measured["lesion_bottom"] - measured["lesion_top"]
    kept = measured[np.maximum(width, height) <= side].reset_index(drop=True)
    rows = []
    for row in kept.itertuples():
        content = content_box(row.width, row.height, size)
        box = cover_box(edges(row, "lesion"), content, side)
        rows.append((*box, area(box) < side**2, area(box) / area(content),
                     area(with_column(box, content)) / area(content)))
    columns = [*(f"box_{e}" for e in EDGES), "box_is_cut", "covered_k", "covered_k_plus"]
    return pd.concat([kept, pd.DataFrame(rows, columns=columns)], axis=1)


def annotation_table(measured, params):
    """Return the text and its position for every clean image without real annotations."""
    table = measured[~measured["has_annotation"]].reset_index(drop=True)
    rows = [choose_text((r.width, r.height), edges(r, "original"), i, params)
            for i, r in enumerate(table.itertuples())]
    return pd.concat([table, pd.DataFrame(rows, columns=["text", "text_left", "text_top", "text_touches_lesion"])], axis=1)


def annotated_images(row, params):
    """Return {kind: image} with the plain grayscale image as `original`."""
    im = load_gray(ROOT / row.path)
    lesion = edges(row, "original")
    return {"original": im} | {
        k: annotate(im, k, lesion, row.text, row.text_left, row.text_top, params)
        for k in ANNOTATIONS
    }


def draw_sheet(rows, titles, cell, path, gap=10, header=34):
    """Save a grid of images with column titles and row numbers only."""
    width, height = cell
    sheet = Image.new("L", (gap + 34 + len(titles) * (width + gap),
                            header + len(rows) * (height + gap)), 255)
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(20)
    for j, title in enumerate(titles):
        draw.text((44 + j * (width + gap), 6), title, font=font, fill=0)
    for i, images in enumerate(rows):
        y = header + i * (height + gap)
        draw.text((8, y), str(i + 1), font=font, fill=0)
        for j, im in enumerate(images):
            sheet.paste(ImageOps.pad(im, cell, color=0), (44 + j * (width + gap), y))
    sheet.save(path)


def summarise(measured, versions, annotations, cfg):
    """Return the numbers for the report."""
    side, size = cfg["box"]["side"], cfg["input_size"]
    width = versions["box_right"] - versions["box_left"]
    height = versions["box_bottom"] - versions["box_top"]
    visible = width * height / side**2

    def spread(values):
        return {"mean": float(values.mean()), "median": float(values.median()),
                "min": float(values.min()), "max": float(values.max()),
                "n_above_half": int((values > 0.5).sum())}

    return {
        "box_side": side,
        "lesion_side_percentiles": {str(q): float(np.percentile(measured["lesion_side"], q))
                                    for q in (50, 80, 95)},
        "box_share_of_canvas": side**2 / size**2,
        "n_clean": len(measured), "n_kept": len(versions),
        "n_removed": len(measured) - len(versions),
        "n_boxes_cut": int(versions["box_is_cut"].sum()),
        "n_boxes_cut_in_width": int((width < side).sum()),
        "n_boxes_cut_in_height": int((height < side).sum()),
        "visible_share_of_box": {**spread(visible), **visible.groupby(
            versions["label"]).mean().to_dict()},
        "share_of_boxes_cut_by_class": versions.groupby("label")["box_is_cut"].mean().to_dict(),
        "covered_share_of_content": {"K": spread(versions["covered_k"]),
                                     "K+": spread(versions["covered_k_plus"])},
        "covered_share_of_content_by_class": versions.groupby("label")[
            ["covered_k", "covered_k_plus"]].mean().to_dict("index"),
        "n_annotated": len(annotations),
        "n_annotated_with_several_masks": int(
            annotations["mask_paths"].str.contains(";").sum()),
        "n_texts_touching_lesion": int(annotations["text_touches_lesion"].sum()),
        "share_of_rt_labels_by_class": annotations["text"].str.startswith("RT").groupby(
            annotations["label"]).mean().to_dict(),
    }


def main():
    """Write the tables, the summary and the two example sheets."""
    cfg = load_h3_settings()
    out, sheets = ROOT / cfg["results"], cfg["sheets"]
    out.mkdir(parents=True, exist_ok=True)
    measured = measure(load_images(), cfg["input_size"])
    versions = version_table(measured, cfg)
    annotations = annotation_table(measured, cfg["annotations"])

    keys = ["image_id", "label", "fold", "group_id", "has_annotation"]
    lesion, box = ([f"{name}_{e}" for e in EDGES] for name in ("lesion", "box"))
    write_csv(versions[[*keys, "lesion_side", *lesion, *box, "box_is_cut", "covered_k",
                        "covered_k_plus"]], out / "versions.csv")
    write_csv(annotations[["image_id", "text", "text_left", "text_top",
                           "text_touches_lesion", *(f"original_{e}" for e in EDGES)]], out / "annotations.csv")
    kept = measured["image_id"].isin(versions["image_id"])
    counts = measured.assign(kept=kept).groupby(["fold", "label"])["kept"].agg(["size", "sum"])
    counts = counts.rename(columns={"size": "n_clean", "sum": "n_kept"}).reset_index()
    write_csv(counts, out / "counts.csv")
    summary = summarise(measured, versions, annotations, cfg)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    first = versions.sample(sheets["n_images"], random_state=sheets["versions_seed"])
    second = annotations.sample(sheets["n_images"], random_state=sheets["annotations_seed"])
    size = cfg["input_size"]
    draw_sheet(
        [[Image.fromarray(v) for v in load_versions(r, size, cfg["box"]["grey"]).values()]
         for r in first.itertuples()],
        VERSIONS, (size, size), out / "sheet_versions.png",
    )
    draw_sheet(
        [list(annotated_images(r, cfg["annotations"]).values()) for r in second.itertuples()],
        ("Original", "Lines", "Text", "Both"), tuple(sheets["annotation_cell"]),
        out / "sheet_annotations.png",
    )
    print(counts.to_string(index=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
