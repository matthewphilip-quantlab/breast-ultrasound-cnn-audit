"""The five H3 image versions at the input size (PRD section 3).

F:  the whole image.              K:  grey box over the lesion.
K+: grey box and the column below it.
M and M+: the shapes of K and K+ alone, on a black canvas.

Boxes are (left, top, right, bottom) in pixels; right and bottom are excluded.
"""

import math

import numpy as np
from PIL import Image

from src.data.common import ROOT
from src.preprocess import load_gray, pad_to_square

VERSIONS = ("F", "K", "K+", "M", "M+")


def load_mask(paths):
    """Return the union of all masks of one image as a boolean array."""
    union = None
    for path in paths.split(";"):
        with Image.open(ROOT / path) as im:
            mask = np.asarray(im.convert("L")) > 127
        union = mask if union is None else union | mask
    if not union.any():
        raise ValueError(f"Empty mask: {paths}")
    return union


def bounding_box(mask):
    """Return the smallest box around the true pixels."""
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def longest_side(box):
    """Return the longest side of a box."""
    return max(box[2] - box[0], box[3] - box[1])


def scaled_side(mask, size):
    """Return the longest lesion side after resizing, before rounding to pixels."""
    return longest_side(bounding_box(mask)) * size / max(mask.shape)


def resized_box(mask, size):
    """Return the box of every input pixel that contains any part of the mask."""
    im = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))
    return bounding_box(np.asarray(pad_to_square(im, size)) > 0)


def content_box(width, height, size):
    """Return the part of the canvas that is image and not padding."""
    return resized_box(np.ones((height, width), dtype=bool), size)


def box_side(sides, percentile):
    """Return the side of the square box: the percentile, rounded up to a pixel."""
    return math.ceil(np.percentile(sides, percentile))


def cover_box(lesion, content, side):
    """Return the square box centred on the lesion, cut at the edge of the content.

    Stops if the lesion is larger than the box, so the lesion is always covered.
    """
    if longest_side(lesion) > side:
        raise ValueError("The lesion is larger than the box")
    left, top = ((lesion[i] + lesion[i + 2] - side) // 2 for i in (0, 1))
    return (max(left, content[0]), max(top, content[1]),
            min(left + side, content[2]), min(top + side, content[3]))


def with_column(box, content):
    """Return the box extended to the lower edge of the content."""
    return box[0], box[1], box[2], content[3]


def area(box):
    """Return the number of pixels in a box."""
    return (box[2] - box[0]) * (box[3] - box[1])


def make_version(pixels, version, box, content, grey):
    """Return one version of an input-size grayscale image as a new uint8 array."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown version: {version}")
    out = np.zeros_like(pixels) if version.startswith("M") else pixels.copy()
    if version != "F":
        left, top, right, bottom = with_column(box, content) if version.endswith("+") else box
        out[top:bottom, left:right] = grey
    return out


def load_versions(row, size, grey):
    """Return {version: array} for one row of the version table."""
    pixels = np.asarray(pad_to_square(load_gray(ROOT / row.path), size))
    box = (row.box_left, row.box_top, row.box_right, row.box_bottom)
    content = content_box(row.width, row.height, size)
    return {v: make_version(pixels, v, box, content, grey) for v in VERSIONS}
