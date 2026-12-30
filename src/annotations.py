"""Synthetic measurement lines and text that imitate the annotations in BUSI.

Everything is drawn on the grayscale image at its original resolution. The
text and its position depend only on the seed and the row, never on the class.
"""

import numpy as np
from PIL import ImageDraw, ImageFont

ANNOTATIONS = ("lines", "text", "both")


def lengths(size, params):
    """Return the drawing sizes in pixels for an image of this (width, height)."""
    names = ("marker_size", "marker_stroke", "dot_size", "dot_step", "font_size", "font_bold",
             "outline")
    return {name: params[name] * max(size) for name in names}


def line_ends(lesion, size, margin):
    """Return the ends of the width line and the height line of the lesion.

    Both lines cross in the centre of the lesion box. Ends are moved inwards
    if the plus sign would leave the image.
    """
    left, top, right, bottom = lesion
    x = np.clip([left, (left + right) / 2, right], margin, size[0] - 1 - margin).tolist()
    y = np.clip([top, (top + bottom) / 2, bottom], margin, size[1] - 1 - margin).tolist()
    return ((x[0], y[1]), (x[2], y[1])), ((x[1], y[0]), (x[1], y[2]))


def draw_lines(im, lesion, params):
    """Draw two dotted lines with a plus sign at each end."""
    px, draw = lengths(im.size, params), ImageDraw.Draw(im)
    arm, stroke, outline = px["marker_size"] / 2, px["marker_stroke"] / 2, px["outline"]
    half = max(px["dot_size"] / 2, 0.5)
    for start, end in line_ends(lesion, im.size, arm + outline):
        distance = np.hypot(end[0] - start[0], end[1] - start[1])
        for t in np.linspace(0, 1, max(2, round(distance / px["dot_step"]) + 1)):
            x, y = (a + t * (b - a) for a, b in zip(start, end))
            draw.rectangle([x - half, y - half, x + half, y + half], fill=params["grey"])
        for x, y in (start, end):
            for grow, fill in ((outline, params["outline_grey"]), (0, params["grey"])):
                a, s = arm + grow, stroke + grow
                draw.rectangle([x - a, y - s, x + a, y + s], fill=fill)
                draw.rectangle([x - s, y - a, x + s, y + a], fill=fill)


def overlap(a, b):
    """Return the shared area of two boxes."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(width, 0) * max(height, 0)


def choose_text(size, lesion, row, params):
    """Return (text, left, top, whether it touches the lesion or a plus sign).

    Positions are drawn until the text is off the lesion and its plus signs.
    If none is found, the position with the smallest overlap is used.
    """
    rng, px = np.random.default_rng([params["seed"], row]), lengths(size, params)
    # Two spaces, because one is hardly visible in this font with a dark outline.
    text = f"{rng.choice(params['sides'])}  {rng.choice(params['places'])}"
    font = ImageFont.load_default(px["font_size"])
    edge = px["font_bold"] + px["outline"]
    x0, y0, x1, y1 = font.getbbox(text, stroke_width=edge)
    margin, best = px["marker_size"], None
    keep_off = (lesion[0] - margin, lesion[1] - margin, lesion[2] + margin, lesion[3] + margin)
    for _ in range(params["max_tries"]):
        left = min(rng.uniform(*params["text_left"]) * size[0], size[0] - (x1 - x0) - 1)
        top = min(rng.uniform(*params["text_top"]) * size[1], size[1] - (y1 - y0) - 1)
        shared = overlap((left, top, left + x1 - x0, top + y1 - y0), keep_off)
        if best is None or shared < best[0]:
            best = shared, round(left - x0), round(top - y0)
        if shared == 0:
            break
    return text, best[1], best[2], best[0] > 0


def draw_text(im, text, left, top, params):
    """Draw light semi-bold text with a thin dark outline."""
    px, draw = lengths(im.size, params), ImageDraw.Draw(im)
    font = ImageFont.load_default(px["font_size"])
    for grow, fill in ((px["outline"], params["outline_grey"]), (0, params["grey"])):
        draw.text((left, top), text, font=font, fill=fill, stroke_width=px["font_bold"] + grow,
                  stroke_fill=fill)


def annotate(im, kind, lesion, text, left, top, params):
    """Return a copy of a grayscale image with lines, text or both."""
    if kind not in ANNOTATIONS:
        raise ValueError(f"Unknown annotation: {kind}")
    out = im.copy()
    if kind != "text":
        draw_lines(out, lesion, params)
    if kind != "lines":
        draw_text(out, text, left, top, params)
    return out
