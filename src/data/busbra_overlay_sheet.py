"""Draw 50 random BUS-BRA images on one sheet, without labels or file names.

Philip checks this sheet for text or caliper marks. This is the only allowed
use of BUS-BRA pixels before the freeze. The sheet must not be opened by
Claude Code and is not committed.

Run: python -m src.data.busbra_overlay_sheet
"""

import random

from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.data.common import ROOT, load_config
from src.data.external import external_root


def draw_overlay_sheet(paths, columns, cell):
    """Return a numbered contact sheet in colour with aspect ratios kept."""
    width, height = cell
    header, gap = 30, 10
    n_rows = -(-len(paths) // columns)
    size = (columns * (width + gap) + gap, n_rows * (height + header + gap))
    sheet = Image.new("RGB", size, "white")
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=22)
    for k, path in enumerate(paths):
        left = gap + (k % columns) * (width + gap)
        top = (k // columns) * (height + header + gap)
        draw.text((left, top + 2), str(k + 1), fill="black", font=font)
        with Image.open(path) as im:
            rgba = im.convert("RGBA")
        flat = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba)
        sheet.paste(ImageOps.pad(flat.convert("RGB"), cell, color="black"), (left, top + header))
    return sheet


def main():
    """Sample images with a fixed seed and save the sheet."""
    cfg = load_config()
    external_root(cfg, "busbra")  # fails without FREEZE.json
    spec = cfg["external"]["busbra"]["overlay_sheet"]
    images = sorted((ROOT / cfg["paths"]["busbra_images"]).glob("*.png"))
    chosen = random.Random(spec["seed"]).sample(images, spec["n_images"])
    out = ROOT / cfg["paths"]["busbra_overlay_sheet"]
    sheet = draw_overlay_sheet(chosen, spec["columns"], tuple(spec["cell"]))
    sheet.save(out)
    print(f"Wrote {len(chosen)} images to {out.relative_to(ROOT)}, {sheet.width} x {sheet.height}")


if __name__ == "__main__":
    main()
