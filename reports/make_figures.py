"""Draw the four figures of the final report from the committed result tables.

Every value and interval is read from a CSV file in results/. Nothing is
computed from images or predictions, and no patient image is shown.

Run from the repository root: python reports/make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

# All AUROC panels share this axis, so the figures can be compared with each other.
AUROC_AXIS = (0.5, 1.0)
AUROC_LABEL = "AUROC (axis starts at 0.5, the level of chance)"
# 0.4 wide next to 0.5 above: with a width ratio of 1.25 to 1, one unit has the same length.
DIFFERENCE_AXIS = (-0.05, 0.35)
DIFFERENCE_LABEL = "AUROC difference (same scale as left panel)"
INTERVAL_NOTE = "Dots are estimates and lines are 95% bootstrap intervals."

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "svg.hashsalt": "breast-ultrasound-cnn-audit",   # same file on every run
}


def read(path, **where):
    """Return estimate, lower and upper limit of the one row that matches."""
    table = pd.read_csv(RESULTS / path)
    for column, value in where.items():
        table = table[table[column] == value]
    if len(table) != 1:
        raise ValueError(f"{path} has {len(table)} rows for {where}")
    row = table.iloc[0]
    return tuple(float(row[c]) for c in ("estimate" if "estimate" in row else "difference",
                                         "ci_low", "ci_high"))


def intervals(ax, rows, limits, label, text, reference=None):
    """Draw one horizontal interval per row. Rows are (name, values, colour)."""
    for y, (_, (estimate, low, high), colour) in enumerate(rows):
        ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt="o", color=colour,
                    markersize=6, elinewidth=2, capsize=4, capthick=2, zorder=3)
        # Keep the text to the right of the reference line, also for a small difference.
        x = estimate if reference is None else max(estimate, reference + 0.105)
        ax.annotate(text(estimate, low, high), (x, y), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
        if not (limits[0] <= low and high <= limits[1]):
            raise ValueError("An interval does not fit on the axis")
    if reference is not None:
        ax.axvline(reference, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.set_yticks(range(len(rows)), [name for name, _, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.set_xlim(*limits)
    ax.set_xlabel(label, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def score(estimate, low, high):
    return f"{estimate:.3f} ({low:.3f}–{high:.3f})"


def difference(estimate, low, high):
    return f"{estimate:.3f} ({low:.3f} to {high:.3f})"


def percent(estimate, low, high):
    return f"{estimate:.1f}% ({low:.1f}–{high:.1f}%)"


def finish(fig, name, title, note, folder):
    """Add the title and the note, then save as SVG without a date."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.supxlabel(note, x=0.01, ha="left", fontsize=8.5, color=MUTED)
    fig.savefig(folder / name, facecolor="white", metadata={"Date": None, "Title": title})
    plt.close(fig)


def two_panels(height):
    return plt.subplots(1, 2, figsize=(10, height), layout="constrained",
                        gridspec_kw={"width_ratios": [1.25, 1]})


def figure_h1(folder):
    """AUROC of scenarios A, B and C, and the two planned differences."""
    names = {"A": "A: B with twins of the\ntest images swapped in",
             "B": "B: raw images,\nno known twins",
             "C": "C: clean images,\nno known twins"}
    fig, (left, right) = two_panels(3.9)
    intervals(left, [(names[s], read("phase_4/metrics.csv", scenario=s, metric="auroc"), BLUE)
                     for s in "ABC"], AUROC_AXIS, AUROC_LABEL, score)
    pairs = [("A − B\n(primary)", "A", "B"), ("B − C\n(secondary)", "B", "C")]
    intervals(right, [(name, read("phase_4/paired_differences.csv", scenario_a=a, scenario_b=b,
                                  metric="auroc"), ORANGE) for name, a, b in pairs],
              DIFFERENCE_AXIS, DIFFERENCE_LABEL, difference, 0)
    finish(fig, "h1_leakage.svg", "H1: AUROC with and without twins of the test images in training",
           "BUSI, the same 457 test images in every scenario, development performance. "
           + INTERVAL_NOTE, folder)


def figure_h2(folder):
    """BUSI against BrEaST (primary) and against BUS-BRA (secondary)."""
    breast, busbra = "phase_6/breast/h2.csv", "phase_6/busbra/h2.csv"
    fig, (left, right) = two_panels(4.4)
    intervals(left, [
        ("BUSI, 332 images\nwithout text", read(breast, quantity="auroc_busi_no_annotation"), BLUE),
        ("BrEaST,\n252 patients", read(breast, quantity="auroc_breast"), BLUE),
        ("BUSI, all 457\nclean images", read(busbra, quantity="auroc_busi_all_clean"), BLUE),
        ("BUS-BRA,\n1,064 patients", read(busbra, quantity="auroc_busbra"), BLUE),
    ], AUROC_AXIS, AUROC_LABEL, score)
    left.axhline(1.42, color=GRID, linewidth=1)
    intervals(right, [
        ("BUSI − BrEaST\n(primary)", read(breast, quantity="difference"), ORANGE),
        ("BUSI − BUS-BRA\n(secondary)", read(busbra, quantity="difference"), ORANGE),
    ], DIFFERENCE_AXIS, DIFFERENCE_LABEL, difference, 0)
    finish(fig, "h2_external.svg", "H2: AUROC on BUSI and on the two external datasets",
           "Mean of the 5 fold models on both sides. BUSI scores are development performance. "
           "The BUS-BRA\ndifference also includes text and measurement lines. " + INTERVAL_NOTE,
           folder)


def figure_h3(folder):
    """AUROC of the five image versions and the two planned differences."""
    names = {"F": "F: whole image", "K": "K: lesion covered\nby a box",
             "K+": "K+: box and the\ncolumn below it", "M": "M: shape of the\nK box only",
             "M+": "M+: shape of the\nK+ box and column"}
    fig, (left, right) = two_panels(5.0)
    intervals(left, [(name, read("phase_5/h3_metrics.csv", version=v, subset="all_h3",
                                 metric="auroc"), BLUE) for v, name in names.items()],
              AUROC_AXIS, AUROC_LABEL, score)
    pairs = [("K − M\n(primary)", "K", "M"), ("K+ − M+\n(secondary)", "K+", "M+")]
    intervals(right, [(name, read("phase_5/h3_differences.csv", version_a=a, version_b=b,
                                  subset="all_h3", metric="auroc"), ORANGE)
                      for name, a, b in pairs],
              DIFFERENCE_AXIS, DIFFERENCE_LABEL, difference, 0)
    finish(fig, "h3_outside_lesion.svg", "H3: AUROC when the lesion is covered",
           "BUSI, the 364 clean images whose lesion fits in the box, development performance. "
           + INTERVAL_NOTE, folder)


def figure_text(folder):
    """Sensitivity and specificity before and after the synthetic annotations."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), layout="constrained", sharey=True)
    images = {"sensitivity": "127 malignant images", "specificity": "205 benign images"}
    for ax, (metric, who) in zip(axes, images.items()):
        rows = []
        for annotation, name, colour in [("original", "Original\nimages", BLUE),
                                         ("both", "With text\nand lines", ORANGE)]:
            values = read("phase_5/text_operating_points.csv", model="C", annotation=annotation,
                          metric=metric)
            rows.append((name, tuple(100 * v for v in values), colour))
        intervals(ax, rows, (0, 100), f"{metric.capitalize()} in %, {who}", percent)
    finish(fig, "text_annotations.svg",
           "Text test: the same BUSI images before and after synthetic text and lines",
           "Main model at its fixed threshold, 332 images, development performance. "
           + INTERVAL_NOTE, folder)


def main(folder=FIGURES):
    """Write all figures to the folder."""
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for draw in (figure_h1, figure_h2, figure_h3, figure_text):
            draw(folder)


if __name__ == "__main__":
    main()
