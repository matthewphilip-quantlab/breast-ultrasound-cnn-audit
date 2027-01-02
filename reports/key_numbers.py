"""Trace every main number in the report, the model card and the README to a result file.

key_numbers.csv has one row per number: where it comes from and how it is
written. This module reads the value from the result file and writes it as text.
The tests check that the documents contain exactly that text.

Run from the repository root to print the appendix of the report:
python reports/key_numbers.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "reports" / "key_numbers.csv"


def load_registry():
    """Return the rows of key_numbers.csv."""
    with REGISTRY.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def conditions(entry):
    """Split 'a=x;b=y' into a dictionary."""
    return dict(part.split("=", 1) for part in entry["select"].split(";") if part)


def find_row(entry):
    """Return the one row of a table, or the one object of a JSON file, that an entry means."""
    path, where = ROOT / entry["file"], conditions(entry)
    if path.suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        for key in filter(None, where.get("path", "").split(".")):
            value = value[key]
        return value
    with path.open(encoding="utf-8", newline="") as file:
        rows = [row for row in csv.DictReader(file) if all(row[k] == v for k, v in where.items())]
    if len(rows) != 1:
        raise ValueError(f"{entry['name']}: {len(rows)} rows in {entry['file']}")
    return rows[0]


def render(entry):
    """Return the number as it must be written in the documents."""
    kind = entry["format"]
    if kind == "quote":      # a number stated in a document, not in a table
        quote = conditions(entry)["quote"]
        if quote not in (ROOT / entry["file"]).read_text(encoding="utf-8"):
            raise ValueError(f"{entry['name']}: '{quote}' is not in {entry['file']}")
        return quote.replace(",", ".").replace("–", " to ")
    if kind == "rows":
        with (ROOT / entry["file"]).open(encoding="utf-8", newline="") as file:
            return f"{sum(1 for _ in csv.DictReader(file)):,}"
    row = find_row(entry)
    value = float(row[entry["column"]])
    if kind in ("integer", "decimal", "percent", "hundred"):    # hundred: already in percent
        return {"integer": f"{value:,.0f}", "decimal": f"{value:.3f}",
                "percent": f"{100 * value:.1f}%", "hundred": f"{value:.1f}%"}[kind]
    if kind == "count":
        return f"{100 * value:.1f}% ({row['n_correct']} of {row['n_images']})"
    low, high = float(row["ci_low"]), float(row["ci_high"])
    return {
        "score": f"{value:.3f} ({low:.3f}–{high:.3f})",
        "difference": f"{value:.3f} ({low:.3f} to {high:.3f})",
        "logit": f"{value:.2f} ({low:.2f} to {high:.2f})",
        "rate": f"{100 * value:.1f}% ({100 * low:.1f}–{100 * high:.1f}%)",
        "points": f"{100 * value:+.1f} ({100 * low:+.1f} to {100 * high:+.1f})",
    }[kind]


def appendix():
    """Return the appendix of the report: every number with its file and row."""
    lines = ["| Result | Value | File | Row |", "|---|---|---|---|"]
    for entry in load_registry():
        row = entry["select"].replace(";", ", ") or "all rows"
        if entry["column"] not in ("", "estimate"):
            row += f", column {entry['column']}"
        link = f"[{entry['file']}](../{entry['file']})"
        lines.append(f"| {entry['label']} | {render(entry)} | {link} | `{row}` |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(appendix())
