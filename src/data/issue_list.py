"""Parser for the BUSI issue list of Pawlowska et al. (2023).

One row describes one unique image. "&" separates multiplied occurrences of
that image (stated in the paper). Objection and Annotation apply to every
occurrence in the row (checked against Tables 2 and 3 of the paper).
"""

import csv
import re
from dataclasses import dataclass

FILE_PATTERN = re.compile(r"(benign|malignant|normal) \((\d+)\)")


@dataclass(frozen=True)
class IssueRow:
    """One row of the issue list."""

    image_ids: tuple  # in the order listed in the file
    objection: str
    annotations: tuple


def make_image_id(label, number):
    """Build an image ID such as benign_0001."""
    return f"{label}_{int(number):04d}"


def read_issue_list(path):
    """Read the issue list and fail on any row that cannot be parsed fully."""
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for raw in csv.DictReader(f, delimiter=";"):
            names = raw["Filename"].strip("{}").split("&")
            matches = [FILE_PATTERN.fullmatch(n.strip()) for n in names]
            if not all(matches):
                raise ValueError(f"Cannot parse Filename: {raw['Filename']}")
            rows.append(
                IssueRow(
                    image_ids=tuple(make_image_id(*m.groups()) for m in matches),
                    objection=raw["Objection"].strip(),
                    annotations=tuple(a for a in raw["Annotation"].split("&") if a),
                )
            )
    return rows
