"""Tests that the final documents match the result files and that their links work."""

import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from reports import key_numbers, make_figures
from src.data.common import ROOT

REPORT, CARD, README = "reports/FINAL_REPORT.md", "MODEL_CARD.md", "README.md"
DOCUMENTS = [REPORT, CARD, README]
# Decimals and percentages that are not results: confidence level, sensitivity target,
# chance level, covered canvas and its limit, plan versions, licence and Python version.
NOT_RESULTS = {"95%", "90%", "0.5", "65%", "50%", "1.0", "1.1", "4.0", "3.13"}
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+\.\d+%?|(?<![\w.])\d+%")


def read(document):
    return (ROOT / document).read_text(encoding="utf-8")


def body(document):
    """Return the text without the appendix, code blocks, headings and link targets."""
    text = read(document).split("\n## Appendix")[0]
    text = re.sub(r"```.*?```|^#.*?$", "", text, flags=re.S | re.M)
    return re.sub(r"\]\([^)]*\)|<https?://[^>]*>", "]", text)


def line_with(document, *parts):
    """Return the one line of the body that contains all parts."""
    lines = [li for li in body(document).splitlines() if all(p in li for p in parts)]
    assert len(lines) == 1, (document, parts, len(lines))
    return lines[0]


@pytest.fixture(scope="module")
def values():
    return {e["name"]: key_numbers.render(e) for e in key_numbers.load_registry()}


def test_names_in_the_registry_are_unique():
    names = [e["name"] for e in key_numbers.load_registry()]
    assert len(names) == len(set(names))


def test_appendix_equals_the_result_files():
    assert read(REPORT).split("\n## Appendix")[1].endswith("\n" + key_numbers.appendix() + "\n")


def test_every_traced_number_is_in_the_report(values):
    text = body(REPORT)
    missing = [n for n, v in values.items() if not re.search(rf"(?<![\d.]){re.escape(v)}", text)]
    assert missing == []


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_decimal_and_percentage_is_traced(document, values):
    text = body(document)
    for value in sorted(values.values(), key=len, reverse=True):
        if not value.replace(",", "").isdigit():
            text = re.sub(rf"(?<![\d.]){re.escape(value)}(?![\d%]|\.\d)", " ", text)
    assert [n for n in NUMBER.findall(text) if n not in NOT_RESULTS] == []


# The main numbers must also stand next to the right words.
@pytest.mark.parametrize("document, name, words", [
    (REPORT, "h1_AB", ["**H1.**"]), (REPORT, "h2_breast", ["**H2.**"]),
    (REPORT, "h3_KM_all_h3", ["**H3.**"]),
    (REPORT, "h1_AB", ["**A − B, primary**"]), (REPORT, "h1_BC", ["B − C, secondary"]),
    (REPORT, "h1_BC", ["B − C, effect of cleaning"]), (REPORT, "h1_C2C", ["C2 − C, sensitivity"]),
    (REPORT, "h1_A", ["| A, with twins"]), (REPORT, "h1_B", ["| B, without known twins"]),
    (REPORT, "h1_C", ["| C, clean images"]), (REPORT, "h1_C2", ["| C2, C with"]),
    (REPORT, "h2_breast", ["**BrEaST, primary**"]),
    (REPORT, "h2_breast_ext", ["**BrEaST, primary**"]),
    (REPORT, "h2_busbra", ["| BUS-BRA, secondary"]),
    (REPORT, "h2_busbra_ext", ["| BUS-BRA, secondary"]),
    (REPORT, "e_breast_sensitivity", ["| BrEaST |", "%"]),
    (REPORT, "e_busbra_sensitivity", ["| BUS-BRA |", "%"]),
    *[(REPORT, f"h3_{v}_all_h3", [f"| {v} |", "0."])
      for v in ("F", "K", "K+", "M", "M+")],
    (REPORT, "h3_KM_all_h3", ["**K − M, primary**"]),
    (REPORT, "h3_K+M+_all_h3", ["K+ − M+, secondary"]),
    (REPORT, "log_C_both_all", ["**All 332, primary**"]),
    (REPORT, "op_both_sensitivity", ["| Sensitivity |"]),
    (REPORT, "oc_both_sensitivity", ["| Sensitivity |"]),
    (REPORT, "op_both_specificity", ["| Specificity |"]),
    (CARD, "c_resnet18", ["AUROC, mean of the fold"]),
    (CARD, "h2_breast_ext", ["AUROC, mean of the fold"]),
    (CARD, "h2_busbra_ext", ["AUROC, mean of the fold"]),
    (CARD, "e_breast_auroc_before", ["AUROC, ensemble"]),
    (CARD, "e_busbra_auroc_before", ["AUROC, ensemble"]),
    (CARD, "e_breast_sensitivity", ["Sensitivity, fold"]),
    (CARD, "e_busbra_sensitivity", ["Sensitivity, fold"]),
    (CARD, "e_breast_calibration_slope_after", ["Slope after"]),
    (CARD, "e_busbra_calibration_intercept_after", ["Intercept after"]),
    (CARD, "h2_breast", ["drop to BrEaST"]),
    (README, "h1_AB", ["Leakage raised"]), (README, "h2_breast", ["another country"]),
    (README, "h2_breast_ext", ["another country"]),
    (README, "h3_KM_all_h3", ["outside the lesion.**"]),
    (README, "h1_BC", ["B − C", "not shown"]), (README, "op_both_sensitivity", ["extra test"]),
])
def test_main_numbers_stand_next_to_the_right_words(document, name, words, values):
    assert values[name] in line_with(document, *words)


def heading_anchors(path):
    """Return the GitHub anchors of the headings of a markdown file."""
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in headings}


@pytest.mark.parametrize("document", DOCUMENTS)
def test_all_local_links_exist(document):
    targets = re.findall(r"\]\(([^)]+)\)", read(document))
    local = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert local
    for target in local:
        name, _, anchor = unquote(target).partition("#")
        path = (ROOT / document).parent / name if name else ROOT / document
        assert path.exists(), target
        assert not anchor or anchor in heading_anchors(path), target


@pytest.mark.parametrize("document", [*DOCUMENTS, "reports/make_figures.py"])
def test_wording_does_not_claim_too_much(document):
    banned = r"\bproves?\b|\bproven\b|\bdiagnoses\b|clinically useful|\bno effect\b"
    assert re.findall(banned, read(document), flags=re.I) == []


@pytest.mark.parametrize("document", DOCUMENTS)
def test_documents_say_not_for_clinical_use(document):
    assert "not for clinical use" in "\n".join(read(document).splitlines()[:12]).lower()


def test_figures_are_identical_when_drawn_again(tmp_path):
    make_figures.main(tmp_path)
    committed = {p.name: p.read_bytes() for p in (ROOT / "reports/figures").iterdir()
                 if p.name != ".DS_Store"}
    assert {p.name: p.read_bytes() for p in Path(tmp_path).iterdir()} == committed
    assert len(committed) == 4


def test_count_of_decisions_up_to_phase_6():
    rows = [line.strip().strip("|").split(" | ") for line in read("DECISIONS.md").splitlines()
            if line.startswith("| 2026-")]
    deciders = [row[-1].strip() for row in rows]
    counts = {
        "Philip": sum(d == "Philip" for d in deciders),
        "Claude, mostly technical details": sum(d.startswith("Claude") for d in deciders),
        "Proposed by Claude, approved by Philip": sum(d.startswith("Diusulkan") for d in deciders),
        "Stated by the data source": sum(d == "Sumber data" for d in deciders),
    }
    assert sum(counts.values()) == len(rows) and f"has {len(rows)} entries" in read(REPORT)
    for who, count in counts.items():
        assert f"| {who} | {count} |" in read(REPORT)
