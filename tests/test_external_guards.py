"""Tests of the freeze and the one-time guard, run in temporary copies with fake data.

Nothing here reads real external data or writes to this repository.
"""

import json
import shutil

import pandas as pd
import pytest
from fake_external import REPO, SMALL, build, freeze_and_tag, git, python

pytestmark = pytest.mark.skipif(
    len(list((REPO / "models/phase_3").glob("resnet18_fold*_seed*.pt"))) != 15,
    reason="The model weights are only on Philip's computer")


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """One frozen and tagged copy, not changed by the tests."""
    root = tmp_path_factory.mktemp("frozen") / "repo"
    root.mkdir()
    build(root, SMALL)
    return root


@pytest.fixture
def copy(frozen, tmp_path):
    """A copy of the frozen copy that a test may break."""
    return shutil.copytree(frozen, tmp_path / "repo", symlinks=True)


def attempts(root):
    return pd.read_csv(root / "results/phase_6/attempts.csv", keep_default_na=False)


def assert_stopped(root, message, name="breast"):
    done = python(root, "src.evaluate_external", name)
    assert done.returncode != 0 and message in done.stderr, done.stderr
    assert not (root / f"results/phase_6/{name}/predictions.csv").exists()
    log = attempts(root)
    assert log["event"].tolist() == ["started", "stopped"] and message in log["detail"].iloc[-1]
    assert str(root) not in (root / "results/phase_6/attempts.csv").read_text()


def edit_json(path, change):
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record, indent=2) + "\n")


def commit(root):
    git(root, "commit", "-aqm", "Change")


def move_tag(root):
    commit(root)
    git(root, "tag", "-f", "-a", "freeze-v1", "-m", "Moved")


def append_to(path, text="\n"):
    with open(path, "a") as f:
        f.write(text)


def change_weights(root):
    path = root / "models/phase_3/resnet18_fold2_seed1.pt"
    content = path.read_bytes()
    path.unlink()  # the link, not the real weights
    path.write_bytes(content + b"x")


def change_threshold(root):
    edit_json(root / "results/phase_3/threshold.json", lambda r: r.update(threshold_logit=0.0))
    move_tag(root)


def change_library(root):
    edit_json(root / "FREEZE.json", lambda r: r["libraries"].update(numpy="0.0.1"))
    move_tag(root)


def first_image(root):
    return next((root / "data/external/breast").rglob("case001.png"))


CASES = {
    "no_freeze_file": (lambda r: (r / "FREEZE.json").unlink(), "FREEZE.json does not exist"),
    "no_tag": (lambda r: git(r, "tag", "-d", "freeze-v1"), "The tag freeze-v1 does not exist"),
    "code_changed": (lambda r: append_to(r / "src/preprocess.py"), "Changed since the tag"),
    "code_changed_and_committed": (
        lambda r: (append_to(r / "src/evaluation.py"), commit(r)), "Changed since the tag"),
    "new_code_file": (lambda r: (r / "src/new.py").write_text(""), "Changed since the tag"),
    "weights_changed": (change_weights, "The weights of resnet18_fold2_seed1 do not match"),
    "threshold_changed": (change_threshold, "Different from FREEZE.json"),
    "library_changed": (change_library, "Different from FREEZE.json: libraries: numpy"),
    "external_file_changed": (
        lambda r: append_to(first_image(r)), "0 missing, 0 extra, 1 changed"),
    "external_file_missing": (lambda r: first_image(r).unlink(), "1 missing, 0 extra, 0 changed"),
    "external_file_added": (
        lambda r: (first_image(r).parent / "case999.png").write_text(""), "1 extra, 0 changed"),
}


@pytest.mark.parametrize("case", CASES)
def test_the_script_stops_before_any_prediction(case, copy):
    change, message = CASES[case]
    change(copy)
    assert_stopped(copy, message)


@pytest.mark.parametrize("name", ["breast", "busbra"])
def test_a_dataset_is_scored_once(name, copy):
    done = python(copy, "src.evaluate_external", name)
    assert done.returncode == 0, done.stderr
    out = copy / "results/phase_6" / name
    table = pd.read_csv(out / "predictions.csv")
    counts = SMALL[name]
    if name == "breast":
        assert len(table) == counts["benign"] + counts["malignant"]  # no normal images
    else:
        assert table["patient_id"].nunique() == counts["benign"][0] + counts["malignant"][0]
        assert len(table) == sum(n + two for n, two in counts.values())
    assert sum(c.startswith("logit_") for c in table) == 15 and table.notna().all(axis=None)
    decision = json.loads((out / "decision.json").read_text())
    assert (decision["decision"] is None) == (name == "busbra")

    before = {p.name: p.read_bytes() for p in out.iterdir()}
    again = python(copy, "src.evaluate_external", name)
    assert again.returncode != 0 and "already scored" in again.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    shutil.rmtree(out)  # the log alone is enough to refuse
    assert "already scored" in python(copy, "src.evaluate_external", name).stderr
    assert not out.exists()
    assert attempts(copy)["event"].tolist() == [
        "started", "checks_passed", "predictions_saved", "finished", *["started", "stopped"] * 2]


def test_predictions_are_saved_before_the_metrics_and_block_a_second_run(copy):
    path = copy / "src/evaluate_external.py"
    text = path.read_text()
    head = "def analyse(name, table, cfg, ext, ev, out):\n"
    assert text.count(head) == 1
    path.write_text(text.replace(head, head + "    raise RuntimeError('broken metric')\n"))
    git(copy, "tag", "-d", "freeze-v1")
    freeze_and_tag(copy)
    out = copy / "results/phase_6"
    assert "broken metric" in python(copy, "src.evaluate_external", "breast").stderr
    assert [p.name for p in (out / "breast").iterdir()] == ["predictions.csv"]
    (out / "attempts.csv").unlink()  # the predictions alone are enough to refuse
    assert "already scored" in python(copy, "src.evaluate_external", "breast").stderr


def test_the_freeze_file_cannot_be_rewritten_after_the_tag(copy):
    before = (copy / "FREEZE.json").read_bytes()
    done = python(copy, "src.freeze")
    assert done.returncode != 0 and "already exists" in done.stderr
    assert (copy / "FREEZE.json").read_bytes() == before
