"""Tests that the committed FREEZE.json describes the frozen models, code and data records."""

import json
import subprocess

import pandas as pd
import pytest

import src.evaluate_external as external
import src.freeze as freeze
from src.data.common import ROOT, load_config, sha256_file
from src.train_cnn import load_settings


@pytest.fixture(scope="module")
def settings():
    return load_settings(), load_config("configs/external.yaml"), load_config()


@pytest.fixture(scope="module")
def record():
    return json.loads((ROOT / "FREEZE.json").read_text())


def weights_are_here(cfg, ext):
    rows = freeze.model_rows(cfg, ext)
    return all((ROOT / cfg["models"] / f"{job}.pt").exists() for job in rows["job"])


def test_freeze_file_equals_the_current_state(settings, record):
    if not weights_are_here(*settings[:2]):
        pytest.skip("The model weights are only on Philip's computer")
    current = json.loads(json.dumps(freeze.build_record(*settings)))
    assert freeze.differences(record, current) == []


def test_freeze_file_has_the_phase_3_models_and_threshold(record):
    table = pd.read_csv(ROOT / "results/phase_3/weights.csv").set_index("job")["sha256"]
    names = [f"resnet18_fold{k}_seed{s}" for k in range(5) for s in range(3)]
    assert record["models"]["weights_sha256"] == table[names].to_dict()
    threshold = json.loads((ROOT / "results/phase_3/threshold.json").read_text())
    assert record["threshold_logit"] == threshold["threshold_logit"]
    assert record["recalibration"] == threshold["recalibration"]
    run = json.loads((ROOT / "results/phase_3/run_info.json").read_text())
    assert run["libraries"].items() <= record["libraries"].items()
    assert run["config"]["preprocess"].items() <= record["preprocessing"].items()
    assert run["evaluation"] == record["evaluation"]


def test_freeze_file_has_all_code_settings_and_external_checksums(record):
    files = record["files_sha256"]
    for pattern in ("src/**/*.py", "configs/*.yaml"):
        assert {p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern)} <= files.keys()
    for name, value in record["external_data"].items():
        path = f"data/manifests/external_{name}.json"
        manifest = json.loads((ROOT / path).read_text())
        assert value["combined_sha256"] == manifest["combined_sha256"]
        assert value["n_files"] == len(manifest["file_sha256"])
        assert value["manifest_sha256"] == files[path] == sha256_file(ROOT / path)


def test_predictions_on_this_path_equal_phase_3(settings):
    if not weights_are_here(*settings[:2]):
        pytest.skip("The model weights are only on Philip's computer")
    result = external.busi_check(*settings)
    assert result["n_images"] == 457 and result["limit"] == 1e-5 and result["passed"]
    saved = json.loads((ROOT / "results/phase_6/busi_check.json").read_text())
    assert saved["passed"] and saved["n_images"] == 457


def test_external_predictions_were_committed_only_after_the_tag(settings):
    ext = settings[1]
    for name in ext["datasets"]:
        path = f"{ext['results']}/{name}/predictions.csv"
        command = ["git", "log", "--diff-filter=A", "--format=%H", "--", path]
        for commit in subprocess.check_output(command, cwd=ROOT, text=True).split():
            assert freeze.tag_commit(ext["tag"]) not in (None, commit)
            assert freeze.git("merge-base", "--is-ancestor", ext["tag"], commit).returncode == 0
