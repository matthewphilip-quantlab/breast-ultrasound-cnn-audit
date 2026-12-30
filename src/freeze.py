"""Write and check FREEZE.json, the record of everything fixed before the external data.

The record holds the checksums of the 15 model weights, the threshold, the
recalibration, the preprocessing, all code and settings, the library versions
and the checksums of the external data recorded in Phase 1.

Run once, before the tag: python -m src.freeze
"""

import json
import platform
import re
import subprocess
from importlib.metadata import version

import pandas as pd
from torchvision.models import ResNet18_Weights

from src.data.common import ROOT, load_config, sha256_file


class FreezeError(RuntimeError):
    """Raised when something differs from the frozen state."""


def git(*args):
    """Run git in the repository and return the finished process."""
    return subprocess.run(["git", *args], cwd=ROOT, text=True, capture_output=True)


def tag_commit(tag):
    """Return the commit of a tag, or None if the tag does not exist."""
    done = git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
    return done.stdout.strip() if done.returncode == 0 else None


def model_rows(cfg, ext):
    """Return the rows of weights.csv of the frozen models: one per fold and seed."""
    spec = ext["model"]
    table = pd.read_csv(ROOT / cfg["results"] / "weights.csv")
    rows = table[(table["architecture"] == spec["architecture"]) & ~table["shuffled_labels"]]
    expected = {(k, s) for k in spec["folds"] for s in spec["seeds"]}
    if len(rows) != len(expected) or set(zip(rows["fold"], rows["seed"])) != expected:
        raise FreezeError("weights.csv does not have one model per fold and seed")
    return rows.sort_values(["fold", "seed"], ignore_index=True)


def frozen_files(ext):
    """Return the repository files that are frozen, without FREEZE.json itself."""
    listed = git("ls-files", "--cached", "--others", "--exclude-standard", "--",
                 *ext["frozen_paths"])
    if listed.returncode:
        raise FreezeError(listed.stderr.strip())
    freeze = load_config()["paths"]["freeze"]
    return sorted(f for f in listed.stdout.splitlines() if f != freeze)


def library_versions():
    """Return the installed version of every library in requirements.txt."""
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    names = [re.split(r"==", line)[0].strip() for line in lines if "==" in line]
    return {name: version(name) for name in names}


def external_record(name, data_cfg):
    """Return what the Phase 1 manifest says about one external dataset."""
    path = data_cfg["paths"]["external_manifest"].format(name=name)
    record = json.loads((ROOT / path).read_text(encoding="utf-8"))
    return {
        "manifest": path,
        "manifest_sha256": sha256_file(ROOT / path),
        "n_files": len(record["file_sha256"]),
        "n_images": record["n_images"],
        "combined_sha256": record["combined_sha256"],
    }


def build_record(cfg, ext, data_cfg):
    """Return the frozen state of the repository, the weights and the libraries."""
    threshold = json.loads((ROOT / ext["model"]["threshold"]).read_text(encoding="utf-8"))
    preprocess, evaluation = (load_config("configs/baselines.yaml")[k]
                              for k in ("preprocess", "evaluation"))
    norm = ResNet18_Weights[preprocess["weights"]].transforms()
    weights = {}
    for row in model_rows(cfg, ext).itertuples():
        weights[row.job] = sha256_file(ROOT / cfg["models"] / f"{row.job}.pt")
        if weights[row.job] != row.sha256:
            raise FreezeError(f"The weights of {row.job} do not match weights.csv")
    return {
        "tag": ext["tag"],
        "models": {
            "architecture": ext["model"]["architecture"],
            "h2": "mean logit of the 3 seeds per fold, then the mean over the 5 folds",
            "main_performance": "mean logit of all 15 models",
            "weights_sha256": weights,
        },
        "threshold_logit": threshold["threshold_logit"],
        "recalibration": threshold["recalibration"],
        "preprocessing": {
            **preprocess, "mean": list(norm.mean), "std": list(norm.std),
            "steps": "transparency on black, grayscale, bilinear resize with the aspect ratio "
                     "kept, black padding, three equal channels, ImageNet mean and std",
        },
        "evaluation": evaluation,
        "external_evaluation": ext,
        "python": platform.python_version(),
        "libraries": library_versions(),
        "external_data": {name: external_record(name, data_cfg) for name in ext["datasets"]},
        "files_sha256": {f: sha256_file(ROOT / f) for f in frozen_files(ext)},
    }


def differences(frozen, current, prefix=""):
    """Return the names of all entries that differ between two nested records."""
    names = []
    for key in sorted(set(frozen) | set(current)):
        a, b = frozen.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            names += differences(a, b, f"{prefix}{key}: ")
        elif a != b:
            names.append(f"{prefix}{key}")
    return names


def check_freeze(cfg, ext, data_cfg):
    """Stop unless everything equals FREEZE.json and the tag. Returns the tag commit."""
    path = ROOT / data_cfg["paths"]["freeze"]
    if not path.is_file():
        raise FreezeError(f"{path.name} does not exist")
    commit = tag_commit(ext["tag"])
    if commit is None:
        raise FreezeError(f"The tag {ext['tag']} does not exist")
    changed = git("diff", "--name-only", commit, "--", *ext["frozen_paths"])
    new = git("ls-files", "--others", "--exclude-standard", "--", *ext["frozen_paths"])
    if changed.returncode or new.returncode:
        raise FreezeError((changed.stderr + new.stderr).strip())
    files = changed.stdout.splitlines() + new.stdout.splitlines()
    if files:
        raise FreezeError(f"Changed since the tag {ext['tag']}: {', '.join(files[:5])}")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    # Through JSON, so that both sides have the same types.
    names = differences(frozen, json.loads(json.dumps(build_record(cfg, ext, data_cfg))))
    if names:
        raise FreezeError(f"Different from {path.name}: {'; '.join(names[:5])}")
    return commit


def main():
    """Write FREEZE.json. Stops if the tag exists, because the state is then final."""
    from src.train_cnn import load_settings

    ext, data_cfg = load_config("configs/external.yaml"), load_config()
    if tag_commit(ext["tag"]):
        raise SystemExit(f"The tag {ext['tag']} already exists. FREEZE.json is final.")
    record = build_record(load_settings(), ext, data_cfg)
    path = ROOT / data_cfg["paths"]["freeze"]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(record['models']['weights_sha256'])} weights, "
          f"{len(record['files_sha256'])} files, {len(record['libraries'])} libraries")


if __name__ == "__main__":
    main()
