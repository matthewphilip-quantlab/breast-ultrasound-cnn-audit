"""Fake BrEaST and BUS-BRA data in a temporary copy of the repository.

The copy is a separate git repository with its own FREEZE.json and tag, so the
real evaluation script runs unchanged and nothing is written to this repository.
All pixels are random and all scores from them are meaningless.

Full rehearsal with the real file counts: python tests/fake_external.py breast
                                          python tests/fake_external.py busbra
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FULL = {"breast": {"benign": 154, "malignant": 98, "normal": 4},
        "busbra": {"benign": (722, 546), "malignant": (342, 265)}}  # (patients, with two images)
SMALL = {"breast": {"benign": 14, "malignant": 9, "normal": 2},
         "busbra": {"benign": (12, 8), "malignant": (8, 5)}}


def run(root, *args):
    """Run a command in the copy and return the finished process."""
    return subprocess.run(args, cwd=root, text=True, capture_output=True)


def git(root, *args):
    """Run git in the copy and stop if it fails."""
    done = run(root, "git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
               "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args)
    assert done.returncode == 0, done.stderr
    return done.stdout


def python(root, module, *args):
    """Run a module of the copy."""
    return run(root, sys.executable, "-m", module, *args)


def manifest(name):
    """Return the committed Phase 1 manifest, used only for file and column names."""
    return json.loads((REPO / f"data/manifests/external_{name}.json").read_text())


def noise(rng, path, mode):
    """Save a random image, as RGBA for BrEaST and as grayscale for BUS-BRA."""
    height, width = rng.integers(60, 160, 2)
    shape = (height, width, 4) if mode == "RGBA" else (height, width)
    pixels = rng.integers(0, 256, shape, dtype=np.uint8)
    if mode == "RGBA":
        pixels[..., 3] = 255
    Image.fromarray(pixels).save(path)


def write_breast(root, sizes):
    """Write a fake BrEaST folder: images, masks, clinical table and archive."""
    base, rng = root / "data/external/breast", np.random.default_rng(1)
    folder = base / "BrEaST-Lesions_USG-images_and_masks"
    folder.mkdir(parents=True)
    labels = rng.permutation([c for c, n in sizes.items() for _ in range(n)])
    rows = []
    for i, label in enumerate(labels, 1):
        noise(rng, folder / f"case{i:03d}.png", "RGBA")
        if label != "normal":
            Image.new("L", (8, 8)).save(folder / f"case{i:03d}_tumor.png")
        rows.append({"CaseID": i, "Image_filename": f"case{i:03d}.png", "Classification": label})
    Image.new("L", (8, 8)).save(folder / "case001_other1.png")
    table = pd.DataFrame(rows).reindex(columns=manifest("breast")["clinical_columns"])
    table.to_excel(base / "BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx", index=False)
    (base / "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip").write_bytes(b"fake")
    return {"images": len(labels), **sizes}


def write_busbra(root, sizes):
    """Write a fake BUS-BRA folder: images, masks, tables, licence and archive."""
    base, rng = root / "data/external/busbra", np.random.default_rng(2)
    for name in ("Images", "Masks"):
        (base / "BUSBRA" / name).mkdir(parents=True)
    patients = [(c, i < two) for c, (n, two) in sizes.items() for i in range(n)]
    rows = []
    for case, k in enumerate(rng.permutation(len(patients)), 1):
        label, has_two = patients[k]
        for side in ("l", "r") if has_two else ("s",):
            noise(rng, base / f"BUSBRA/Images/bus_{case:04d}-{side}.png", "L")
            Image.new("L", (8, 8)).save(base / f"BUSBRA/Masks/mask_{case:04d}-{side}.png")
            rows.append({"ID": f"bus_{case:04d}-{side}", "Case": case, "Pathology": label})
    table = pd.DataFrame(rows).reindex(columns=manifest("busbra")["table_columns"])
    table.to_csv(base / "BUSBRA/bus_data.csv", index=False)
    for name in ("BUSBRA/5-fold-cv.csv", "BUSBRA/10-fold-cv.csv", "BUSBRA/LICENSE.txt", "BUSBRA.zip"):
        (base / name).write_text("fake")
    return {"images": len(rows), "patients": len(patients),
            **{f"{c}_patients": n for c, (n, _) in sizes.items()}}


def build(root, sizes):
    """Make a frozen and tagged copy of the repository with fake external data."""
    listed = run(REPO, "git", "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in filter(None, listed.stdout.split("\0")):
        if name != "FREEZE.json" and (REPO / name).is_file():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REPO / name, root / name)
    shutil.rmtree(root / "results/phase_6", ignore_errors=True)
    (root / "models/phase_3").mkdir(parents=True)
    for path in (REPO / "models/phase_3").glob("resnet18_fold*_seed*.pt"):
        (root / "models/phase_3" / path.name).symlink_to(path)

    settings = yaml.safe_load((root / "configs/data.yaml").read_text())
    for name, write in (("breast", write_breast), ("busbra", write_busbra)):
        settings["external"][name]["expected"] = write(root, sizes[name])
    (root / "configs/data.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    (root / "FREEZE.json").write_text("{}")  # lets the Phase 1 recorder read the fake data
    done = python(root, "src.data.record_external")
    assert done.returncode == 0, done.stderr
    git(root, "init", "-q", "-b", "main")
    git(root, "add", "-A")
    freeze_and_tag(root)


def freeze_and_tag(root):
    """Write FREEZE.json, commit everything and set the tag."""
    done = python(root, "src.freeze")
    assert done.returncode == 0, done.stderr
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "Fake freeze")
    git(root, "tag", "-a", "freeze-v1", "-m", "Fake freeze")


def rehearse(name):
    """Run the whole evaluation on fake data with the real file counts, then delete it."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        build(root, FULL)
        for key in FULL:
            fake = json.loads((root / f"data/manifests/external_{key}.json").read_text())
            assert fake["matches_expected"] and fake["n_images"] == manifest(key)["n_images"]
        first, second = (python(root, "src.evaluate_external", name) for _ in range(2))
        assert first.returncode == 0, first.stderr
        assert second.returncode != 0 and "already scored" in second.stderr
        out = root / "results/phase_6"
        tables = {p.name: pd.read_csv(p) for p in sorted((out / name).glob("*.csv"))}
        summary = {k: list(t.shape) for k, t in tables.items()}
        counts = tables["metrics.csv"].iloc[0][["n_images", "n_patients", "prevalence"]].to_dict()
        print(json.dumps({
            "dataset": name, "data": "FAKE", "table_shapes": summary, **counts,
            "undefined_samples": int(tables["metrics.csv"]["n_undefined_samples"].sum()),
            "sklearn": json.loads((out / name / "sklearn_check.json").read_text()),
            "files": sorted(p.name for p in (out / name).iterdir()),
            "events": pd.read_csv(out / "attempts.csv")["event"].tolist(),
        }, indent=2))
    print("The temporary folder was deleted:", not root.exists())


if __name__ == "__main__":
    rehearse(sys.argv[1])
