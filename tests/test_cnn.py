"""Tests of the CNN code. No test-fold score is computed here."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

import src.cnn as cnn
import src.evaluate_cnn as evaluate_cnn
import src.train_cnn as train_cnn
from src.data.common import ROOT, load_config
from src.data.folds import load_folds
from src.preprocess import load_gray, pad_to_square


@pytest.fixture(scope="module")
def settings():
    return train_cnn.load_settings()


@pytest.fixture(scope="module")
def loaded(cfg):
    return load_folds(cfg)


@pytest.fixture(scope="module")
def some_paths(loaded):
    return loaded[0]["path"].iloc[[0, 100, 300, 400]].tolist()


@pytest.fixture
def small(settings, tmp_path):
    """The real settings, but one short CPU epoch and a temporary model folder."""
    training = {**settings["training"], "device": "cpu", "epochs": 1, "batch_size": 8}
    return {**settings, "training": training, "models": str(tmp_path)}


def test_configuration_follows_the_phase_3_instructions(settings):
    t = settings["training"]
    assert (t["weight_decay"], t["batch_size"], t["epochs"]) == (0.01, 32, 30)
    assert train_cnn.candidates(settings["selection"]) == [
        (1e-4, "last_block"), (1e-4, "all"), (3e-4, "last_block"), (3e-4, "all")
    ]
    assert len(train_cnn.final_jobs(settings, range(5))) == 2 * 15 + 5


def test_training_images_contain_no_test_purged_or_unclean_image(cfg, loaded):
    images, folds = loaded
    purge = pd.read_csv(ROOT / cfg["paths"]["purge"])
    for k, (_, test) in folds.items():
        train = train_cnn.training_images(images, folds, k)
        used = set(train["image_id"])
        assert used == set(folds[k][0])
        assert not used & set(test)
        assert not used & set(purge.loc[purge["fold"] == k, "image_id"])
        assert k not in set(train["fold"])


def test_inner_folds_do_not_share_groups_and_have_both_classes(loaded, settings):
    images, folds = loaded
    for k in folds:
        train = train_cnn.training_images(images, folds, k)
        for fit, held in train_cnn.inner_splits(train, settings["selection"]):
            assert not set(train["group_id"].iloc[fit]) & set(train["group_id"].iloc[held])
            assert set(train["y"].iloc[fit]) == set(train["y"].iloc[held]) == {0, 1}


def test_selection_never_reads_a_test_or_purged_image(loaded, small, monkeypatch):
    """Record every image that is opened and every image that gets a score."""
    images, folds = loaded
    opened = set()

    def recording_load(path):
        opened.add(str(path.relative_to(ROOT)))
        return load_gray(path)

    monkeypatch.setattr(cnn, "load_gray", recording_load)
    monkeypatch.setitem(small, "selection", {**small["selection"], "learning_rates": [1e-4],
                                             "scopes": ["last_block"]})
    k = 2
    train = train_cnn.training_images(images, folds, k)
    inner = train_cnn.select_fold(train, "resnet18", k, small, "test")
    assert opened == set(train["path"])
    assert not opened & set(images.loc[images["fold"] == k, "path"])
    assert inner["n_validation"].sum() == len(train)

    # Other test labels give the same choice, because they never reach the selection.
    changed = images.copy()
    changed.loc[~changed["image_id"].isin(folds[k][0]), ["y", "path"]] = [1, "missing.png"]
    assert train_cnn.training_images(changed, folds, k).equals(train)


def test_choice_uses_the_mean_and_breaks_ties(settings):
    selection = settings["selection"]

    def table(scores):
        return pd.DataFrame([
            {"learning_rate": lr, "scope": scope, "auroc": score + d}
            for (lr, scope), score in scores.items() for d in (-0.05, 0, 0.05)
        ])

    keys = train_cnn.candidates(selection)
    assert train_cnn.choose(table(dict.fromkeys(keys, 0.8)), selection)[:2] == (1e-4, "last_block")
    tie = dict(zip(keys, (0.7, 0.8, 0.8, 0.8)))
    assert train_cnn.choose(table(tie), selection)[:2] == (1e-4, "all")
    best = dict(zip(keys, (0.7, 0.8, 0.8, 0.81)))
    assert train_cnn.choose(table(best), selection)[:2] == (3e-4, "all")


def test_prediction_uses_no_augmentation_and_eval_mode(settings, some_paths, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Augmentation was used for a prediction")

    monkeypatch.setattr(cnn, "augment", forbidden)
    monkeypatch.setattr(cnn, "load_training_pixels", forbidden)
    torch.manual_seed(0)
    model = cnn.build_model("efficientnet_b0", settings["architectures"]["efficientnet_b0"])
    model.train()  # predict() has to switch dropout and BatchNorm to eval mode itself
    first = cnn.predict(model, some_paths, settings["preprocess"])
    again = cnn.predict(model, some_paths, settings["preprocess"])
    assert not model.training
    assert np.array_equal(first, again)


def test_training_input_without_augmentation_equals_the_evaluation_input(settings, some_paths):
    pixels, _ = cnn.load_training_pixels(some_paths, settings["preprocess"]["input_size"])
    plain = cnn.normalise(pixels, settings["preprocess"]["weights"])
    assert torch.equal(plain, cnn.load_evaluation_inputs(some_paths, settings["preprocess"]))


def test_both_architectures_use_the_same_normalisation():
    a, b = (w.IMAGENET1K_V1.transforms() for _, w in cnn.ARCHITECTURES.values())
    assert (a.mean, a.std) == (b.mean, b.std)


def fixed(**changes):
    """Augmentation limits that change nothing, except for the given ones."""
    return {"flip_probability": 0.0, "max_rotation_deg": 0, "scale": [1.0, 1.0],
            "max_brightness": 0.0, "max_contrast": 0.0, **changes}


def test_augmentation_geometry():
    rng = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 32, 32, generator=rng)
    ones = torch.ones_like(x)
    assert torch.allclose(cnn.augment(x, ones, fixed(), rng), x, atol=1e-5)
    flipped = cnn.augment(x, ones, fixed(flip_probability=1.0), rng)
    assert torch.allclose(flipped, x.flip(3), atol=1e-5)
    # A centred square gets larger with zoom 1.1 and stays centred.
    square = torch.zeros(1, 1, 200, 200)
    square[..., 50:150, 50:150] = 1
    larger = cnn.augment(square, torch.ones_like(square), fixed(scale=[1.1, 1.1]), rng)
    assert larger.sum() == pytest.approx(110**2, rel=0.01)


def test_augmentation_stays_within_its_limits(settings):
    rng = torch.Generator().manual_seed(0)
    params = settings["augmentation"]
    assert params == {"flip_probability": 0.5, "max_rotation_deg": 10, "scale": [0.9, 1.1],
                      "max_brightness": 0.15, "max_contrast": 0.15}
    n = 400
    # A dot below the centre must stay in the lower half: no vertical flip.
    dot = torch.zeros(n, 1, 101, 101)
    dot[..., 86:95, 46:55] = 1
    out = cnn.augment(dot, torch.ones_like(dot), {**params, "max_brightness": 0,
                                                  "max_contrast": 0}, rng)
    rows = torch.arange(101.0).view(1, 1, -1, 1)
    cols = torch.arange(101.0).view(1, 1, 1, -1)
    y = (out * rows).sum((1, 2, 3)) / out.sum((1, 2, 3)) - 50
    x = (out * cols).sum((1, 2, 3)) / out.sum((1, 2, 3)) - 50
    assert (y > 0).all()
    angle = torch.rad2deg(torch.atan2(x, y)).abs()
    radius = torch.hypot(x, y) / 40
    assert 9 < angle.max() <= 10.1
    assert 0.895 < radius.min() < 0.92 and 1.08 < radius.max() < 1.105
    grey = torch.full((n, 1, 8, 8), 0.5)
    level = cnn.augment(grey, torch.ones_like(grey), fixed(max_brightness=0.15), rng)[:, 0, 4, 4]
    assert 0.425 <= level.min() < 0.43 and 0.57 < level.max() <= 0.575


def test_augmentation_keeps_the_padding_black(settings, some_paths):
    pixels, masks = cnn.load_training_pixels(some_paths, 224)
    assert (pixels[masks == 0] == 0).all() and (masks == 0).any()
    out = cnn.augment(pixels, masks, fixed(max_brightness=0.15, max_contrast=0.15),
                      torch.Generator().manual_seed(1))
    assert out[masks == 0].abs().max() < 1e-3
    assert out.min() >= 0 and out.max() <= 1


@pytest.mark.parametrize("arch", ["resnet18", "efficientnet_b0"])
@pytest.mark.parametrize("scope", ["last_block", "all"])
def test_only_the_scope_is_trained(loaded, small, arch, scope):
    train = loaded[0].groupby("y").head(8)
    arch_cfg = small["architectures"][arch]
    before = cnn.build_model(arch, arch_cfg).state_dict()
    model, _ = train_cnn.fit(train, train["y"], arch, 1e-3, scope, 0, small)
    after = model.state_dict()
    inside = tuple(f"{name}." for name in arch_cfg["last_block"])
    # Parameters and BatchNorm statistics outside the scope are bit-identical.
    for name in before:
        if name.endswith("num_batches_tracked"):
            updated = after[name] > before[name]
            assert updated == (scope == "all" or name.startswith(inside)), name
        elif scope == "last_block" and not name.startswith(inside):
            assert torch.equal(before[name], after[name]), name
        elif "running" in name:
            assert not torch.equal(before[name], after[name]), name
    first = "conv1.weight" if arch == "resnet18" else "features.0.0.weight"
    assert torch.equal(before[first], after[first]) == (scope == "last_block")


def test_same_seed_gives_the_same_model_on_the_cpu(loaded, small):
    train = loaded[0].groupby("y").head(8)
    states = [
        train_cnn.fit(train, train["y"], "resnet18", 1e-3, "all", seed, small)[0].state_dict()
        for seed in (0, 0, 1)
    ]
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    assert not torch.equal(states[0]["fc.weight"], states[2]["fc.weight"])


def test_finished_jobs_are_reused_and_protected(small):
    calls = []

    def work():
        calls.append(1)
        return torch.nn.Linear(2, 1), {"value": 0.1}

    first = train_cnn.run_job("job", small, "mark", work, save_weights=True)
    assert train_cnn.run_job("job", small, "mark", work, save_weights=True) == first
    assert len(calls) == 1
    with pytest.raises(SystemExit, match="other code or data"):
        train_cnn.run_job("job", small, "changed", work, save_weights=True)
    (ROOT / small["models"] / "job.pt").write_bytes(b"broken")
    with pytest.raises(SystemExit, match="checksum"):
        train_cnn.run_job("job", small, "mark", work, save_weights=True)


def test_shuffled_labels_keep_the_class_counts(loaded):
    y = loaded[0]["y"]
    shuffled = train_cnn.shuffled_labels(y, 0, 1)
    assert shuffled.sum() == y.sum() and not np.array_equal(shuffled, y)
    assert np.array_equal(shuffled, train_cnn.shuffled_labels(y, 0, 1))


def test_threshold_is_the_highest_with_enough_sensitivity():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], [296, 161])
    logit = rng.normal(size=457) + 2 * y
    t = evaluate_cnn.highest_threshold(y, logit, 0.9)
    assert (logit[y == 1] >= t).sum() == 145  # 145 / 161 = 0.9006, 144 / 161 = 0.894
    higher = logit[logit > t].min()
    assert (logit[y == 1] >= higher).mean() < 0.9


def test_recalibration_equals_an_unpenalised_logistic_regression():
    rng = np.random.default_rng(0)
    logit = rng.normal(size=400)
    y = (rng.random(400) < expit(0.4 + 1.7 * logit)).astype(int)
    ours = evaluate_cnn.recalibration(pd.DataFrame({"y": y, "logit": logit}))
    reference = LogisticRegression(alpha=0, tol=1e-10, max_iter=1000).fit(logit[:, None], y)
    assert ours["slope"] == pytest.approx(reference.coef_[0, 0], abs=1e-5)
    assert ours["intercept"] == pytest.approx(reference.intercept_[0], abs=1e-5)


def test_result_files_from_made_up_predictions(loaded, settings, tmp_path):
    """Run the whole report code on random logits, before any real score exists."""
    images = loaded[0]
    base = images[["image_id", "group_id", "fold", "has_annotation", "y"]]
    rng = np.random.default_rng(0)

    def made_up(signal):
        noise = rng.normal(size=len(base))
        return evaluate_cnn.with_logit(base, noise + signal * base["y"].to_numpy() - 0.7)

    tables = {(a, s): made_up(1.5) for a in settings["architectures"] for s in (0, 1, 2)}
    ev = {**load_config("configs/baselines.yaml")["evaluation"], "n_bootstrap": 50}
    evaluate_cnn.write_results(tables, made_up(0), made_up(1.5), settings, ev, tmp_path)
    mean = pd.read_csv(tmp_path / "oof" / "resnet18.csv")
    logits = [tables[("resnet18", s)]["logit"] for s in (0, 1, 2)]
    assert np.allclose(mean["logit"], np.mean(logits, axis=0))
    differences = pd.read_csv(tmp_path / "paired_differences.csv")
    assert set(zip(differences["model_a"], differences["model_b"])) == {
        ("resnet18", "resnet18_frozen"), ("efficientnet_b0", "resnet18")
    }
    metrics = pd.read_csv(tmp_path / "metrics.csv")
    assert set(metrics["subset"]) == {"all_clean", "no_annotation", "with_annotation"}
