"""Tests for the shared preprocessing and the baseline features."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.data.common import load_config
from src.features import resnet_features, size_features, texture_vector
from src.preprocess import to_model_input


@pytest.fixture(scope="module")
def bcfg():
    return load_config("configs/baselines.yaml")


def test_model_input_keeps_the_aspect_ratio_and_copies_channels(bcfg):
    size, weights = bcfg["preprocess"]["input_size"], bcfg["preprocess"]["weights"]
    x = to_model_input(Image.new("L", (200, 100), 255), size, weights)
    assert x.shape == (3, 224, 224)
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    gray = x.numpy() * std[:, None, None] + mean[:, None, None]
    assert np.allclose(gray[0], gray[1], atol=1e-6) and np.allclose(gray[0], gray[2], atol=1e-6)
    assert np.allclose(gray[:, :55], 0, atol=1e-6) and np.allclose(gray[:, 57:167], 1, atol=1e-6)


def test_size_features():
    x = size_features(pd.DataFrame({"width": [200], "height": [100]}))
    assert np.allclose(x, [[200, 100, 2, np.log(20000)]])


def test_texture_parts_are_normalised_and_ignore_the_image_size(bcfg):
    params = bcfg["texture"]
    flat = [texture_vector(np.full(shape, 90, np.uint8), params) for shape in ((60, 80), (90, 50))]
    bins = params["histogram_bins"]
    assert flat[0][:bins].sum() == pytest.approx(1)
    assert np.allclose(flat[0][: bins + 15], flat[1][: bins + 15])
    noise = np.random.default_rng(0).integers(0, 256, (64, 64)).astype(np.uint8)
    vector = texture_vector(noise, params)
    assert len(vector) == bins + 5 * 3 + 10 + 18 and np.isfinite(vector).all()
    assert vector[-28:-18].sum() == pytest.approx(1) and vector[-18:].sum() == pytest.approx(1)


def test_resnet_features_do_not_depend_on_the_batch(tmp_path, bcfg):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(3):
        paths.append(tmp_path / f"{i}.png")
        Image.fromarray(rng.integers(0, 256, (80, 120)).astype(np.uint8)).save(paths[-1])
    images = pd.DataFrame({"path": [str(p) for p in paths]})
    x = resnet_features(images, bcfg["preprocess"], 64)
    assert x.shape == (3, 512)
    assert np.array_equal(x, resnet_features(images, bcfg["preprocess"], 64))
    assert np.allclose(x, resnet_features(images, bcfg["preprocess"], 1), atol=1e-5)
