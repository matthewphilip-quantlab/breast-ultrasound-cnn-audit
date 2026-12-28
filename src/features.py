"""Features of the baselines. One row per image, no labels involved."""

import numpy as np
import torch
from joblib import Parallel, delayed
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from torchvision.models import ResNet18_Weights, resnet18

from src.data.common import ROOT
from src.preprocess import load_gray, to_model_input

N_JOBS = 6  # speed only, no effect on the results


def size_features(images):
    """Return width, height, width/height and log area of the original images."""
    width = images["width"].to_numpy(dtype=float)
    height = images["height"].to_numpy(dtype=float)
    return np.column_stack([width, height, width / height, np.log(width * height)])


def texture_vector(gray, params):
    """Return intensity histogram, GLCM properties and LBP histograms of one image.

    All parts are normalised by the pixel count, so the image size is not an
    explicit input.
    """
    bins = params["histogram_bins"]
    parts = [np.bincount(gray.ravel().astype(int) * bins // 256, minlength=bins) / gray.size]
    levels = params["glcm_levels"]
    glcm = graycomatrix(
        (gray.astype(int) * levels // 256).astype(np.uint8),
        distances=params["glcm_distances"],
        angles=np.deg2rad(params["glcm_angles_deg"]),
        levels=levels,
        symmetric=True,
        normed=True,
    )
    parts += [graycoprops(glcm, name).mean(axis=1) for name in params["glcm_properties"]]
    for points, radius in params["lbp"]:
        codes = local_binary_pattern(gray, points, radius, method="uniform").astype(int)
        parts.append(np.bincount(codes.ravel(), minlength=points + 2) / gray.size)
    return np.concatenate(parts)


def texture_features(images, params):
    """Return the texture vectors of the original, unpadded images."""

    def one(path):
        return texture_vector(np.asarray(load_gray(ROOT / path)), params)

    # Parallel for speed only. The results keep the row order.
    return np.stack(Parallel(n_jobs=N_JOBS)(delayed(one)(p) for p in images["path"]))


def resnet_features(images, preprocess, batch_size):
    """Return the 512 average-pooled features of a frozen ImageNet ResNet-18 (CPU)."""
    model = resnet18(weights=ResNet18_Weights[preprocess["weights"]])
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False)
    x = torch.stack(
        [
            to_model_input(load_gray(ROOT / p), preprocess["input_size"], preprocess["weights"])
            for p in images["path"]
        ]
    )
    with torch.inference_mode():
        return torch.cat([model(b) for b in x.split(batch_size)]).double().numpy()


def build_features(images, cfg):
    """Return {baseline: feature matrix}, in the row order of the image table."""
    return {
        "image_size": size_features(images),
        "texture": texture_features(images, cfg["texture"]),
        "resnet18_frozen": resnet_features(images, cfg["preprocess"], cfg["resnet"]["batch_size"]),
        "has_annotation": images[["has_annotation"]].to_numpy(dtype=float),
    }
