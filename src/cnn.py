"""CNN construction, augmentation, training and prediction.

Everything random depends only on the seed given to `train_model`, so the
result of one training does not depend on which trainings ran before it.
"""

import math

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    resnet18,
)

from src.data.common import ROOT
from src.preprocess import load_gray, pad_to_square, to_model_input

ARCHITECTURES = {
    "resnet18": (resnet18, ResNet18_Weights),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights),
}


def build_model(arch, arch_cfg):
    """Return the ImageNet model with a new output layer that gives one logit."""
    builder, weights = ARCHITECTURES[arch]
    model = builder(weights=weights[arch_cfg["weights"]])
    if arch == "resnet18":
        model.fc = nn.Linear(model.fc.in_features, 1)
    else:
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model


def set_trainable(model, scope, last_block):
    """Freeze every parameter outside the scope and return the trainable ones."""
    if scope not in ("all", "last_block"):
        raise ValueError(f"Unknown scope: {scope}")
    model.requires_grad_(scope == "all")
    if scope == "last_block":
        for name in last_block:
            model.get_submodule(name).requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def set_train_mode(model, scope, last_block):
    """Use train mode, but keep the frozen part (with its BatchNorm) in eval mode."""
    model.train(scope == "all")
    if scope == "last_block":
        for name in last_block:
            model.get_submodule(name).train()


def load_training_pixels(paths, size):
    """Return (pixels in 0-1, content mask), each n x 1 x size x size.

    The mask is 0 on the black padding, so that augmentation keeps it black.
    """
    pixels, masks = [], []
    for path in paths:
        im = load_gray(ROOT / path)
        pixels.append(np.asarray(pad_to_square(im, size)))
        masks.append(np.asarray(pad_to_square(Image.new("L", im.size, 255), size)) > 127)
    pixels, masks = (
        torch.from_numpy(np.stack(a).astype(np.float32))[:, None] for a in (pixels, masks)
    )
    return pixels / 255, masks


def load_evaluation_inputs(paths, preprocess):
    """Return the plain model inputs, exactly as used by the Phase 2 baselines."""
    size, weights = preprocess["input_size"], preprocess["weights"]
    return torch.stack([to_model_input(load_gray(ROOT / p), size, weights) for p in paths])


def normalise(pixels, weights_name):
    """Copy to three channels and apply the ImageNet mean and std."""
    norm = ResNet18_Weights[weights_name].transforms()
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (norm.mean, norm.std))
    return (pixels.expand(-1, 3, -1, -1) - mean) / std


def augment(pixels, masks, params, rng):
    """Return randomly changed copies of a batch. One draw per image.

    Brightness multiplies the pixels. Contrast scales them around the mean of
    the image content. Flip, rotation and zoom are one bilinear resampling.
    """
    n = len(pixels)

    def uniform(low, high):
        return low + (high - low) * torch.rand(n, 1, 1, 1, generator=rng)

    brightness = uniform(1 - params["max_brightness"], 1 + params["max_brightness"])
    contrast = uniform(1 - params["max_contrast"], 1 + params["max_contrast"])
    angle = torch.deg2rad(uniform(-params["max_rotation_deg"], params["max_rotation_deg"])).flatten()
    zoom = uniform(*params["scale"]).flatten()
    flip = torch.where(torch.rand(n, generator=rng) < params["flip_probability"], -1.0, 1.0)

    x = pixels * brightness
    mean = (x * masks).sum(dim=(1, 2, 3), keepdim=True) / masks.sum(dim=(1, 2, 3), keepdim=True)
    x = ((x - mean) * contrast + mean).clamp(0, 1) * masks

    # Maps output to input coordinates, so the zoom is inverted.
    cos, sin, zero = torch.cos(angle) / zoom, torch.sin(angle) / zoom, torch.zeros(n)
    theta = torch.stack(
        [torch.stack([flip * cos, -flip * sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1
    )
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def steps_per_epoch(n_images, params):
    """Return the number of batches per epoch."""
    if params["drop_last"]:
        return n_images // params["batch_size"]
    return math.ceil(n_images / params["batch_size"])


def train_model(paths, y, arch, arch_cfg, learning_rate, scope, seed, training, preprocess,
                augmentation, load_pixels=load_training_pixels):
    """Train one model for a fixed number of epochs.

    augmentation=None turns augmentation off (memorisation check only).
    load_pixels(paths, size) gives the pixels and content masks before augmentation.
    Returns (model in eval mode, mean training loss per epoch).
    """
    device = torch.device(training["device"])
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    pixels, masks = load_pixels(paths, preprocess["input_size"])
    target = torch.tensor(np.array(y), dtype=torch.float32)

    model = build_model(arch, arch_cfg).to(device)
    trainable = set_trainable(model, scope, arch_cfg["last_block"])
    optimizer = torch.optim.AdamW(
        trainable, lr=learning_rate, weight_decay=training["weight_decay"]
    )
    batch, n_batches = training["batch_size"], steps_per_epoch(len(paths), training)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_batches * training["epochs"]
    )
    set_train_mode(model, scope, arch_cfg["last_block"])
    history = []
    for _ in range(training["epochs"]):
        order, total = torch.randperm(len(paths), generator=rng), 0.0
        for i in range(n_batches):
            rows = order[i * batch : (i + 1) * batch]
            x = pixels[rows]
            if augmentation is not None:
                x = augment(x, masks[rows], augmentation, rng)
            x = normalise(x, preprocess["weights"]).to(device)
            loss = F.binary_cross_entropy_with_logits(model(x).squeeze(1), target[rows].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        history.append(total / n_batches)
        if not math.isfinite(history[-1]):
            raise RuntimeError("The training loss is not finite")
    return model.eval(), history


def predict(model, paths, preprocess, batch_size=64):
    """Return one logit per image, without augmentation and in eval mode."""
    return predict_inputs(model, load_evaluation_inputs(paths, preprocess), batch_size)


def predict_inputs(model, x, batch_size=64):
    """Return one logit per prepared model input, in eval mode."""
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        logits = [model(b.to(device)).squeeze(1).cpu() for b in x.split(batch_size)]
    return torch.cat(logits).double().numpy()
