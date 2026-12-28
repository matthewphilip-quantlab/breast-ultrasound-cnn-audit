"""Image preprocessing shared by the baselines and the CNN (PRD section 4, item 1).

Grayscale, aspect ratio kept, padded with black to a square, copied to three
channels and normalised with the fixed ImageNet statistics. Nothing here is
estimated from the data.
"""

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import ResNet18_Weights


def load_gray(path):
    """Load an image as grayscale, with transparency composited on black."""
    with Image.open(path) as im:
        if "A" in im.getbands() or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (0, 0, 0, 255)), im)
        return im.convert("L")


def pad_to_square(im, size):
    """Resize with the aspect ratio kept and pad with black to size x size."""
    return ImageOps.pad(im, (size, size), method=Image.Resampling.BILINEAR, color=0)


def to_model_input(im, size, weights_name):
    """Return one grayscale image as a normalised 3 x size x size tensor."""
    norm = ResNet18_Weights[weights_name].transforms()
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (norm.mean, norm.std))
    x = np.asarray(pad_to_square(im, size)).astype(np.float32) / 255
    return (torch.from_numpy(x).expand(3, -1, -1) - mean) / std
