"""Image preprocessing: gamma correction, luma histogram equalisation, torchvision transforms."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def gamma_correction(img: Image.Image, gamma: float) -> Image.Image:
    """Apply out = 255 * (in / 255) ** (1 / gamma) through a lookup table."""
    table = (np.power(np.arange(256) / 255.0, 1.0 / gamma) * 255.0).astype(np.uint8)
    return Image.fromarray(table[np.asarray(img.convert("RGB"))])


def equalize_luma(img: Image.Image) -> Image.Image:
    """Histogram-equalise the luma (Y) channel only, keeping colour (the SWE overlay)."""
    y, cb, cr = img.convert("YCbCr").split()
    return Image.merge("YCbCr", (ImageOps.equalize(y), cb, cr)).convert("RGB")


class Preprocess:
    """Optional gamma correction followed by optional luma histogram equalisation."""

    def __init__(self, gamma: float | None = None, hist_eq: bool = False) -> None:
        self.gamma = gamma
        self.hist_eq = hist_eq

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.gamma:
            img = gamma_correction(img, self.gamma)
        if self.hist_eq:
            img = equalize_luma(img)
        return img


def build_transforms(cfg: dict[str, Any], train: bool) -> transforms.Compose:
    """Build the train (augmented) or eval transform from the `image` config section."""
    size = cfg["size"]
    steps: list[Any] = [
        Preprocess(cfg.get("gamma"), cfg.get("hist_eq", False)),
        transforms.Resize((size, size)),
    ]
    if train:
        aug = cfg["augment"]
        steps += [
            transforms.RandomRotation(aug["rotation"]),
            transforms.RandomAffine(
                degrees=0,
                translate=(aug["translate"], aug["translate"]),
                scale=(1 - aug["scale"], 1 + aug["scale"]),
            ),
        ]
        if aug.get("color_jitter"):
            steps.append(
                transforms.ColorJitter(brightness=aug["color_jitter"], contrast=aug["color_jitter"])
            )
        steps.append(transforms.RandomHorizontalFlip(p=aug["hflip"]))
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)
