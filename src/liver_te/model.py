"""CNN backbone + tabular MLP regressor, RadImageNet weight loading, staged unfreezing."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torchvision import models

_BACKBONES = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1, "classifier"),
}
_STRIP_PREFIXES = ("module.", "backbone.", "image_backbone.")


def load_radimagenet(backbone: nn.Module, path: str) -> None:
    """Load a local RadImageNet PyTorch checkpoint into a torchvision backbone.

    Loads non-strictly (the checkpoint has no classifier head) but fails if no key matched,
    so a key-name mismatch cannot silently leave the backbone randomly initialised.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    cleaned = {}
    for key, value in state.items():
        for prefix in _STRIP_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    result = backbone.load_state_dict(cleaned, strict=False)
    matched = len(cleaned) - len(result.unexpected_keys)
    if matched == 0:
        raise RuntimeError(f"no RadImageNet weights matched backbone keys in {path}")
    print(
        f"RadImageNet: loaded {matched} tensors, "
        f"{len(result.missing_keys)} backbone keys left at init"
    )


def build_backbone(name: str, weights: str | None) -> tuple[nn.Module, int]:
    """Return a headless backbone and its feature size.

    weights: "imagenet", None (random init), or a path to a RadImageNet .pt file.
    """
    factory, imagenet_weights, head_attr = _BACKBONES[name]
    net = factory(weights=imagenet_weights if weights == "imagenet" else None)
    if weights not in (None, "imagenet"):
        load_radimagenet(net, weights)
    feat_dim = getattr(net, head_attr).in_features
    setattr(net, head_attr, nn.Identity())
    return net, feat_dim


def _mlp(in_dim: int, hidden: list[int], dropout: float) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    for i, h in enumerate(hidden):
        layers += [nn.Linear(in_dim, h), nn.ReLU(inplace=True)]
        if i < len(hidden) - 1:
            layers.append(nn.Dropout(dropout))
        in_dim = h
    return nn.Sequential(*layers), in_dim


class TERegressor(nn.Module):
    """Image backbone features + tabular MLP features -> MLP -> TE (kPa)."""

    def __init__(self, model_cfg: dict[str, Any], tab_dim: int) -> None:
        super().__init__()
        self.backbone, feat_dim = build_backbone(model_cfg["backbone"], model_cfg["weights"])
        self.tabular, tab_out = _mlp(tab_dim, model_cfg["tab_hidden"], model_cfg["tab_dropout"])
        head: list[nn.Module] = []
        in_dim = feat_dim + tab_out
        for h in model_cfg["head_hidden"]:
            head += [
                nn.Linear(in_dim, h),
                nn.ReLU(inplace=True),
                nn.Dropout(model_cfg["head_dropout"]),
            ]
            in_dim = h
        head.append(nn.Linear(in_dim, 1))
        self.head = nn.Sequential(*head)

    def forward(self, image: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([self.backbone(image), self.tabular(tab)], dim=1)
        return self.head(feats).squeeze(1)


def set_backbone_trainable(model: TERegressor, prefixes: list[str] | None) -> None:
    """Train only backbone parameters whose name starts with one of `prefixes`.

    `None` makes the whole backbone trainable. Tabular MLP and head always train.
    """
    for name, param in model.backbone.named_parameters():
        param.requires_grad = prefixes is None or name.startswith(tuple(prefixes))
