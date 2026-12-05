"""Stage weights, weighted L1 loss and the two local WMAE variants used during the competition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from liver_te.data import STAGE_COL


def inverse_frequency_weights(df: pd.DataFrame, stages: list[str]) -> torch.Tensor:
    """Per-stage weight 1/count, normalised to sum to 1 (stages absent from `df` get weight 0)."""
    counts = df[STAGE_COL].value_counts()
    raw = torch.tensor(
        [1.0 / counts[s] if s in counts else 0.0 for s in stages], dtype=torch.float32
    )
    return raw / raw.sum()


def weighted_l1_loss(
    pred: torch.Tensor, target: torch.Tensor, stage: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """sum(w_stage * |pred - target|) / sum(w_stage)."""
    w = weights.to(pred.device)[stage]
    return (w * (pred - target).abs()).sum() / (w.sum() + 1e-12)


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(pred - target)))


def wmae_by_stage(
    pred: np.ndarray, target: np.ndarray, stage: np.ndarray, weights: np.ndarray
) -> float:
    """WMAE with inverse stage-frequency weights (variant used in the ResNet notebooks)."""
    w = weights[stage]
    return float(np.sum(w * np.abs(pred - target)) / np.sum(w))


def wmae_inverse_target(pred: np.ndarray, target: np.ndarray) -> float:
    """WMAE with weight 1 / y_true (variant used in the AutoGluon notebook)."""
    w = 1.0 / (target + 1e-6)
    return float(np.sum(w * np.abs(pred - target)) / np.sum(w))


def all_metrics(
    pred: np.ndarray, target: np.ndarray, stage: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """MAE plus both WMAE variants."""
    return {
        "mae": mae(pred, target),
        "wmae_stage": wmae_by_stage(pred, target, stage, weights),
        "wmae_inv_target": wmae_inverse_target(pred, target),
    }
