"""Training and evaluation loops for the CNN regressor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from liver_te.data import TEDataset, load_metadata, oversample, subject_split, tabular_dim
from liver_te.metrics import all_metrics, inverse_frequency_weights, weighted_l1_loss
from liver_te.model import TERegressor, set_backbone_trainable
from liver_te.preprocessing import build_transforms


def prepare_splits(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train.csv, split by subject, oversample the train part only.

    Returns (train_oversampled, train_original, val).
    """
    data_cfg = cfg["data"]
    df = load_metadata(data_cfg["train_csv"], data_cfg["stages"])
    train_df, val_df = subject_split(df, data_cfg["val_fraction"], cfg["seed"])
    train_os = oversample(train_df, data_cfg["oversample"], cfg["seed"], data_cfg.get("cap"))
    return train_os, train_df, val_df


def make_loader(
    df: pd.DataFrame, cfg: dict[str, Any], train: bool, num_workers: int = 0
) -> DataLoader:
    """DataLoader over a metadata frame with train or eval transforms."""
    ds = TEDataset(df, cfg["data"], build_transforms(cfg["image"], train=train))
    return DataLoader(
        ds, batch_size=cfg["train"]["batch_size"], shuffle=train, num_workers=num_workers
    )


@torch.no_grad()
def predict(model: TERegressor, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    """Run the model over a loader; returns predictions, targets and stage indices."""
    model.eval()
    preds, targets, stages = [], [], []
    for image, tab, target, stage in loader:
        preds.append(model(image.to(device), tab.to(device)).cpu())
        targets.append(target)
        stages.append(stage)
    return {
        "pred": torch.cat(preds).numpy(),
        "target": torch.cat(targets).numpy(),
        "stage": torch.cat(stages).numpy(),
    }


def train(cfg: dict[str, Any], out_dir: str | Path, max_steps_per_epoch: int | None = None) -> dict:
    """Train with staged unfreezing; save the best checkpoint by `train.select_metric`.

    Returns the best validation metrics.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = cfg["train"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_os, train_df, val_df = prepare_splits(cfg)
    stages = cfg["data"]["stages"]
    # Loss weights come from the frame the loss actually sees (after oversampling, as in the
    # original run); metric weights come from the train split before oversampling.
    loss_weights = inverse_frequency_weights(train_os, stages)
    metric_weights = inverse_frequency_weights(train_df, stages).numpy()

    workers = tcfg.get("num_workers", 0)
    train_loader = make_loader(train_os, cfg, train=True, num_workers=workers)
    val_loader = make_loader(val_df, cfg, train=False, num_workers=workers)

    model = TERegressor(cfg["model"], tabular_dim(cfg["data"])).to(device)
    freeze_epochs = tcfg["freeze_epochs"]
    if freeze_epochs > 0:
        set_backbone_trainable(model, tcfg["unfrozen_prefixes"])
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=tcfg["plateau_patience"]
    )

    best: dict[str, float] = {}
    for epoch in range(1, tcfg["epochs"] + 1):
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            set_backbone_trainable(model, None)
            for group in optimizer.param_groups:
                group["lr"] = tcfg["finetune_lr"]

        model.train()
        running, n_steps = 0.0, 0
        for step, (image, tab, target, stage) in enumerate(train_loader):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                break
            pred = model(image.to(device), tab.to(device))
            target = target.to(device)
            if tcfg["loss"] == "weighted_l1":
                loss = weighted_l1_loss(pred, target, stage.to(device), loss_weights)
            else:
                loss = torch.nn.functional.l1_loss(pred, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
            n_steps += 1

        out = predict(model, val_loader, device)
        metrics = all_metrics(out["pred"], out["target"], out["stage"], metric_weights)
        scheduler.step(metrics["mae"])
        print(
            f"epoch {epoch}/{tcfg['epochs']} train_loss {running / max(n_steps, 1):.4f} "
            + " ".join(f"val_{k} {v:.4f}" for k, v in metrics.items())
            + f" lr {optimizer.param_groups[0]['lr']:.1e}"
        )
        key = tcfg["select_metric"]
        if not best or metrics[key] < best[key]:
            best = metrics
            torch.save(model.state_dict(), out_dir / "best.pt")
    return best


def evaluate(cfg: dict[str, Any], checkpoint: str | Path, out_dir: str | Path) -> dict[str, float]:
    """Score a checkpoint on the subject-level validation split.

    If `data.test_csv` is set, also writes TE predictions for it to `out_dir/test_predictions.csv`.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, train_df, val_df = prepare_splits(cfg)
    metric_weights = inverse_frequency_weights(train_df, cfg["data"]["stages"]).numpy()

    model = TERegressor({**cfg["model"], "weights": None}, tabular_dim(cfg["data"])).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    out = predict(model, make_loader(val_df, cfg, train=False), device)
    metrics = all_metrics(out["pred"], out["target"], out["stage"], metric_weights)

    test_csv = cfg["data"].get("test_csv")
    if test_csv:
        test_df = load_metadata(test_csv)
        test_out = predict(model, make_loader(test_df, cfg, train=False), device)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        test_df.assign(**{"TE(kPa)": test_out["pred"]}).to_csv(
            out_dir / "test_predictions.csv", index=False
        )
    return metrics
