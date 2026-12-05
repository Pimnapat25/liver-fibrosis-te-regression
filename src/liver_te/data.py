"""Metadata loading, subject-level split, train-only oversampling, and the image+tabular Dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

SUBJECT_COL = "subject"
IMAGE_COL = "image_name"
VIEW_COL = "view"
STAGE_COL = "SWE fibrosis stage"
TARGET_COL = "TE(kPa)"
IMAGE_EXTENSIONS = (".png", ".jpg")


def load_metadata(csv_path: str | Path, stages: list[str] | None = None) -> pd.DataFrame:
    """Read a metadata CSV and strip whitespace from view/stage.

    If `stages` is given, rows whose stage is not in it (e.g. the unlabelled "-") are dropped.
    """
    df = pd.read_csv(csv_path)
    df[VIEW_COL] = df[VIEW_COL].astype(str).str.strip()
    df[STAGE_COL] = df[STAGE_COL].astype(str).str.strip()
    if stages is not None:
        df = df[df[STAGE_COL].isin(stages)]
    return df.reset_index(drop=True)


def subject_split(
    df: pd.DataFrame, val_fraction: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into train/val so that no subject appears in both."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, groups=df[SUBJECT_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


def oversample(df: pd.DataFrame, mode: str, seed: int, cap: int | None = None) -> pd.DataFrame:
    """Resample smaller stage groups with replacement. Call on the train split only.

    mode: "none"; "max" (every stage up to the largest stage count);
    "second_largest" (smaller stages up to the second-largest count, optionally capped).
    """
    if mode == "none":
        return df
    counts = df[STAGE_COL].value_counts()
    if mode == "max":
        target = int(counts.iloc[0])
    elif mode == "second_largest":
        target = int(counts.iloc[1]) if len(counts) > 1 else int(counts.iloc[0])
    else:
        raise ValueError(f"unknown oversample mode: {mode}")
    if cap is not None:
        target = min(target, cap)
    parts = []
    for _, group in df.groupby(STAGE_COL, sort=True):
        if len(group) < target:
            group = group.sample(n=target, replace=True, random_state=seed)
        parts.append(group)
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def one_hot(value: str, categories: list[str]) -> list[float]:
    """One-hot encode `value`; an unseen value gives all zeros."""
    return [1.0 if value == c else 0.0 for c in categories]


def tabular_features(row: pd.Series, cfg: dict[str, Any]) -> list[float]:
    """Concatenate one-hot encodings of the configured tabular columns (view and/or stage)."""
    feats: list[float] = []
    for name in cfg["tabular"]:
        if name == "view":
            feats += one_hot(row[VIEW_COL], cfg["views"])
        elif name == "stage":
            feats += one_hot(row[STAGE_COL], cfg["stages"])
        else:
            raise ValueError(f"unknown tabular feature: {name}")
    return feats


def tabular_dim(cfg: dict[str, Any]) -> int:
    """Length of the tabular feature vector for a data config."""
    sizes = {"view": len(cfg["views"]), "stage": len(cfg["stages"])}
    return sum(sizes[name] for name in cfg["tabular"])


def find_image(image_dir: str | Path, image_name: str) -> Path:
    """Resolve `<image_dir>/<image_name>.png|.jpg`."""
    for ext in IMAGE_EXTENSIONS:
        path = Path(image_dir) / f"{image_name}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"no .png/.jpg image for {image_name!r} in {image_dir}")


class TEDataset(Dataset):
    """Returns (image tensor, tabular tensor, TE target, stage index).

    Target and stage index are NaN / -1 when the frame has no labels (test set).
    """

    def __init__(self, df: pd.DataFrame, data_cfg: dict[str, Any], transform: Any) -> None:
        self.df = df.reset_index(drop=True)
        self.cfg = data_cfg
        self.transform = transform
        self.stage_index = {s: i for i, s in enumerate(data_cfg["stages"])}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        row = self.df.iloc[idx]
        image = Image.open(find_image(self.cfg["image_dir"], row[IMAGE_COL])).convert("RGB")
        tab = torch.tensor(tabular_features(row, self.cfg), dtype=torch.float32)
        target = float(row[TARGET_COL]) if TARGET_COL in row else float("nan")
        stage = self.stage_index.get(row[STAGE_COL], -1)
        return self.transform(image), tab, torch.tensor(target, dtype=torch.float32), stage


def make_synthetic_data(
    out_dir: str | Path, n_rows: int = 12, image_size: int = 64, seed: int = 0
) -> Path:
    """Write random-noise PNGs and a fake train.csv with the real column schema.

    Used only for --dry-run and tests. Returns the CSV path; images go to `out_dir/images`.
    """
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    image_dir = out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    views = ["Intercostal", "Subcostal_hepatic_vein", "Liver/RK"]
    stages = ["F0-1", "F2", "F3", "F4"]
    rows = []
    for i in range(n_rows):
        name = f"fake_{i:03d}"
        pixels = rng.integers(0, 256, size=(image_size, image_size, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(image_dir / f"{name}.png")
        stage = stages[i % len(stages)]
        rows.append(
            {
                SUBJECT_COL: f"s{i // 2}",
                IMAGE_COL: name,
                VIEW_COL: views[i % len(views)],
                STAGE_COL: stage,
                TARGET_COL: round(float(rng.uniform(3.0, 20.0)), 1),
                "TE result": stage.replace("F0-1", "F1"),
            }
        )
    csv_path = out_dir / "train.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path
