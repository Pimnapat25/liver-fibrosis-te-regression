"""CPU-only, offline checks on synthetic data (random-noise images, fake rows)."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from liver_te.config import load_config
from liver_te.data import (
    SUBJECT_COL,
    load_metadata,
    make_synthetic_data,
    oversample,
    subject_split,
)
from liver_te.medgemma import train as medgemma
from liver_te.medgemma.formatting import build_prompt, build_target, parse_te
from liver_te.metrics import inverse_frequency_weights, wmae_by_stage, wmae_inverse_target
from liver_te.model import TERegressor, set_backbone_trainable
from liver_te.preprocessing import equalize_luma, gamma_correction

ROOT = Path(__file__).resolve().parents[1]


def run_script(script: str, config: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), "--config", config, "--dry-run"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_subject_split_then_oversample_train_only(tmp_path: Path) -> None:
    df = load_metadata(make_synthetic_data(tmp_path, n_rows=12, image_size=8))
    train_df, val_df = subject_split(df, val_fraction=0.34, seed=0)
    assert not set(train_df[SUBJECT_COL]) & set(val_df[SUBJECT_COL])
    train_os = oversample(train_df, "max", seed=0)
    assert train_os["SWE fibrosis stage"].value_counts().nunique() == 1
    assert set(train_os["image_name"]) <= set(train_df["image_name"])
    assert not set(train_os["image_name"]) & set(val_df["image_name"])


def test_preprocessing_keeps_shape() -> None:
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8))
    for out in (gamma_correction(img, 1.5), equalize_luma(img)):
        assert out.size == img.size and out.mode == "RGB"


def test_metrics() -> None:
    pred, target = np.array([5.0, 10.0]), np.array([4.0, 12.0])
    assert wmae_by_stage(pred, target, np.array([0, 1]), np.array([0.5, 0.5])) == 1.5
    assert abs(wmae_inverse_target(pred, target) - (1 / 4 + 2 / 12) / (1 / 4 + 1 / 12)) < 1e-6


def test_staged_unfreezing() -> None:
    cfg = load_config(ROOT / "configs" / "cnn_resnet50.yaml")
    model_cfg = {**cfg["model"], "backbone": "resnet18", "weights": None}
    model = TERegressor(model_cfg, tab_dim=3)
    set_backbone_trainable(model, ["layer4"])
    trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("layer4") for n in trainable)
    set_backbone_trainable(model, None)
    assert all(p.requires_grad for p in model.parameters())
    out = model(torch.randn(2, 3, 64, 64), torch.randn(2, 3))
    assert out.shape == (2,)


def test_inverse_frequency_weights(tmp_path: Path) -> None:
    df = load_metadata(make_synthetic_data(tmp_path, n_rows=12, image_size=8))
    w = inverse_frequency_weights(df, ["F0-1", "F2", "F3", "F4"])
    assert torch.isclose(w.sum(), torch.tensor(1.0))


def test_cnn_train_dry_run() -> None:
    assert "wmae_stage" in run_script("train.py", "configs/cnn_resnet50.yaml")


def test_cnn_evaluate_dry_run() -> None:
    assert "wmae_inv_target" in run_script("evaluate.py", "configs/cnn_resnet50.yaml")


def test_prompt_formatting_and_parsing() -> None:
    prompt = build_prompt("Liver/RK", "F2", "xml")
    assert "<fibrosis_stage>F2</fibrosis_stage>" in prompt
    assert "Liver/RK" in build_prompt("Liver/RK", "F2", "plain")
    assert parse_te(build_target(7.4, "xml")) == 7.4
    assert parse_te("about 12.5 kPa") == 12.5
    assert parse_te("no number") is None


def test_mask_labels() -> None:
    ids = torch.tensor([[2, 101, 100, 102, 5, 0]])
    assert medgemma.mask_labels(ids, [0, 100, 101, 102]).tolist() == [
        [2, -100, -100, -100, 5, -100]
    ]


def test_medgemma_dry_run(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "medgemma_lora.yaml")
    csv_path = make_synthetic_data(tmp_path, n_rows=12, image_size=8)
    result = medgemma.dry_run(cfg, csv_path, tmp_path / "images")
    assert result["n_records"] > 0
    assert "<te_kpa>" in result["first_target"]
    assert result["vision_lora_params"] == 0
    assert np.isfinite(result["loss"])
