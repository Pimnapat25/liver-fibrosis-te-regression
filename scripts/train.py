"""Train a model from a config: python scripts/train.py --config configs/<x>.yaml [--dry-run]."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

from liver_te.config import load_config, seed_everything
from liver_te.data import make_synthetic_data


def dry_run_cnn_config(cfg: dict[str, Any], tmp: Path) -> dict[str, Any]:
    """Swap in 12 synthetic rows, 64x64 noise images and a random-init resnet18."""
    csv_path = make_synthetic_data(tmp, n_rows=12, image_size=64, seed=cfg["seed"])
    cfg["data"].update(train_csv=str(csv_path), test_csv=None, image_dir=str(tmp / "images"))
    cfg["image"]["size"] = 64
    cfg["model"].update(backbone="resnet18", weights=None)
    cfg["train"].update(
        epochs=2, freeze_epochs=1, unfrozen_prefixes=["layer4"], batch_size=4, num_workers=0
    )
    cfg["out_dir"] = str(tmp / "out")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic data, tiny model, CPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    if cfg["model_type"] == "medgemma":
        from liver_te.medgemma import train as medgemma

        if args.dry_run:
            with tempfile.TemporaryDirectory() as tmp:
                csv_path = make_synthetic_data(tmp, seed=cfg["seed"])
                print(json.dumps(medgemma.dry_run(cfg, csv_path, Path(tmp) / "images"), indent=2))
            return
        medgemma.train(cfg, cfg["out_dir"])
        return

    from liver_te.engine import train

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dry_run_cnn_config(cfg, Path(tmp))
            print(json.dumps(train(cfg, cfg["out_dir"], max_steps_per_epoch=1), indent=2))
        return
    print(json.dumps(train(cfg, cfg["out_dir"]), indent=2))


if __name__ == "__main__":
    main()
