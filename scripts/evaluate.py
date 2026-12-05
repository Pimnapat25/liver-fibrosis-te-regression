"""Evaluate on the subject-level validation split:
python scripts/evaluate.py --config configs/<x>.yaml [--checkpoint PATH] [--dry-run]."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from liver_te.config import load_config, seed_everything

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train import dry_run_cnn_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", help="CNN .pt file or MedGemma adapter dir")
    parser.add_argument("--dry-run", action="store_true", help="synthetic data, tiny model, CPU")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])

    if cfg["model_type"] == "medgemma":
        if args.dry_run:
            sys.exit("MedGemma evaluation needs the real model; its dry run is in scripts/train.py")
        from liver_te.medgemma.train import evaluate

        adapter = args.checkpoint or str(Path(cfg["out_dir"]) / "final_adapter")
        print(json.dumps(evaluate(cfg, adapter), indent=2))
        return

    from liver_te.engine import evaluate, train

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dry_run_cnn_config(cfg, Path(tmp))
            train(cfg, cfg["out_dir"], max_steps_per_epoch=1)
            ckpt = Path(cfg["out_dir"]) / "best.pt"
            print(json.dumps(evaluate(cfg, ckpt, cfg["out_dir"]), indent=2))
        return
    ckpt = args.checkpoint or str(Path(cfg["out_dir"]) / "best.pt")
    print(json.dumps(evaluate(cfg, ckpt, cfg["out_dir"]), indent=2))


if __name__ == "__main__":
    main()
