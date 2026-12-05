"""LoRA supervised fine-tuning of MedGemma to generate TE (kPa) as text, with TRL's SFTTrainer.

The real run needs a CUDA GPU and the google/medgemma-4b-it weights. `dry_run` exercises the
formatting, label masking, LoRA construction and one optimisation step on a tiny random Gemma 3
model, offline on CPU.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Gemma3Config,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    SiglipVisionConfig,
    set_seed,
)
from trl import SFTConfig, SFTTrainer

from liver_te.data import (
    IMAGE_COL,
    STAGE_COL,
    TARGET_COL,
    VIEW_COL,
    find_image,
    load_metadata,
    oversample,
    subject_split,
)
from liver_te.medgemma.formatting import build_messages, build_prompt, build_target, parse_te
from liver_te.metrics import all_metrics, inverse_frequency_weights

VISION_TOWER_PATTERN = r".*vision_tower.*"


def build_records(df: pd.DataFrame, image_dir: str, style: str) -> list[dict[str, Any]]:
    """One SFT record per row: image path + chat messages (prompt and TE answer)."""
    records = []
    for _, row in df.iterrows():
        prompt = build_prompt(row[VIEW_COL], row[STAGE_COL], style)
        records.append(
            {
                "image_path": str(find_image(image_dir, row[IMAGE_COL])),
                "messages": build_messages(prompt, build_target(row[TARGET_COL], style)),
            }
        )
    return records


def mask_labels(input_ids: torch.Tensor, ignore_ids: list[int]) -> torch.Tensor:
    """Copy input_ids to labels with padding and image tokens set to -100 (no loss)."""
    labels = input_ids.clone()
    labels[torch.isin(input_ids, torch.tensor(ignore_ids, dtype=input_ids.dtype))] = -100
    return labels


def image_token_ids(processor: Any) -> list[int]:
    """Pad, image, begin-of-image and end-of-image token ids that get no loss."""
    tok = processor.tokenizer
    return [
        tok.pad_token_id,
        tok.image_token_id,
        tok.convert_tokens_to_ids(tok.boi_token),
        tok.convert_tokens_to_ids(tok.eoi_token),
    ]


def make_collate_fn(processor: Any, image_size: int):
    """Collate records into processor tensors with masked labels."""
    ignore = image_token_ids(processor)

    def collate(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        images = [
            [Image.open(ex["image_path"]).convert("RGB").resize((image_size, image_size))]
            for ex in examples
        ]
        texts = [
            processor.apply_chat_template(
                ex["messages"], add_generation_prompt=False, tokenize=False
            ).strip()
            for ex in examples
        ]
        batch = processor(text=texts, images=images, return_tensors="pt", padding=True)
        batch["labels"] = mask_labels(batch["input_ids"], ignore)
        return batch

    return collate


def build_lora_config(lcfg: dict[str, Any]) -> LoraConfig:
    """LoRA on all linear layers of the language model.

    With `freeze_vision_tower`, the vision tower is excluded from the LoRA targets so it gets
    no adapters (with plain "all-linear", PEFT would also adapt the vision tower's linears).
    """
    return LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        bias="none",
        target_modules="all-linear",
        exclude_modules=VISION_TOWER_PATTERN if lcfg["freeze_vision_tower"] else None,
        task_type="CAUSAL_LM",
    )


def load_model_and_processor(mcfg: dict[str, Any]) -> tuple[Any, Any]:
    """Load MedGemma in bf16, optionally 4-bit NF4 (QLoRA-style). Requires CUDA."""
    if not torch.cuda.is_available():
        raise SystemError("MedGemma fine-tuning needs a CUDA GPU; use --dry-run on CPU.")
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": "eager",
        "device_map": "auto",
    }
    if mcfg["load_in_4bit"]:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        )
    model = AutoModelForImageTextToText.from_pretrained(mcfg["model_id"], **kwargs)
    processor = AutoProcessor.from_pretrained(mcfg["model_id"])
    processor.tokenizer.padding_side = "right"
    return model, processor


def prepare_splits(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Subject-level split, then oversample the train part only.

    Returns (train_oversampled, train_original, val).
    """
    dcfg = cfg["data"]
    df = load_metadata(dcfg["train_csv"], dcfg["stages"])
    train_df, val_df = subject_split(df, dcfg["val_fraction"], cfg["seed"])
    train_os = oversample(train_df, dcfg["oversample"], cfg["seed"], dcfg.get("cap"))
    return train_os, train_df, val_df


def train(cfg: dict[str, Any], out_dir: str | Path) -> None:
    """Fine-tune LoRA adapters with SFTTrainer and save them to `out_dir/final_adapter`."""
    from datasets import Dataset

    set_seed(cfg["seed"])
    train_os, _, val_df = prepare_splits(cfg)
    style, image_dir = cfg["prompt_style"], cfg["data"]["image_dir"]
    train_ds = Dataset.from_list(build_records(train_os, image_dir, style))
    eval_records = build_records(val_df, image_dir, style)[: cfg["eval_subset"]]

    model, processor = load_model_and_processor(cfg["model"])
    args = SFTConfig(
        output_dir=str(out_dir),
        seed=cfg["seed"],
        dataset_kwargs={"skip_prepare_dataset": True},
        remove_unused_columns=False,
        label_names=["labels"],
        **cfg["sft"],
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=Dataset.from_list(eval_records),
        peft_config=build_lora_config(cfg["lora"]),
        processing_class=processor,
        data_collator=make_collate_fn(processor, cfg["image_size"]),
    )
    trainer.train()
    trainer.save_model(str(Path(out_dir) / "final_adapter"))
    processor.save_pretrained(str(Path(out_dir) / "final_adapter"))


@torch.no_grad()
def generate_te(model: Any, processor: Any, df: pd.DataFrame, cfg: dict[str, Any]) -> np.ndarray:
    """Greedy-generate an answer per row with the training prompt; NaN if no number is found."""
    preds = []
    for _, row in df.iterrows():
        prompt = build_prompt(row[VIEW_COL], row[STAGE_COL], cfg["prompt_style"])
        text = processor.apply_chat_template(
            build_messages(prompt), add_generation_prompt=True, tokenize=False
        )
        size = cfg["image_size"]
        image = Image.open(find_image(cfg["data"]["image_dir"], row[IMAGE_COL])).convert("RGB")
        inputs = processor(
            text=[text], images=[[image.resize((size, size))]], return_tensors="pt"
        ).to(model.device)
        out = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False)
        answer = processor.decode(out[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        value = parse_te(answer)
        preds.append(np.nan if value is None else value)
    return np.array(preds, dtype=float)


def evaluate(cfg: dict[str, Any], adapter_dir: str | Path) -> dict[str, float]:
    """MAE / WMAE of generated TE on the subject-level validation split."""
    from peft import PeftModel

    _, train_df, val_df = prepare_splits(cfg)
    base, processor = load_model_and_processor(cfg["model"])
    model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
    pred = generate_te(model, processor, val_df, cfg)
    stages = cfg["data"]["stages"]
    stage_idx = val_df[STAGE_COL].map({s: i for i, s in enumerate(stages)}).to_numpy()
    ok = ~np.isnan(pred)
    print(f"parsed a number for {ok.sum()}/{len(pred)} validation rows")
    weights = inverse_frequency_weights(train_df, stages).numpy()
    return all_metrics(pred[ok], val_df[TARGET_COL].to_numpy()[ok], stage_idx[ok], weights)


def tiny_gemma3(image_size: int = 28) -> Gemma3ForConditionalGeneration:
    """Randomly initialised Gemma 3 image-text model with a few thousand parameters."""
    text = Gemma3TextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=128,
        sliding_window=16,
    )
    vision = SiglipVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=image_size,
        patch_size=14,
    )
    config = Gemma3Config(
        text_config=text,
        vision_config=vision,
        mm_tokens_per_image=4,
        image_token_index=100,
        boi_token_index=101,
        eoi_token_index=102,
    )
    return Gemma3ForConditionalGeneration(config)


def dry_run(cfg: dict[str, Any], csv_path: str | Path, image_dir: str | Path) -> dict[str, Any]:
    """Offline CPU check: records, SFTConfig, LoRA on a tiny model, one optimisation step."""
    set_seed(cfg["seed"])
    df = load_metadata(csv_path, cfg["data"]["stages"])
    train_df, _ = subject_split(df, cfg["data"]["val_fraction"], cfg["seed"])
    records = build_records(train_df, str(image_dir), cfg["prompt_style"])
    SFTConfig(output_dir="unused", **{**cfg["sft"], "bf16": False, "optim": "adamw_torch"})

    model = get_peft_model(tiny_gemma3(), build_lora_config(cfg["lora"]))
    vision_lora = [n for n, _ in model.named_parameters() if "vision_tower" in n and "lora_" in n]
    pad, boi, image, eoi = 0, 101, 100, 102
    input_ids = torch.tensor([[2, boi, image, image, image, image, eoi, 5, 6, 7, pad]])
    labels = mask_labels(input_ids, [pad, boi, image, eoi])
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    out = model(
        input_ids=input_ids,
        attention_mask=(input_ids != pad).long(),
        pixel_values=torch.randn(1, 3, 28, 28),
        token_type_ids=(input_ids == image).long(),
        labels=labels,
    )
    out.loss.backward()
    optimizer.step()
    return {
        "n_records": len(records),
        "first_prompt": records[0]["messages"][0]["content"][1]["text"],
        "first_target": records[0]["messages"][1]["content"][0]["text"],
        "vision_lora_params": len(vision_lora),
        "loss": float(out.loss),
    }
