"""Prompt/target formatting for MedGemma supervised fine-tuning, and parsing of generated TE."""

from __future__ import annotations

import html
import re
from typing import Any

INSTRUCTION = (
    "Analyze the provided liver ultrasound image in conjunction with the given clinical context "
    "to accurately predict the Tissue Elasticity (TE) value in kilopascals (kPa). The TE value is "
    "a quantitative measure of liver stiffness, a key indicator of fibrosis. Your prediction "
    "should be a single numerical value representing the TE(kPa)."
)

_TE_XML = re.compile(r"<te_kpa>\s*([-+]?\d*\.?\d+)\s*</te_kpa>")
_FIRST_NUMBER = re.compile(r"[-+]?\d*\.?\d+")


def build_prompt(view: str, stage: str, style: str) -> str:
    """User prompt carrying the clinical context.

    style "xml": structured <vlm_task> prompt; style "plain": one sentence.
    """
    if style == "plain":
        return (
            "Predict the TE(kPa) value for an image with the following characteristics. "
            f"SWE fibrosis stage: {stage}, View: {view}."
        )
    if style != "xml":
        raise ValueError(f"unknown prompt style: {style}")
    return (
        "<vlm_task>\n"
        f"    <instruction>{INSTRUCTION}</instruction>\n"
        "    <input>\n"
        "        <clinical_context>\n"
        f"            <view_description>{html.escape(view)}</view_description>\n"
        f"            <fibrosis_stage>{html.escape(stage)}</fibrosis_stage>\n"
        "        </clinical_context>\n"
        "    </input>\n"
        "</vlm_task>"
    )


def build_target(te_kpa: float, style: str) -> str:
    """Assistant answer the model is trained to generate."""
    if style == "xml":
        return f"<output><te_kpa>{te_kpa}</te_kpa></output>"
    return str(te_kpa)


def build_messages(prompt: str, target: str | None = None) -> list[dict[str, Any]]:
    """Chat messages with one image placeholder; the assistant turn is omitted at inference."""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    ]
    if target is not None:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return messages


def parse_te(text: str) -> float | None:
    """Read the TE value from generated text: <te_kpa> tag first, else the first number."""
    tagged = _TE_XML.search(text)
    if tagged:
        return float(tagged.group(1))
    number = _FIRST_NUMBER.search(text)
    return float(number.group(0)) if number else None
