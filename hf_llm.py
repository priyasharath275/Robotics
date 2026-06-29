from __future__ import annotations

import os
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = os.environ.get("HF_MODEL", "google/gemma-2-2b-it")

_tokenizer: Optional[AutoTokenizer] = None
_model: Optional[AutoModelForCausalLM] = None
_device: Optional[str] = None


def _pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load() -> None:
    global _tokenizer, _model, _device

    if _model is not None and _tokenizer is not None:
        return

    _device = _pick_device()
    dtype = _pick_dtype()

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if _tokenizer.pad_token_id is None:
        _tokenizer.pad_token = _tokenizer.eos_token

    if torch.cuda.is_available():
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
            device_map="auto",
        )
    else:
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=dtype,
        )
        _model.to(_device)

    _model.eval()


def generate_text(prompt: str, max_new_tokens: int = 160) -> str:
    _load()

    assert _tokenizer is not None
    assert _model is not None
    assert _device is not None

    inputs = _tokenizer(prompt, return_tensors="pt", truncation=True)

    if not torch.cuda.is_available():
        inputs = {k: v.to(_device) for k, v in inputs.items()}
    else:
        model_device = next(_model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=_tokenizer.pad_token_id,
            eos_token_id=_tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output_ids[0][prompt_len:]
    text = _tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    if not text:
        text = _tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        if text.startswith(prompt):
            text = text[len(prompt):].strip()

    return text