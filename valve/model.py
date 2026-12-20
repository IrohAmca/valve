"""Model loading and architecture helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

_DTYPES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(dtype: str | torch.dtype | None, device: str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in (None, "auto"):
        return torch.float16 if device.startswith("cuda") else torch.float32
    try:
        return _DTYPES[dtype.lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown dtype: {dtype!r}. Options: {sorted(_DTYPES)}") from exc


def resolve_device(device: str | None) -> str:
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def load_model(
    name: str,
    dtype: str | torch.dtype | None = "auto",
    device: str | None = "auto",
    load_in_4bit: bool = False,
    trust_remote_code: bool = False,
    device_map: str | dict | None = None,
):
    """Load a causal LM and its tokenizer from the Hugging Face Hub or a local path.

    Returns ``(model, tokenizer)``. The tokenizer is set to left padding, which the
    extractor relies on to find post-instruction positions at the end of each row.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = resolve_device(device)
    torch_dtype = resolve_dtype(dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"dtype": torch_dtype, "trust_remote_code": trust_remote_code}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = device_map or device
    elif device_map is not None:
        # e.g. "auto" to split a model that does not fit one GPU across several (2x T4 on Kaggle).
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()
    return model, tokenizer


def get_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of transformer decoder blocks for common HF architectures."""
    candidates = (
        "model.layers",  # Llama, Qwen2, Mistral, Gemma, Phi-3
        "model.model.layers",  # wrapped (e.g. PEFT)
        "transformer.h",  # GPT-2, Falcon
        "gpt_neox.layers",
        "model.decoder.layers",  # OPT
        "language_model.model.layers",
        "model.language_model.layers",
    )
    for path in candidates:
        obj: Any = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return obj
    raise ValueError(
        f"Decoder layers not found for {type(model).__name__}; add a path to get_layers."
    )


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device
