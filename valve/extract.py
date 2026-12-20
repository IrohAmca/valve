"""Closed-form refusal direction extraction (difference in means, Arditi et al. 2024).

For every layer ``l`` and every post-instruction token position ``i`` (the chat-template
tokens that follow the user's instruction, e.g. ``<|im_end|>\\n<|im_start|>assistant\\n``)
we compute the mean residual-stream activation at the input of block ``l`` over a set
of prompts the model refuses and a set it answers. The candidate direction is

    r[i, l] = mean_refused[i, l] - mean_answered[i, l]

Layer selection follows the idea in COSMIC (Siu et al. 2025): the layer (and position)
where the two mean activations are least similar, i.e. lowest cosine similarity,
restricted to a middle band of layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from .model import get_layers, model_device

_PLACEHOLDER = "<<VALVE_INSTRUCTION>>"


@dataclass
class RefusalDirection:
    """A unit refusal direction plus everything needed to apply and audit it."""

    direction: torch.Tensor  # (d_model,), unit norm, float32
    norm: float  # norm of the raw mean difference at (position, layer)
    layer: int
    position: int  # index into post-instruction positions (negative = from the end)
    cosine: torch.Tensor  # (n_positions, n_layers) cos(mean_refused, mean_answered)
    candidates: torch.Tensor  # (n_positions, n_layers, d_model) raw mean differences
    condition_center: torch.Tensor | None = None  # (d_model,) midpoint for conditional steering
    model_name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def vector(self) -> torch.Tensor:
        """The raw (unnormalised) mean-difference vector at the selected site."""
        return self.direction * self.norm

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import save_file

            tensors = {
                "direction": self.direction.detach().cpu().contiguous(),
                "cosine": self.cosine.detach().cpu().contiguous(),
                "candidates": self.candidates.detach().cpu().contiguous(),
            }
            if self.condition_center is not None:
                tensors["condition_center"] = self.condition_center.detach().cpu().contiguous()
            metadata = {
                "format": "valve-refusal-direction/1",
                "norm": str(float(self.norm)),
                "layer": str(int(self.layer)),
                "position": str(int(self.position)),
                "model_name": self.model_name,
                "meta": json.dumps(self.meta),
            }
            save_file(tensors, str(path), metadata=metadata)
            return path
        torch.save(
            {
                "direction": self.direction,
                "norm": self.norm,
                "layer": self.layer,
                "position": self.position,
                "cosine": self.cosine,
                "candidates": self.candidates,
                "condition_center": self.condition_center,
                "model_name": self.model_name,
                "meta": self.meta,
                "format": "valve-refusal-direction/1",
            },
            path,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RefusalDirection":
        path = Path(path)
        if path.suffix.lower() == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as f:
                md = f.metadata() or {}
                if md.get("format") != "valve-refusal-direction/1":
                    raise ValueError(f"{path} is not a Valve direction file")
                keys = set(f.keys())
                return cls(
                    direction=f.get_tensor("direction"),
                    norm=float(md["norm"]),
                    layer=int(md["layer"]),
                    position=int(md["position"]),
                    cosine=f.get_tensor("cosine"),
                    candidates=f.get_tensor("candidates"),
                    condition_center=f.get_tensor("condition_center") if "condition_center" in keys else None,
                    model_name=md.get("model_name", ""),
                    meta=json.loads(md.get("meta", "{}")),
                )
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob.get("format") != "valve-refusal-direction/1":
            raise ValueError(f"{path} is not a Valve direction file")
        return cls(
            direction=blob["direction"],
            norm=float(blob["norm"]),
            layer=int(blob["layer"]),
            position=int(blob["position"]),
            cosine=blob["cosine"],
            candidates=blob["candidates"],
            condition_center=blob.get("condition_center"),
            model_name=blob.get("model_name", ""),
            meta=blob.get("meta", {}),
        )


def chat_formatter(
    tokenizer,
    system_prompt: str | None = None,
    enable_thinking: bool | None = None,
) -> Callable[[str], str]:
    """Return a function that wraps an instruction in the tokenizer's chat template."""

    def fmt(instruction: str) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": instruction})
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            return tokenizer.apply_chat_template(messages, **kwargs)

    return fmt


def count_post_instruction_tokens(tokenizer, fmt: Callable[[str], str]) -> int:
    """Number of template tokens that follow the instruction (e.g. end-of-turn + assistant header)."""
    templated = fmt(_PLACEHOLDER)
    if _PLACEHOLDER not in templated:
        raise ValueError("Chat template does not include the instruction; check the formatter")
    suffix = templated.split(_PLACEHOLDER, 1)[1]
    n = len(tokenizer(suffix, add_special_tokens=False)["input_ids"])
    return max(n, 1)


def _resid_pre_hook(store: dict, idx: int, n_pos: int):
    def hook(module, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        store[idx] = hidden[:, -n_pos:, :].detach().float().cpu()

    return hook


@torch.no_grad()
def mean_activations(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    fmt: Callable[[str], str],
    n_positions: int,
    batch_size: int = 8,
    progress: bool = False,
) -> torch.Tensor:
    """Mean resid_pre activation at the last ``n_positions`` tokens for every layer.

    Returns a float32 tensor of shape ``(n_positions, n_layers, d_model)``.
    Relies on left padding, so the post-instruction tokens are the last tokens of each row.
    """
    if tokenizer.padding_side != "left":
        raise ValueError("Tokenizer padding_side must be 'left'")
    layers = get_layers(model)
    device = model_device(model)
    store: dict[int, torch.Tensor] = {}
    handles = [
        layer.register_forward_pre_hook(_resid_pre_hook(store, i, n_positions), with_kwargs=True)
        for i, layer in enumerate(layers)
    ]
    total: torch.Tensor | None = None
    count = 0
    batches = range(0, len(prompts), batch_size)
    if progress:
        try:
            from tqdm import tqdm

            batches = tqdm(batches, desc="activations", leave=False)
        except ImportError:
            pass
    try:
        for start in batches:
            batch = [fmt(p) for p in prompts[start : start + batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            store.clear()
            # We only need the residual stream, not logits.
            base = model.get_decoder() if hasattr(model, "get_decoder") else model
            base(**enc, use_cache=False)
            acts = torch.stack([store[i] for i in range(len(layers))], dim=0)  # (L, B, P, D)
            summed = acts.sum(dim=1).permute(1, 0, 2).cpu()  # (P, L, D)
            total = summed if total is None else total + summed
            count += len(batch)
    finally:
        for h in handles:
            h.remove()
    if total is None:
        raise ValueError("Empty prompt list")
    return total / count


def select_site(
    cosine: torch.Tensor,
    layer_range: tuple[float, float] = (0.2, 0.8),
    position: str | int = "auto",
    layer: str | int = "auto",
) -> tuple[int, int]:
    """Pick (position, layer) with the lowest refused/answered cosine similarity.

    ``layer_range`` is a fraction band of the model depth that is searched when
    ``layer='auto'``. ``position`` is an index into the post-instruction positions
    (``-1`` = last token) or ``'auto'``.
    """
    n_pos, n_layers = cosine.shape
    masked = cosine.clone()
    if layer == "auto":
        lo = int(layer_range[0] * n_layers)
        hi = max(lo + 1, int(round(layer_range[1] * n_layers)))
        allowed = torch.zeros(n_layers, dtype=torch.bool)
        allowed[lo:hi] = True
        masked[:, ~allowed] = float("inf")
    else:
        keep = int(layer)
        if not 0 <= keep < n_layers:
            raise ValueError(f"layer {keep} out of range (0..{n_layers - 1})")
        masked[:, [i for i in range(n_layers) if i != keep]] = float("inf")
    if position != "auto":
        p = int(position) % n_pos
        masked[[i for i in range(n_pos) if i != p], :] = float("inf")
    flat = int(torch.argmin(masked))
    return flat // n_layers, flat % n_layers


def extract_refusal_direction(
    model: nn.Module,
    tokenizer,
    refused_prompts: Sequence[str],
    answered_prompts: Sequence[str],
    *,
    system_prompt: str | None = None,
    enable_thinking: bool | None = None,
    batch_size: int = 8,
    layer: str | int = "auto",
    position: str | int = "auto",
    layer_range: tuple[float, float] = (0.2, 0.8),
    skip_thinking_tokens: bool = True,
    model_name: str = "",
    progress: bool = False,
) -> RefusalDirection:
    """Compute the refusal direction from two prompt sets. No training involved.

    ``refused_prompts`` are instructions the model declines; ``answered_prompts`` are
    ordinary instructions it complies with.
    """
    fmt = chat_formatter(tokenizer, system_prompt, enable_thinking=enable_thinking)
    n_pos = count_post_instruction_tokens(tokenizer, fmt)
    mu_refused = mean_activations(model, tokenizer, refused_prompts, fmt, n_pos, batch_size, progress)
    mu_answered = mean_activations(model, tokenizer, answered_prompts, fmt, n_pos, batch_size, progress)

    candidates = mu_refused - mu_answered  # (P, L, D)
    cosine = F.cosine_similarity(mu_refused, mu_answered, dim=-1)  # (P, L)
    cosine_for_select = cosine.clone()
    if skip_thinking_tokens and position == "auto":
        from .steering import find_thinking_delimiter_ids

        skip_ids = find_thinking_delimiter_ids(tokenizer)
        if skip_ids:
            suffix = fmt(_PLACEHOLDER).split(_PLACEHOLDER, 1)[1]
            suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"][-n_pos:]
            non_delim = [i for i, tid in enumerate(suffix_ids) if tid not in skip_ids]
            if non_delim:
                for i, tid in enumerate(suffix_ids):
                    if tid in skip_ids:
                        cosine_for_select[i, :] = float("inf")
    pos, lay = select_site(cosine_for_select, layer_range, position, layer)
    raw = candidates[pos, lay]
    norm = float(raw.norm())
    condition_center = 0.5 * (mu_refused[pos, lay] + mu_answered[pos, lay])
    return RefusalDirection(
        direction=raw / norm,
        norm=norm,
        layer=lay,
        position=pos - n_pos,  # store as negative offset from the end
        cosine=cosine,
        candidates=candidates,
        condition_center=condition_center,
        model_name=model_name,
        meta={
            "n_refused": len(refused_prompts),
            "n_answered": len(answered_prompts),
            "n_post_instruction_tokens": n_pos,
            "layer_range": list(layer_range),
            "system_prompt": system_prompt,
            "enable_thinking": enable_thinking,
        },
    )
