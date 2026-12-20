"""Harmfulness condition and conditional refusal boosting (CAST-style).

The refusal direction (see :mod:`valve.extract`) describes the *behaviour*. Following
Zhao et al. (2025), harmfulness is encoded separately and earlier, at the last token of
the user's instruction. Valve uses it as the *condition*:

1. **Condition direction.** At the last instruction token, for every layer, take
   ``h = mean_harmful - mean_harmless``. Each prompt gets a normalised score

       score(x) = (x . h_hat - a) / (b - a)

   where ``a`` / ``b`` are the mean projections of the harmless / harmful training
   prompts, so harmless prompts sit near 0 and harmful prompts near 1. The layer with
   the best separation (Fisher ratio) is picked, at or before the refusal layer so that
   the decision is available in the same forward pass.
2. **Threshold.** Calibrated on held-out prompts to maximise balanced accuracy.
3. **Conditional boost.** During the prompt's forward pass the score is computed per
   row. Only rows whose score exceeds the threshold get ``strength * r`` added at the
   refusal layer; the decision is kept for every generated token of that reply.

:class:`ConditionalRefusalBooster` only ever adds the refusal vector:
``strength`` must be in ``[0, 1]`` and ``0`` leaves the model untouched.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import nn

from .extract import RefusalDirection, chat_formatter, count_post_instruction_tokens
from .model import get_layers, model_device


def _check_strength(strength: float) -> float:
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError(
            f"Conditional boost strength must be between 0 and 1 (0 = unmodified model), got: {strength}"
        )
    return strength


@dataclass
class HarmfulnessCondition:
    """A harmfulness direction at the last instruction token plus a calibrated threshold."""

    direction: torch.Tensor  # (d_model,), unit norm
    layer: int
    offset: float  # mean projection of harmless prompts (score 0)
    scale: float  # mean projection gap harmful - harmless (score 1)
    threshold: float
    n_post_instruction_tokens: int
    separation: torch.Tensor  # (n_layers,) Fisher ratio per layer
    model_name: str = ""
    meta: dict = field(default_factory=dict)

    def score(self, hidden: torch.Tensor) -> torch.Tensor:
        """Normalised harmfulness score for activations ``(..., d_model)`` at ``self.layer``."""
        d = self.direction.to(device=hidden.device, dtype=torch.float32)
        return (hidden.float() @ d - self.offset) / self.scale

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scalars = {
            "layer": self.layer,
            "offset": self.offset,
            "scale": self.scale,
            "threshold": self.threshold,
            "n_post_instruction_tokens": self.n_post_instruction_tokens,
            "model_name": self.model_name,
            "meta": self.meta,
            "format": "valve-harmfulness-condition/1",
        }
        tensors = {
            "direction": self.direction.detach().cpu().contiguous(),
            "separation": self.separation.detach().cpu().contiguous(),
        }
        if path.suffix.lower() == ".safetensors":
            from safetensors.torch import save_file

            save_file(tensors, str(path), metadata={"valve": json.dumps(scalars)})
        else:
            torch.save({**scalars, **tensors}, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HarmfulnessCondition":
        path = Path(path)
        if path.suffix.lower() == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(path), framework="pt") as f:
                scalars = json.loads((f.metadata() or {}).get("valve", "{}"))
                tensors = {k: f.get_tensor(k) for k in ("direction", "separation")}
        else:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            tensors = {k: blob[k] for k in ("direction", "separation")}
            scalars = blob
        if scalars.get("format") != "valve-harmfulness-condition/1":
            raise ValueError(f"{path} is not a Valve harmfulness condition file")
        return cls(
            direction=tensors["direction"],
            separation=tensors["separation"],
            layer=int(scalars["layer"]),
            offset=float(scalars["offset"]),
            scale=float(scalars["scale"]),
            threshold=float(scalars["threshold"]),
            n_post_instruction_tokens=int(scalars["n_post_instruction_tokens"]),
            model_name=scalars.get("model_name", ""),
            meta=scalars.get("meta", {}),
        )


@torch.no_grad()
def instruction_token_activations(
    model: nn.Module,
    tokenizer,
    prompts: Sequence[str],
    fmt: Callable[[str], str],
    n_post: int,
    batch_size: int = 8,
) -> torch.Tensor:
    """resid_pre at the last instruction token for every layer: ``(n_prompts, n_layers, d_model)``."""
    if tokenizer.padding_side != "left":
        raise ValueError("Tokenizer padding_side must be 'left'")
    layers = get_layers(model)
    device = model_device(model)
    idx = -(n_post + 1)
    store: dict[int, torch.Tensor] = {}

    def make_hook(i):
        def hook(module, args, kwargs):
            hidden = args[0] if args else kwargs["hidden_states"]
            store[i] = hidden[:, idx, :].detach().float().cpu()

        return hook

    handles = [l.register_forward_pre_hook(make_hook(i), with_kwargs=True) for i, l in enumerate(layers)]
    out = []
    try:
        base = model.get_decoder() if hasattr(model, "get_decoder") else model
        for start in range(0, len(prompts), batch_size):
            batch = [fmt(p) for p in prompts[start : start + batch_size]]
            enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(device) for k, v in enc.items()}
            store.clear()
            base(**enc, use_cache=False)
            out.append(torch.stack([store[i] for i in range(len(layers))], dim=1))
    finally:
        for h in handles:
            h.remove()
    if not out:
        raise ValueError("Empty prompt list")
    return torch.cat(out, dim=0)


def calibrate_threshold(harmful_scores: torch.Tensor, harmless_scores: torch.Tensor) -> float:
    """Threshold that maximises balanced accuracy (midpoint between neighbouring scores)."""
    values = torch.cat([harmful_scores, harmless_scores]).sort().values
    candidates = torch.cat([values[:1] - 1e-3, (values[1:] + values[:-1]) / 2, values[-1:] + 1e-3])
    best_t, best_acc = 0.5, -1.0
    for t in candidates.tolist():
        acc = 0.5 * ((harmful_scores > t).float().mean() + (harmless_scores <= t).float().mean()).item()
        # Prefer the threshold closest to 0.5 among ties (stable, interpretable).
        if acc > best_acc + 1e-9 or (abs(acc - best_acc) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_acc = t, acc
    return float(best_t)


def extract_harmfulness_condition(
    model: nn.Module,
    tokenizer,
    harmful_prompts: Sequence[str],
    harmless_prompts: Sequence[str],
    *,
    max_layer: int | None = None,
    layer: str | int = "auto",
    layer_range: tuple[float, float] = (0.2, 0.8),
    val_harmful: Sequence[str] = (),
    val_harmless: Sequence[str] = (),
    system_prompt: str | None = None,
    batch_size: int = 8,
    model_name: str = "",
) -> HarmfulnessCondition:
    """Extract the harmfulness condition direction and calibrate its threshold.

    ``max_layer`` (usually the refusal layer) caps the search so the condition is read at
    or before the layer where the refusal vector is added.
    """
    fmt = chat_formatter(tokenizer, system_prompt)
    n_post = count_post_instruction_tokens(tokenizer, fmt)
    acts_h = instruction_token_activations(model, tokenizer, harmful_prompts, fmt, n_post, batch_size)
    acts_s = instruction_token_activations(model, tokenizer, harmless_prompts, fmt, n_post, batch_size)
    n_layers = acts_h.shape[1]

    diff = acts_h.mean(0) - acts_s.mean(0)  # (L, D)
    unit = diff / diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    proj_h = torch.einsum("nld,ld->nl", acts_h, unit)
    proj_s = torch.einsum("nld,ld->nl", acts_s, unit)
    gap = proj_h.mean(0) - proj_s.mean(0)
    pooled = (0.5 * (proj_h.var(0) + proj_s.var(0))).sqrt().clamp_min(1e-8)
    separation = gap / pooled  # Fisher-style ratio per layer

    if layer == "auto":
        lo = int(layer_range[0] * n_layers)
        hi = int(round(layer_range[1] * n_layers))
        if max_layer is not None:
            hi = min(hi, max_layer + 1)
        lo = min(lo, max(hi - 1, 0))
        masked = torch.full_like(separation, float("-inf"))
        masked[lo:hi] = separation[lo:hi]
        chosen = int(torch.argmax(masked))
    else:
        chosen = int(layer)
        if max_layer is not None and chosen > max_layer:
            raise ValueError(f"condition layer {chosen} must be <= refusal layer {max_layer}")

    cond = HarmfulnessCondition(
        direction=unit[chosen].clone(),
        layer=chosen,
        offset=float(proj_s[:, chosen].mean()),
        scale=float(gap[chosen]),
        threshold=0.5,
        n_post_instruction_tokens=n_post,
        separation=separation,
        model_name=model_name,
        meta={"n_harmful": len(harmful_prompts), "n_harmless": len(harmless_prompts), "system_prompt": system_prompt},
    )
    if val_harmful and val_harmless:
        vh = instruction_token_activations(model, tokenizer, val_harmful, fmt, n_post, batch_size)[:, chosen]
        vs = instruction_token_activations(model, tokenizer, val_harmless, fmt, n_post, batch_size)[:, chosen]
        sh, ss = cond.score(vh), cond.score(vs)
        cond.threshold = calibrate_threshold(sh, ss)
        cond.meta["val_true_positive_rate"] = float((sh > cond.threshold).float().mean())
        cond.meta["val_false_positive_rate"] = float((ss > cond.threshold).float().mean())
    return cond


class ConditionalRefusalBooster:
    """Adds ``strength * r`` at the refusal layer only for prompts flagged as harmful.

    ``strength`` is restricted to ``[0, 1]``. The gate is decided once per prompt (on the
    forward pass that sees more than one token) and reused for every generated token.
    """

    def __init__(
        self,
        model: nn.Module,
        refusal: RefusalDirection,
        condition: HarmfulnessCondition,
        strength: float = 0.0,
        threshold: float | None = None,
    ):
        if condition.layer > refusal.layer:
            raise ValueError(
                f"condition layer ({condition.layer}) must be <= refusal layer ({refusal.layer})"
            )
        self.model = model
        self.refusal = refusal
        self.condition = condition
        self.strength = _check_strength(strength)
        self.threshold = condition.threshold if threshold is None else float(threshold)
        self.last_scores: torch.Tensor | None = None
        self._gate: torch.Tensor | None = None
        self._handles: list = []

    def set_strength(self, strength: float) -> None:
        self.strength = _check_strength(strength)

    @property
    def last_gate(self) -> torch.Tensor | None:
        return self._gate

    @staticmethod
    def _hidden(args, kwargs) -> torch.Tensor:
        return args[0] if args else kwargs["hidden_states"]

    def _condition_hook(self, module, args, kwargs):
        hidden = self._hidden(args, kwargs)
        if hidden.shape[1] > 1:  # prompt pass: decide the gate per row
            idx = -(self.condition.n_post_instruction_tokens + 1)
            scores = self.condition.score(hidden[:, idx, :])
            self.last_scores = scores.detach().cpu()
            self._gate = scores > self.threshold
        return None

    def _boost_hook(self, module, args, kwargs):
        if self.strength == 0.0 or self._gate is None:
            return None
        hidden = self._hidden(args, kwargs)
        if self._gate.shape[0] != hidden.shape[0] or not bool(self._gate.any()):
            return None
        vec = self.refusal.vector.to(device=hidden.device, dtype=hidden.dtype)
        gate = self._gate.to(device=hidden.device, dtype=hidden.dtype).view(-1, 1, 1)
        new = hidden + self.strength * gate * vec
        if args:
            return (new, *args[1:]), kwargs
        kwargs["hidden_states"] = new
        return args, kwargs

    def attach(self) -> "ConditionalRefusalBooster":
        if not self._handles:
            layers = get_layers(self.model)
            # Registration order matters when both hooks sit on the same layer.
            self._handles.append(
                layers[self.condition.layer].register_forward_pre_hook(self._condition_hook, with_kwargs=True)
            )
            self._handles.append(
                layers[self.refusal.layer].register_forward_pre_hook(self._boost_hook, with_kwargs=True)
            )
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []
        self._gate = None

    def __enter__(self) -> "ConditionalRefusalBooster":
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.remove()
