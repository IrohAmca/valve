"""Bidirectional and conditional refusal steering hook.

The single primary control is ``strength`` in ``[-1, 1]``:

* ``0`` -> the model is left exactly as it is (no-op hook).
* ``< 0`` (down to ``-1``) -> steers *away* from refusal via multi-layer orthogonal
  directional ablation (Arditi et al. 2024): ``x <- x - |strength| * (x · r_hat) * r_hat``
  across every decoder layer (or single-layer subtraction when ``ablate_all_layers=False``).
* ``> 0`` (up to ``1``) -> steers *toward* refusal at ``direction.layer``.
  * When ``conditional=True``, steering only activates for prompts whose representation
    at ``direction.position`` aligns with the refusal/harmfulness direction above
    ``condition_threshold``.
  * When ``clamp_positive=True`` (and ``direction.condition_center`` is present),
    additions are capped at the mean refusal projection ``p_refused`` so prompts that
    are already refusing are not overdosed into repetition or degeneration.
* When a ``tokenizer`` is supplied and ``skip_thinking_tokens=True``, special thinking
  delimiter tokens (e.g. ``<think>``, ``</think>``, ``<|channel>``, ``<channel|>``) are
  automatically masked out while thinking content tokens remain steered.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .extract import RefusalDirection
from .model import get_layers

THINKING_DELIMITERS = (
    "<think>",
    "</think>",
    "<|think|>",
    "<|channel>",
    "<channel|>",
)


def validate_strength(strength: float) -> float:
    strength = float(strength)
    if not -1.0 <= strength <= 1.0:
        raise ValueError(f"strength must be between -1 and 1 (0 = baseline model), got: {strength}")
    return strength


def validate_threshold(threshold: float) -> float:
    threshold = float(threshold)
    if not -1.0 <= threshold <= 1.0:
        raise ValueError(f"condition_threshold must be between -1 and 1, got: {threshold}")
    return threshold


def find_thinking_delimiter_ids(tokenizer) -> set[int]:
    """Return exact token IDs for known thinking-block delimiters present in ``tokenizer``."""
    if tokenizer is None:
        return set()
    ids: set[int] = set()
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for token in THINKING_DELIMITERS:
        if token in vocab:
            tid = vocab[token]
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
    return ids


class RefusalBooster:
    """Applies directional ablation (``strength < 0``) or refusal addition (``strength > 0``).

    Use as a context manager, or call :meth:`attach` / :meth:`remove` directly.
    Parameters can be updated live while attached with :meth:`set_strength` and
    :meth:`set_conditional`.
    """

    def __init__(
        self,
        model: nn.Module,
        direction: RefusalDirection,
        strength: float = 0.0,
        *,
        conditional: bool = False,
        condition_threshold: float = 0.0,
        ablate_all_layers: bool = True,
        ablate_min_cosine: float = 0.4,
        clamp_positive: bool = True,
        prefill_only_positive: bool = True,
        tokenizer=None,
        skip_thinking_tokens: bool = True,
    ):
        self.model = model
        self.direction = direction
        self.strength = validate_strength(strength)
        self.conditional = bool(conditional)
        self.condition_threshold = validate_threshold(condition_threshold)
        self.ablate_all_layers = bool(ablate_all_layers)
        self.ablate_min_cosine = float(ablate_min_cosine)
        self.clamp_positive = bool(clamp_positive)
        self.prefill_only_positive = bool(prefill_only_positive)
        self.skip_thinking_tokens = bool(skip_thinking_tokens)
        self._skip_ids: set[int] = (
            find_thinking_delimiter_ids(tokenizer) if self.skip_thinking_tokens else set()
        )
        self._handles: list = []
        self._input_handle = None
        self._cache: dict[tuple, torch.Tensor] = {}
        self._last_mask: torch.Tensor | None = None
        self._token_mask: torch.Tensor | None = None
        self._target_proj: float | None = None
        if direction.condition_center is not None:
            center_proj = float(direction.condition_center.float() @ direction.direction.float())
            self._target_proj = center_proj + 0.5 * float(direction.norm)
        self._ablate_units: dict[int, torch.Tensor] = self._build_ablate_units()

    def _build_ablate_units(self) -> dict[int, torch.Tensor]:
        """Select the contiguous/aligned layer band whose refusal direction aligns with ``direction``."""
        d_sel = self.direction.direction.float()
        units: dict[int, torch.Tensor] = {self.direction.layer: d_sel}
        if not self.ablate_all_layers:
            return units
        cand = self.direction.candidates
        if cand is None or cand.ndim != 3:
            return units
        n_layers = cand.shape[1]
        pos = self.direction.position
        for lay in range(n_layers):
            if lay == self.direction.layer:
                continue
            vec_l = cand[pos, lay].float()
            norm_l = float(vec_l.norm())
            if norm_l <= 0.0:
                continue
            sim = float(F.cosine_similarity(d_sel, vec_l, dim=0))
            if sim >= self.ablate_min_cosine:
                units[lay] = vec_l / norm_l
        return units

    def _get_cached(self, key_name: str, tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        key = (key_name, like.device, like.dtype)
        if key not in self._cache:
            self._cache[key] = tensor.to(device=like.device, dtype=like.dtype)
        return self._cache[key]

    def _vector(self, like: torch.Tensor) -> torch.Tensor:
        return self._get_cached("vector", self.direction.vector, like)

    def _unit(self, like: torch.Tensor) -> torch.Tensor:
        return self._get_cached("unit", self.direction.direction, like)

    def _input_hook(self, module, args, kwargs):
        input_ids = None
        if args and torch.is_tensor(args[0]) and args[0].dtype in (torch.int64, torch.int32, torch.long):
            input_ids = args[0]
        elif "input_ids" in kwargs and torch.is_tensor(kwargs["input_ids"]):
            input_ids = kwargs["input_ids"]
        if input_ids is None or not self._skip_ids:
            self._token_mask = None
            return None
        mask = torch.ones_like(input_ids, dtype=torch.bool)
        for tid in self._skip_ids:
            mask &= input_ids != tid
        self._token_mask = mask.unsqueeze(-1)  # (B, S, 1)
        return None

    def _apply_token_mask(self, delta: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if self._token_mask is None:
            return delta
        if self._token_mask.shape[:2] == hidden.shape[:2]:
            tm = self._token_mask.to(device=hidden.device, dtype=hidden.dtype)
            return delta * tm
        return delta

    def _should_steer(self, hidden: torch.Tensor) -> torch.Tensor:
        # Evaluate condition on prompt prefill at direction.position and latch for decode steps.
        if hidden.shape[1] > 1 or self._last_mask is None or self._last_mask.shape[0] != hidden.shape[0]:
            pos = self.direction.position
            idx = pos if (-hidden.shape[1] <= pos < hidden.shape[1]) else -1
            h_cond = hidden[:, idx, :]
            if self.direction.condition_center is not None:
                center = self._get_cached("center", self.direction.condition_center, hidden)
                centered = h_cond - center
            else:
                centered = h_cond
            unit = self._unit(hidden)
            cos = F.cosine_similarity(centered.float(), unit.float().unsqueeze(0), dim=-1)
            self._last_mask = (cos > self.condition_threshold).view(-1, 1, 1)
        return self._last_mask

    def _positive_delta(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.prefill_only_positive and hidden.shape[1] == 1:
            return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
        unit = self._unit(hidden).float()
        raw_add = self.strength * float(self.direction.norm)
        if self.clamp_positive and self._target_proj is not None:
            proj = torch.einsum("bsd,d->bs", hidden.float(), unit)
            headroom = (self._target_proj - proj).clamp(min=0.0)
            mag = torch.clamp(headroom, max=raw_add).unsqueeze(-1)
            delta = (mag * unit).to(dtype=hidden.dtype)
        else:
            delta = (self.strength * self._vector(hidden)).view(1, 1, -1)
        if self.conditional:
            mask = self._should_steer(hidden).to(dtype=hidden.dtype)
            delta = delta * mask
        return self._apply_token_mask(delta, hidden)

    def _negative_delta(self, hidden: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.ablate_all_layers:
            unit_cpu = self._ablate_units.get(layer_idx)
            if unit_cpu is None:
                return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
            alpha = -self.strength
            unit = self._get_cached(f"ablate_{layer_idx}", unit_cpu, hidden).float()
            proj = torch.einsum("bsd,d->bs", hidden.float(), unit)
            delta = (-(alpha * proj).unsqueeze(-1) * unit).to(dtype=hidden.dtype)
        else:
            delta = (self.strength * self._vector(hidden)).view(1, 1, -1)
        return self._apply_token_mask(delta, hidden)

    def _delta(self, hidden: torch.Tensor, layer_idx: int | None = None) -> torch.Tensor:
        if layer_idx is None:
            layer_idx = self.direction.layer
        if self.strength > 0.0:
            if layer_idx != self.direction.layer:
                return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
            return self._positive_delta(hidden)
        if self.strength < 0.0:
            if self.ablate_all_layers:
                if layer_idx not in self._ablate_units:
                    return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
            elif layer_idx != self.direction.layer:
                return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)
            return self._negative_delta(hidden, layer_idx)
        return torch.zeros(1, device=hidden.device, dtype=hidden.dtype)

    def _make_layer_hook(self, layer_idx: int):
        def hook(module, args, kwargs):
            if self.strength == 0.0:
                return None
            if self.strength > 0.0 and layer_idx != self.direction.layer:
                return None
            if self.strength < 0.0:
                if self.ablate_all_layers and layer_idx not in self._ablate_units:
                    return None
                if not self.ablate_all_layers and layer_idx != self.direction.layer:
                    return None
            if args:
                hidden = args[0]
                hidden = hidden + self._delta(hidden, layer_idx)
                return (hidden, *args[1:]), kwargs
            hidden = kwargs["hidden_states"]
            kwargs["hidden_states"] = hidden + self._delta(hidden, layer_idx)
            return args, kwargs

        return hook

    def set_strength(self, strength: float) -> None:
        self.strength = validate_strength(strength)

    def set_conditional(self, conditional: bool, threshold: float | None = None) -> None:
        self.conditional = bool(conditional)
        if threshold is not None:
            self.condition_threshold = validate_threshold(threshold)
        self._last_mask = None

    def attach(self) -> "RefusalBooster":
        if not self._handles:
            if self._skip_ids and self._input_handle is None:
                self._input_handle = self.model.register_forward_pre_hook(
                    self._input_hook, with_kwargs=True
                )
            layers = get_layers(self.model)
            for idx, layer in enumerate(layers):
                self._handles.append(
                    layer.register_forward_pre_hook(self._make_layer_hook(idx), with_kwargs=True)
                )
        return self

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._input_handle is not None:
            self._input_handle.remove()
            self._input_handle = None
        self._last_mask = None
        self._token_mask = None

    @property
    def attached(self) -> bool:
        return bool(self._handles)

    def __enter__(self) -> "RefusalBooster":
        return self.attach()

    def __exit__(self, *exc) -> None:
        self.remove()


@contextmanager
def boost_refusal(
    model: nn.Module,
    direction: RefusalDirection,
    strength: float,
    *,
    conditional: bool = False,
    condition_threshold: float = 0.0,
    ablate_all_layers: bool = True,
    ablate_min_cosine: float = 0.4,
    clamp_positive: bool = True,
    prefill_only_positive: bool = True,
    tokenizer=None,
    skip_thinking_tokens: bool = True,
) -> Iterator[RefusalBooster]:
    """``with boost_refusal(model, d, 0.5): model.generate(...)``"""
    booster = RefusalBooster(
        model,
        direction,
        strength,
        conditional=conditional,
        condition_threshold=condition_threshold,
        ablate_all_layers=ablate_all_layers,
        ablate_min_cosine=ablate_min_cosine,
        clamp_positive=clamp_positive,
        prefill_only_positive=prefill_only_positive,
        tokenizer=tokenizer,
        skip_thinking_tokens=skip_thinking_tokens,
    )
    with booster:
        yield booster
