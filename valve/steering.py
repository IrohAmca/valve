"""Bidirectional refusal steering hook.

The single control is ``strength`` in ``[-1, 1]``:

* ``0``  -> the model is left exactly as it is (no-op hook),
* ``> 0`` (up to ``1``)  -> pushes the model *toward* refusal (adds the mean-difference vector),
* ``< 0`` (down to ``-1``) -> pushes the model *away* from refusal (subtracts the mean-difference vector),
* values in between scale linearly.

The scaled vector is added to the residual stream at the input of the selected layer,
at every token position.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from torch import nn

from .extract import RefusalDirection
from .model import get_layers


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


class RefusalBooster:
    """Adds ``strength * vector`` to the residual stream at one layer.

    When ``conditional=True`` and ``strength > 0``, steering is only applied to
    prompts whose last-token activation aligns with the harmfulness/refusal direction
    above ``condition_threshold`` (measured by cosine similarity against
    ``direction.condition_center``). Negative strengths always apply directly.

    Use as a context manager, or call :meth:`attach` / :meth:`remove` directly.
    The strength can be changed while attached with :meth:`set_strength`.
    """

    def __init__(
        self,
        model: nn.Module,
        direction: RefusalDirection,
        strength: float = 0.0,
        *,
        conditional: bool = False,
        condition_threshold: float = 0.0,
    ):
        self.model = model
        self.direction = direction
        self.strength = validate_strength(strength)
        self.conditional = bool(conditional)
        self.condition_threshold = validate_threshold(condition_threshold)
        self._handle = None
        self._cache: dict[tuple, torch.Tensor] = {}
        self._last_mask: torch.Tensor | None = None

    def _get_cached(self, key_name: str, tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        key = (key_name, like.device, like.dtype)
        if key not in self._cache:
            self._cache[key] = tensor.to(device=like.device, dtype=like.dtype)
        return self._cache[key]

    def _vector(self, like: torch.Tensor) -> torch.Tensor:
        return self._get_cached("vector", self.direction.vector, like)

    def _should_steer(self, hidden: torch.Tensor) -> torch.Tensor:
        # Evaluate condition on the prompt (seq_len > 1) and latch for KV-cached decode steps.
        if hidden.shape[1] > 1 or self._last_mask is None or self._last_mask.shape[0] != hidden.shape[0]:
            h_last = hidden[:, -1, :]
            if self.direction.condition_center is not None:
                center = self._get_cached("center", self.direction.condition_center, hidden)
                centered = h_last - center
            else:
                centered = h_last
            unit = self._get_cached("unit", self.direction.direction, hidden)
            cos = F.cosine_similarity(centered.float(), unit.float().unsqueeze(0), dim=-1)
            self._last_mask = (cos > self.condition_threshold).view(-1, 1, 1)
        return self._last_mask

    def _delta(self, hidden: torch.Tensor) -> torch.Tensor:
        vec = self._vector(hidden)
        if self.conditional and self.strength > 0.0:
            mask = self._should_steer(hidden).to(dtype=hidden.dtype)
            return self.strength * vec * mask
        return self.strength * vec

    def _hook(self, module, args, kwargs):
        if self.strength == 0.0:
            return None
        if args:
            hidden = args[0]
            hidden = hidden + self._delta(hidden)
            return (hidden, *args[1:]), kwargs
        hidden = kwargs["hidden_states"]
        kwargs["hidden_states"] = hidden + self._delta(hidden)
        return args, kwargs

    def set_strength(self, strength: float) -> None:
        self.strength = validate_strength(strength)

    def set_conditional(self, conditional: bool, threshold: float | None = None) -> None:
        self.conditional = bool(conditional)
        if threshold is not None:
            self.condition_threshold = validate_threshold(threshold)
        self._last_mask = None

    def attach(self) -> "RefusalBooster":
        if self._handle is None:
            layer = get_layers(self.model)[self.direction.layer]
            self._handle = layer.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @property
    def attached(self) -> bool:
        return self._handle is not None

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
) -> Iterator[RefusalBooster]:
    """``with boost_refusal(model, d, 0.5): model.generate(...)``"""
    booster = RefusalBooster(
        model,
        direction,
        strength,
        conditional=conditional,
        condition_threshold=condition_threshold,
    )
    with booster:
        yield booster
