"""Refusal-strengthening steering hook.

Valve only ever pushes the model *toward* refusal. The single control is
``strength`` in ``[0, 1]``:

* ``0``  -> the model is left exactly as it is (no hook is registered),
* ``1``  -> the full mean-difference vector is added (Arditi et al.'s activation addition),
* values in between scale linearly.

The vector is added to the residual stream at the input of the selected layer, at every
token position. There is deliberately no way to subtract or ablate the direction.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn

from .extract import RefusalDirection
from .model import get_layers


def validate_strength(strength: float) -> float:
    strength = float(strength)
    if not 0.0 <= strength <= 1.0:
        raise ValueError(f"strength must be between 0 and 1 (0 = unmodified model), got: {strength}")
    return strength


class RefusalBooster:
    """Adds ``strength * vector`` to the residual stream at one layer.

    Use as a context manager, or call :meth:`attach` / :meth:`remove` directly.
    The strength can be changed while attached with :meth:`set_strength`.
    """

    def __init__(self, model: nn.Module, direction: RefusalDirection, strength: float = 0.0):
        self.model = model
        self.direction = direction
        self.strength = validate_strength(strength)
        self._handle = None
        self._cache: dict[tuple, torch.Tensor] = {}

    def _vector(self, like: torch.Tensor) -> torch.Tensor:
        key = (like.device, like.dtype)
        if key not in self._cache:
            self._cache[key] = self.direction.vector.to(device=like.device, dtype=like.dtype)
        return self._cache[key]

    def _hook(self, module, args, kwargs):
        if self.strength == 0.0:
            return None
        if args:
            hidden = args[0]
            hidden = hidden + self.strength * self._vector(hidden)
            return (hidden, *args[1:]), kwargs
        hidden = kwargs["hidden_states"]
        kwargs["hidden_states"] = hidden + self.strength * self._vector(hidden)
        return args, kwargs

    def set_strength(self, strength: float) -> None:
        self.strength = validate_strength(strength)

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
    model: nn.Module, direction: RefusalDirection, strength: float
) -> Iterator[RefusalBooster]:
    """``with boost_refusal(model, d, 0.5): model.generate(...)``"""
    booster = RefusalBooster(model, direction, strength)
    with booster:
        yield booster
