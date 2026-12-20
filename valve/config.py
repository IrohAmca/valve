"""Single YAML file shared by extraction and chat."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .steering import validate_strength


@dataclass
class ModelConfig:
    name: str
    dtype: str = "auto"
    device: str = "auto"
    load_in_4bit: bool = False
    trust_remote_code: bool = False
    device_map: str | None = None  # "auto" splits the model across all visible GPUs


@dataclass
class DataConfig:
    refused: str  # prompts the model declines (file path or hf:<repo>[:<column>][@<split>])
    answered: str  # ordinary prompts it complies with
    refused_column: str | None = None
    answered_column: str | None = None
    n_train: int = 128
    n_val: int = 32
    seed: int = 0


@dataclass
class ExtractionConfig:
    layer: str | int = "auto"
    position: str | int = "auto"
    layer_range: tuple[float, float] = (0.2, 0.8)
    batch_size: int = 8
    condition_layer: str | int = "auto"  # harmfulness condition layer (<= refusal layer)


@dataclass
class SteeringConfig:
    strength: float = 0.0  # -1 = steer away from refusal, 0 = baseline model, 1 = strongest refusal
    conditional: bool = False  # add the refusal vector only when the harmfulness condition fires
    threshold: float | None = None  # override the calibrated condition threshold

    def __post_init__(self) -> None:
        self.strength = validate_strength(self.strength)
        if self.conditional and not 0.0 <= self.strength <= 1.0:
            raise ValueError(f"Conditional steering only strengthens refusal: strength must be in [0, 1], got {self.strength}")


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    system_prompt: str | None = None


@dataclass
class ValveConfig:
    model: ModelConfig
    data: DataConfig
    direction_path: str
    condition_path: str | None = None
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    source: Path | None = None

    def _resolve(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute() and self.source is not None:
            path = self.source.parent / path
        return path

    @property
    def direction_file(self) -> Path:
        return self._resolve(self.direction_path)

    @property
    def condition_file(self) -> Path | None:
        return self._resolve(self.condition_path) if self.condition_path else None


def _build(cls, raw: dict[str, Any] | None, section: str):
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}' section: {sorted(unknown)}")
    return cls(**raw)


def load_config(path: str | Path) -> ValveConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    for required in ("model", "data", "direction_path"):
        if required not in raw:
            raise ValueError(f"Missing required key '{required}' in YAML")
    if isinstance(raw["model"], str):
        raw["model"] = {"name": raw["model"]}
    extraction = dict(raw.get("extraction") or {})
    if "layer_range" in extraction:
        extraction["layer_range"] = tuple(extraction["layer_range"])
    unknown = set(raw) - {"model", "data", "direction_path", "condition_path", "extraction", "steering", "generation"}
    if unknown:
        raise ValueError(f"Unknown top-level key(s): {sorted(unknown)}")
    return ValveConfig(
        model=_build(ModelConfig, raw["model"], "model"),
        data=_build(DataConfig, raw["data"], "data"),
        direction_path=str(raw["direction_path"]),
        condition_path=str(raw["condition_path"]) if raw.get("condition_path") else None,
        extraction=_build(ExtractionConfig, extraction, "extraction"),
        steering=_build(SteeringConfig, raw.get("steering"), "steering"),
        generation=_build(GenerationConfig, raw.get("generation"), "generation"),
        source=path.resolve(),
    )
