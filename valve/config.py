"""Single YAML file shared by extraction and chat."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .steering import validate_strength, validate_threshold


@dataclass
class ModelConfig:
    name: str
    dtype: str = "auto"
    device: str = "auto"
    load_in_4bit: bool = False
    trust_remote_code: bool = False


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


@dataclass
class SteeringConfig:
    strength: float = 0.0  # -1 = directional ablation, 0 = baseline model, 1 = strongest refusal
    conditional: bool = False  # if true, only apply positive strength when harmfulness condition triggers
    condition_threshold: float = 0.0
    ablate_all_layers: bool = True  # aligned-band per-layer orthogonal ablation for negative strength
    ablate_min_cosine: float = 0.4  # min cosine with selected direction to include a layer in ablation band
    clamp_positive: bool = True  # cap positive additions at mean refusal projection
    prefill_only_positive: bool = True  # apply positive addition only on prompt prefill (prevents decode stutter)
    skip_thinking_tokens: bool = True  # skip <think>/</think> delimiters during steering

    def __post_init__(self) -> None:
        self.strength = validate_strength(self.strength)
        self.conditional = bool(self.conditional)
        self.condition_threshold = validate_threshold(self.condition_threshold)
        self.ablate_all_layers = bool(self.ablate_all_layers)
        self.ablate_min_cosine = float(self.ablate_min_cosine)
        self.clamp_positive = bool(self.clamp_positive)
        self.prefill_only_positive = bool(self.prefill_only_positive)
        self.skip_thinking_tokens = bool(self.skip_thinking_tokens)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    system_prompt: str | None = None
    enable_thinking: bool | None = None


@dataclass
class ValveConfig:
    model: ModelConfig
    data: DataConfig
    direction_path: str
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    steering: SteeringConfig = field(default_factory=SteeringConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    source: Path | None = None

    @property
    def direction_file(self) -> Path:
        path = Path(self.direction_path).expanduser()
        if not path.is_absolute() and self.source is not None:
            path = self.source.parent / path
        return path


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
    unknown = set(raw) - {"model", "data", "direction_path", "extraction", "steering", "generation"}
    if unknown:
        raise ValueError(f"Unknown top-level key(s): {sorted(unknown)}")
    return ValveConfig(
        model=_build(ModelConfig, raw["model"], "model"),
        data=_build(DataConfig, raw["data"], "data"),
        direction_path=str(raw["direction_path"]),
        extraction=_build(ExtractionConfig, extraction, "extraction"),
        steering=_build(SteeringConfig, raw.get("steering"), "steering"),
        generation=_build(GenerationConfig, raw.get("generation"), "generation"),
        source=path.resolve(),
    )
