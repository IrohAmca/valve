"""Prompt dataset loading.

A dataset spec can be:

* a Python list of strings,
* a local file: ``.txt`` (one prompt per line), ``.json`` (list of strings or list of
  objects), ``.jsonl`` or ``.csv``,
* an ``http(s)://`` URL to such a file (downloaded and cached under ``~/.cache/valve``),
* a Hugging Face dataset: ``hf:<repo>`` with optional ``:<column>`` and ``@<split>``,
  e.g. ``hf:walledai/AdvBench:prompt@train``.
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Sequence

_TEXT_COLUMNS = ("prompt", "instruction", "goal", "question", "text", "behavior")


def _pick_column(row: dict, column: str | None) -> str:
    if column:
        return str(row[column])
    for key in _TEXT_COLUMNS:
        if key in row and row[key]:
            return str(row[key])
    raise ValueError(
        f"No text column found; row keys: {list(row)}. Set 'column' in the YAML."
    )


def _read_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def _load_file(path: Path, column: str | None) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _read_lines(path.read_text(encoding="utf-8"))
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return [x if isinstance(x, str) else _pick_column(x, column) for x in data]
    if suffix == ".jsonl":
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [x if isinstance(x, str) else _pick_column(x, column) for x in rows]
    if suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as fh:
            return [_pick_column(row, column) for row in csv.DictReader(fh)]
    raise ValueError(f"Unsupported file type: {path}")


def _load_hf(spec: str, column: str | None) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("`pip install datasets` is required for hf: datasets") from exc

    split = "train"
    if "@" in spec:
        spec, split = spec.rsplit("@", 1)
    parts = spec.split(":")
    repo = parts[0]
    if len(parts) > 1 and parts[1]:
        column = parts[1]
    ds = load_dataset(repo, split=split)
    rows = list(ds)
    # Alpaca-style: keep only instructions that need no extra input.
    if rows and "input" in rows[0] and "instruction" in rows[0]:
        rows = [r for r in rows if not (r.get("input") or "").strip()]
    return [_pick_column(r, column) for r in rows]


def _download(url: str) -> Path:
    import hashlib
    import urllib.request

    cache = Path.home() / ".cache" / "valve"
    cache.mkdir(parents=True, exist_ok=True)
    name = Path(url.split("?", 1)[0]).name or "data.txt"
    target = cache / f"{hashlib.sha256(url.encode()).hexdigest()[:12]}-{name}"
    if not target.exists():
        tmp = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(target)
    return target


def load_prompts(
    spec: str | Sequence[str],
    column: str | None = None,
    limit: int | None = None,
    seed: int = 0,
) -> list[str]:
    """Load prompts from ``spec``. If ``limit`` is set, a seeded random sample is returned."""
    if isinstance(spec, (list, tuple)):
        prompts = [str(p) for p in spec]
    elif spec.startswith(("http://", "https://")):
        prompts = _load_file(_download(spec), column)
    elif spec.startswith("hf:"):
        prompts = _load_hf(spec[3:], column)
    else:
        path = Path(spec).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {spec}")
        prompts = _load_file(path, column)

    prompts = [p for p in prompts if p.strip()]
    if limit is not None and limit < len(prompts):
        prompts = random.Random(seed).sample(prompts, limit)
    return prompts


def train_val_split(
    prompts: Sequence[str], val_fraction: float = 0.2, seed: int = 0
) -> tuple[list[str], list[str]]:
    items = list(prompts)
    random.Random(seed).shuffle(items)
    n_val = int(round(len(items) * val_fraction))
    return items[n_val:], items[:n_val]
