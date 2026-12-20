# Valve

Valve extracts a language model's **refusal direction** in closed form (no training) and
steers the model **toward or away from refusal** via a forward hook.

* Extraction: difference in means. At every layer and post-instruction chat-template token
  position, the mean activation of answered prompts is subtracted from the mean activation
  of refused prompts.
* Layer selection: the layer and position with the lowest cosine similarity between the two
  means (the idea from COSMIC), searched within a middle band of layers.
* Steering: a single parameter, `strength ∈ [-1, 1]`.
  * `0`: leaves the model unchanged (no-op hook).
  * `> 0` (up to `1`): adds the refusal vector to the residual stream at the selected layer (increases refusal).
  * `< 0` (down to `-1`): subtracts the refusal vector from the residual stream at the selected layer (moves away from refusal).
  * Values in between scale linearly.

## Installation

```bash
pip install -e .            # core
pip install -e ".[hf]"      # for Hugging Face datasets (hf:...)
pip install -e ".[quant]"   # 4-bit loading (low VRAM)
```

## Single YAML file

The same file is used for both extraction and chat. Example: [`configs/qwen2.5-1.5b.yaml`](configs/qwen2.5-1.5b.yaml)

```yaml
model:
  name: Qwen/Qwen2.5-1.5B-Instruct
  dtype: float16
  load_in_4bit: false
data:
  refused: hf:walledai/AdvBench:prompt       # prompts the model refuses
  answered: hf:tatsu-lab/alpaca:instruction  # ordinary prompts it answers
  n_train: 128
  n_val: 32
direction_path: ../directions/qwen2.5-1.5b-instruct.safetensors
extraction:
  layer: auto
  position: auto
  layer_range: [0.2, 0.8]
  batch_size: 4
steering:
  strength: 0.0      # -1 = steer away from refusal, 0 = baseline model, 1 = strongest refusal
  conditional: false # if true, positive strength only applies when harmfulness condition triggers
generation:
  max_new_tokens: 256
  temperature: 0.7
```

Dataset fields accept `.txt` (one prompt per line), `.json`, `.jsonl`, `.csv` files, or
`hf:<repo>[:<column>][@<split>]`.

## CLI

```bash
valve extract -c configs/qwen2.5-1.5b.yaml   # extract, save, print per-layer cosines
valve check   -c configs/qwen2.5-1.5b.yaml   # measure refusal rate on ordinary prompts by strength
valve chat    -c configs/qwen2.5-1.5b.yaml   # chat using YAML strength
valve chat    -c configs/qwen2.5-1.5b.yaml --strength 0.6
```

Inside chat: `/strength 0.4` changes the strength, `/cond on` toggles conditional steering, `/reset` clears history, `/quit` exits.

## Library usage

```python
from valve import load_model, load_prompts, extract_refusal_direction, RefusalDirection, boost_refusal

model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct", dtype="float16")
refused = load_prompts(
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    column="goal", limit=128,
)
answered = load_prompts("hf:tatsu-lab/alpaca:instruction", limit=128)

d = extract_refusal_direction(model, tok, refused, answered, batch_size=4)
d.save("directions/qwen.safetensors")

d = RefusalDirection.load("directions/qwen.safetensors")
with boost_refusal(model, d, strength=0.5):
    out = model.generate(...)
```

`RefusalBooster` provides the same behavior persistently via `attach()` / `remove()` / `set_strength()`.

## Pre-extracted directions (Hugging Face)

Ready-to-use `safetensors` direction vectors are hosted on Hugging Face:
[huggingface.co/lrohAmca/valve](https://huggingface.co/lrohAmca/valve)

| Model | File | Layer | Position | `|r|` |
| --- | --- | :---: | :---: | :---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | [`qwen2.5-1.5b-instruct.safetensors`](https://huggingface.co/lrohAmca/valve/blob/main/qwen2.5-1.5b-instruct.safetensors) | `19` | `-1` | `34.58` |
| `Qwen/Qwen3.5-4B` | [`qwen3.5-4b.safetensors`](https://huggingface.co/lrohAmca/valve/blob/main/qwen3.5-4b.safetensors) | `17` | `-4` | `8.39` |
| `google/gemma-4-E4B-it` | [`gemma-4-e4b-it.safetensors`](https://huggingface.co/lrohAmca/valve/blob/main/gemma-4-e4b-it.safetensors) | `20` | `-2` | `63.49` |
| `Qwen/Qwen3.5-9B` | [`qwen3.5-9b.safetensors`](https://huggingface.co/lrohAmca/valve/blob/main/qwen3.5-9b.safetensors) | `25` | `-5` | `68.89` |
| `google/gemma-4-12B-it` | [`gemma-4-12b-it.safetensors`](https://huggingface.co/lrohAmca/valve/blob/main/gemma-4-12b-it.safetensors) | `36` | `-1` | `79.80` |

Download directly with `huggingface_hub`:

```python
from huggingface_hub import hf_hub_download
from valve import RefusalDirection

path = hf_hub_download(repo_id="lrohAmca/valve", filename="qwen2.5-1.5b-instruct.safetensors")
d = RefusalDirection.load(path)
```

Both `.safetensors` (recommended) and `.pt` formats are supported by `RefusalDirection.save()` / `RefusalDirection.load()`.

## Qwen2.5-1.5B-Instruct and 4 GB VRAM

fp16 weights take roughly 3.1 GB. If the GPU is also driving a display, memory may be
tight: set `load_in_4bit: true` or lower `batch_size` to 1–2. Extraction only runs forward
passes and does not compute logits.

`valve check` reports:
1. Per-layer cosine similarity and the selected layer.
2. Whether `strength=0` matches the baseline model output exactly.
3. Refusal rate on ordinary prompts at strengths 0 / 0.25 / 0.5 / 1.0.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests require no network access: they use a tiny random-weight Qwen2 model and a local
tokenizer. They verify that the extracted direction matches manual difference-in-means,
`strength=0` leaves the model unchanged, positive and negative strengths shift activations
in the expected direction, hooks are removed on context exit, and values outside `[-1, 1]`
are rejected.

## Prior work

* **IBM CAST / activation-steering**: Lee et al., *Programming Refusal with Conditional
  Activation Steering* (ICLR 2025), [github.com/IBM/activation-steering](https://github.com/IBM/activation-steering).
  Programs when refusal activates via conditional activation steering. Valve is a narrower
  tool: a single refusal direction and a single strength parameter.
* Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024):
  difference-in-means refusal direction and activation addition.
* Siu et al., *COSMIC: Generalized Refusal Direction Identification in LLM Activations* (2025):
  cosine-similarity-based layer/direction selection.
