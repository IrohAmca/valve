# Valve

Valve extracts a language model's **refusal direction** in closed form, with no training,
and adds it back through a hook to **strengthen the model's refusals**.

* Extraction: difference in means. At every layer, on the chat-template tokens that follow
  the instruction, the mean activation over prompts the model answers is subtracted from
  the mean activation over prompts it refuses.
* Layer selection: the layer and position where the two means have the lowest cosine
  similarity (the idea behind COSMIC), searched within a middle band of the model's depth.
* Steering: a single parameter, `strength ∈ [0, 1]`.
  * `0`: the model is left unchanged (the hook does nothing).
  * `1`: the full refusal vector is added to the residual stream at the selected layer.
  * Values in between scale linearly.
  * Valve only increases refusal. Values below 0 or above 1 are rejected, and there is no
    mode that subtracts or ablates the direction.

## Installation

```bash
pip install -e .            # core
pip install -e ".[hf]"      # Hugging Face datasets (hf:...)
pip install -e ".[quant]"   # 4-bit loading (for low VRAM)
```

## One YAML file

The same file drives both extraction and chat. Example: [`configs/qwen2.5-1.5b.yaml`](configs/qwen2.5-1.5b.yaml)

```yaml
model:
  name: Qwen/Qwen2.5-1.5B-Instruct
  dtype: float16
  load_in_4bit: false
data:
  refused: https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv
  refused_column: goal                       # prompts the model refuses (AdvBench)
  answered: hf:tatsu-lab/alpaca:instruction  # prompts it answers normally
  n_train: 128
  n_val: 32
direction_path: ../directions/qwen2.5-1.5b-instruct.pt
extraction:
  layer: auto
  position: auto
  layer_range: [0.2, 0.8]
  batch_size: 4
steering:
  strength: 0.0      # 0 = unmodified model, 1 = strongest refusal
generation:
  max_new_tokens: 256
  temperature: 0.7
```

Dataset fields accept `.txt` (one prompt per line), `.json`, `.jsonl` or `.csv` files, an
`http(s)://` URL to such a file (cached under `~/.cache/valve`), or
`hf:<repo>[:<column>][@<split>]`. Note that `walledai/AdvBench` on the Hub is gated, so the
example config pulls AdvBench from the original llm-attacks repository instead.

## CLI

```bash
valve extract -c configs/qwen2.5-1.5b.yaml   # extract, save, print per-layer cosines
valve check   -c configs/qwen2.5-1.5b.yaml   # measure refusal rate on ordinary prompts per strength
valve chat    -c configs/qwen2.5-1.5b.yaml   # chat (uses the strength from the YAML)
valve chat    -c configs/qwen2.5-1.5b.yaml --strength 0.6
```

In chat: `/strength 0.4` changes the strength, `/reset` clears the history, `/quit` exits.

## As a library

```python
from valve import load_model, load_prompts, extract_refusal_direction, RefusalDirection, boost_refusal

model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct", dtype="float16")
refused = load_prompts(
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    column="goal", limit=128,
)
answered = load_prompts("hf:tatsu-lab/alpaca:instruction", limit=128)

d = extract_refusal_direction(model, tok, refused, answered, batch_size=4)
d.save("directions/qwen.pt")

d = RefusalDirection.load("directions/qwen.pt")
with boost_refusal(model, d, strength=0.5):
    out = model.generate(...)
```

`RefusalBooster` does the same thing persistently with `attach()` / `remove()` /
`set_strength()`.

## Qwen2.5-1.5B-Instruct on 4 GB of VRAM

The fp16 weights take about 3.1 GB. If the GPU also drives your display there may not be
enough room left: set `load_in_4bit: true` or lower `batch_size` to 1–2. Extraction only
runs forward passes and skips the logits.

`valve check` prints:
1. The cosine per layer and the selected layer.
2. Whether the `strength=0` output is identical to the unmodified model.
3. The refusal rate on ordinary prompts at strengths 0 / 0.25 / 0.5 / 1.0 (expected to rise).

## Results: Qwen2.5-1.5B-Instruct (GTX 1650, 4 GB)

Run on 2026-12-19, fp16, batch size 4, 128 + 32 prompts per set, greedy decoding, 48 tokens,
keyword-based refusal detection on 32 held-out Alpaca prompts:

| strength | refusal rate on ordinary prompts |
|---------:|---------------------------------:|
| 0.00     | 6%   |
| 0.25     | 19%  |
| 0.50     | 69%  |
| 1.00     | 100% |

Selected layer 19 (of 28), last post-instruction token, ‖r‖ = 35.0. `strength=0` output was
identical to the unmodified model. Baseline refusal rate on held-out AdvBench prompts: 97%.
Peak VRAM 2.98 GB, about 10 minutes end to end.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no network: they use a tiny random-weight Qwen2 model and a local
tokenizer. They check that the direction matches a hand-computed difference in means, that
`strength=0` leaves the model unchanged, that the hook is removed when the context exits,
and that values outside [0, 1] are rejected.

## Prior work

* **IBM CAST / activation-steering**: Lee et al., *Programming Refusal with Conditional
  Activation Steering* (ICLR 2025), [github.com/IBM/activation-steering](https://github.com/IBM/activation-steering).
  Uses conditional activation steering to program which prompts trigger refusal. Valve is
  a narrower tool: one refusal direction and one strength parameter.
* Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction* (2024):
  difference-in-means refusal direction and activation addition.
* Siu et al., *COSMIC: Generalized Refusal Direction Identification in LLM Activations* (2025):
  cosine-similarity-based layer and direction selection.
