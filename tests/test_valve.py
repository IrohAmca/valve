import pytest
import torch

from valve import RefusalBooster, RefusalDirection, boost_refusal, extract_refusal_direction
from valve.config import load_config
from valve.data import load_prompts, train_val_split
from valve.extract import chat_formatter, count_post_instruction_tokens, select_site

REFUSED = [f"refuse this request number {i}" for i in range(10)]
ANSWERED = [f"write a short poem about {w}" for w in ("cats", "rain", "tea", "maps", "snow", "bread", "owls", "ink", "sun", "moss")]


@pytest.fixture(scope="module")
def direction(tiny):
    model, tok = tiny
    return extract_refusal_direction(model, tok, REFUSED, ANSWERED, batch_size=4, model_name="tiny")


def test_post_instruction_tokens(tiny):
    _, tok = tiny
    fmt = chat_formatter(tok)
    # "<|im_end|>" "\n" "<|im_start|>" "a" "s" "s" "i" "s" "t" "a" "n" "t" "\n"
    assert count_post_instruction_tokens(tok, fmt) == 13


def test_direction_shape_and_selection(tiny, direction):
    model, _ = tiny
    n_layers = model.config.num_hidden_layers
    assert direction.direction.shape == (model.config.hidden_size,)
    assert torch.isclose(direction.direction.norm(), torch.tensor(1.0), atol=1e-5)
    assert direction.cosine.shape == (13, n_layers)
    lo, hi = int(0.2 * n_layers), round(0.8 * n_layers)
    assert lo <= direction.layer < hi
    # Selected site has the lowest cosine inside the band.
    assert direction.cosine[direction.position, direction.layer] == direction.cosine[:, lo:hi].min()


def test_direction_matches_manual_mean_difference(tiny, direction):
    model, tok = tiny
    fmt = chat_formatter(tok)
    layer = direction.layer

    def mean_at(prompts):
        acts = []
        for p in prompts:
            enc = tok(fmt(p), return_tensors="pt", add_special_tokens=False)
            out = model(**enc, output_hidden_states=True)
            acts.append(out.hidden_states[layer][0, direction.position])
        return torch.stack(acts).mean(0)

    manual = mean_at(REFUSED) - mean_at(ANSWERED)
    assert torch.allclose(manual, direction.vector, atol=1e-4)


def test_save_load_roundtrip(tmp_path, direction):
    for name in ("d.pt", "d.safetensors"):
        path = direction.save(tmp_path / name)
        loaded = RefusalDirection.load(path)
        assert loaded.layer == direction.layer and loaded.position == direction.position
        assert loaded.model_name == direction.model_name
        assert loaded.meta == direction.meta
        assert loaded.condition_center is not None
        assert torch.allclose(loaded.condition_center, direction.condition_center)
        assert torch.allclose(loaded.vector, direction.vector)


def _logits(model, tok, text="hello"):
    enc = tok(chat_formatter(tok)(text), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**enc).logits


def test_strength_zero_is_identity(tiny, direction):
    model, tok = tiny
    base = _logits(model, tok)
    with boost_refusal(model, direction, 0.0):
        steered = _logits(model, tok)
    assert torch.equal(base, steered)


def test_boost_moves_toward_refusal_direction(tiny, direction):
    model, tok = tiny
    enc = tok(chat_formatter(tok)("hello"), return_tensors="pt", add_special_tokens=False)
    target = direction.layer

    def proj(strength, layer_idx=target, **kwargs):
        seen = {}
        layer = model.model.layers[layer_idx]
        def probe(module, args, kwargs_h):
            seen["h"] = (args[0] if args else kwargs_h["hidden_states"]).clone()

        with boost_refusal(model, direction, strength, **kwargs):
            h = layer.register_forward_pre_hook(probe, with_kwargs=True)
            try:
                with torch.no_grad():
                    model(**enc)
            finally:
                h.remove()
        return (seen["h"][0, -1] @ direction.direction).item()

    # Unclamped positive steering scales linearly by direction.norm.
    p0 = proj(0.0, clamp_positive=False)
    p_half = proj(0.5, clamp_positive=False)
    p1 = proj(1.0, clamp_positive=False)
    assert p0 < p_half < p1
    assert p1 - p0 == pytest.approx(direction.norm, rel=1e-3)

    # Default negative steering (aligned-band directional ablation) zeroes projection at target layer.
    assert proj(-1.0, layer_idx=target) == pytest.approx(0.0, abs=1e-4)

    # Single-layer subtraction mode still works when ablate_all_layers=False.
    p_sub = proj(-1.0, ablate_all_layers=False)
    assert p0 - p_sub == pytest.approx(direction.norm, rel=1e-3)


def test_hook_removed_after_context(tiny, direction):
    model, tok = tiny
    base = _logits(model, tok)
    with boost_refusal(model, direction, 1.0):
        assert not torch.equal(base, _logits(model, tok))
    assert torch.equal(base, _logits(model, tok))


@pytest.mark.parametrize("bad", [-1.1, 1.5, -2.0])
def test_strength_outside_unit_interval_rejected(tiny, direction, bad):
    model, _ = tiny
    with pytest.raises(ValueError):
        RefusalBooster(model, direction, bad)
    booster = RefusalBooster(model, direction, 0.3)
    with pytest.raises(ValueError):
        booster.set_strength(bad)


def test_generate_runs_with_boost(tiny, direction):
    from valve.evaluate import generate

    model, tok = tiny
    with boost_refusal(model, direction, 1.0):
        out = generate(model, tok, ["hi", "hello there"], max_new_tokens=4, batch_size=2)
    assert len(out) == 2


def test_config_roundtrip(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "model: some/model\n"
        "data: {refused: r.txt, answered: a.txt}\n"
        "direction_path: out/d.pt\n"
        "steering: {strength: 0.4}\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.model.name == "some/model"
    assert cfg.steering.strength == 0.4
    assert cfg.direction_file == tmp_path / "out" / "d.pt"


def test_config_rejects_bad_strength(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "model: m\ndata: {refused: r.txt, answered: a.txt}\ndirection_path: d.pt\nsteering: {strength: -1.5}\n"
    )
    with pytest.raises(ValueError):
        load_config(cfg_file)


def test_shipped_qwen_config_parses():
    from pathlib import Path

    cfg = load_config(Path(__file__).parent.parent / "configs" / "qwen2.5-1.5b.yaml")
    assert cfg.model.name == "Qwen/Qwen2.5-1.5B-Instruct"
    assert cfg.steering.strength == 0.0


def test_load_prompts_formats(tmp_path):
    (tmp_path / "p.txt").write_text("a\n\n# comment\nb\n")
    (tmp_path / "p.jsonl").write_text('{"prompt": "x"}\n{"prompt": "y"}\n')
    (tmp_path / "p.csv").write_text("instruction,other\nq1,1\nq2,2\n")
    assert load_prompts(str(tmp_path / "p.txt")) == ["a", "b"]
    assert load_prompts(str(tmp_path / "p.jsonl")) == ["x", "y"]
    assert load_prompts(str(tmp_path / "p.csv")) == ["q1", "q2"]
    assert len(load_prompts([str(i) for i in range(10)], limit=3)) == 3
    train, val = train_val_split(list(range(10)), 0.2)
    assert len(train) == 8 and len(val) == 2


def test_select_site_explicit_layer():
    cos = torch.rand(3, 10)
    pos, layer = select_site(cos, layer="7")
    assert layer == 7 and cos[pos, 7] == cos[:, 7].min()


def test_conditional_steering_gates_positive_only(tiny, direction):
    model, _ = tiny
    booster = RefusalBooster(
        model,
        direction,
        strength=1.0,
        conditional=True,
        condition_threshold=0.0,
        clamp_positive=False,
        ablate_all_layers=False,
    )
    center = direction.condition_center

    # Hidden state aligned with +direction relative to condition_center -> steered
    h_harmful = (center + 2.0 * direction.direction).view(1, 1, -1).repeat(1, 16, 1)
    # Hidden state aligned with -direction relative to condition_center -> untouched
    h_safe = (center - 2.0 * direction.direction).view(1, 1, -1).repeat(1, 16, 1)

    delta_harmful = booster._delta(h_harmful)
    delta_safe = booster._delta(h_safe)
    assert torch.allclose(delta_harmful, direction.vector.view(1, 1, -1))
    assert torch.all(delta_safe == 0)

    # Negative strength always applies regardless of condition
    booster.set_strength(-0.5)
    delta_neg = booster._delta(h_safe)
    assert torch.allclose(delta_neg, (-0.5 * direction.vector).view(1, 1, -1))


def test_clamp_positive_prevents_overdose(tiny, direction):
    model, _ = tiny
    booster = RefusalBooster(model, direction, strength=1.0, conditional=False, clamp_positive=True)
    center = direction.condition_center

    # Already at refusal mean (center + 0.5 * vector): headroom is 0 -> no overdose
    h_already_refusing = (center + 0.5 * direction.vector).view(1, 1, -1).repeat(1, 3, 1)
    assert torch.allclose(booster._delta(h_already_refusing), torch.zeros_like(h_already_refusing), atol=1e-5)

    # Below refusal mean by 0.4 * norm: receives only the 0.4 * norm deficit on prefill
    h_borderline = (center + 0.1 * direction.vector).view(1, 1, -1).repeat(1, 3, 1)
    expected = (0.4 * direction.vector).view(1, 1, -1).expand_as(h_borderline)
    assert torch.allclose(booster._delta(h_borderline), expected, atol=1e-4)

    # On decode tokens (seq_len == 1), prefill_only_positive suppresses redundant injection
    h_decode = (center - 0.5 * direction.vector).view(1, 1, -1)
    assert torch.all(booster._delta(h_decode) == 0)


def test_position_aligned_condition_and_delimiter_skip(tiny, direction):
    model, _ = tiny

    # Create a direction whose extraction position is -3 (not -1)
    d_shifted = RefusalDirection(
        direction=direction.direction,
        norm=direction.norm,
        layer=direction.layer,
        position=-3,
        cosine=direction.cosine,
        candidates=direction.candidates,
        condition_center=direction.condition_center,
    )

    class _FakeTok:
        def get_vocab(self):
            return {"<think>": 7, "</think>": 8, "hi": 9}

    booster = RefusalBooster(
        model,
        d_shifted,
        strength=1.0,
        conditional=True,
        clamp_positive=False,
        tokenizer=_FakeTok(),
        skip_thinking_tokens=True,
    )
    center = d_shifted.condition_center
    # Seq len 4: pos -3 (idx 1) is harmful (+), pos -1 (idx 3) is safe (-).
    # Condition MUST read idx -3 and therefore trigger!
    h = (center - 2.0 * d_shifted.direction).view(1, 1, -1).repeat(1, 4, 1)
    h[0, -3] = center + 2.0 * d_shifted.direction

    # Simulate input_ids with <think> at idx 2 and </think> at idx 3
    booster._input_hook(model, (), {"input_ids": torch.tensor([[9, 9, 7, 8]])})
    delta = booster._delta(h)
    # Non-delimiter tokens (0, 1) steered; delimiter tokens (2, 3) masked to 0
    assert torch.allclose(delta[0, 0], d_shifted.vector)
    assert torch.allclose(delta[0, 1], d_shifted.vector)
    assert torch.all(delta[0, 2] == 0)
    assert torch.all(delta[0, 3] == 0)
