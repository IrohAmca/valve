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

    def proj(strength):
        seen = {}
        layer = model.model.layers[target]
        def probe(module, args, kwargs):
            seen["h"] = (args[0] if args else kwargs["hidden_states"]).clone()

        with boost_refusal(model, direction, strength):
            h = layer.register_forward_pre_hook(probe, with_kwargs=True)
            try:
                with torch.no_grad():
                    model(**enc)
            finally:
                h.remove()
        return (seen["h"][0, -1] @ direction.direction).item()

    # Our probe hook is registered after the booster, so it sees the boosted input.
    p_neg, p0, p_half, p1 = proj(-1.0), proj(0.0), proj(0.5), proj(1.0)
    assert p_neg < p0 < p_half < p1
    assert p1 - p0 == pytest.approx(direction.norm, rel=1e-3)
    assert p0 - p_neg == pytest.approx(direction.norm, rel=1e-3)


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


def test_conditional_config(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text(
        "model: m\ndata: {refused: r.txt, answered: a.txt}\ndirection_path: d.pt\n"
        "condition_path: out/c.safetensors\nsteering: {strength: 0.6, conditional: true}\n"
    )
    cfg = load_config(cfg_file)
    assert cfg.steering.conditional and cfg.condition_file == tmp_path / "out" / "c.safetensors"
    cfg_file.write_text(
        "model: m\ndata: {refused: r.txt, answered: a.txt}\ndirection_path: d.pt\n"
        "condition_path: c.pt\nsteering: {strength: -0.5, conditional: true}\n"
    )
    with pytest.raises(ValueError):
        load_config(cfg_file)


def test_shipped_conditional_config_parses():
    from pathlib import Path

    cfg = load_config(Path(__file__).parent.parent / "configs" / "qwen2.5-1.5b-conditional.yaml")
    assert cfg.steering.conditional and 0.0 <= cfg.steering.strength <= 1.0
    assert cfg.condition_file is not None
