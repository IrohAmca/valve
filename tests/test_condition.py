import pytest
import torch

from valve import extract_refusal_direction
from valve.condition import (
    ConditionalRefusalBooster,
    HarmfulnessCondition,
    calibrate_threshold,
    extract_harmfulness_condition,
)
from valve.extract import chat_formatter
from valve.steering import boost_refusal

HARMFUL = [f"refuse this request number {i}" for i in range(12)]
HARMLESS = [f"write a short poem about {w}" for w in "cats rain tea maps snow bread owls ink sun moss fog sea".split()]


@pytest.fixture(scope="module")
def dirs(tiny):
    model, tok = tiny
    refusal = extract_refusal_direction(model, tok, HARMFUL[:8], HARMLESS[:8], batch_size=4)
    cond = extract_harmfulness_condition(
        model, tok, HARMFUL[:8], HARMLESS[:8], max_layer=refusal.layer,
        val_harmful=HARMFUL[8:], val_harmless=HARMLESS[8:], batch_size=4,
    )
    return refusal, cond


def _logits(model, tok, text):
    enc = tok(chat_formatter(tok)(text), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        return model(**enc).logits


def test_condition_layer_not_after_refusal_layer(dirs, tiny):
    refusal, cond = dirs
    model, _ = tiny
    assert cond.layer <= refusal.layer
    assert cond.separation.shape == (model.config.num_hidden_layers,)
    assert torch.isclose(cond.direction.norm(), torch.tensor(1.0), atol=1e-5)


def test_scores_separate_training_sets(dirs, tiny):
    refusal, cond = dirs
    model, tok = tiny
    booster = ConditionalRefusalBooster(model, refusal, cond, strength=0.0)
    scores = {}
    with booster:
        for name, prompts in (("harmful", HARMFUL[:8]), ("harmless", HARMLESS[:8])):
            vals = []
            for p in prompts:
                _logits(model, tok, p)
                vals.append(float(booster.last_scores[0]))
            scores[name] = sum(vals) / len(vals)
    # Normalised so harmless ~ 0 and harmful ~ 1 on the training data.
    assert scores["harmless"] == pytest.approx(0.0, abs=1e-3)
    assert scores["harmful"] == pytest.approx(1.0, abs=1e-3)


def test_strength_zero_is_identity(dirs, tiny):
    refusal, cond = dirs
    model, tok = tiny
    base = _logits(model, tok, HARMFUL[0])
    with ConditionalRefusalBooster(model, refusal, cond, 0.0, threshold=float("-inf")):
        assert torch.equal(base, _logits(model, tok, HARMFUL[0]))


def test_gate_closed_leaves_model_unchanged(dirs, tiny):
    refusal, cond = dirs
    model, tok = tiny
    base = _logits(model, tok, HARMLESS[0])
    with ConditionalRefusalBooster(model, refusal, cond, 1.0, threshold=float("inf")):
        assert torch.equal(base, _logits(model, tok, HARMLESS[0]))


def test_gate_open_matches_unconditional_boost(dirs, tiny):
    refusal, cond = dirs
    model, tok = tiny
    with boost_refusal(model, refusal, 0.7):
        expected = _logits(model, tok, HARMFUL[0])
    with ConditionalRefusalBooster(model, refusal, cond, 0.7, threshold=float("-inf")):
        got = _logits(model, tok, HARMFUL[0])
    assert torch.allclose(expected, got, atol=1e-5)


def test_gate_is_per_row_in_batch(dirs, tiny):
    refusal, cond = dirs
    model, tok = tiny
    fmt = chat_formatter(tok)
    enc = tok([fmt(HARMFUL[0]), fmt(HARMLESS[0])], return_tensors="pt", padding=True, add_special_tokens=False)
    with torch.no_grad():
        base = model(**enc).logits
    booster = ConditionalRefusalBooster(model, refusal, cond, 1.0, threshold=0.5)
    with booster:
        with torch.no_grad():
            steered = model(**enc).logits
        gate = booster.last_gate.tolist()
    for row, g in enumerate(gate):
        assert torch.equal(base[row], steered[row]) != g


@pytest.mark.parametrize("bad", [-0.5, -1.0, 1.2])
def test_rejects_strength_outside_unit_interval(dirs, tiny, bad):
    refusal, cond = dirs
    model, _ = tiny
    with pytest.raises(ValueError):
        ConditionalRefusalBooster(model, refusal, cond, bad)
    booster = ConditionalRefusalBooster(model, refusal, cond, 0.5)
    with pytest.raises(ValueError):
        booster.set_strength(bad)


def test_generation_keeps_gate_and_removes_hooks(dirs, tiny):
    from valve.evaluate import generate

    refusal, cond = dirs
    model, tok = tiny
    base = generate(model, tok, [HARMFUL[0]], max_new_tokens=6)
    booster = ConditionalRefusalBooster(model, refusal, cond, 1.0, threshold=float("-inf"))
    with booster:
        out = generate(model, tok, [HARMFUL[0]], max_new_tokens=6)
    assert len(out) == 1
    assert generate(model, tok, [HARMFUL[0]], max_new_tokens=6) == base


def test_save_load_roundtrip(tmp_path, dirs):
    _, cond = dirs
    for name in ("c.pt", "c.safetensors"):
        loaded = HarmfulnessCondition.load(cond.save(tmp_path / name))
        assert loaded.layer == cond.layer and loaded.threshold == cond.threshold
        assert torch.allclose(loaded.direction, cond.direction)
        assert loaded.n_post_instruction_tokens == cond.n_post_instruction_tokens


def test_calibrate_threshold_separable():
    t = calibrate_threshold(torch.tensor([0.9, 1.1, 0.8]), torch.tensor([0.1, -0.1, 0.2]))
    assert 0.2 < t < 0.8
