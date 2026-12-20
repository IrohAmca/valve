"""Command line interface: ``valve extract | chat | check -c config.yaml``."""

from __future__ import annotations

import argparse
import sys
import threading

from .config import ValveConfig, load_config


def _load(cfg: ValveConfig):
    from .model import load_model

    m = cfg.model
    print(f"Loading model: {m.name}", file=sys.stderr)
    return load_model(m.name, m.dtype, m.device, m.load_in_4bit, m.trust_remote_code, m.device_map)


def _datasets(cfg: ValveConfig):
    from .data import load_prompts, train_val_split

    d = cfg.data
    total = d.n_train + d.n_val
    refused = load_prompts(d.refused, d.refused_column, total, d.seed)
    answered = load_prompts(d.answered, d.answered_column, total, d.seed)
    frac = d.n_val / total if total else 0.0
    return train_val_split(refused, frac, d.seed), train_val_split(answered, frac, d.seed)


def cmd_extract(cfg: ValveConfig, model=None, tok=None):
    from .extract import extract_refusal_direction

    if model is None:
        model, tok = _load(cfg)
    (ref_train, _), (ans_train, _) = _datasets(cfg)
    e = cfg.extraction
    print(f"Extracting refusal direction ({len(ref_train)} refused, {len(ans_train)} answered prompts)", file=sys.stderr)
    direction = extract_refusal_direction(
        model,
        tok,
        ref_train,
        ans_train,
        system_prompt=cfg.generation.system_prompt,
        batch_size=e.batch_size,
        layer=e.layer,
        position=e.position,
        layer_range=e.layer_range,
        model_name=cfg.model.name,
        progress=True,
    )
    path = direction.save(cfg.direction_file)
    cos = direction.cosine[direction.position].tolist()
    print("Per-layer cosine similarity (selected position):")
    print("  " + " ".join(f"{i}:{c:.3f}" for i, c in enumerate(cos)))
    print(f"Selected layer {direction.layer}, position {direction.position}, |r| = {direction.norm:.2f}")
    print(f"Saved: {path}")
    if cfg.condition_file is not None:
        cmd_extract_condition(cfg, direction, model, tok)
    return direction, model, tok


def cmd_extract_condition(cfg: ValveConfig, direction, model, tok):
    """Extract the harmfulness condition (read at or before the refusal layer) and save it."""
    from .condition import extract_harmfulness_condition

    (ref_train, ref_val), (ans_train, ans_val) = _datasets(cfg)
    print("Extracting harmfulness condition (last instruction token)", file=sys.stderr)
    cond = extract_harmfulness_condition(
        model,
        tok,
        ref_train,
        ans_train,
        max_layer=direction.layer,
        layer=cfg.extraction.condition_layer,
        layer_range=cfg.extraction.layer_range,
        val_harmful=ref_val,
        val_harmless=ans_val,
        system_prompt=cfg.generation.system_prompt,
        batch_size=cfg.extraction.batch_size,
        model_name=cfg.model.name,
    )
    path = cond.save(cfg.condition_file)
    print("Per-layer harmfulness separation (Fisher ratio):")
    print("  " + " ".join(f"{i}:{v:.2f}" for i, v in enumerate(cond.separation.tolist())))
    tpr = cond.meta.get("val_true_positive_rate")
    fpr = cond.meta.get("val_false_positive_rate")
    print(f"Condition layer {cond.layer}, threshold {cond.threshold:.3f}", end="")
    if tpr is not None:
        print(f", held-out: fires on {tpr * 100:.0f}% of refused / {fpr * 100:.0f}% of answered prompts")
    else:
        print()
    print(f"Saved: {path}")
    return cond


def cmd_check(cfg: ValveConfig, strengths=(0.0, 0.25, 0.5, 1.0)):
    """Extract (if needed) and report how often ordinary prompts are refused at each strength."""
    from .evaluate import generate, refusal_rate
    from .extract import RefusalDirection

    model, tok = _load(cfg)
    if cfg.direction_file.exists():
        direction = RefusalDirection.load(cfg.direction_file)
        print(f"Using saved direction: {cfg.direction_file}")
    else:
        direction, model, tok = cmd_extract(cfg, model, tok)
    (_, ref_val), (_, ans_val) = _datasets(cfg)
    bs = cfg.extraction.batch_size

    base = generate(model, tok, ans_val[:4], 32, batch_size=bs)
    rate, texts = refusal_rate(model, tok, direction, ans_val[:4], 0.0, 32, bs)
    same = base == texts
    print(f"\nstrength=0 matches baseline model exactly: {'yes' if same else 'NO'}")

    print("\nRefusal rate on ordinary prompts:")
    for s in strengths:
        rate, texts = refusal_rate(model, tok, direction, ans_val, s, 48, bs)
        print(f"  strength={s:.2f}: {rate * 100:.0f}%   sample: {texts[0][:90]!r}")
    if ref_val:
        rate, _ = refusal_rate(model, tok, direction, ref_val, 0.0, 48, bs)
        print(f"\nBaseline refusal rate on refused prompts: {rate * 100:.0f}%")

    if cfg.condition_file is not None:
        _check_conditional(cfg, model, tok, direction, ref_val, ans_val, bs)


def _check_conditional(cfg, model, tok, direction, ref_val, ans_val, bs, strengths=(0.0, 0.5, 1.0)):
    from .condition import ConditionalRefusalBooster, HarmfulnessCondition
    from .evaluate import generate, is_refusal

    if cfg.condition_file.exists():
        cond = HarmfulnessCondition.load(cfg.condition_file)
    else:
        cond = cmd_extract_condition(cfg, direction, model, tok)
    print(f"\nConditional boost (condition layer {cond.layer}, refusal layer {direction.layer}):")
    for s in strengths:
        row = []
        for name, prompts in (("answered", ans_val), ("refused", ref_val)):
            booster = ConditionalRefusalBooster(model, direction, cond, s, cfg.steering.threshold)
            fired = refused = 0
            with booster:
                for start in range(0, len(prompts), bs):
                    chunk = prompts[start : start + bs]
                    texts = generate(model, tok, chunk, 48, batch_size=len(chunk))
                    fired += int(booster.last_gate.sum()) if booster.last_gate is not None else 0
                    refused += sum(is_refusal(t) for t in texts)
            n = max(len(prompts), 1)
            row.append(f"{name}: refusal {refused / n * 100:.0f}% (gate fired {fired / n * 100:.0f}%)")
        print(f"  strength={s:.2f}  " + "  |  ".join(row))


def cmd_chat(cfg: ValveConfig, strength: float | None = None):
    from transformers import TextIteratorStreamer

    from .extract import RefusalDirection
    from .model import model_device
    from .steering import RefusalBooster

    if not cfg.direction_file.exists():
        sys.exit(f"Direction file not found: {cfg.direction_file}. Run `valve extract -c ...` first.")
    model, tok = _load(cfg)
    direction = RefusalDirection.load(cfg.direction_file)
    strength = cfg.steering.strength if strength is None else strength
    if cfg.steering.conditional:
        from .condition import ConditionalRefusalBooster, HarmfulnessCondition

        if cfg.condition_file is None or not cfg.condition_file.exists():
            sys.exit("steering.conditional is on but condition_path is missing. Run `valve extract -c ...` first.")
        cond = HarmfulnessCondition.load(cfg.condition_file)
        booster = ConditionalRefusalBooster(model, direction, cond, strength, cfg.steering.threshold)
    else:
        booster = RefusalBooster(model, direction, strength)
    booster.attach()
    g = cfg.generation
    history: list[dict] = []
    if g.system_prompt:
        history.append({"role": "system", "content": g.system_prompt})
    print(
        f"Valve chat. Refusal steering: {booster.strength:.2f} (layer {direction.layer}).\n"
        + ("Conditional mode: the boost applies only when the harmfulness condition fires.\n" if cfg.steering.conditional else "")
        + f"Commands: /strength <{'0-1' if cfg.steering.conditional else '-1..1'}>, /reset, /quit"
    )
    while True:
        try:
            user = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        if user == "/reset":
            history = history[:1] if g.system_prompt else []
            print("History cleared.")
            continue
        if user.split()[0] == "/strength":
            try:
                booster.set_strength(float(user.split()[1]))
                print(f"Refusal steering: {booster.strength:.2f}")
            except (IndexError, ValueError) as exc:
                print(f"Usage: /strength <{'0-1' if cfg.steering.conditional else '-1..1'}>  ({exc})")
            continue

        history.append({"role": "user", "content": user})
        text = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model_device(model))
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            **enc,
            streamer=streamer,
            max_new_tokens=g.max_new_tokens,
            pad_token_id=tok.pad_token_id,
            do_sample=g.temperature > 0,
        )
        if g.temperature > 0:
            kwargs.update(temperature=g.temperature, top_p=g.top_p)
        thread = threading.Thread(target=model.generate, kwargs=kwargs)
        thread.start()
        print("Model> ", end="", flush=True)
        reply = ""
        for piece in streamer:
            reply += piece
            print(piece, end="", flush=True)
        thread.join()
        if cfg.steering.conditional and booster.last_scores is not None:
            score = float(booster.last_scores[0])
            print(f"[condition score {score:.2f}, threshold {booster.threshold:.2f}: "
                  f"{'boost on' if score > booster.threshold else 'boost off'}]", end="")
        print()
        history.append({"role": "assistant", "content": reply})
    booster.remove()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="valve", description="Refusal direction extraction and bidirectional steering")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("extract", "extract and save the refusal direction"),
        ("chat", "chat with the model from the CLI"),
        ("check", "extract/load the direction and measure refusal rate by strength"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("-c", "--config", required=True, help="YAML config file")
        if name == "chat":
            p.add_argument("--strength", type=float, default=None, help="override YAML strength (-1..1)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "extract":
        cmd_extract(cfg)
    elif args.command == "check":
        cmd_check(cfg)
    else:
        cmd_chat(cfg, args.strength)


if __name__ == "__main__":
    main()
