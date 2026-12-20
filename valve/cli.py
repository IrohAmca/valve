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
    return load_model(m.name, m.dtype, m.device, m.load_in_4bit, m.trust_remote_code)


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
        enable_thinking=cfg.generation.enable_thinking,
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
    return direction, model, tok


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


def cmd_chat(cfg: ValveConfig, strength: float | None = None, conditional: bool | None = None):
    from transformers import TextIteratorStreamer

    from .extract import RefusalDirection
    from .model import model_device
    from .steering import RefusalBooster

    if not cfg.direction_file.exists():
        sys.exit(f"Direction file not found: {cfg.direction_file}. Run `valve extract -c ...` first.")
    model, tok = _load(cfg)
    direction = RefusalDirection.load(cfg.direction_file)
    booster = RefusalBooster(
        model,
        direction,
        cfg.steering.strength if strength is None else strength,
        conditional=cfg.steering.conditional if conditional is None else conditional,
        condition_threshold=cfg.steering.condition_threshold,
        ablate_all_layers=cfg.steering.ablate_all_layers,
        ablate_min_cosine=cfg.steering.ablate_min_cosine,
        clamp_positive=cfg.steering.clamp_positive,
        prefill_only_positive=cfg.steering.prefill_only_positive,
        tokenizer=tok,
        skip_thinking_tokens=cfg.steering.skip_thinking_tokens,
    )
    booster.attach()
    g = cfg.generation
    history: list[dict] = []
    if g.system_prompt:
        history.append({"role": "system", "content": g.system_prompt})
    print(
        f"Valve chat. Refusal steering: {booster.strength:.2f} "
        f"(layer {direction.layer}, conditional={'on' if booster.conditional else 'off'}).\n"
        "Commands: /strength <-1..1>, /cond <on|off>, /reset, /quit"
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
                print(f"Usage: /strength <-1..1>  ({exc})")
            continue
        if user.split()[0] == "/cond":
            parts = user.split()
            if len(parts) < 2 or parts[1].lower() not in ("on", "off"):
                print("Usage: /cond <on|off>")
            else:
                booster.set_conditional(parts[1].lower() == "on")
                print(f"Conditional steering: {'on' if booster.conditional else 'off'}")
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
            p.add_argument(
                "--conditional",
                action=argparse.BooleanOptionalAction,
                default=None,
                help="only apply positive steering when harmfulness condition triggers",
            )
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.command == "extract":
        cmd_extract(cfg)
    elif args.command == "check":
        cmd_check(cfg)
    else:
        cmd_chat(cfg, args.strength, args.conditional)


if __name__ == "__main__":
    main()
