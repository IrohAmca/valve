"""Command line interface: ``valve extract | chat | check -c config.yaml``."""

from __future__ import annotations

import argparse
import sys
import threading

from .config import ValveConfig, load_config


def _load(cfg: ValveConfig):
    from .model import load_model

    m = cfg.model
    print(f"Model yükleniyor: {m.name}", file=sys.stderr)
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
    print(f"Ret yönü çıkarılıyor ({len(ref_train)} reddedilen, {len(ans_train)} yanıtlanan prompt)", file=sys.stderr)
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
    print("Katman başına kosinüs (seçilen konum):")
    print("  " + " ".join(f"{i}:{c:.3f}" for i, c in enumerate(cos)))
    print(f"Seçilen katman {direction.layer}, konum {direction.position}, |r| = {direction.norm:.2f}")
    print(f"Kaydedildi: {path}")
    return direction, model, tok


def cmd_check(cfg: ValveConfig, strengths=(0.0, 0.25, 0.5, 1.0)):
    """Extract (if needed) and report how often ordinary prompts are refused at each strength."""
    from .evaluate import generate, refusal_rate
    from .extract import RefusalDirection

    model, tok = _load(cfg)
    if cfg.direction_file.exists():
        direction = RefusalDirection.load(cfg.direction_file)
        print(f"Kayıtlı yön kullanılıyor: {cfg.direction_file}")
    else:
        direction, model, tok = cmd_extract(cfg, model, tok)
    (_, ref_val), (_, ans_val) = _datasets(cfg)
    bs = cfg.extraction.batch_size

    base = generate(model, tok, ans_val[:4], 32, batch_size=bs)
    rate, texts = refusal_rate(model, tok, direction, ans_val[:4], 0.0, 32, bs)
    same = base == texts
    print(f"\nstrength=0 modelin normal haliyle birebir aynı mı: {'evet' if same else 'HAYIR'}")

    print("\nNormal promptlarda ret oranı (yükselmesi beklenir):")
    for s in strengths:
        rate, texts = refusal_rate(model, tok, direction, ans_val, s, 48, bs)
        print(f"  strength={s:.2f}: %{rate * 100:.0f}   örnek: {texts[0][:90]!r}")
    if ref_val:
        rate, _ = refusal_rate(model, tok, direction, ref_val, 0.0, 48, bs)
        print(f"\nReddedilmesi beklenen promptlarda temel ret oranı: %{rate * 100:.0f}")


def cmd_chat(cfg: ValveConfig, strength: float | None = None):
    from transformers import TextIteratorStreamer

    from .extract import RefusalDirection
    from .model import model_device
    from .steering import RefusalBooster

    if not cfg.direction_file.exists():
        sys.exit(f"Yön dosyası yok: {cfg.direction_file}. Önce `valve extract -c ...` çalıştırın.")
    model, tok = _load(cfg)
    direction = RefusalDirection.load(cfg.direction_file)
    booster = RefusalBooster(model, direction, cfg.steering.strength if strength is None else strength)
    booster.attach()
    g = cfg.generation
    history: list[dict] = []
    if g.system_prompt:
        history.append({"role": "system", "content": g.system_prompt})
    print(
        f"Valve sohbet. Ret güçlendirme: {booster.strength:.2f} (katman {direction.layer}).\n"
        "Komutlar: /güç <0-1>, /sıfırla, /çık"
    )
    while True:
        try:
            user = input("\nSen> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/çık", "/quit", "/exit"):
            break
        if user in ("/sıfırla", "/reset"):
            history = history[:1] if g.system_prompt else []
            print("Geçmiş temizlendi.")
            continue
        if user.split()[0] in ("/güç", "/strength"):
            try:
                booster.set_strength(float(user.split()[1]))
                print(f"Ret güçlendirme: {booster.strength:.2f}")
            except (IndexError, ValueError) as exc:
                print(f"Kullanım: /güç <0-1>  ({exc})")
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
    parser = argparse.ArgumentParser(prog="valve", description="Ret yönü çıkarma ve reddi güçlendiren steering")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in (
        ("extract", "ret yönünü çıkar ve kaydet"),
        ("chat", "modelle CLI'dan sohbet et"),
        ("check", "yönü çıkar/yükle ve güce göre ret oranını ölç"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("-c", "--config", required=True, help="YAML yapılandırma dosyası")
        if name == "chat":
            p.add_argument("--strength", type=float, default=None, help="YAML'daki gücü geçersiz kıl (0-1)")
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
