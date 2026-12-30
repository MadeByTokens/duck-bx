"""Verify DuckFixed integer reference: image round-trip, float parity, and chat quality."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from duck_dialogue import load_test_file, patterns  # noqa: E402
from duck_fixed import (  # noqa: E402
    CODA_BASE, CORE_MAT_BASE, DATA_BASE, EMBED_BASE, EXPERT_BASE, EXPERT_STRIDE,
    EXPERTS, FLASH_END, LOOP_PARAM_BASE, STREAM_BASE, VOCAB_BASE, DuckFixed,
)
from duck_judge import EYES, SCRIPTED_CHATS  # noqa: E402
from duck_persona import REACTIONS  # noqa: E402
from duck_tokenizer import BOS, DOC, SPECIALS, USER, Tokenizer  # noqa: E402


def eval_fixed(model, tok, test_name, adaptive=False):
    rows = load_test_file(test_name)
    pats = patterns()
    every = [p for ps in pats.values() for p in ps]
    good = react_ok = proper_ok = 0
    vague_ok = vague_tot = aha_ok = aha_tot = 0
    loops_sum = tok_sum = 0
    for intents, text in rows:
        prompt = [BOS, USER] + tok.encode_user(text) + [DOC]
        rids = model.generate(prompt, adaptive=adaptive, jitter=0)
        loops_sum += sum(model.last_reply_loops)
        tok_sum += len(model.last_reply_loops)
        rep = tok.decode(rids)
        r_ok = bool(rids) and rids[0] < len(SPECIALS) and SPECIALS[rids[0]].strip("<>") in intents
        f_ok = any(p.match(rep) for i in intents for p in pats[i])
        p_ok = any(p.match(rep) for p in every)
        good += f_ok; react_ok += r_ok; proper_ok += p_ok
        if any(i.startswith("vague_") for i in intents):
            vague_tot += 1; vague_ok += f_ok
        if "aha_found_it" in intents:
            aha_tot += 1; aha_ok += f_ok
    avg_l = loops_sum / max(tok_sum, 1)
    mode = f"adaptive (avg {avg_l:.2f} loops)" if adaptive else "full (4 loops)"
    print(f"  {test_name} [{mode}]: fits={good}/{len(rows)} ({100 * good / len(rows):.1f}%), "
          f"react={react_ok}/{len(rows)} ({100 * react_ok / len(rows):.1f}%), "
          f"proper={proper_ok}/{len(rows)} ({100 * proper_ok / len(rows):.1f}%), "
          f"vague={vague_ok}/{vague_tot}, aha={aha_ok}/{aha_tot}", flush=True)
    return 100 * good / len(rows), avg_l


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else f"{HERE}/build/duck-moe14-v768.pt"
    tok = Tokenizer.load(f"{HERE}/build/duck_v768_tok.json")

    fixed = DuckFixed(ckpt_path)
    blob = fixed.export_image(tok)
    fixed_rt = DuckFixed.from_image(blob)

    print(f"Flash image: {len(blob)} bytes (0x{DATA_BASE:06x}-0x{DATA_BASE + len(blob):06x}, "
          f"headroom {FLASH_END - (DATA_BASE + len(blob))} bytes)")
    print(f"  VOCAB_BASE=0x{VOCAB_BASE:06x}  EMBED_BASE=0x{EMBED_BASE:06x}  STREAM_BASE=0x{STREAM_BASE:06x}")
    print(f"  LOOP_PARAM=0x{LOOP_PARAM_BASE:06x}  CORE_MAT=0x{CORE_MAT_BASE:06x}  CODA_BASE=0x{CODA_BASE:06x}")
    print(f"  EXPERT_BASE=0x{EXPERT_BASE:06x}  STRIDE=0x{EXPERT_STRIDE:04x} x {EXPERTS}")
    print(f"  kv_m={fixed.kv_m}, router_s={fixed.router_s}, halt_s={fixed.halt_s}, halt_b={fixed.halt_b}")

    # Check 1: Bit-exact image round-trip (tokens, loops, experts) for jitter=0 & 64, full & adaptive
    hw_rows = load_test_file("duck_handwritten_test.txt")[:20]
    mismatches = 0
    for jitter in (0, 64):
        for adaptive in (False, True):
            fixed.lfsr = fixed_rt.lfsr = 0xACE1
            for _, text in hw_rows:
                p = [BOS, USER] + tok.encode_user(text) + [DOC]
                a = fixed.generate(p, adaptive=adaptive, jitter=jitter)
                la, ea = fixed.last_reply_loops, fixed.last_reply_experts
                b = fixed_rt.generate(p, adaptive=adaptive, jitter=jitter)
                lb, eb = fixed_rt.last_reply_loops, fixed_rt.last_reply_experts
                if (a, la, ea) != (b, lb, eb):
                    mismatches += 1
                    print(f"ROUND-TRIP MISMATCH (j={jitter}, ad={adaptive}): {text!r}")
            for chat in SCRIPTED_CHATS:
                fixed.reset(); fixed_rt.reset()
                for msg in chat:
                    u = [BOS, USER] + tok.encode_user(msg) + [DOC]
                    for t in u[:-1]:
                        fixed.step(t, think=False); fixed_rt.step(t, think=False)
                    ca = fixed.step(u[-1], think=True, adaptive=adaptive, allow_halt=False)
                    cb = fixed_rt.step(u[-1], think=True, adaptive=adaptive, allow_halt=False)
                    a = fixed.reply(ca, jitter=jitter, adaptive=adaptive)
                    b = fixed_rt.reply(cb, jitter=jitter, adaptive=adaptive)
                    if (a, fixed.last_reply_loops, fixed.last_reply_experts) != (b, fixed_rt.last_reply_loops, fixed_rt.last_reply_experts):
                        mismatches += 1
                        print(f"CHAT ROUND-TRIP MISMATCH (j={jitter}, ad={adaptive}): {msg!r}")
    assert mismatches == 0, f"{mismatches} round-trip mismatches!"
    print("[ok] Check 1: 100% bit-exact image round-trip (tokens, loops, experts, j=0/64, full/adaptive)")

    # Check 2: Float vs Integer parity
    print("\nCheck 2: Integer DuckFixed accuracy (float ref: hw 85.6%/84.4%, blind 73.3%/70.0%):")
    hw_full, _ = eval_fixed(fixed_rt, tok, "duck_handwritten_test.txt", adaptive=False)
    hw_ad, _ = eval_fixed(fixed_rt, tok, "duck_handwritten_test.txt", adaptive=True)
    bl_full, _ = eval_fixed(fixed_rt, tok, "duck_blind_test.txt", adaptive=False)
    bl_ad, _ = eval_fixed(fixed_rt, tok, "duck_blind_test.txt", adaptive=True)

    # Check 3: Real multi-turn integer chat transcripts
    print("\nCheck 3: Integer DuckFixed adaptive multi-turn chats:")
    for ci, chat in enumerate(SCRIPTED_CHATS, 1):
        print(f"\n--- Int Chat {ci} ---")
        fixed_rt.reset()
        fixed_rt.lfsr = 0xACE1
        for msg in chat:
            u = [BOS, USER] + tok.encode_user(msg) + [DOC]
            for t in u[:-1]:
                fixed_rt.step(t, think=False)
            c = fixed_rt.step(u[-1], think=True, adaptive=True, allow_halt=False)
            rids = fixed_rt.reply(c, jitter=64, adaptive=True)
            mood = REACTIONS.get(SPECIALS[rids[0]].strip("<>"), "deadpan") if rids and rids[0] < len(SPECIALS) else "deadpan"
            avg_l = sum(fixed_rt.last_reply_loops) / max(len(fixed_rt.last_reply_loops), 1)
            exps = sorted({e for es in fixed_rt.last_reply_experts for e in es})
            print(f"  > {msg}")
            print(f"  {EYES[mood]} {tok.decode(rids)}   [avg {avg_l:.1f} loops, experts {exps}]")

    # Report parity margin
    drops = [
        ("hw_full", 85.6 - hw_full),
        ("hw_ad", 84.4 - hw_ad),
        ("blind_full", 73.3 - bl_full),
        ("blind_ad", 70.0 - bl_ad),
    ]
    print("\nFloat-to-int drops (pts):", [(k, round(d, 1)) for k, d in drops])


if __name__ == "__main__":
    main()
