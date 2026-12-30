"""Export Duck BX lookup tables, flash userdata image, and Verilator reference trace."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/model")

from duck_fixed import DATA_BASE, EXP, FLASH_END, RSQRT, DuckFixed  # noqa: E402
from duck_persona import MOODS, REACTIONS  # noqa: E402
from duck_tokenizer import BOS, DOC, SPECIALS, USER, Tokenizer  # noqa: E402

CHAT = [
    "hey duck",
    "my motor controller randomly resets",
    "it only happens when the motor starts spinning",
    "...oh the motor and MCU share the same LDO",
    "my SPI display returns 0xFF every time",
    "wait CPOL and CPHA were mode 0 instead of mode 3",
    "bye",
]


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/model/build/duck-moe14-v768.pt"
    out = f"{ROOT}/sim/build"
    os.makedirs(out, exist_ok=True)

    # 1. Lookup tables (rtl/duck_*.hex)
    with open(f"{ROOT}/rtl/duck_exp.hex", "w") as f:
        f.writelines(f"{v:03x}\n" for v in EXP)
    with open(f"{ROOT}/rtl/duck_rsqrt.hex", "w") as f:
        f.writelines(f"{v:04x}\n" for v in RSQRT)
    with open(f"{ROOT}/rtl/duck_moods.hex", "w") as f:
        moods = [MOODS.index(REACTIONS[s.strip("<>")]) if s.strip("<>") in REACTIONS else 0 for s in SPECIALS]
        f.writelines(f"{m:x}\n" for m in moods + [0] * (64 - len(moods)))

    # 2. Flash userdata image (0x50000..0xFC0E0)
    tok = Tokenizer.load(f"{ROOT}/model/build/duck_v768_tok.json")
    model = DuckFixed(ckpt)
    blob = model.export_image(tok)
    assert DATA_BASE + len(blob) < FLASH_END, f"Image too big: {len(blob)}"
    weights_path = f"{out}/duck_weights.bin"
    with open(weights_path, "wb") as f:
        f.write(blob)
    print(f"Wrote {weights_path}: {len(blob)} bytes (0x{DATA_BASE:06x}-0x{DATA_BASE + len(blob):06x})")

    # 3. Bit-exact reference trace for Verilator:
    #    "token think allow_halt jitter expected_tok expected_loops expected_experts_csv no_repeat"
    exp_path = f"{out}/duck_expected.txt"
    with open(exp_path, "w") as f:
        for jitter in (0, 1):
            for adaptive in (False, True):
                f.write(f"reset {int(adaptive)}\n")
                model.reset()
                model.lfsr = 0xACE1
                for text in CHAT:
                    u = [BOS, USER] + tok.encode_user(text) + [DOC]
                    for t in u[:-1]:
                        model.step(t, think=False)
                        f.write(f"{t} 0 0 {jitter} 0 0 - 0\n")
                    t = u[-1]
                    said = []
                    for step_i in range(40):
                        allow_halt = 1 if step_i >= 2 else 0
                        cands = model.step(t, think=True, adaptive=adaptive, allow_halt=bool(allow_halt))
                        tok_jit = 0 if step_i == 0 else jitter
                        no_rep = 1 if (step_i == 1 and tok_jit != 0) else 0
                        nxt = model.pick(cands, 64 * tok_jit, no_repeat=bool(no_rep))
                        ecsv = ",".join(str(e) for e in model.last_experts)
                        f.write(f"{t} 1 {allow_halt} {tok_jit} {nxt} {model.last_loops} {ecsv} {no_rep}\n")
                        if nxt == BOS:
                            break
                        said.append(nxt)
                        t = nxt
                    if jitter == 0 and adaptive:
                        print(f"[ad j=0] {text} -> {tok.decode(said)}")
    print(f"Wrote {exp_path}")


if __name__ == "__main__":
    main()
