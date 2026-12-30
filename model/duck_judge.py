"""Evaluate a trained Duck BX Looped-MoE checkpoint on tests or scripted multi-turn chats.

Examples:
  python model/duck_judge.py model/build/duck-moe14-v768.pt data/duck_handwritten_test.txt
  python model/duck_judge.py model/build/duck-moe14-v768.pt data/duck_blind_test.txt --adaptive
  python model/duck_judge.py model/build/duck-moe14-v768.pt --chat
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from duck_dialogue import load_test_file, patterns  # noqa: E402
from duck_net import DuckConfig, DuckNet  # noqa: E402
from duck_persona import REACTIONS  # noqa: E402
from duck_tokenizer import BOS, DOC, SPECIALS, USER, Tokenizer  # noqa: E402
from duck_train import generate  # noqa: E402

EYES = {"deadpan": "(-_-)", "skeptical": "(o_-)", "smug": "(-_u)", "alert": "(O_O)", "waiting": "(._.)"}
SCRIPTED_CHATS = [
    [
        "hey duck",
        "my motor controller randomly resets",
        "it only happens when the motor starts spinning",
        "probed 3.3V and it sags to 2.1V",
        "...oh the motor and MCU share the same LDO",
        "bye",
    ],
    [
        "my SPI display returns 0xFF every time",
        "CS is wired right and the clock is toggling",
        "I am pretty sure it should work",
        "wait CPOL and CPHA were mode 0 instead of mode 3",
        "thanks duck",
    ],
    [
        "my Verilog works in Verilator but fails on the iCE40",
        "I didn't change anything important",
        "wait I have a button input crossing clock domains with no synchronizer",
        "found it, adding a 2-FF sync",
        "bye",
    ],
    [
        "who are you and do you run in the cloud?",
        "UART is printing total garbage",
        "baud rate is 9600 on one side and 115200 on the other oh",
        "you are actually kind of smart",
    ],
    [
        "this is impossible, the ISR flag never updates in main",
        "tried everything for three hours",
        "I forgot volatile on the shared flag didn't I",
        "bye",
    ],
]


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cuda")
    cfg = DuckConfig(**ckpt["config"])
    net = DuckNet(cfg).cuda()
    net.load_state_dict(ckpt["state"])
    net.eval()
    tok = Tokenizer.load(f"{HERE}/build/duck_v{cfg.vocab}_tok.json")
    return net, tok, cfg


def run_test(net, tok, test_rel, adaptive=False):
    name = os.path.basename(test_rel)
    rows = load_test_file(name)
    pats = patterns()
    every = [p for ps in pats.values() for p in ps]
    prompts = [[BOS, USER] + tok.encode_user(text) + [DOC] for _, text in rows]
    replies = []
    tot_loops = 0.0
    for k in range(0, len(prompts), 32):
        batch, avg_l = generate(net, prompts[k:k + 32], adaptive=adaptive)
        replies.extend(batch)
        tot_loops += avg_l * len(batch)

    good = react_ok = proper_ok = 0
    groups = {"vague": [0, 0], "aha": [0, 0], "all": [0, 0]}
    misses = []
    for (intents, text), rep_ids in zip(rows, replies):
        rep = tok.decode(rep_ids)
        r_ok = bool(rep_ids) and rep_ids[0] < len(SPECIALS) and SPECIALS[rep_ids[0]].strip("<>") in intents
        p_ok = any(p.match(rep) for p in every)
        ok = any(p.match(rep) for i in intents for p in pats[i])
        good += ok; react_ok += r_ok; proper_ok += p_ok
        groups["all"][1] += 1; groups["all"][0] += ok
        if any(i.startswith("vague_") for i in intents):
            groups["vague"][1] += 1; groups["vague"][0] += ok
        if "aha_found_it" in intents:
            groups["aha"][1] += 1; groups["aha"][0] += ok
        if not ok:
            misses.append((intents, text, rep))

    mode = f"adaptive (avg {tot_loops / len(rows):.2f} loops)" if adaptive else f"full ({net.c.loops} loops)"
    print(f"== {name} [{mode}]: fits={good}/{len(rows)} ({100 * good / len(rows):.1f}%), "
          f"react={react_ok}/{len(rows)} ({100 * react_ok / len(rows):.1f}%), "
          f"proper={proper_ok}/{len(rows)} ({100 * proper_ok / len(rows):.1f}%)")
    for g in ("vague", "aha"):
        if groups[g][1]:
            print(f"   {g}: {groups[g][0]}/{groups[g][1]} ({100 * groups[g][0] / groups[g][1]:.1f}%)")
    for intents, text, rep in misses:
        print(f"   X [{','.join(intents)}] {text!r} -> {rep!r}")


def run_chats(net, tok, adaptive=True):
    for ci, turns in enumerate(SCRIPTED_CHATS, 1):
        print(f"\n--- Chat {ci} ---")
        hist = [BOS]
        for msg in turns:
            hist = hist + [USER] + tok.encode_user(msg) + [DOC]
            out_batch, avg_l = generate(net, [hist[-180:]], adaptive=adaptive)
            rids = out_batch[0]
            mood = REACTIONS.get(SPECIALS[rids[0]].strip("<>"), "deadpan") if rids and rids[0] < len(SPECIALS) else "deadpan"
            text = tok.decode(rids)
            print(f"  > {msg}")
            print(f"  {EYES[mood]} {text}   [{avg_l:.1f} loops]")
            hist = hist + rids + [BOS]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("test", nargs="?", help="e.g. data/duck_handwritten_test.txt")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--chat", action="store_true")
    a = p.parse_args()
    net, tok, _ = load_model(a.ckpt)
    if a.test:
        run_test(net, tok, a.test, adaptive=a.adaptive)
    if a.chat:
        run_chats(net, tok, adaptive=a.adaptive)


if __name__ == "__main__":
    main()
