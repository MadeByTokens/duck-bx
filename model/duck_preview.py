"""Interactive Python preview of Duck BX (zero-wait TF-IDF + persona prototype).

Use this to test whether the senior-engineer rubber duck personality is sharp
and funny on real bugs BEFORE investing in full Looped-MoE training & RTL.

  python3 model/duck_preview.py         # interactive chat
  python3 model/duck_preview.py --demo  # non-interactive sample debugging session
"""
import argparse
import collections
import json
import math
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from duck_persona import INTENTS, KEYED_INTENTS  # noqa: E402

EYES = {
    "deadpan":  "(-_-)",
    "skeptical": "(o_-)",
    "smug":     "(-_u)",
    "alert":    "(O_O)",
    "waiting":  "(._.)",
}
VAGUE_PATTERNS = [
    ("vague_randomly", re.compile(r"\b(randomly|intermittently|sometimes|occasionally|sporadic\w*)\b", re.I)),
    ("vague_should", re.compile(r"\b(should|supposed to|ought to)\b", re.I)),
    ("vague_impossible", re.compile(r"\b(impossible|can'?t happen|physically impossible|makes no sense)\b", re.I)),
]
DEMO_CHAT = [
    "hey duck",
    "my motor controller randomly resets",
    "it only happens when the motor starts spinning",
    "i probed the 3.3V rail and it dips to 2.1V",
    "...oh, the motor and MCU share the same LDO",
    "bye",
]


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _feats(text):
    t = _norm(text)
    padded = f" {t} "
    cnt = collections.Counter()
    for w in t.split():
        cnt[f"W:{w}"] += 1.0
    for n in (3, 4):
        for i in range(max(0, len(padded) - n + 1)):
            cnt[f"C:{padded[i:i + n]}"] += 0.6
    return cnt


class DuckPreview:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.used = set()
        self.questions = 0
        self.bugs_found = 0
        self._fit()

    def _fit(self):
        rows = [json.loads(l) for l in open(f"{HERE}/data/duck_users.jsonl")]
        self.labels = sorted(INTENTS)
        l2i = {l: i for i, l in enumerate(self.labels)}
        df = collections.Counter()
        raw_feats = []
        for r in rows:
            f = _feats(r["text"])
            raw_feats.append((f, l2i[r["intent"]], r.get("key")))
            for k in f:
                df[k] += 1
        n = len(rows)
        self.idf = {k: math.log((n + 1) / (c + 1)) + 1.0 for k, c in df.items() if c >= 2}
        self.cents = [collections.defaultdict(float) for _ in self.labels]
        self.keywords = set()
        for f, ci, key in raw_feats:
            if key:
                self.keywords.add(key.lower())
            sq = 0.0
            vf = {}
            for k, v in f.items():
                w = self.idf.get(k)
                if w is not None:
                    val = v * w
                    vf[k] = val
                    sq += val * val
            inv = 1.0 / math.sqrt(sq) if sq > 0 else 0.0
            for k, val in vf.items():
                self.cents[ci][k] += val * inv
        for c in self.cents:
            sq = sum(v * v for v in c.values())
            inv = 1.0 / math.sqrt(sq) if sq > 0 else 0.0
            for k in list(c):
                c[k] *= inv

    def classify(self, text):
        # Always challenge vague words first, matching Duck BX behavior.
        for intent, pat in VAGUE_PATTERNS:
            m = pat.search(text)
            if m:
                return intent, m.group(0)
        f = _feats(text)
        vf = {k: v * self.idf[k] for k, v in f.items() if k in self.idf}
        sq = sum(v * v for v in vf.values())
        if sq == 0:
            return "confused_lost", None
        best_i = max(range(len(self.labels)), key=lambda ci: sum(v * self.cents[ci].get(k, 0.0) for k, v in vf.items()))
        intent = self.labels[best_i]
        key = None
        if intent in KEYED_INTENTS:
            words = re.findall(r"[A-Za-z0-9_./]+", text)
            for w in words:
                if w.lower() in self.keywords:
                    key = w
                    break
            if not key and words:
                key = max(words, key=len)
        return intent, key

    def reply(self, text):
        if not text.strip():
            return "waiting", "Go on.", "silence_nudge"
        intent, key = self.classify(text)
        if intent == "aha_found_it":
            self.bugs_found += 1
        elif intent not in ("greeting", "bye", "thanks", "compliment"):
            self.questions += 1
        if intent == "bye":
            line = f"{self.questions} questions asked. {self.bugs_found} bug{'s' if self.bugs_found != 1 else ''} found. By you. That's one bread."
            return "smug", line, intent
        _, mood, _, reps = INTENTS[intent]
        ok = reps if key else ([r for r in reps if "{K}" not in r] or reps)
        fresh = [r for r in ok if r not in self.used] or ok
        tpl = self.rng.choice(fresh)
        self.used.add(tpl)
        out = tpl.replace("{K}", key) if (key and "{K}" in tpl) else tpl
        return mood, out, intent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="run a sample 6-turn debugging transcript")
    a = p.parse_args()
    duck = DuckPreview(seed=7)
    if a.demo:
        print("DUCK BX PREVIEW (--demo)\n")
        for line in DEMO_CHAT:
            print(f"> {line}")
            mood, rep, intent = duck.reply(line)
            print(f"{EYES[mood]}  {rep}   [{intent}]\n")
        return
    print("DUCK BX PREVIEW. Ctrl-D to leave.\n")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        mood, rep, intent = duck.reply(text)
        print(f"{EYES[mood]}  {rep}\n")
        if intent == "bye":
            break


if __name__ == "__main__":
    main()
