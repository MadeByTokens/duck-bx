"""Builds Duck BX multi-turn debugging dialogues from duck_users.jsonl and duck_arcs.jsonl.

A turn is (user, reply, intent, key). Replies start with a <reaction> token.
`key` is exact text the reply copies/quotes back, or None.
"""
import json
import os
import random
import re
import zlib

from duck_persona import INTENTS, KEYED_INTENTS
from duck_tokenizer import clean_duck_text

HERE = os.path.dirname(os.path.abspath(__file__))

# Domain-neutral identifiers for copy-pointer augmentation (never swaps SPI into thermal bugs!)
NEUTRAL_IDS = [
    "u1", "u2", "u3", "u4", "u7", "r4", "r7", "r12", "c3", "c8", "c12",
    "ch0", "ch1", "ch2", "ch3", "dev0", "dev1", "dev2", "mod_a", "mod_b",
    "node1", "node2", "pin4", "pin7", "pin9", "reg0", "reg3", "reg7",
    "buf0", "buf1", "buf2", "sig_a", "sig_b", "stage1", "stage2",
    "task_a", "task_b", "slot0", "slot1", "line4", "line9", "rail_a", "rail_b",
    "bus_a", "bus_b", "chip_a", "chip_b", "blk0", "blk2", "port1", "port3",
    "sensor_a", "sensor_x", "board_a", "board_b", "module_a", "module_b",
    "unit_1", "unit_2", "bank0", "bank1", "lane0", "lane1", "val_a", "val_b",
    "id_a", "id_b", "cfg_a", "cfg_b", "flag_a", "flag_b", "ctx0", "ctx1",
]


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def bucket(text):
    """Stable 0-99 split: below 5 is kept out of training."""
    return zlib.crc32(norm(text).encode()) % 100


def load_words(path="/usr/share/dict/words"):
    try:
        with open(path) as f:
            words = sorted({
                w.strip() for w in f
                if w.strip().isascii() and w.strip().isalpha() and 4 <= len(w.strip()) <= 10
            })
        return words
    except OSError:
        return []


def load_test_file(name):
    """Load 'intent | message' lines from model/data/<name>."""
    out = []
    with open(f"{HERE}/data/{name}") as f:
        for line in f:
            line = line.strip()
            if "|" in line and not line.startswith("#"):
                intents, text = line.split("|", 1)
                out.append(([x.strip() for x in intents.split(",")], clean_duck_text(text)))
    return out


def _banned_norms():
    banned = set()
    for fname in ("duck_handwritten_test.txt", "duck_blind_test.txt", "duck_wild_test.txt"):
        path = f"{HERE}/data/{fname}"
        if os.path.exists(path):
            for _, t in load_test_file(fname):
                banned.add(norm(t))
    return banned


def _ood_words(test=False):
    """Build clean everyday OOD word pool excluding embedded/tech & held-out test words."""
    dict_words = load_words()
    if not dict_words:
        return []
    exclude = set()
    # Exclude words appearing in technical / domain rows or any held-out test set
    non_ood_intents = set(INTENTS) - {"confused_lost"}
    with open(f"{HERE}/data/duck_users.jsonl") as f:
        for line in f:
            d = json.loads(line)
            if d["intent"] in non_ood_intents:
                for w in norm(d["text"]).split():
                    exclude.add(w)
    for fname in ("duck_handwritten_test.txt", "duck_blind_test.txt", "duck_wild_test.txt"):
        path = f"{HERE}/data/{fname}"
        if os.path.exists(path):
            for _, t in load_test_file(fname):
                for w in norm(t).split():
                    exclude.add(w)
    # Also exclude very common function/greeting words
    exclude |= {
        "hello", "hey", "hi", "bye", "thanks", "thank", "good", "bad", "duck",
        "randomly", "should", "impossible", "sometimes", "always", "never",
        "yesterday", "changed", "nothing", "everything", "help", "stuck", "lost",
    }
    return [
        w.lower() for w in dict_words
        if 3 <= len(w) <= 10 and w.lower() not in exclude and (bucket(w) < 5) == test
    ]


def load_users(test=False):
    """intent -> [(text, key_or_None)]. Stable 5% held-out split; excludes test files."""
    banned = _banned_norms()
    users = {i: [] for i in INTENTS}
    with open(f"{HERE}/data/duck_users.jsonl") as f:
        for line in f:
            d = json.loads(line)
            intent = d["intent"]
            if intent not in users:
                continue
            text = clean_duck_text(d["text"]).lower()
            key = clean_duck_text(d.get("key", "")).lower() or None
            nt = norm(text)
            if not text or not nt:
                continue
            if not test and nt in banned:
                continue
            if intent in KEYED_INTENTS and key and key not in text:
                key = None
            if test == (bucket(text) < 5):
                users[intent].append((text, key))
    return users


def load_arcs(test=False):
    """List of multi-turn user-message arcs [[(user, intent, key_or_None), ...], ...].

    Replies are drawn from canonical duck_persona templates during generation so
    the output space stays tight and crisp (270 replies instead of 1,065).
    """
    banned = _banned_norms()
    arcs = []
    path = f"{HERE}/data/duck_arcs.jsonl"
    if not os.path.exists(path):
        return arcs
    with open(path) as f:
        for line in f:
            raw_turns = json.loads(line)
            if not raw_turns:
                continue
            first_user = clean_duck_text(raw_turns[0]["user"]).lower()
            if not test and any(norm(clean_duck_text(t["user"])) in banned for t in raw_turns):
                continue
            if test != (bucket(first_user) < 5):
                continue
            turns = []
            for t in raw_turns:
                u = clean_duck_text(t["user"]).lower()
                intent = t["intent"]
                key = clean_duck_text(t.get("key", "")).lower() or None
                if key and key not in u:
                    key = None
                turns.append((u, intent, key))
            arcs.append(turns)
    return arcs


TECH_INTENTS = [
    i for i in INTENTS
    if i not in {
        "greeting", "bye", "who_are_you", "how_it_works", "thanks", "compliment",
        "insult", "silence_nudge", "quack_banter", "my_name_is", "smalltalk_mood",
        "ask_duck_advice", "aha_found_it", "confused_lost", "what_changed_followup",
    }
]
PLAIN_BANTER = [
    "greeting", "who_are_you", "how_it_works", "thanks", "compliment", "insult",
    "silence_nudge", "quack_banter", "my_name_is", "smalltalk_mood", "ask_duck_advice",
]
ARC_FOLLOWUPS = [
    "what_changed_followup", "logs_error", "ask_duck_advice",
    "vague_randomly", "vague_should", "vague_impossible",
]


class Generator:
    def __init__(self, seed=0, test=False, arc_prob=0.35):
        self.r = random.Random(seed)
        self.test = test
        self.arc_prob = arc_prob
        self.users = load_users(test)
        self.arcs = load_arcs(test)
        self.all_intents = [i for i in INTENTS if self.users[i]]
        self.tech_intents = [i for i in TECH_INTENTS if self.users[i]]
        self.neutral_ids = [w.lower() for w in NEUTRAL_IDS if (bucket(w) < 5) == test]
        if not self.neutral_ids:
            self.neutral_ids = [w.lower() for w in NEUTRAL_IDS]
        self.ood_words = _ood_words(test)

    def messy(self, s, protected_key=None):
        """Realistic lowercase terminal messiness + light word dropout without corrupting key."""
        s = s.lower()
        if self.test:
            return s
        # Light word dropout (12%) on longer lines for multi-cue generalization
        if self.r.random() < 0.12:
            words = s.split()
            if len(words) >= 6:
                pk = set((protected_key or "").lower().split())
                cands = [idx for idx, w in enumerate(words) if re.sub(r"[^a-z0-9_]", "", w) not in pk]
                if cands:
                    words.pop(self.r.choice(cands))
                    s = " ".join(words)
        x = self.r.random()
        if x < 0.60:
            return s
        if x < 0.78:
            return re.sub(r"[.,!?]", "", s)
        if x < 0.90:
            return s.rstrip(".!?") + self.r.choice(["", ".", "?", "...", "??"])
        if x < 0.96 and len(s) > 8:
            lo = 1
            hi = len(s) - 2
            p_lo = p_hi = -1
            if protected_key:
                idx = s.find(protected_key.lower())
                if idx >= 0:
                    p_lo, p_hi = idx, idx + len(protected_key)
            for _ in range(5):
                i = self.r.randrange(lo, hi)
                if not (p_lo <= i <= p_hi):
                    return self.r.choice([
                        s[:i] + s[i + 1] + s[i] + s[i + 2:],
                        s[:i] + s[i + 1:],
                        s[:i] + s[i] + s[i:],
                    ])
            return s
        return self.r.choice(["uh ", "um ", "ok ", "so ", "hey ", "well "]) + s

    def pick_reply(self, st, intent, key):
        reps = INTENTS[intent][3]
        if key:
            ok = list(reps)
        else:
            ok = [x for x in reps if "{K}" not in x] or list(reps)
        fresh = [x for x in ok if x not in st["used"]] or ok
        tpl = self.r.choice(fresh)
        st["used"].add(tpl)
        if "{K}" in tpl:
            return f"<{intent}>" + tpl.replace("{K}", key or "that"), key
        return f"<{intent}>" + tpl, None

    def ood_confused_turn(self, st):
        w = self.r.choice(self.ood_words)
        w2 = self.r.choice(self.ood_words)
        tpl = self.r.choice([
            "{w}",
            "{w}?",
            "{w1} {w2}",
            "the {w}",
            "random {w}",
            "weird {w}",
        ])
        text = tpl.format(w=w, w1=w, w2=w2)
        reply, used_key = self.pick_reply(st, "confused_lost", w)
        return self.messy(text, protected_key=used_key), reply, "confused_lost", used_key

    def single_turn(self, st, intent):
        if intent == "confused_lost" and not self.test and self.ood_words and self.r.random() < 0.15:
            return self.ood_confused_turn(st)
        text, key = self.r.choice(self.users[intent])
        if not self.test and intent in self.tech_intents and self.r.random() < 0.12:
            tl = text.lower()
            skip_pfx = (
                "my ", "i ", "i'", "im ", "why ", "how ", "what ", "who ",
                "when ", "where ", "is ", "are ", "does ", "do ", "can ",
                "did ", "the ", "a ", "an ", "this ", "that ", "oh ", "wait ",
            )
            if tl.startswith("the "):
                cand = "my " + text[4:]
                if not key or key.lower() in cand.lower():
                    text = cand
            elif not tl.startswith(skip_pfx):
                text = "my " + text
        # Domain-neutral identifier swap (teaches unseen-word copying without cross-domain poison)
        can_swap = (
            intent in KEYED_INTENTS
            and not intent.startswith("vague_")
            and key is not None
            and len(key.split()) == 1
            and self.r.random() < (0.35 if self.test else 0.20)
        )
        if can_swap:
            pattern = re.compile(rf"\b{re.escape(key)}\b", re.IGNORECASE)
            if pattern.search(text) and self.neutral_ids:
                new_k = self.r.choice(self.neutral_ids)
                text = pattern.sub(new_k, text, count=1)
                key = new_k
        reply, used_key = self.pick_reply(st, intent, key)
        return self.messy(text, protected_key=used_key), reply, intent, used_key

    def dialogue(self, turns=None):
        st = {"used": set()}
        if self.arcs and self.r.random() < self.arc_prob:
            arc = self.r.choice(self.arcs)
            out = []
            if self.r.random() < 0.20 and self.users.get("greeting"):
                out.append(self.single_turn(st, "greeting"))
            for u, intent, key in arc:
                reply, used_key = self.pick_reply(st, intent, key)
                out.append((self.messy(u, protected_key=used_key), reply, intent, used_key))
            if self.r.random() < 0.25 and out[-1][2] != "bye" and self.users.get("bye"):
                out.append(self.single_turn(st, "bye"))
            return out

        n_turns = turns or self.r.randint(2, 7)
        seq = []
        for idx in range(n_turns):
            x = self.r.random()
            if idx == 0 and x < 0.10:
                intent = "greeting"
            elif idx == n_turns - 1 and x < 0.10:
                intent = "bye"
            else:
                y = self.r.random()
                if y < 0.03 and self.users.get("confused_lost"):
                    intent = "confused_lost"
                elif idx > 0 and y < 0.06 and self.users.get("aha_found_it"):
                    intent = "aha_found_it"
                elif idx > 0 and y < 0.16:
                    intent = self.r.choice([i for i in ARC_FOLLOWUPS if self.users.get(i)])
                elif y < 0.36:
                    intent = self.r.choice([i for i in PLAIN_BANTER if self.users.get(i)])
                else:
                    intent = self.r.choice(self.tech_intents or self.all_intents)
            seq.append(self.single_turn(st, intent))
        return seq


def patterns():
    """intent -> compiled regexes matching canonical replies in duck_persona.py."""
    def rx(s):
        return re.compile("^" + re.escape(s).replace(r"\{K\}", "(?P<k>.+?)") + "$")

    return {i: [rx(x) for x in v[3]] for i, v in INTENTS.items()}
