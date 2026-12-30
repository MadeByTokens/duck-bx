"""Mixed-case BPE tokenizer (greedy longest match) for Duck BX.

Greedy longest match needs no merge table, so it runs identically on the
TinyFPGA BX by scanning the fixed 16-byte VOCAB_BASE flash table (length byte
followed by up to 15 ASCII bytes per token).
"""
import collections
import json
import re

from duck_persona import REACTIONS

BOS, USER, DOC = 0, 1, 2
SPECIALS = ["<bos>", "<user>", "<doc>"] + [f"<{r}>" for r in REACTIONS]
DUCK_CHARS = " ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.,?!'\"-:;/()_+=<>"
DUCK_CHAR_SET = set(DUCK_CHARS)
MAX_PIECE_LEN = 15  # fits in 16-byte VOCAB_BASE slot: [len, ascii_0..ascii_14]


def clean_duck_text(text):
    """Keep printable ASCII in DUCK_CHARS, preserve case, collapse spaces."""
    kept = "".join(c for c in text if c in DUCK_CHAR_SET)
    return re.sub(r" +", " ", kept).strip()


class Tokenizer:
    def __init__(self, pieces):
        self.pieces = list(pieces)
        self.index = {p: i for i, p in enumerate(self.pieces) if i >= len(SPECIALS)}
        self.longest = min(MAX_PIECE_LEN, max(map(len, self.index))) if self.index else 1

    @classmethod
    def train(cls, texts, size=768):
        """Learn BPE pieces over mixed-case text, capping piece length at MAX_PIECE_LEN."""
        words = collections.Counter()
        for t in texts:
            cleaned = clean_duck_text(t)
            if not cleaned:
                continue
            for w in cleaned.split(" "):
                if w:
                    words[" " + w] += 1
        seqs = {w: list(w) for w in words}
        pieces = list(SPECIALS) + list(DUCK_CHARS)
        piece_set = set(pieces)
        skipped = set()

        while len(pieces) < size:
            pairs = collections.Counter()
            for w, s in seqs.items():
                freq = words[w]
                for p in zip(s, s[1:]):
                    if p not in skipped and len(p[0]) + len(p[1]) <= MAX_PIECE_LEN:
                        pairs[p] += freq
            if not pairs:
                break
            (a, b), _ = pairs.most_common(1)[0]
            merged = a + b
            if merged in piece_set:
                skipped.add((a, b))
                continue
            pieces.append(merged)
            piece_set.add(merged)
            for w, s in seqs.items():
                i, out = 0, []
                while i < len(s):
                    if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                seqs[w] = out
        return cls(pieces)

    def encode_reply(self, reply):
        """A reply is formatted as '<reaction>Text...'."""
        if not reply.startswith("<") or ">" not in reply:
            raise ValueError(f"Reply missing <reaction> prefix: {reply!r}")
        reaction, text = reply.split(">", 1)
        return [SPECIALS.index(reaction + ">")] + self.encode(text)

    def encode_user(self, text):
        """Canonical lowercase encoding for user input (matches rx | 0x20 on FPGA)."""
        return self.encode(text.lower())

    def encode(self, text):
        """Greedy longest-match encoding matching the FPGA VOCAB_BASE scanner."""
        cleaned = clean_duck_text(text)
        if not cleaned:
            return []
        text = " " + cleaned
        out, i = [], 0
        n_text = len(text)
        while i < n_text:
            for n in range(min(self.longest, n_text - i), 0, -1):
                t = self.index.get(text[i:i + n])
                if t is not None:
                    out.append(t)
                    i += n
                    break
            else:
                raise ValueError(f"Unencodable char {text[i]!r} in {text!r}")
        return out

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids if len(SPECIALS) <= i < len(self.pieces)).strip()

    def export_vocab_table(self):
        """Fixed 16-byte slot per token: [len, ascii_0..ascii_14] padded with 0x00."""
        buf = bytearray()
        for i, p in enumerate(self.pieces):
            if i < len(SPECIALS):
                raw = b""
            else:
                raw = p.encode("ascii")
            assert len(raw) <= MAX_PIECE_LEN, f"Piece {i} too long: {p!r}"
            buf.append(len(raw))
            buf.extend(raw.ljust(MAX_PIECE_LEN, b"\x00"))
        return bytes(buf)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.pieces, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f))
