"""Integer-only Duck BX Looped-MoE: the bit-exact reference the FPGA must match.

Architecture: duck-moe14-v768
  d=128, kv=64 (4 heads x 16), ff=512, vocab=768, ctx=192, experts=14, loops=4
  Prelude (1 dense block) -> Looped Core (shared attn + Top-1 MoE FFN + x0>>1 injection)
  -> Coda (1 dense block) -> Out head + copy pointer -> optional 1-row halt gate

Number formats:
  residual x, x0: int16, unit 1/256, saturating [-32768, 32767]
  activations h, embeddings: int8, unit 1/32, [-127, 127]
  q, k, v: int4, unit 1/4, [-7, 7]
  attention scores: unit 1/32
  logits, router scores, halt score: unit 1/64
"""
import numpy as np
import torch

from duck_net import DuckConfig
from duck_tokenizer import BOS, DOC, USER, Tokenizer

# ---- Fixed hardware dimensions & 4 KB-aligned flash map (0x50000 - 0x100000)
D, KV, HEADS, HD, FF, VOCAB, CTX, HISTORY, EXPERTS, LOOPS = 128, 64, 4, 16, 512, 768, 192, 2, 14, 4

DATA_BASE = 0x50000
VOCAB_BASE = 0x50000        # 768 * 16 B = 0x3000 -> ends 0x53000
EMBED_BASE = 0x53000        # 768 * 128 B = 0x18000 -> ends 0x6B000
STREAM_BASE = 0x6B000       # shared KV + Prelude dense block (< 0x78000)
LOOP_PARAM_BASE = 0x78000   # 4 * 0x400 = 0x1000 -> ends 0x79000
LOOP_PARAM_STRIDE = 0x400
CORE_MAT_BASE = 0x79000     # core_attn (q/o) + core_router + core_halt (< 0x7A800)
UI_BASE = 0x7A800           # NUL-terminated ASCII UI strings for duck_terminal (< 0x7B000)
CODA_BASE = 0x7B000         # Coda dense block + copy + out (< 0x8C000)
EXPERT_BASE = 0x8C000       # 14 * 0x8010 = 0x700E0 -> ends 0xFC0E0 (< 0x100000)
EXPERT_STRIDE = 0x8010
FLASH_END = 0x100000

UI_STRINGS = [
    (0x000, b"(-_-) \x00"),
    (0x008, b"(o_-) \x00"),
    (0x010, b"(-_u) \x00"),
    (0x018, b"(O_O) \x00"),
    (0x020, b"(._.) \x00"),
    (0x028, b"Duck BX. Senior listener, unpaid.\r\n> \x00"),
    (0x050, b"> \x00"),
    (0x054, b"\r\n> \x00"),
    (0x05A, b"^C\r\n> \x00"),
    (0x062, b"\b \b\x00"),
    (0x068, b"[memory cleared]\r\n> \x00"),
    (0x080, b"[4 loops fixed]\r\n> \x00"),
    (0x098, b"[adaptive depth]\r\n> \x00"),
    (0x0B0, b"[noise 0]\r\n> \x00"),
    (0x0C0, b"[noise 1]\r\n> \x00"),
    (0x0D0, b"[noise 2]\r\n> \x00"),
    (0x0E0, b"[bootloader]\r\n\x00"),
    (0x0F0, b"\r\n\x00"),
    (0x0F4, b"\r\n(._.) Go on.\r\n> \x00"),
    (0x108, b"/reset /adapt /full /noise 0-2 /boot\r\n> \x00"),
    (0x138, b"\r\n[\x01\x02 question\x03 asked. \x04\x05 bug\x06 found. By you.]\r\n> \x00"),
]

# round(511 * exp(-i / 32)), and round(32 * sqrt(128) * 2^10 / sqrt(i + 0.5)) for i in [64, 256)
EXP = np.round(511 * np.exp(-np.arange(256) / 32)).astype(np.int64)
RSQRT = np.array(
    [0] * 64 + [int(round(32 * (D ** 0.5) * 1024 / np.sqrt(i + 0.5))) for i in range(64, 256)],
    dtype=np.int64,
)


def scale(g, bits=8):
    """Multiply by positive float g as (x * m + (1 << s >> 1)) >> s with `bits`-bit m."""
    g = float(g)
    assert g >= 0, f"Negative scale gain not supported: {g}"
    if g == 0:
        return 0, 0
    s = 0
    while g * (2 ** (s + 1)) < (2 ** bits) - 0.5 and s < 31:
        s += 1
    m = int(round(g * (2 ** s)))
    while m >= (2 ** bits) and s > 0:
        s -= 1
        m = int(round(g * (2 ** s)))
    assert 0 <= m < (2 ** bits), f"Scale overflow for g={g}: m={m}, s={s}"
    return m, s


def mul(x, ms):
    """Rounded (x * m) >> s."""
    m, s = ms
    if s == 0:
        return x * m
    return (x * m + (1 << (s - 1))) >> s


def _pack_weights(w):
    code = (np.asarray(w, dtype=np.int64).flatten() & 3).reshape(-1, 4)
    return (code @ np.array([64, 16, 4, 1], dtype=np.int64)).astype(np.uint8).tobytes()


def _unpack_weights(buf, off, shape):
    n = int(np.prod(shape))
    assert n % 4 == 0
    raw = np.frombuffer(buf, dtype=np.uint8, count=n // 4, offset=off)
    codes = np.empty((len(raw), 4), dtype=np.int64)
    codes[:, 0] = (raw >> 6) & 3
    codes[:, 1] = (raw >> 4) & 3
    codes[:, 2] = (raw >> 2) & 3
    codes[:, 3] = raw & 3
    vals = np.where(codes == 3, -1, codes).reshape(shape)
    return vals, off + n // 4


def _pack_i16(arr):
    out = bytearray()
    for x in np.asarray(arr, dtype=np.int64).flatten().tolist():
        x = max(-32768, min(32767, int(x)))
        out.append((x >> 8) & 0xFF)
        out.append(x & 0xFF)
    return bytes(out)


def _unpack_i16(buf, off, shape):
    n = int(np.prod(shape))
    raw = np.frombuffer(buf, dtype=">i2", count=n, offset=off).astype(np.int64).reshape(shape)
    return raw.copy(), off + 2 * n


class DuckFixed:
    def __init__(self, path=None):
        self.c = DuckConfig()
        self.vocab_pieces = None
        self.lfsr = 0xACE1
        self.reset()
        if path is not None:
            self._load_checkpoint(path)

    def _load_checkpoint(self, path):
        saved = torch.load(path, map_location="cpu")
        self.c = c = DuckConfig(**saved["config"])
        assert (c.d, c.kv, c.heads, c.ff, c.vocab, c.ctx, c.history, c.experts, c.loops) == (
            D, KV, HEADS, FF, VOCAB, CTX, HISTORY, EXPERTS, LOOPS
        ), f"Unexpected config for duck_fixed: {c}"
        st = {k: v.double().numpy() for k, v in saved["state"].items()}

        def tern(name):
            w = st[name + ".weight"]
            sc = max(float(np.abs(w).mean()), 1e-6)
            return np.clip(np.round(w / sc), -1, 1).astype(np.int64), float(st[name + ".gain"])

        self.embed = np.clip(np.round(st["embed.weight"] * 32), -127, 127).astype(np.int64)
        kv = [tern("kv_now")] + [tern(f"kv_prev.{i}") for i in range(c.history)]
        self.kv_w = [w for w, _ in kv]
        self.kv_m = [int(round(g * 1024)) for _, g in kv]  # sum((w @ h) * m) >> 13
        assert all(0 <= m <= 255 for m in self.kv_m), f"kv_m overflow uint8: {self.kv_m}"

        def load_dense(prefix):
            q, o = tern(f"{prefix}.attn.q"), tern(f"{prefix}.attn.o")
            up, down = tern(f"{prefix}.ffn.up"), tern(f"{prefix}.ffn.down")
            return dict(
                q=q[0], qs=scale(q[1] / 8),
                o=o[0], os=scale(o[1] * 8),
                up=up[0], us=scale(up[1]),
                down=down[0], ds=scale(down[1] * 8),
                bias=np.clip(np.round(st[f"{prefix}.bias"] * 256), -32768, 32767).astype(np.int64),
                temp=np.clip(np.round(st[f"{prefix}.temp"] * 256), 0, 255).astype(np.int64),
            )

        self.prelude = load_dense("prelude")
        self.coda = load_dense("coda")

        cq_w, cq_g = tern("core_attn.q")
        co_w, co_g = tern("core_attn.o")
        self.core_q, self.core_qs = cq_w, scale(cq_g / 8)
        self.core_o, self.core_os = co_w, scale(co_g * 8)
        self.core_bias = np.clip(np.round(st["core_bias"] * 256), -32768, 32767).astype(np.int64)
        self.core_temp = np.clip(np.round(st["core_temp"] * 256), 0, 255).astype(np.int64)

        rw, rg = tern("core_ffn.router")
        self.router_w, self.router_s = rw, scale(rg * 2)  # unit 1/64
        self.router_bias = np.clip(np.round(st["core_ffn.router_bias"] * 64), -32768, 32767).astype(np.int64)

        self.experts = []
        for e in range(EXPERTS):
            up = tern(f"core_ffn.experts.{e}.up")
            down = tern(f"core_ffn.experts.{e}.down")
            self.experts.append(dict(up=up[0], us=scale(up[1]), down=down[0], ds=scale(down[1] * 8)))

        hw, hg = tern("halt_w")
        self.halt_w, self.halt_s = hw, scale(hg * 2)  # unit 1/64
        self.halt_b = int(np.clip(np.round(float(st["halt_b"].item()) * 64), -32768, 32767))

        out_w, out_g = tern("out")
        cp_w, cp_g = tern("copy")
        self.out_w, self.out_s = out_w, scale(out_g * 2)
        self.copy_w, self.copy_s = cp_w, scale(cp_g / 8)
        self.copy_temp = scale(float(st["copy_temp"]) * 4)
        self.copy_bias = int(np.clip(np.round(float(st["copy_bias"]) * 64), -32768, 32767))
        self.match = np.clip(np.round(st["copy_match"] * 64), -32768, 32767).astype(np.int64)

    def reset(self):
        self.n = 0
        self.k = np.zeros((CTX, KV), np.int64)
        self.v = np.zeros((CTX, KV), np.int64)
        self.ids = np.full(CTX, -1)
        self.typed = np.zeros(CTX, bool)
        self.prev = [np.zeros(D, np.int64), np.zeros(D, np.int64)]
        self.turn_start = 0
        self.typing = False
        self.last_loops = LOOPS
        self.last_experts = []
        self.rw = [0, 0, 0, 0]

    @staticmethod
    def norm(x):
        """RMSNorm to unit 1/32: x * 32 * sqrt(128 / sum(x^2))."""
        x = np.clip(x, -32768, 32767)
        s = int((x * x).sum())
        if s == 0:
            return np.zeros_like(x)
        e = max(0, (s.bit_length() - 7) // 2)  # s ~ m * 4^e with m in [64, 256)
        r = int(RSQRT[s >> (2 * e)])
        return np.clip(mul(x, (r, 10 + e)), -127, 127)

    def _attn(self, x, k, v, count, dist, bias_a, temp, q_w, q_s, o_w, o_s):
        h = self.norm(x + bias_a)
        q = np.clip(mul(q_w @ h, q_s), -7, 7)
        a = np.empty(KV, np.int64)
        for hd in range(HEADS):
            sl = slice(HD * hd, HD * hd + HD)
            m = (self.n - self.turn_start + 1) if hd >= 2 else count
            m = min(m, count)
            s = mul(k[:m, sl] @ q[sl], (int(temp[hd]), 7)) - dist[:m] * (0, 1, 0, 8)[hd]
            w = EXP[np.minimum(s.max() - s, 255)]
            num, den = w @ v[:m, sl], int(w.sum())
            a[sl] = np.sign(num) * ((np.abs(num) * 8 + den // 2) // den)
        return np.clip(x + mul(o_w @ a, o_s), -32768, 32767)

    def _ffn(self, x, bias_f, up_w, up_s, down_w, down_s):
        h = self.norm(x + bias_f)
        f = np.clip(mul(up_w @ h, up_s), 0, 127)
        return np.clip(x + mul(down_w @ f, down_s), -32768, 32767)

    def _dense(self, x, blk, k, v, count, dist):
        x = self._attn(x, k, v, count, dist, blk["bias"][0], blk["temp"], blk["q"], blk["qs"], blk["o"], blk["os"])
        return self._ffn(x, blk["bias"][1], blk["up"], blk["us"], blk["down"], blk["ds"])

    def step(self, token, think=True, adaptive=False, allow_halt=True):
        """Feed one token; if think=True returns (tokens, scores) in hardware order."""
        n = self.n
        slot = n % CTX
        if token == USER:
            self.turn_start, self.typing = n, True
        if token == DOC:
            self.typing = False
        self.ids[slot], self.typed[slot] = token, self.typing

        x = self.embed[token] * 8
        e = self.norm(x)
        acc = sum((w @ h) * m for w, h, m in zip(self.kv_w, [e, *self.prev], self.kv_m))
        kv = np.clip((acc + (1 << 12)) >> 13, -7, 7)
        self.prev = [e, self.prev[0]]
        self.k[slot], self.v[slot] = kv[:KV], kv[KV:]
        if not think:
            self.n += 1
            self.last_loops = 0
            self.last_experts = []
            return None

        count = min(n + 1, CTX)
        dist = np.arange(count)
        at = (n - dist) % CTX
        k, v = self.k[at], self.v[at]

        # Prelude
        x = self._dense(x, self.prelude, k, v, count, dist)
        x0 = x.copy()

        # Looped Core with Top-1 MoE FFN and optional early exit
        experts_used = []
        loops_used = LOOPS
        for r in range(LOOPS):
            if r >= 1:
                x = np.clip(x + (x0 >> 1), -32768, 32767)
            x = self._attn(
                x, k, v, count, dist,
                self.core_bias[r, 0], self.core_temp[r],
                self.core_q, self.core_qs, self.core_o, self.core_os,
            )
            h_f = self.norm(x + self.core_bias[r, 1])
            r_scores = mul(self.router_w @ h_f, self.router_s) + self.router_bias[r]
            eid = int(r_scores.argmax())
            experts_used.append(eid)
            ex = self.experts[eid]
            f = np.clip(mul(ex["up"] @ h_f, ex["us"]), 0, 127)
            x = np.clip(x + mul(ex["down"] @ f, ex["ds"]), -32768, 32767)
            if adaptive and allow_halt and r < LOOPS - 1:
                h_score = int(mul(self.halt_w @ self.norm(x), self.halt_s)[0]) + self.halt_b
                if h_score > 0:
                    loops_used = r + 1
                    break

        self.last_loops = loops_used
        self.last_experts = experts_used

        # Coda + Out + Copy pointer
        x = self._dense(x, self.coda, k, v, count, dist)
        h = self.norm(x)
        logits = mul(self.out_w @ h, self.out_s)
        cq = np.clip(mul(self.copy_w @ h, self.copy_s), -7, 7)
        s = mul(k @ cq, self.copy_temp) + self.copy_bias - dist
        run = np.ones(count, bool)
        for j in range(3):
            now = self.ids[(n - j) % CTX] if n >= j else -1
            before = np.where(dist + j + 1 < count, self.ids[(n - dist - j - 1) % CTX], -2)
            run &= before == now
            s = s + run * self.match[j]
        ok = self.typed[at][::-1]  # oldest first
        self.n += 1
        return (
            np.concatenate([self.ids[at][::-1][ok], np.arange(len(logits))]),
            np.concatenate([s[::-1][ok], logits]),
        )

    def pick(self, candidates, jitter, no_repeat=False):
        """First best candidate, after adding LFSR noise and optional anti-repetition penalty."""
        tokens, scores = candidates
        if not jitter:
            return int(tokens[scores.argmax()])
        n_copy = len(tokens) - VOCAB
        best, choice = -10 ** 9, 0
        for idx, (t, s) in enumerate(zip(tokens.tolist(), scores.tolist())):
            n = ((self.lfsr & 127) * jitter) >> 7
            if no_repeat:
                n <<= 2
            s += n
            self.lfsr = (self.lfsr >> 1) ^ (0xB400 if self.lfsr & 1 else 0)
            if no_repeat and idx >= n_copy and t != 0 and t in self.rw:
                s -= 1024
            if s > best:
                best, choice = s, t
        if no_repeat:
            self.rw = [choice, *self.rw[:3]]
        return choice

    def generate(self, prompt, limit=40, jitter=0, adaptive=False):
        self.reset()
        for t in prompt[:-1]:
            self.step(t, think=False)
        candidates = self.step(prompt[-1], think=True, adaptive=adaptive, allow_halt=False)
        return self.reply(candidates, limit=limit, jitter=jitter, adaptive=adaptive)

    def reply(self, candidates, limit=40, jitter=0, adaptive=False):
        """Generate reply tokens; jitter is forced to 0 on token 0 (reaction)."""
        out = []
        loops = []
        experts = []
        while len(out) < limit:
            said = len(out)
            t = self.pick(candidates, 0 if said == 0 else jitter, no_repeat=(said == 1 and jitter != 0))
            loops.append(self.last_loops)
            experts.append(list(self.last_experts))
            if t == BOS:
                break
            out.append(t)
            # Reaction (0) and first reply token (1) always run full depth
            candidates = self.step(t, think=True, adaptive=adaptive, allow_halt=(len(out) >= 2))
        self.last_reply_loops = loops
        self.last_reply_experts = experts
        return out

    # ---- Flash image pack & byte-exact unpack
    def export_image(self, tok: Tokenizer) -> bytes:
        """Build complete userdata image mapped to 0x50000..0xFC0E0 (< 0x100000)."""
        assert len(tok.pieces) == VOCAB, f"Expected {VOCAB} vocab pieces, got {len(tok.pieces)}"
        img = bytearray(b"\xff" * (FLASH_END - DATA_BASE))

        def place(abs_addr, data, next_base):
            rel = abs_addr - DATA_BASE
            assert rel >= 0 and abs_addr + len(data) <= next_base, (
                f"Region overflow at 0x{abs_addr:06x}: len={len(data)} end=0x{abs_addr + len(data):06x} > 0x{next_base:06x}"
            )
            img[rel:rel + len(data)] = data

        # 1. VOCAB_BASE
        vocab_bytes = tok.export_vocab_table()
        place(VOCAB_BASE, vocab_bytes, EMBED_BASE)

        # 2. EMBED_BASE
        emb = np.asarray(self.embed, dtype=np.int8).tobytes()
        place(EMBED_BASE, emb, STREAM_BASE)

        def pack_dense(blk):
            buf = bytearray()
            buf += _pack_i16(blk["bias"][0])
            buf += bytes(blk["qs"])
            buf += _pack_weights(blk["q"])
            buf += bytes(int(x) & 255 for x in blk["temp"])
            buf += bytes(blk["os"])
            buf += _pack_weights(blk["o"])
            buf += _pack_i16(blk["bias"][1])
            buf += bytes(blk["us"])
            buf += _pack_weights(blk["up"])
            buf += bytes(blk["ds"])
            buf += _pack_weights(blk["down"])
            return bytes(buf)

        # 3. STREAM_BASE: shared KV + Prelude
        stream = bytearray()
        stream += bytes([*self.kv_m, 0])
        stream += _pack_weights(np.stack(self.kv_w, 1))
        stream += pack_dense(self.prelude)
        place(STREAM_BASE, bytes(stream), LOOP_PARAM_BASE)

        # 4. LOOP_PARAM_BASE: 4 slots x 0x400
        for r in range(LOOPS):
            lp = bytearray()
            lp += _pack_i16(self.core_bias[r, 0])
            lp += bytes(int(x) & 255 for x in self.core_temp[r])
            lp += _pack_i16(self.core_bias[r, 1])
            lp += _pack_i16(self.router_bias[r])
            assert len(lp) <= LOOP_PARAM_STRIDE
            place(LOOP_PARAM_BASE + r * LOOP_PARAM_STRIDE, bytes(lp), LOOP_PARAM_BASE + (r + 1) * LOOP_PARAM_STRIDE)

        # 5. CORE_MAT_BASE: core_attn (q/o) + core_router + core_halt
        cm = bytearray()
        cm += bytes(self.core_qs) + _pack_weights(self.core_q)
        cm += bytes(self.core_os) + _pack_weights(self.core_o)
        cm += bytes(self.router_s) + _pack_weights(self.router_w)
        cm += bytes(self.halt_s) + _pack_weights(self.halt_w) + _pack_i16([self.halt_b])
        place(CORE_MAT_BASE, bytes(cm), UI_BASE)

        # 5b. UI_BASE: NUL-terminated standalone terminal UI strings
        ui_buf = bytearray(0x200)
        prev_end = 0
        for off, raw in UI_STRINGS:
            assert off >= prev_end, f"UI string overlap at 0x{off:03x} (prev end 0x{prev_end:03x})"
            assert off + len(raw) <= len(ui_buf), f"UI string overflow at 0x{off:03x}"
            ui_buf[off:off + len(raw)] = raw
            prev_end = off + len(raw)
        place(UI_BASE, bytes(ui_buf), CODA_BASE)

        # 6. CODA_BASE: Coda dense + copy + out
        cd = bytearray()
        cd += pack_dense(self.coda)
        cd += bytes(self.copy_s) + _pack_weights(self.copy_w)
        cd += bytes(self.copy_temp) + _pack_i16([self.copy_bias, *self.match])
        cd += bytes(self.out_s) + _pack_weights(self.out_w)
        place(CODA_BASE, bytes(cd), EXPERT_BASE)

        # 7. EXPERT_BASE: 14 x 0x8010
        for e in range(EXPERTS):
            ex = self.experts[e]
            eb = bytearray()
            eb += bytes(ex["us"]) + _pack_weights(ex["up"])
            eb += bytes(ex["ds"]) + _pack_weights(ex["down"])
            assert len(eb) <= EXPERT_STRIDE
            eb_end = EXPERT_BASE + (e + 1) * EXPERT_STRIDE
            assert eb_end < FLASH_END, f"Expert {e} reaches 0x{eb_end:06x}"
            place(EXPERT_BASE + e * EXPERT_STRIDE, bytes(eb), eb_end)

        used_end = EXPERT_BASE + EXPERTS * EXPERT_STRIDE
        return bytes(img[:used_end - DATA_BASE])

    @classmethod
    def from_image(cls, blob: bytes):
        """Reconstruct DuckFixed purely from raw flash image bytes (exact hardware layout)."""
        obj = cls(path=None)

        def unpack_dense(off):
            bias0, off = _unpack_i16(blob, off, (D,))
            qs = (blob[off], blob[off + 1]); off += 2
            q, off = _unpack_weights(blob, off, (KV, D))
            temp = np.frombuffer(blob, dtype=np.uint8, count=HEADS, offset=off).astype(np.int64).copy(); off += HEADS
            os_ = (blob[off], blob[off + 1]); off += 2
            o, off = _unpack_weights(blob, off, (D, KV))
            bias1, off = _unpack_i16(blob, off, (D,))
            us = (blob[off], blob[off + 1]); off += 2
            up, off = _unpack_weights(blob, off, (FF, D))
            ds = (blob[off], blob[off + 1]); off += 2
            down, off = _unpack_weights(blob, off, (D, FF))
            return dict(
                q=q, qs=qs, o=o, os=os_, up=up, us=us, down=down, ds=ds,
                bias=np.stack([bias0, bias1], 0), temp=temp,
            ), off

        # 1. VOCAB_BASE
        v_off = VOCAB_BASE - DATA_BASE
        pieces = []
        for i in range(VOCAB):
            slot = blob[v_off + i * 16:v_off + (i + 1) * 16]
            ln = slot[0]
            pieces.append(slot[1:1 + ln].decode("ascii"))
        obj.vocab_pieces = pieces

        # 2. EMBED_BASE
        e_off = EMBED_BASE - DATA_BASE
        obj.embed = np.frombuffer(blob, dtype=np.int8, count=VOCAB * D, offset=e_off).astype(np.int64).reshape(VOCAB, D).copy()

        # 3. STREAM_BASE
        off = STREAM_BASE - DATA_BASE
        obj.kv_m = [int(blob[off]), int(blob[off + 1]), int(blob[off + 2])]; off += 4
        kv_stack, off = _unpack_weights(blob, off, (2 * KV, 1 + HISTORY, D))
        obj.kv_w = [kv_stack[:, j, :].copy() for j in range(1 + HISTORY)]
        obj.prelude, off = unpack_dense(off)

        # 4. LOOP_PARAM_BASE
        cb = np.zeros((LOOPS, 2, D), dtype=np.int64)
        ct = np.zeros((LOOPS, HEADS), dtype=np.int64)
        rb = np.zeros((LOOPS, EXPERTS), dtype=np.int64)
        for r in range(LOOPS):
            loff = LOOP_PARAM_BASE - DATA_BASE + r * LOOP_PARAM_STRIDE
            cb[r, 0], loff = _unpack_i16(blob, loff, (D,))
            ct[r] = np.frombuffer(blob, dtype=np.uint8, count=HEADS, offset=loff).astype(np.int64).copy(); loff += HEADS
            cb[r, 1], loff = _unpack_i16(blob, loff, (D,))
            rb[r], loff = _unpack_i16(blob, loff, (EXPERTS,))
        obj.core_bias, obj.core_temp, obj.router_bias = cb, ct, rb

        # 5. CORE_MAT_BASE
        off = CORE_MAT_BASE - DATA_BASE
        obj.core_qs = (blob[off], blob[off + 1]); off += 2
        obj.core_q, off = _unpack_weights(blob, off, (KV, D))
        obj.core_os = (blob[off], blob[off + 1]); off += 2
        obj.core_o, off = _unpack_weights(blob, off, (D, KV))
        obj.router_s = (blob[off], blob[off + 1]); off += 2
        obj.router_w, off = _unpack_weights(blob, off, (EXPERTS, D))
        obj.halt_s = (blob[off], blob[off + 1]); off += 2
        obj.halt_w, off = _unpack_weights(blob, off, (1, D))
        hb, off = _unpack_i16(blob, off, (1,))
        obj.halt_b = int(hb[0])

        # 6. CODA_BASE
        off = CODA_BASE - DATA_BASE
        obj.coda, off = unpack_dense(off)
        obj.copy_s = (blob[off], blob[off + 1]); off += 2
        obj.copy_w, off = _unpack_weights(blob, off, (KV, D))
        obj.copy_temp = (blob[off], blob[off + 1]); off += 2
        cm, off = _unpack_i16(blob, off, (4,))
        obj.copy_bias, obj.match = int(cm[0]), cm[1:].copy()
        obj.out_s = (blob[off], blob[off + 1]); off += 2
        obj.out_w, off = _unpack_weights(blob, off, (VOCAB, D))

        # 7. EXPERT_BASE
        obj.experts = []
        for e in range(EXPERTS):
            eoff = EXPERT_BASE - DATA_BASE + e * EXPERT_STRIDE
            us = (blob[eoff], blob[eoff + 1]); eoff += 2
            up, eoff = _unpack_weights(blob, eoff, (FF, D))
            ds = (blob[eoff], blob[eoff + 1]); eoff += 2
            down, eoff = _unpack_weights(blob, eoff, (D, FF))
            obj.experts.append(dict(up=up, us=us, down=down, ds=ds))

        obj.reset()
        return obj
