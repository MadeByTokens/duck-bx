"""Hardware-shaped Recurrent-Depth Sparse-MoE Looped Transformer for Duck BX.

Target: Lattice iCE40LP8K (32/32 BRAM, ~80% LUTs, ~96% of 704 KB user flash)
  - d=128, kv=64 (4 heads x 16), ff=512, ctx=192
  - Prelude (1 dense block) -> Looped Core (shared attn + Top-1 MoE FFN, x0 input injection)
    -> Coda (1 dense block) -> Out head + copy pointer
  - Distilled 1-row ternary halt gate for adaptive early exit (reactions always run full depth)
  - Ternary weights {-1, 0, +1} with one learned gain per matrix
"""
import dataclasses

import torch
import torch.nn as nn
import torch.nn.functional as F

from duck_tokenizer import DOC, USER


@dataclasses.dataclass
class DuckConfig:
    d: int = 128
    kv: int = 64
    heads: int = 4
    ff: int = 512
    vocab: int = 768
    ctx: int = 192
    history: int = 2
    experts: int = 14
    loops: int = 4
    dropout: float = 0.15
    non_looped: bool = False

    def flash_bytes(self):
        """Estimate flash usage inside the 704 KiB userdata area (0x50000-0x100000)."""
        vocab_table = self.vocab * 16
        embed = self.vocab * self.d
        shared_kv = ((1 + self.history) * 2 * self.kv * self.d) // 4
        copy_q = (self.kv * self.d) // 4
        out_head = (self.vocab * self.d) // 4
        dense_block = (2 * self.d * self.kv + 2 * self.d * self.ff) // 4
        if self.non_looped:
            blocks = dense_block * (2 + self.loops)
            core_meta = 0
            experts_bytes = 0
        else:
            blocks = dense_block * 2  # prelude + coda
            core_attn = (2 * self.d * self.kv) // 4
            core_router = (self.d * self.experts) // 4
            core_halt = self.d // 4
            core_meta = core_attn + core_router + core_halt + 4096  # biases/gains/scales headroom
            experts_bytes = self.experts * 0x8010  # 32 KB weights + 16 B header per expert
        total = vocab_table + embed + shared_kv + copy_q + out_head + blocks + core_meta + experts_bytes
        return dict(
            vocab_table=vocab_table,
            embed=embed,
            shared=shared_kv + copy_q + out_head,
            blocks=blocks,
            core_meta=core_meta,
            experts=experts_bytes,
            total=total,
            limit=0xB0000,
            fits=total < 0xB0000,
        )


def ste(x, q):
    return x + (q - x).detach()


def quant(x, step, limit):
    x = torch.clamp(x, -limit * step, limit * step)
    return ste(x, torch.round(x / step) * step)


class Ternary(nn.Module):
    """Weights {-1, 0, +1} times one learned gain per matrix."""

    def __init__(self, i, o, gain=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(o, i))
        self.gain = nn.Parameter(torch.tensor(gain * (i ** -0.5)))

    def forward(self, x):
        w = self.weight
        scale = w.abs().mean().detach().clamp(min=1e-6)
        wq = ste(w / scale, torch.clamp(torch.round(w / scale), -1, 1))
        return F.linear(x, wq.to(x.dtype)) * self.gain.to(x.dtype)


def norm(x):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)
    return quant(y, 1 / 32, 127).to(x.dtype)


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.q = Ternary(c.d, c.kv)
        self.o = Ternary(c.kv, c.d, 0.5)


class FFNBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.up = Ternary(c.d, c.ff)
        self.down = Ternary(c.ff, c.d, 0.5)

    def forward(self, h, dropout=0.0, training=False):
        f = quant(F.relu(self.up(h)), 1 / 32, 127)
        y = self.down(f)
        return F.dropout(y, dropout, training) if (training and dropout > 0) else y


class DenseBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn = AttnBlock(c)
        self.ffn = FFNBlock(c)
        self.bias = nn.Parameter(torch.zeros(2, c.d))
        self.temp = nn.Parameter(torch.full((c.heads,), 0.5))


class MoEFFN(nn.Module):
    """Top-1 sparse MoE FFN with unit forward gate (argmax only on FPGA)."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.router = Ternary(c.d, c.experts)
        self.router_bias = nn.Parameter(torch.zeros(c.loops, c.experts))
        self.experts = nn.ModuleList(FFNBlock(c) for _ in range(c.experts))

    def forward(self, h, loop_idx):
        c = self.c
        b, t, d = h.shape
        r_logits = self.router(h).float() + self.router_bias[loop_idx].float()
        probs = F.softmax(r_logits, dim=-1)
        top1 = r_logits.argmax(dim=-1)
        top1_p = probs.gather(-1, top1.unsqueeze(-1))
        # Forward value is identically 1.0 -> FPGA needs only argmax(router(h)), no softmax!
        gate = (1.0 + (top1_p - top1_p.detach())).to(h.dtype)

        # Load-balancing auxiliary loss (Switch) + router z-loss
        f_tok = F.one_hot(top1, c.experts).float().mean(dim=(0, 1))
        p_mean = probs.mean(dim=(0, 1))
        aux_loss = c.experts * (f_tok * p_mean).sum()
        z_loss = r_logits.logsumexp(-1).pow(2).mean()

        flat_h = h.reshape(-1, d)
        flat_top1 = top1.reshape(-1)
        order = flat_top1.argsort()
        counts = torch.bincount(flat_top1, minlength=c.experts).tolist()
        chunks = flat_h.index_select(0, order).split(counts)
        out_chunks = []
        for e, ch in enumerate(chunks):
            if ch.shape[0] == 0:
                continue
            out_chunks.append(self.experts[e](ch, c.dropout, self.training))
        ys = torch.cat(out_chunks, dim=0)
        flat_out = torch.empty_like(flat_h)
        flat_out.index_copy_(0, order, ys.to(flat_out.dtype))

        out = flat_out.view(b, t, d) * gate
        return out, aux_loss, z_loss, top1


class DuckNet(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab, c.d)
        self.kv_now = Ternary(c.d, 2 * c.kv)
        self.kv_prev = nn.ModuleList(Ternary(c.d, 2 * c.kv) for _ in range(c.history))

        self.prelude = DenseBlock(c)
        if c.non_looped:
            self.extra_blocks = nn.ModuleList(DenseBlock(c) for _ in range(c.loops))
        else:
            self.core_attn = AttnBlock(c)
            self.core_ffn = MoEFFN(c)
            self.core_bias = nn.Parameter(torch.zeros(c.loops, 2, c.d))
            self.core_temp = nn.Parameter(torch.full((c.loops, c.heads), 0.5))
        self.coda = DenseBlock(c)

        self.out = Ternary(c.d, c.vocab, 1.0)
        self.copy = Ternary(c.d, c.kv)
        self.copy_temp = nn.Parameter(torch.tensor(0.5))
        self.copy_bias = nn.Parameter(torch.tensor(-4.0))
        self.copy_match = nn.Parameter(torch.tensor([2.0, 2.0, 2.0]))

        # Distilled 1-row ternary halt gate (frozen during backbone training)
        self.halt_w = Ternary(c.d, 1)
        self.halt_b = nn.Parameter(torch.zeros(1))

        self.register_buffer("local", torch.tensor([False, False, True, True]))
        self.register_buffer("slope", torch.tensor([0.0, 1 / 32, 0.0, 1 / 4]))

    def split(self, x):
        b, t, _ = x.shape
        return quant(x, 1 / 4, 7).view(b, t, self.c.heads, -1).transpose(1, 2)

    def _prep_context(self, ids):
        c = self.c
        b, t = ids.shape
        x = quant(self.embed(ids), 1 / 32, 127)
        x = F.dropout(x, c.dropout, self.training)
        pos = torch.arange(t, device=ids.device)
        dist = pos[:, None] - pos[None, :]
        blocked = (dist < 0) | (dist >= c.ctx)
        turn = (ids == USER).cumsum(-1)
        other = turn[:, None, :, None] != turn[:, None, None, :]
        blocked = blocked | (other & self.local[:, None, None])
        penalty = dist * self.slope[:, None, None]
        typed = turn > (ids == DOC).cumsum(-1)

        e = norm(x)
        kv = self.kv_now(e)
        for n, m in enumerate(self.kv_prev, 1):
            kv = kv + m(F.pad(e, (0, 0, n, 0))[:, :t])
        k, v = map(self.split, kv.chunk(2, -1))
        keys = k.transpose(1, 2).reshape(b, t, -1)
        return x, k, v, keys, blocked, penalty, dist, typed

    def _attn(self, x, k, v, bias_a, temp, attn_block, blocked, penalty):
        b, t, _ = x.shape
        h = norm(x + bias_a.to(x.dtype))
        q = self.split(attn_block.q(h))
        s = (q @ k.transpose(-1, -2)).float() * temp.float()[:, None, None] - penalty.float()
        a = s.masked_fill(blocked, float("-inf")).softmax(-1).to(v.dtype)
        av = (a @ v).transpose(1, 2).reshape(b, t, -1)
        return x + attn_block.o(quant(av, 1 / 32, 127))

    def _dense_block(self, x, blk, k, v, blocked, penalty):
        x = self._attn(x, k, v, blk.bias[0], blk.temp, blk.attn, blocked, penalty)
        h = norm(x + blk.bias[1].to(x.dtype))
        return x + blk.ffn(h, self.c.dropout, self.training)

    def _head(self, x, ids, k, v, keys, blocked, penalty, dist, typed):
        c = self.c
        b, t = ids.shape
        x = self._dense_block(x, self.coda, k, v, blocked, penalty)
        h = norm(x)
        logits = self.out(h).float()

        cq = quant(self.copy(h), 1 / 4, 7)
        s = (cq @ keys.transpose(-1, -2)).float() * self.copy_temp.float() + self.copy_bias.float() - dist.float() / 64.0
        run = torch.ones((1, t, t), dtype=torch.bool, device=ids.device)
        for n in range(3):
            now = F.pad(ids, (n, 0), value=-1)[:, :t]
            before = F.pad(ids, (n + 1, 0), value=-2)[:, :t]
            run = run & (now[:, :, None] == before[:, None, :])
            s = s + run.float() * self.copy_match[n].float()
        s = s.masked_fill((dist < 0) | (dist >= c.ctx) | ~typed[:, None, :], -1e4)
        top = s.amax(-1, keepdim=True).detach()
        votes = torch.zeros(b, t, c.vocab, device=ids.device, dtype=torch.float32).scatter_add(
            2, ids[:, None, :].expand(b, t, t), (s - top).exp()
        )
        return torch.logaddexp(logits, (votes + 1e-9).log() + top)

    def halt_score(self, x):
        return (self.halt_w(norm(x)).float() + self.halt_b.float()).squeeze(-1)

    def forward(self, ids, n_loops=None, early_supervise=False, return_hidden=False, return_stats=False):
        c = self.c
        r_max = n_loops if n_loops is not None else c.loops
        x, k, v, keys, blocked, penalty, dist, typed = self._prep_context(ids)
        x = self._dense_block(x, self.prelude, k, v, blocked, penalty)
        x0 = x

        aux_total = torch.zeros((), device=ids.device, dtype=torch.float32)
        z_total = torch.zeros((), device=ids.device, dtype=torch.float32)
        hiddens = []
        top1_all = []

        if c.non_looped:
            for r in range(r_max):
                x = self._dense_block(x, self.extra_blocks[r], k, v, blocked, penalty)
                hiddens.append(x)
        else:
            for r in range(r_max):
                if r >= 1:
                    x = x + 0.5 * x0  # exact FPGA right-shift x0 >>> 1
                x = self._attn(x, k, v, self.core_bias[r, 0], self.core_temp[r], self.core_attn, blocked, penalty)
                h = norm(x + self.core_bias[r, 1].to(x.dtype))
                ff_out, aux, z, top1 = self.core_ffn(h, r)
                x = x + ff_out
                aux_total = aux_total + aux
                z_total = z_total + z
                hiddens.append(x)
                if return_stats:
                    top1_all.append(top1)

        aux_mean = aux_total / max(r_max, 1)
        z_mean = z_total / max(r_max, 1)
        logits_full = self._head(hiddens[-1], ids, k, v, keys, blocked, penalty, dist, typed)

        if early_supervise and r_max > 1:
            r_early = int(torch.randint(0, r_max - 1, ()).item())
            logits_early = self._head(hiddens[r_early], ids, k, v, keys, blocked, penalty, dist, typed)
            return logits_full, logits_early, aux_mean, z_mean

        if return_hidden:
            ctx = (ids, k, v, keys, blocked, penalty, dist, typed)
            return logits_full, hiddens, ctx

        if return_stats:
            return logits_full, aux_mean, z_mean, top1_all

        return logits_full

    @torch.no_grad()
    def forward_last_adaptive(self, ids, force_full_mask=None, halt_thresh=0.0):
        """Run exact early-exit inference, returning (logits_last [B, V], loops_used [B])."""
        c = self.c
        b = ids.shape[0]
        logits_full, hiddens, ctx = self.forward(ids, return_hidden=True)
        if c.non_looped or c.loops <= 1:
            return logits_full[:, -1], torch.full((b,), c.loops, dtype=torch.long, device=ids.device)

        ids_, k, v, keys, blocked, penalty, dist, typed = ctx
        out_logits = logits_full[:, -1].clone()
        loops_used = torch.full((b,), c.loops, dtype=torch.long, device=ids.device)
        exited = torch.zeros(b, dtype=torch.bool, device=ids.device)
        if force_full_mask is not None:
            exited = exited | force_full_mask

        for r in range(c.loops - 1):
            hs = self.halt_score(hiddens[r][:, -1:])[:, 0]
            want = (~exited) & (hs > halt_thresh)
            if want.any():
                idx = want.nonzero(as_tuple=True)[0]
                sub_logits = self._head(
                    hiddens[r].index_select(0, idx),
                    ids_.index_select(0, idx),
                    k.index_select(0, idx),
                    v.index_select(0, idx),
                    keys.index_select(0, idx),
                    blocked, penalty, dist,
                    typed.index_select(0, idx),
                )
                out_logits[idx] = sub_logits[:, -1]
                loops_used[idx] = r + 1
                exited[idx] = True
            if exited.all():
                break
        return out_logits, loops_used
