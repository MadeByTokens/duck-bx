"""Train, distill halt gate, and score Duck BX Looped-MoE candidates.

Examples:
  python model/duck_train.py prepare --vocab 768
  python model/duck_train.py duck-moe14-v768 --steps 300 --amp
  python model/duck_train.py duck-moe14-v768 --steps 8000 --amp
"""
import argparse
import json
import multiprocessing
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from duck_dialogue import Generator, load_test_file, patterns  # noqa: E402
from duck_net import DuckConfig, DuckNet  # noqa: E402
from duck_persona import INTENTS  # noqa: E402
from duck_tokenizer import BOS, DOC, SPECIALS, USER, Tokenizer  # noqa: E402

OUT = os.path.join(HERE, "build")
CANDIDATES = {
    "duck-moe14-v768": dict(vocab=768, experts=14, loops=4),
    "duck-moe13-v1024": dict(vocab=1024, experts=13, loops=4),
    "duck-moe8-v768": dict(vocab=768, experts=8, loops=4),
    "duck-dense-v768": dict(vocab=768, experts=1, loops=4, non_looped=True),
}
SEQ = 224
REACTION_WEIGHT = 20
COPY_WEIGHT = 3


def encode_dialogue(tok, turns):
    ids, mask = [BOS], [0]
    for user, reply, _, key in turns:
        u = [USER] + tok.encode_user(user) + [DOC]
        r = tok.encode_reply(reply) + [BOS]
        ids += u + r
        w = [REACTION_WEIGHT] + [1] * (len(r) - 1)
        k = tok.encode(key.lower()) if key else []
        if k:
            for i in range(1, len(r) - len(k) + 1):
                if r[i:i + len(k)] == k:
                    w[i:i + len(k) + 1] = [COPY_WEIGHT] * (len(k) + 1)
        mask += [0] * len(u) + w
    return ids, mask


def _make_data_part(args):
    tokens, seed, tok_path = args
    tok = Tokenizer.load(tok_path)
    g = Generator(seed)
    ids, mask = [], []
    while len(ids) < tokens:
        i, m = encode_dialogue(tok, g.dialogue())
        ids += i
        mask += m
    n = len(ids) // SEQ * SEQ
    return (
        torch.tensor(ids[:n], dtype=torch.int16).view(-1, SEQ).numpy(),
        torch.tensor(mask[:n], dtype=torch.uint8).view(-1, SEQ).numpy(),
    )


def prepare(vocab, total_tokens=18_000_000, keep_tok=False):
    os.makedirs(OUT, exist_ok=True)
    tok_path = f"{OUT}/duck_v{vocab}_tok.json"
    data_path = f"{OUT}/duck_v{vocab}_data.pt"
    if keep_tok and os.path.exists(tok_path):
        tok = Tokenizer.load(tok_path)
        print(f"Reusing {tok_path}: vocab={len(tok.pieces)}, longest={tok.longest}", flush=True)
    else:
        g = Generator(1)
        corpus = (
            [t[0].lower() for _ in range(4000) for t in g.dialogue()]
            + [r for v in INTENTS.values() for r in v[3] * 20]
        )
        tok = Tokenizer.train(corpus, size=vocab)
        tok.save(tok_path)
        vt = tok.export_vocab_table()
        print(f"Saved {tok_path}: vocab={len(tok.pieces)}, table={len(vt)} B, longest={tok.longest}", flush=True)

    n_workers = 6
    per_worker = total_tokens // n_workers
    with multiprocessing.Pool(n_workers) as pool:
        parts = pool.map(_make_data_part, [(per_worker, 100 + i, tok_path) for i in range(n_workers)])
    ids = torch.cat([torch.from_numpy(p[0]) for p in parts])
    mask = torch.cat([torch.from_numpy(p[1]) for p in parts])
    torch.save((ids, mask), data_path)
    print(f"Saved {data_path}: shape={tuple(ids.shape)} ({ids.numel() / 1e6:.2f}M tokens)", flush=True)


@torch.no_grad()
def generate(net, prompts, limit=40, adaptive=False, halt_thresh=0.0):
    dev = next(net.parameters()).device
    n = torch.tensor([len(p) for p in prompts], device=dev)
    ids = torch.zeros(len(prompts), int(n.max()) + limit, dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p)
    done = torch.zeros(len(prompts), dtype=torch.bool, device=dev)
    row = torch.arange(len(prompts), device=dev)
    start = n.clone()
    total_loops = 0
    total_toks = 0
    for step in range(limit):
        cur_max = int(n.max())
        sub = ids[:, :cur_max]
        if adaptive:
            # Reaction (step 0) and first reply token (step 1) always get full depth
            force_full = torch.full((len(prompts),), step <= 1, dtype=torch.bool, device=dev)
            # Gather causal window ending at n-1 per item
            if (n == cur_max).all():
                logits, loops = net.forward_last_adaptive(sub, force_full_mask=force_full, halt_thresh=halt_thresh)
            else:
                logits = torch.empty((len(prompts), net.c.vocab), device=dev)
                loops = torch.empty((len(prompts),), dtype=torch.long, device=dev)
                for idx in range(len(prompts)):
                    if done[idx]:
                        logits[idx] = 0
                        loops[idx] = 0
                        continue
                    lg, lp = net.forward_last_adaptive(
                        ids[idx:idx + 1, :int(n[idx])],
                        force_full_mask=force_full[idx:idx + 1],
                        halt_thresh=halt_thresh,
                    )
                    logits[idx] = lg[0]
                    loops[idx] = lp[0]
            active = ~done
            total_loops += int(loops[active].sum().item())
            total_toks += int(active.sum().item())
            t = logits.argmax(-1)
        else:
            logits = net(sub)
            t = logits[row, n - 1].argmax(-1)
        done |= t == BOS
        ids[row, n] = torch.where(done, 0, t)
        n = n + (~done).long()
        if done.all():
            break
    out = [ids[i, start[i]:n[i]].tolist() for i in range(len(prompts))]
    avg_loops = total_loops / max(total_toks, 1) if adaptive else float(net.c.loops)
    return out, avg_loops


@torch.no_grad()
def expert_stats(net, ids, batches=20, batch_size=48):
    if net.c.non_looped or net.c.experts <= 1:
        return dict(active=1, min_pct=100.0, max_pct=100.0, hist=[100.0])
    counts = torch.zeros(net.c.experts, dtype=torch.float64, device=ids.device)
    for _ in range(batches):
        i = torch.randint(len(ids), (batch_size,), device=ids.device)
        with torch.autocast("cuda", torch.float16):
            _, _, _, top1_all = net(ids[i].long(), return_stats=True)
        for top1 in top1_all:
            counts += torch.bincount(top1.reshape(-1), minlength=net.c.experts).double()
    pct = (100.0 * counts / counts.sum().clamp(min=1)).cpu().tolist()
    return dict(
        active=sum(p > 0.5 for p in pct),
        min_pct=round(min(pct), 2),
        max_pct=round(max(pct), 2),
        hist=[round(p, 2) for p in pct],
    )


def distill_halt(net, tok, ids, mask, samples=120, batch_size=32):
    """Distill the 1-row ternary halt gate on the frozen backbone, then calibrate on held-out 5%."""
    if net.c.non_looped or net.c.loops <= 1:
        return dict(avg_loops=float(net.c.loops), saved_pct=0.0, thresh_shift=0.0)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    for p in [net.halt_w.weight, net.halt_w.gain, net.halt_b]:
        p.requires_grad_(True)

    opt = torch.optim.Adam([net.halt_w.weight, net.halt_w.gain, net.halt_b], lr=5e-3)
    xs, ys = [], []
    with torch.no_grad():
        for _ in range(samples):
            idx = torch.randint(len(ids), (batch_size,), device=ids.device)
            x = ids[idx, :-1].long()
            m = mask[idx, 1:]
            reply_pos = m > 0
            if not reply_pos.any():
                continue
            with torch.autocast("cuda", torch.float16):
                logits_full, hiddens, ctx = net(x, return_hidden=True)
            ids_, k, v, keys, blocked, penalty, dist, typed = ctx
            full_pred = logits_full.argmax(-1)
            is_react = m == REACTION_WEIGHT
            is_first_word = torch.zeros_like(is_react)
            is_first_word[:, 1:] = is_react[:, :-1]
            must_full = is_react | is_first_word
            for r in range(net.c.loops - 1):
                with torch.autocast("cuda", torch.float16):
                    lr_ = net._head(hiddens[r], ids_, k, v, keys, blocked, penalty, dist, typed)
                top2 = lr_.topk(2, dim=-1).values
                margin = top2[..., 0] - top2[..., 1]
                agree = (lr_.argmax(-1) == full_pred) & (margin > 1.5) & (~must_full)
                sel_h = hiddens[r][reply_pos].float()
                sel_y = agree[reply_pos].float()
                xs.append(sel_h.cpu())
                ys.append(sel_y.cpu())

    X = torch.cat(xs)
    Y = torch.cat(ys)
    print(f"Halt distillation dataset: {len(X)} (pos, loop) samples, positive rate={100 * Y.mean().item():.1f}%", flush=True)

    net.train()
    n_tot = len(X)
    for _ in range(400):
        bi = torch.randint(n_tot, (min(2048, n_tot),))
        xb = X[bi].to(ids.device)
        yb = Y[bi].to(ids.device)
        pred = net.halt_score(xb)
        loss = F.binary_cross_entropy_with_logits(pred, yb)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # Calibrate halt_b directly on 50 held-out 5% prompts (NEVER handwritten or blind!)
    net.eval()
    g_val = Generator(77, test=True)
    pats = patterns()
    val_items = []
    for intent in g_val.all_intents:
        if len(val_items) >= 50:
            break
        t = g_val.single_turn({"used": set()}, intent)
        val_items.append(([BOS, USER] + tok.encode_user(t[0]) + [DOC], intent))
    val_prompts = [p for p, _ in val_items]
    val_intents = [i for _, i in val_items]
    full_out, _ = generate(net, val_prompts, adaptive=False)
    full_fits = sum(any(pat.match(tok.decode(r)) for pat in pats[i]) for r, i in zip(full_out, val_intents)) / len(val_items)

    best_shift = 3.0
    best_loops = float(net.c.loops)
    best_fits = full_fits
    for shift in (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        ad_out, avg_l = generate(net, val_prompts, adaptive=True, halt_thresh=shift)
        ad_fits = sum(any(pat.match(tok.decode(r)) for pat in pats[i]) for r, i in zip(ad_out, val_intents)) / len(val_items)
        if ad_fits >= full_fits - 0.015 and avg_l <= best_loops:
            best_shift, best_loops, best_fits = shift, avg_l, ad_fits
            break  # lowest shift that stays within 1.5% of full depth maximizes loop savings
    net.halt_b.data -= best_shift
    for p in net.parameters():
        p.requires_grad_(True)
    return dict(
        halt_pos_rate=round(100.0 * Y.mean().item(), 1),
        thresh_shift=best_shift,
        val_full_fits=round(100.0 * full_fits, 1),
        val_ad_fits=round(100.0 * best_fits, 1),
        val_avg_loops=round(best_loops, 2),
        est_saved_pct=round(100.0 * (net.c.loops - best_loops) / net.c.loops, 1),
    )


def score(net, tok, ids_gpu):
    """Score on held-out 5% splits + isolated handwritten set (NEVER blind test!)."""
    pats = patterns()
    every = [p for ps in pats.values() for p in ps]
    res, samples = {}, {}

    def run_eval(name, items, adaptive=False):
        prompts = [encode_dialogue(tok, before)[0] + [USER] + tok.encode_user(msg) + [DOC] for before, msg, _, _ in items]
        all_raw = []
        loops_sum = 0.0
        chunks = 0
        for k in range(0, len(prompts), 64):
            batch_out, avg_l = generate(net, prompts[k:k + 64], adaptive=adaptive)
            all_raw.extend(batch_out)
            loops_sum += avg_l * len(batch_out)
            chunks += len(batch_out)
        all_replies = [tok.decode(r) for r in all_raw]
        react_ok = [
            (bool(rids) and rids[0] < len(SPECIALS) and SPECIALS[rids[0]].strip("<>") in it[2])
            for it, rids in zip(items, all_raw)
        ]
        rows = list(zip(items, all_replies))
        fits = [any(p.match(r) for i in it[2] for p in pats[i]) for it, r in rows]
        proper = [any(p.match(r) for p in every) for _, r in rows]
        d = dict(
            n=len(rows),
            react=round(100 * sum(react_ok) / max(len(rows), 1), 1),
            fits=round(100 * sum(fits) / max(len(rows), 1), 1),
            proper=round(100 * sum(proper) / max(len(rows), 1), 1),
        )
        k_hits = []
        k_used = 0
        k_total = 0
        for (it, r), f in zip(rows, fits):
            if it[3] and f:
                k_total += 1
                used_k_tpl = any("{K}" in orig and re.match("^" + re.escape(orig).replace(r"\{K\}", "(?P<k>.+?)") + "$", r) for orig in INTENTS[it[2][0]][3])
                if used_k_tpl:
                    k_used += 1
                    k_hits.append(it[3].lower() in r.lower())
        if k_total:
            d["k_rate"] = round(100 * k_used / k_total, 1)
        if k_hits:
            d["copied_k"] = round(100 * sum(k_hits) / len(k_hits), 1)
        if adaptive:
            d["avg_loops"] = round(loops_sum / max(chunks, 1), 2)
        res[name] = d
        samples[name] = [(it[1], r) for it, r in rows]

    g = Generator(99, test=True)
    plain, keyed, vague, aha = [], [], [], []
    for intent, users in g.users.items():
        if not users:
            continue
        for _ in range(min(4, len(users))):
            st = {"used": set()}
            before = [g.single_turn(st, g.r.choice(g.all_intents)) for _ in range(g.r.randint(0, 1))]
            t = g.single_turn(st, intent)
            if intent.startswith("vague_"):
                vague.append((before, t[0], [intent], t[3]))
            elif intent == "aha_found_it":
                aha.append((before, t[0], [intent], t[3]))
            elif t[3]:
                keyed.append((before, t[0], [intent], t[3]))
            else:
                plain.append((before, t[0], [intent], None))

    run_eval("heldout_plain", plain)
    run_eval("heldout_keyed", keyed)
    run_eval("vague_traps", vague)
    if aha:
        run_eval("aha_credit", aha)
    hw = [([], text, intents, None) for intents, text in load_test_file("duck_handwritten_test.txt")]
    run_eval("handwritten_full", hw, adaptive=False)
    if not net.c.non_looped and net.c.loops > 1:
        run_eval("handwritten_adaptive", hw, adaptive=True)
    wild_path = os.path.join(HERE, "data", "duck_wild_test.txt")
    if os.path.exists(wild_path):
        wi = [([], text, intents, None) for intents, text in load_test_file("duck_wild_test.txt")]
        run_eval("wild_full", wi, adaptive=False)
        if not net.c.non_looped and net.c.loops > 1:
            run_eval("wild_adaptive", wi, adaptive=True)
    res["expert_usage"] = expert_stats(net, ids_gpu)
    return res, samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["prepare", *CANDIDATES])
    p.add_argument("--vocab", type=int, default=768)
    p.add_argument("--tokens", type=int, default=18_000_000)
    p.add_argument("--keep-tok", action="store_true")
    p.add_argument("--init", default=None, help="optional checkpoint .pt to fine-tune from")
    p.add_argument("--out-name", default=None, help="output checkpoint basename (defaults to name)")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    if a.name == "prepare":
        return prepare(a.vocab, a.tokens, keep_tok=a.keep_tok)

    torch.manual_seed(a.seed)
    cfg = DuckConfig(**CANDIDATES[a.name])
    fb = cfg.flash_bytes()
    print(f"Config {a.name}: flash={fb['total'] / 1024:.1f} KiB / {fb['limit'] / 1024:.1f} KiB (fits={fb['fits']})", flush=True)
    assert fb["fits"], f"Flash overflow: {fb}"

    tok = Tokenizer.load(f"{OUT}/duck_v{cfg.vocab}_tok.json")
    ids, mask = (t.cuda() for t in torch.load(f"{OUT}/duck_v{cfg.vocab}_data.pt"))
    net = DuckNet(cfg).cuda()
    if a.init:
        ck = torch.load(a.init, map_location="cuda")
        net.load_state_dict(ck["state"])
        print(f"Initialized weights from {a.init}", flush=True)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for step in range(a.steps):
        opt.zero_grad(set_to_none=True)
        loss_val = 0.0
        aux_val = 0.0
        logits_log = y_log = w_log = None
        for _ in range(a.accum):
            i = torch.randint(len(ids), (a.batch,), device="cuda")
            x, m = ids[i].long(), mask[i]
            w, y = m[:, 1:], x[:, 1:]
            with torch.autocast("cuda", torch.float16, enabled=a.amp):
                do_early = (not cfg.non_looped) and (step % 2 == 0)
                out = net(x[:, :-1], early_supervise=do_early)
                if cfg.non_looped:
                    logits_full = out
                    e_full = F.cross_entropy(logits_full.float().transpose(1, 2), y, reduction="none")
                    loss = (e_full * w).sum() / w.sum().clamp(min=1)
                    aux = torch.zeros((), device="cuda")
                elif do_early:
                    logits_full, logits_early, aux, z = out
                    e_full = F.cross_entropy(logits_full.float().transpose(1, 2), y, reduction="none")
                    e_early = F.cross_entropy(logits_early.float().transpose(1, 2), y, reduction="none")
                    l_full = (e_full * w).sum() / w.sum().clamp(min=1)
                    l_early = (e_early * w).sum() / w.sum().clamp(min=1)
                    loss = 0.80 * l_full + 0.20 * l_early + 0.02 * aux + 0.001 * z
                else:
                    logits_full, aux, z, _ = net(x[:, :-1], early_supervise=False, return_stats=True)
                    e_full = F.cross_entropy(logits_full.float().transpose(1, 2), y, reduction="none")
                    l_full = (e_full * w).sum() / w.sum().clamp(min=1)
                    loss = l_full + 0.02 * aux + 0.001 * z
            scaler.scale(loss / a.accum).backward()
            loss_val += loss.item() / a.accum
            aux_val += aux.item() / a.accum
            logits_log, y_log, w_log = logits_full, y, w

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            sched.step()

        if step % 500 == 0 or step == a.steps - 1:
            dt = time.time() - t0
            ms = 1000 * dt / (step + 1)
            vram = torch.cuda.max_memory_allocated() / (1024 * 1024)
            rm = w_log == REACTION_WEIGHT
            cm = w_log == COPY_WEIGHT
            hit = (logits_log.argmax(-1) == y_log)[rm].float().mean().item() if rm.any() else 0.0
            cpy = (logits_log.argmax(-1) == y_log)[cm].float().mean().item() if cm.any() else 0.0
            est = expert_stats(net, ids, batches=4, batch_size=32) if not cfg.non_looped else dict(min_pct=100, max_pct=100)
            print(
                f"{a.name} step {step:5d}/{a.steps} loss {loss_val:.3f} aux {aux_val:.2f} "
                f"react {100 * hit:4.0f}% copy {100 * cpy:4.0f}% "
                f"exp[{est['min_pct']:.1f}-{est['max_pct']:.1f}%] "
                f"{ms:.0f}ms/step {vram:.0f}MB {dt:.0f}s",
                flush=True,
            )

    halt_info = distill_halt(net, tok, ids, mask) if a.steps >= 500 else dict(skipped=True)
    print("Halt distillation:", halt_info, flush=True)

    net.eval()
    res, samples = score(net, tok, ids)
    save_name = a.out_name or a.name
    res = dict(name=save_name, steps=a.steps, loss=round(loss_val, 4), flash=fb, halt=halt_info, **res)
    pt_path = f"{OUT}/{save_name}.pt"
    js_path = f"{OUT}/{save_name}.json"
    torch.save(dict(config=vars(cfg), state=net.state_dict()), pt_path)
    with open(js_path, "w") as f:
        json.dump(dict(res, samples=samples), f, indent=1)
    print(f"Saved {pt_path} and {js_path}", flush=True)
    for k, v in res.items():
        if k == "flash":
            continue
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    main()
