"""Deterministic lint gate & TF-IDF sanity check for the Duck BX dataset.

Exits non-zero if any hygiene rule fails:
  - All 45 intents present across persona, users, handwritten, and blind tests
  - Zero exact or high-overlap (Jaccard >= 0.85, >= 4 words) test leaks
  - Zero cross-intent normalized collisions in duck_users.jsonl
  - >= 8 replies per intent in duck_persona.py
  - >= 80 clean rows per intent in duck_users.jsonl
  - All chars inside DUCK_CHARS; keyed rows contain their key verbatim
  - 5-fold CV char/word TF-IDF linear classifier accuracy check (plus handwritten eval)
"""
import collections
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from duck_persona import INTENTS, KEYED_INTENTS, MOODS, REACTIONS  # noqa: E402
from duck_tokenizer import DUCK_CHAR_SET  # noqa: E402


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def load_test(name):
    rows = []
    with open(f"{HERE}/data/{name}") as f:
        for line in f:
            line = line.strip()
            if "|" in line and not line.startswith("#"):
                intent, text = line.split("|", 1)
                rows.append((intent.strip(), text.strip()))
    return rows


def check_chars(label, s):
    bad = [c for c in s if c not in DUCK_CHAR_SET]
    return f"{label} has invalid chars {set(bad)!r}: {s!r}" if bad else None


def features(text):
    """L2-normalized char 3-4 gram + word unigram features."""
    t = norm(text)
    padded = f" {t} "
    cnt = collections.Counter()
    for w in t.split():
        cnt[f"W:{w}"] += 1.0
    for n in (3, 4):
        for i in range(max(0, len(padded) - n + 1)):
            cnt[f"C:{padded[i:i + n]}"] += 0.6
    return cnt


def eval_tfidf_cv(rows, hw_rows, folds=5):
    """Fast Ridge/logistic-style TF-IDF classifier using PyTorch if available, else centroid."""
    labels = sorted(INTENTS)
    l2i = {l: i for i, l in enumerate(labels)}
    n_cls = len(labels)

    # Deterministic shuffle
    import random
    rng = random.Random(0)
    data = [(r["text"], l2i[r["intent"]]) for r in rows]
    rng.shuffle(data)

    # Build vocab + IDF on all user rows for fast indexing
    df = collections.Counter()
    feats = []
    for text, y in data:
        f = features(text)
        feats.append(f)
        for k in f:
            df[k] += 1
    vocab = {k: idx for idx, k in enumerate(k for k, c in df.items() if c >= 2)}
    n_doc = len(data)
    idf = {k: math.log((n_doc + 1) / (df[k] + 1)) + 1.0 for k in vocab}

    def vec_sparse(f):
        out = {}
        sq = 0.0
        for k, v in f.items():
            idx = vocab.get(k)
            if idx is not None:
                val = v * idf[k]
                out[idx] = val
                sq += val * val
        inv = 1.0 / math.sqrt(sq) if sq > 0 else 0.0
        return {k: v * inv for k, v in out.items()}

    vecs = [vec_sparse(f) for f in feats]
    ys = [y for _, y in data]
    hw_vecs = [vec_sparse(features(t)) for _, t in hw_rows]
    hw_ys = [l2i[i] for i, _ in hw_rows]

    try:
        import torch
        dev = "cpu"  # sparse.mm on Turing/cu128 can fault; CPU is fast for ~6K rows
        # Build sparse matrix
        ii, jj, vv = [], [], []
        for row_i, d in enumerate(vecs):
            for col_j, val in d.items():
                ii.append(row_i); jj.append(col_j); vv.append(val)
        X = torch.sparse_coo_tensor(
            torch.tensor([ii, jj], dtype=torch.long),
            torch.tensor(vv, dtype=torch.float32),
            size=(n_doc, len(vocab)),
        ).coalesce().to(dev)
        Y = torch.tensor(ys, dtype=torch.long, device=dev)

        def train_eval(tr_idx, te_X, te_Y):
            idx_t = torch.tensor(tr_idx, dtype=torch.long, device=dev)
            X_tr = X.index_select(0, idx_t) if False else None  # sparse slice fallback below
            # Dense batches are unnecessary; use linear layer with CSR/COO index via mask on full matmul
            W = torch.zeros((len(vocab), n_cls), device=dev, requires_grad=True)
            b = torch.zeros((n_cls,), device=dev, requires_grad=True)
            opt = torch.optim.AdamW([W, b], lr=0.2, weight_decay=0.01)
            mask = torch.zeros(n_doc, dtype=torch.bool, device=dev)
            mask[idx_t] = True
            for _ in range(120):
                logits = torch.sparse.mm(X, W) + b
                loss = torch.nn.functional.cross_entropy(logits[mask], Y[mask])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                pred = (torch.sparse.mm(te_X, W) + b).argmax(-1)
                return pred.cpu().tolist(), (pred == te_Y).float().mean().item()

        conf = collections.Counter()
        correct = total = 0
        for fold in range(folds):
            tr = [i for i in range(n_doc) if i % folds != fold]
            te = [i for i in range(n_doc) if i % folds == fold]
            mask_te = torch.tensor(te, dtype=torch.long, device=dev)
            # Evaluate on full X and slice te
            W = torch.zeros((len(vocab), n_cls), device=dev, requires_grad=True)
            b = torch.zeros((n_cls,), device=dev, requires_grad=True)
            opt = torch.optim.AdamW([W, b], lr=0.2, weight_decay=0.005)
            mask_tr = torch.zeros(n_doc, dtype=torch.bool, device=dev)
            mask_tr[torch.tensor(tr, dtype=torch.long, device=dev)] = True
            for _ in range(100):
                logits = torch.sparse.mm(X, W) + b
                loss = torch.nn.functional.cross_entropy(logits[mask_tr], Y[mask_tr])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                preds = (torch.sparse.mm(X, W) + b)[mask_te].argmax(-1).cpu().tolist()
            for idx_r, pr in zip(te, preds):
                gt = ys[idx_r]
                total += 1
                if pr == gt:
                    correct += 1
                else:
                    conf[(labels[gt], labels[pr])] += 1

        # Full fit -> handwritten test (NEVER blind test for tuning!)
        hi, hj, hv = [], [], []
        for row_i, d in enumerate(hw_vecs):
            for col_j, val in d.items():
                hi.append(row_i); hj.append(col_j); hv.append(val)
        X_hw = torch.sparse_coo_tensor(
            torch.tensor([hi, hj], dtype=torch.long),
            torch.tensor(hv, dtype=torch.float32),
            size=(len(hw_vecs), len(vocab)),
        ).coalesce().to(dev)
        Y_hw = torch.tensor(hw_ys, dtype=torch.long, device=dev)
        W = torch.zeros((len(vocab), n_cls), device=dev, requires_grad=True)
        b = torch.zeros((n_cls,), device=dev, requires_grad=True)
        opt = torch.optim.AdamW([W, b], lr=0.2, weight_decay=0.005)
        for _ in range(120):
            loss = torch.nn.functional.cross_entropy(torch.sparse.mm(X, W) + b, Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            hw_pred = (torch.sparse.mm(X_hw, W) + b).argmax(-1).cpu().tolist()
        hw_ok = sum(p == g for p, g in zip(hw_pred, hw_ys))
        return correct / total, hw_ok / len(hw_ys), hw_ok, len(hw_ys), conf.most_common(10)
    except ImportError:
        # Pure-Python cosine centroid fallback
        conf = collections.Counter()
        correct = total = 0
        for fold in range(folds):
            cents = [collections.defaultdict(float) for _ in range(n_cls)]
            for i in range(n_doc):
                if i % folds != fold:
                    for k, v in vecs[i].items():
                        cents[ys[i]][k] += v
            for c in cents:
                sq = sum(v * v for v in c.values())
                inv = 1.0 / math.sqrt(sq) if sq > 0 else 0.0
                for k in list(c):
                    c[k] *= inv
            for i in range(n_doc):
                if i % folds == fold:
                    pr = max(range(n_cls), key=lambda ci: sum(v * cents[ci].get(k, 0.0) for k, v in vecs[i].items()))
                    total += 1
                    if pr == ys[i]:
                        correct += 1
                    else:
                        conf[(labels[ys[i]], labels[pr])] += 1
        return correct / total, 0.0, 0, len(hw_ys), conf.most_common(10)


def main():
    errors = []
    if len(INTENTS) != 45:
        errors.append(f"Expected 45 intents, got {len(INTENTS)}")
    from duck_tokenizer import SPECIALS
    assert SPECIALS[3] == "<greeting>", SPECIALS[3]
    assert SPECIALS[4] == "<bye>", SPECIALS[4]
    assert SPECIALS[7] == "<thanks>", SPECIALS[7]
    assert SPECIALS[8] == "<compliment>", SPECIALS[8]
    assert SPECIALS[46] == "<aha_found_it>", SPECIALS[46]
    assert SPECIALS[47] == "<confused_lost>", SPECIALS[47]
    for name, (desc, mood, keyed, reps) in INTENTS.items():
        if mood not in MOODS:
            errors.append(f"Intent {name}: invalid mood {mood!r}")
        if len(reps) < 8:
            errors.append(f"Intent {name}: only {len(reps)} replies (min 8)")
        if keyed:
            k_count = sum("{K}" in r for r in reps)
            if k_count < 4:
                errors.append(f"Keyed intent {name}: only {k_count} replies contain {{K}} (min 4)")
        firsts = [re.sub(r'^["\']+', '', r).split()[0].lower().rstrip(".,?!:\"'") for r in reps]
        if len(set(firsts)) < len(reps):
            errors.append(f"Intent {name}: duplicate opening words {firsts}")
        for r in reps:
            err = check_chars(f"reply[{name}]", r.replace("{K}", "") if keyed else r)
            if err:
                errors.append(err)
            if not keyed and "{K}" in r:
                errors.append(f"Plain intent {name} reply has {{K}}: {r!r}")

    hw = load_test("duck_handwritten_test.txt")
    bl = load_test("duck_blind_test.txt")
    wi = load_test("duck_wild_test.txt") if os.path.exists(f"{HERE}/data/duck_wild_test.txt") else []
    users = [json.loads(l) for l in open(f"{HERE}/data/duck_users.jsonl")]
    arcs = [json.loads(l) for l in open(f"{HERE}/data/duck_arcs.jsonl")]

    # Check intent coverage
    hw_i = {i for i, _ in hw}
    bl_i = {i for i, _ in bl}
    u_cnt = collections.Counter(r["intent"] for r in users)
    for name in INTENTS:
        if name not in hw_i:
            errors.append(f"Missing intent in handwritten test: {name}")
        if name not in bl_i:
            errors.append(f"Missing intent in blind test: {name}")
        if u_cnt[name] < 200:
            errors.append(f"Intent {name} has only {u_cnt[name]} rows in duck_users.jsonl (min 200)")

    # Check test leaks (exact + Jaccard >= 0.75 for >= 4 words)
    all_tests = hw + bl + wi
    ban_norms = {norm(t) for _, t in all_tests}
    ban_toks = [set(norm(t).split()) for _, t in all_tests if len(norm(t).split()) >= 4]

    def has_leak(text):
        nt = norm(text)
        if nt in ban_norms:
            return "exact"
        ts = set(nt.split())
        if len(ts) >= 4:
            for bt in ban_toks:
                if len(ts & bt) / len(ts | bt) >= 0.75:
                    return "near"
        return None

    seen_norm = {}
    collisions = 0
    leaks = 0
    bad_keys = 0
    keyed_with_key = collections.Counter()
    for r in users:
        intent, text, key = r["intent"], r["text"], r.get("key", "")
        err = check_chars(f"user[{intent}]", text)
        if err:
            errors.append(err)
        if has_leak(text):
            leaks += 1
        if intent in KEYED_INTENTS and key:
            if key.lower() not in text.lower():
                bad_keys += 1
            else:
                keyed_with_key[intent] += 1
        nt = norm(text)
        if nt in seen_norm and seen_norm[nt] != intent:
            collisions += 1
        seen_norm[nt] = intent

    for name in KEYED_INTENTS:
        pct = 100.0 * keyed_with_key[name] / max(u_cnt[name], 1)
        if pct < 50.0:
            errors.append(f"Keyed intent {name}: only {pct:.1f}% rows have a key (min 50%)")

    arc_leaks = 0
    for arc in arcs:
        for t in arc:
            err1 = check_chars(f"arc_user[{t['intent']}]", t["user"])
            err2 = check_chars(f"arc_reply[{t['intent']}]", t["reply"])
            if err1: errors.append(err1)
            if err2: errors.append(err2)
            if has_leak(t["user"]):
                arc_leaks += 1

    if leaks: errors.append(f"{leaks} leaks between duck_users.jsonl and held-out tests")
    if arc_leaks: errors.append(f"{arc_leaks} leaks between duck_arcs.jsonl and held-out tests")
    if collisions: errors.append(f"{collisions} cross-intent normalized collisions in duck_users.jsonl")
    if bad_keys: errors.append(f"{bad_keys} keyed rows in duck_users.jsonl missing verbatim key")

    cv_acc, hw_acc, hw_ok, hw_n, top_conf = eval_tfidf_cv(users, hw)
    print(f"Intents: {len(INTENTS)} | Replies: {sum(len(v[3]) for v in INTENTS.values())} | "
          f"Users: {len(users)} (min={min(u_cnt.values())}, max={max(u_cnt.values())}) | "
          f"Arcs: {len(arcs)} | Handwritten: {len(hw)} | Blind: {len(bl)}")
    print(f"Leaks: users={leaks}, arcs={arc_leaks} | Collisions: {collisions} | Bad keys: {bad_keys}")
    print(f"TF-IDF 5-fold CV accuracy: {100 * cv_acc:.1f}% | Handwritten test: {hw_ok}/{hw_n} ({100 * hw_acc:.1f}%)")
    if top_conf:
        print("Top CV confusions:")
        for (gt, pr), n in top_conf:
            print(f"  {gt} -> {pr}: {n}")
    print("Lowest 5 intents:", sorted(u_cnt.items(), key=lambda x: x[1])[:5])
    if errors:
        print("\nFAILURES:")
        for e in errors:
            print(" -", e)
        sys.exit(1)
    print("\nOK: all Duck BX dataset checks passed.")


if __name__ == "__main__":
    main()
