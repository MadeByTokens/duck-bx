# Training & Dataset Pipeline

How **Duck BX v3** (`duck-moe14-v768-v3c`) was built — from persona taxonomy and dataset hygiene through quantization-aware training, halt-gate distillation, and bit-exact flash export for the TinyFPGA BX (`iCE40LP8K`).

> For the full v1–v3 engineering log and hardware architecture rationale, see [looped-moe-plan.md](looped-moe-plan.md).

---

## Overview & Design Philosophy

A **2.40M-parameter ternary Transformer** living in 16 KiB of BRAM and 689 KiB of SPI flash cannot behave like a frontier chatbot — and it doesn't try to. Three design choices make it feel sharp and consistent inside extreme hardware constraints:

1. **Structured `<reaction>` prefix:** every reply starts with one of 45 intent tokens (`<brownout_reset>`, `<vague_randomly>`, `<aha_found_it>`, …). That single token drives the eye LED mood (`rtl/duck_mood_led.v`), the `bye` question/bug counter, and the first hidden state of the reply.
2. **Tight canonical reply bank (360 lines):** instead of learning open-ended prose from noisy logs, every intent has **8 crisp, deadpan replies** (360 total). Concentrating capacity on classification + clean template selection keeps replies punchy and in-character.
3. **Copy pointer (`{K}`) for echo-backs:** keyed intents quote a term from the user's message (e.g., `"spi."`, `"randomly"`). A hardware 3-gram copy pointer lets the model echo unseen variable names, chips, or typos verbatim without inflating the 768-token vocabulary.

---

## 1. Persona Taxonomy & Reply Bank (`model/duck_persona.py`)

- **45 intents** spanning embedded hardware debugging (brownouts, decoupling, SPI/I2C/UART/USB, RTL/timing, ISR/volatile, stack/memory, watchdog), everyday software/dev topics (`build_compile`, `perf_slow`, `rtfm_howto`, `peripheral_input`, `git_deploy_ops`), vague-word traps (`vague_randomly`, `vague_should`, `vague_impossible`), classic excuses (`worked_yesterday`, `works_on_my_machine`, `nothing_changed`, `tried_everything`, `restarted_it`), banter (`greeting`, `bye`, `who_are_you`, `how_it_works`, `thanks`, `compliment`, `insult`, `quack_banter`, `my_name_is`, `smalltalk_mood`, `ask_duck_advice`, `silence_nudge`), plus `what_changed_followup`, `aha_found_it`, and `confused_lost` (`keyed=True`).
- **5 eye LED moods:** `deadpan` `(-_-)`, `skeptical` `(o_-)`, `smug` `(-_u)`, `alert` `(O_O)`, `waiting` `(._.)`.
- **Fixed `SPECIALS` indices** (kept invariant for `rtl/duck_terminal.v`):
  - `0=<bos>`, `1=<user>`, `2=<doc>`
  - `3=<greeting>`, `4=<bye>`, `7=<thanks>`, `8=<compliment>`
  - `46=<aha_found_it>`, `47=<confused_lost>`
- **360 replies (8 per intent):** every keyed intent has 4 templates containing `{K}` and 4 without `{K}`.
- **0/45 opening BPE token collisions:** after training the `vocab=768` tokenizer, 22/45 intents initially collided on single-capital-letter opening tokens (`' H'`, `' C'`, `' S'`, …). Opening words were edited until **all 8 replies in every intent start with 8 distinct BPE tokens**. That lets the FPGA's 4-slot token-1 anti-repetition ring (`rw0..rw3`, `-1024` logit penalty) rotate cleanly without repeating lines back-to-back.

---

## 2. Dataset Inventory & Curation (`model/data/`)

| File | Rows / Size | Role |
|---|---:|---|
| [model/data/duck_users.jsonl](../model/data/duck_users.jsonl) | **19,252** rows (`45/45` intents, `min=320`, `max=520`, `12,059` keyed) | Single-turn user utterances paired with `intent` and optional verbatim `key` |
| [model/data/duck_arcs.jsonl](../model/data/duck_arcs.jsonl) | **238** arcs (`800` turns) | Multi-turn debugging progressions (including negative failure turns like `"oh dear, it crashed"`) |
| [model/data/duck_handwritten_test.txt](../model/data/duck_handwritten_test.txt) | **90** prompts | Held-out test set — **never trained on** |
| [model/data/duck_blind_test.txt](../model/data/duck_blind_test.txt) | **90** prompts | Held-out test set — **never trained on** |
| [model/data/duck_wild_test.txt](../model/data/duck_wild_test.txt) | **70** prompts | Held-out OOD, short, everyday & adversarial prompts — **never trained on** |

### Automated Hygiene Gate (`model/check_duck_data.py`)

Before any training run, `python3 model/check_duck_data.py` exits non-zero if any check fails:

- All 45 intents present across persona, users, handwritten, and blind sets.
- **Zero exact or high-overlap leaks** (`Jaccard >= 0.85` on ≥4-word lines) against all three held-out test files.
- **Zero cross-intent normalized collisions** inside `duck_users.jsonl`.
- ≥8 replies per intent in `duck_persona.py` and ≥80 clean rows per intent in `duck_users.jsonl`.
- Every character inside `DUCK_CHARS` (printable ASCII supported by the FPGA normalizer) and every keyed row contains its `key` verbatim.
- **Linear baseline sanity check:** 5-fold CV char (3–4 gram) + word unigram TF-IDF classifier scores **`76.0%` CV** and **`84/90 (93.3%)`** on `duck_handwritten_test.txt`.

> `model/duck_dialogue.py` also unconditionally bans the normalized text of all three held-out test files inside `_banned_norms()` so they can never slip into synthetic training or OOD word pools.

---

## 3. Dialogue Synthesis & Augmentations (`model/duck_dialogue.py`)

Training data is generated on the fly from `duck_users.jsonl` + `duck_arcs.jsonl` and packed into `SEQ=224` sequences (`24.00M` tokens for `v3c`):

- **Deterministic 5% internal validation split:** `zlib.crc32(norm(text)) % 100 < 5` is held out from training and used for internal evaluation and `halt_b` calibration.
- **Dialogue mixture (`arc_prob=0.35`):**
  - 35% scripted multi-turn arcs from `duck_arcs.jsonl` (replies are always drawn from canonical `duck_persona.py` templates to keep the output space tight; 20% optional greeting prefix, 25% optional bye suffix).
  - 65% dynamic 2–7 turn chats mixing `tech_intents`, `PLAIN_BANTER`, `ARC_FOLLOWUPS`, `aha_found_it`, and `confused_lost`.
- **Realistic terminal augmentations:**
  - `messy()`: lowercase conversion matching `rx | 0x20` on the FPGA, **12% word dropout** on ≥6-word inputs (protecting `{K}`), punctuation stripping/variation (`""`, `"."`, `"?"`, `"..."`, `"??"`), single-character typos (swap/drop/duplicate outside `{K}`), and conversational filler prefixes (`"uh "`, `"um "`, `"ok "`, `"so "`, `"hey "`, `"well "`).
  - **Domain-neutral identifier swap (`NEUTRAL_IDS`):** 20% train / 35% test chance on single-word keyed rows to swap `{K}` for neutral names (`u1`, `r12`, `pin7`, `buf0`, `mod_a`, …), teaching unseen-token copying without mixing domain cues (e.g., never putting SPI terms into thermal bugs).
  - **Out-of-distribution (`ood_confused_turn()`):** draws clean everyday non-tech words from `/usr/share/dict/words` (excluding all non-OOD dataset words and all held-out test words) with short neutral templates (`"{w}"`, `"{w}?"`, `"{w1} {w2}"`, `"the {w}"`, `"random {w}"`, `"weird {w}"`).
  - **`"my "` prefix augmentation:** 12% chance on `tech_intents` to swap leading `"the "` → `"my "` or prepend `"my "`, neutralizing prefix shortcuts.

### Key Data Bugs Found & Fixed (v1 → v3c)

| Iteration | Failure Observed | Root Cause | Fix Applied |
|---|---|---|---|
| **v1 → v2** | Everyday/unknown inputs broke on live chat | `confused_lost` was omitted from `TECH_INTENTS` and `PLAIN_BANTER` (only 4 arc turns); no OOD nouns | Added `duck_wild_test.txt`, fixed `confused_lost` sampling, added `ood_confused_turn()` |
| **v2 → v3** | Everyday dev bugs fell into `confused_lost`; repeated lines back-to-back | 30/45 intents were EE-bench-only; 4–6 replies/intent; no anti-repetition | Added 9 coding/everyday/banter intents, 8 replies/intent with 0/45 opening BPE collisions, hardware `rw0..rw3` ring |
| **v3 → v3c** | `wild` stuck at `67.1%` (16/23 misses were false `<confused_lost>`) | (1) `18.5%` middle-turn `confused_lost` prior + `"my {w} stopped working"` OOD templates; (2) **`23.4%` `"^my "` shortcut** & `46.6%` ≤5-word bias in `confused_lost`; (3) ternary STE inertia when fine-tuning `v3b` | Lowered `confused_lost` prior to `~2.6%`, removed `"my "` OOD templates, cleaned/rephrased `confused_lost` (`starts_my`: `23.4% → 1.7%`), added 360 short rows across 14 long-heavy intents, added 12% `"my "` aug, trained **fresh** for 14k steps |

---

## 4. Hardware-Shaped Tokenizer (`model/duck_tokenizer.py`)

- **Algorithm:** mixed-case BPE learned over dialogues + 20× weighted canonical reply templates, capped at **`MAX_PIECE_LEN = 15` bytes** per token, **`vocab = 768`** (`48` specials + `720` ASCII/merged pieces; `longest = 9` in `v3c`).
- **Why greedy longest match?** Standard BPE needs a merge priority table. Greedy longest match runs identically on the TinyFPGA BX with **zero CPU and zero merge table** by scanning the fixed 16-byte slots (`[len, ascii_0..ascii_14]`) in `VOCAB_BASE` (`768 × 16 B = 12,288 B`).
- User messages are lowercased before encoding (`encode_user()`), matching the FPGA's `rx | 0x20` normalizer (`rtl/duck_terminal.v`).

---

## 5. Quantization-Aware Training (`model/duck_net.py`, `model/duck_train.py`)

The model is trained with straight-through estimators (STE) matching every integer constraint of the FPGA RTL:

- **Architecture (`duck-moe14-v768`):** `d=128`, `kv=64` (`4` heads × `16`, heads 2–3 masked to the current turn, recency slopes `[0, 1/32, 0, 1/4]`), `ff=512`, `vocab=768`, `ctx=192`, `history=2` (shared KV projection over current + 2 previous normalized embeddings), `14` Top-1 experts, `4` max loops with `x0 >> 1` injection on loops `1–3`.
- **Quantization:**
  - Weights: ternary `{-1, 0, +1}` via `round(w / mean(|w|))`, clipped to `[-1, 1]`, multiplied by one learned positive `gain` per matrix.
  - Residual / activations: RMSNorm quantized to `int8` (`1/32`, `[-127, 127]`); ReLU FFN hidden state quantized to `[0, 127/32]`.
  - Attention Q/K/V and copy Q: `int4` (`1/4`, `[-7, 7]`).
  - **Unit-gate Top-1 MoE:** forward gate is `1.0 + (top1_p - top1_p.detach())`, so gradients flow through softmax probabilities during training while the FPGA computes **pure `argmax(router(h))` — no softmax hardware needed**.
- **Loss function:**
  - Reply-only cross-entropy (prompt tokens masked to weight `0`):
    - **`REACTION_WEIGHT = 20`** on the opening `<reaction>` token.
    - **`COPY_WEIGHT = 3`** on tokens matching the target verbatim `{K}` span.
    - Weight `1` on remaining reply tokens + trailing `<bos>`.
  - Alternating-step early-exit supervision (`step % 2 == 0`): `0.80 * L_full + 0.20 * L_early` (otherwise `L_full`).
  - Switch load-balancing auxiliary loss: **`0.02 * aux`**.
  - Router z-loss: **`0.001 * z`**.
- **Exact `v3c` training hyperparameters** (runs on a single 8 GB GPU):
  - `14,000` steps, `batch=64`, `SEQ=224` (`24.00M`-token pool, `--keep-tok` reusing `duck_v768_tok.json`).
  - `AdamW` (`lr=3e-3`, `weight_decay=0.0`, `betas=(0.9, 0.98)`), `OneCycleLR` (`pct_start=0.05`), FP16 AMP, grad clip `1.0`.
  - Final training state: `loss=0.479`, `aux=1.01`, **`14/14` active experts (`6.26%–8.31%`)**.

---

## 6. Halt-Gate Distillation & Fixed-Point Export

1. **Halt-gate distillation (`distill_halt()` in `model/duck_train.py`):**
   - Freezes the entire backbone and trains only the 1-row ternary `halt_w` + `halt_b` (`128` weights = 32 bytes in flash).
   - Samples `120 × 32` sequences across intermediate loops `0..2`; positive target is `(argmax(early) == argmax(full)) & (top1 - top2 > 1.5) & (~must_full)`.
   - Tokens `0` (`<reaction>`) and `1` (first reply word) are **always forced full-depth** (`4` loops).
   - Calibrates `halt_b` solely on **50 held-out 5% validation prompts** (never `handwritten`, `blind`, or `wild`) to pick the lowest threshold shift staying within 1.5% of full-depth accuracy. For `v3c`, **`halt_b = -160`** (`-2.50` float).
2. **Bit-exact integer reference (`model/duck_fixed.py`) & export (`sim/duck_export.py`):**
   - Quantizes gains to integer `(m, s)` rounded right shifts, exports `rtl/duck_exp.hex`, `rtl/duck_rsqrt.hex`, `rtl/duck_moods.hex`, the packed flash image `sim/build/duck_weights.bin` (`704,736 B`, `0x050000–0x0FC0E0`), and the 600-token verification trace `sim/build/duck_expected.txt`.
3. **Round-trip & held-out evaluation (`model/check_duck_fixed.py`):**

| Benchmark (`DuckFixed`, `v3c`, `halt_b=-160`) | Full (4 loops) | Adaptive (avg loops) |
|---|---|---|
| `duck_handwritten_test.txt` (90) | **92.2%** react / **90.0%** fits / **97.8%** proper | `2.40` loops |
| `duck_blind_test.txt` (90) | **73.3%** react / **71.1%** fits / **95.6%** proper | `2.35` loops |
| `duck_wild_test.txt` (70) | **78.6%** react / **75.7%** fits / **97.1%** proper | `2.38` loops |
| `DuckFixed.from_image()` round-trip | **0/7 mismatches**, exact vocab, **14/14 active experts** | — |

---

## 7. Reproducing Training End-to-End

Run **one** training job at a time on an 8 GB GPU:

```sh
# 1. Lint dataset, check zero held-out leaks, and run TF-IDF baseline
python3 model/check_duck_data.py

# 2. Build tokenizer & pack 24M-token training dataset
#    (omit --keep-tok only when intentionally retraining the BPE vocabulary)
python3 model/duck_train.py prepare --vocab 768 --tokens 24000000 --keep-tok

# 3. Train fresh Looped-MoE model + distill & calibrate halt gate
python3 model/duck_train.py duck-moe14-v768 --steps 14000 --batch 64 --lr 3e-3 --amp --out-name duck-moe14-v768-v3c

# 4. Verify integer round-trip & held-out scores
python3 model/check_duck_fixed.py model/build/duck-moe14-v768-v3c.pt

# 5. Export flash image (duck_weights.bin), RTL LUTs, and expected trace
python3 sim/duck_export.py model/build/duck-moe14-v768-v3c.pt

# 6. Verify bit-exact RTL (Verilator) and browser emulator (Node.js)
make duck-sim
make web-check
```

Do **not** overwrite `release/` until a candidate passes `check_duck_fixed.py`, `make duck-sim`, `make web-check`, a real-board `./duck.sh check`, and a multi-turn live chat review.
