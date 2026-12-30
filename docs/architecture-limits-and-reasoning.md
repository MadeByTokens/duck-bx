# Architecture Limits, Loop Depth & Reasoning Ideas

A concise reference on **Duck BX**'s Recurrent-Depth Sparse-MoE Looped Transformer: why each hardware trick exists, where the model is expected to fail, when more loops actually help, and how to reuse ~90% of this platform for a dedicated deep-loop **reasoning** demo on the TinyFPGA BX (`iCE40LP8K`).

> Related docs: [training-and-dataset.md](training-and-dataset.md) · [web-emulator.md](web-emulator.md) · [looped-moe-plan.md](looped-moe-plan.md) · [future-ideas.md](future-ideas.md)

---

## 1. Architecture Mental Model (Why Every Trick Exists)

Duck BX (`2.40M` ternary/int8 params, `d=128`, `kv=64`, `ff=512`, `vocab=768`, `ctx=192`, `14` experts, `1–4` loops) is co-designed around the iCE40LP8K's hard limits: **7,680 LCs, 16 KiB BRAM (`32/32` blocks), 0 DSP multipliers, and 1 MB Quad-SPI flash**.

```text
Token ─► int8 Embed ─► Shared 3-tap int4 KV (16 KiB BRAM ring, ctx=192)
                     ─► Prelude (dense block) ──► saves x0
                     ─► Looped Core (r = 0..3):
                          • x += x0 >> 1  (r >= 1, skip anchor)
                          • Shared 4-head Attn (2 global + 2 current-turn heads)
                          • Top-1 MoE Router (argmax only) ─► 1 of 14 ternary experts (32 KiB)
                          • 1-row Ternary Halt Gate (early exit for tokens >= 2)
                     ─► Coda (dense block)
                     ─► Out Head (768 vocab) ∪ 3-gram Copy Pointer ─► LFSR + rw0..rw3 mask
```

Key design trade-offs in [model/duck_net.py](../model/duck_net.py) and [rtl/duck_brain.v](../rtl/duck_brain.v):

- **Ternary weights `{-1, 0, +1}` + 1 scalar gain per matrix:** with zero DSPs, dot products collapse into 2-lane add/sub directly from Quad-SPI (`4 bits/clk`), with a single shared serial `mulshift` executed once per output row.
- **Single shared `int4` KV cache (3-tap conv over current + 2 previous embeddings):** 16 KiB of BRAM cannot store per-layer K/V caches, so every block shares one `192 × 64` ring buffer.
- **Asymmetric 4-head attention (`4 × 16`):** heads `0–1` attend globally across `ctx=192` (head `1` decays at `1/32`); heads `2–3` are masked strictly to the **current user turn** (head `3` decays at `1/4`) so earlier turns do not drown out the latest prompt.
- **Looped Sparse-MoE (*flash = capacity, gates = compute*):** reusing one core across `1–4` loops with `x0 >> 1` anchoring adds depth without adding LUTs. Routing to `1` of `14` experts packs `448 KiB` of FFN capacity in flash while streaming only `32 KiB` per loop. The straight-through unit gate (`1 + p - detach(p)`) lets the FPGA run pure **`argmax` with no softmax**.
- **Distilled 1-row halt gate (`halt_b = -160`):** saves compute on predictable continuation tokens (`~2.49` avg loops → `43.1 ms/tok` vs `53.8 ms/tok` at 4 loops), while locking token `0` (`<reaction>`) and token `1` (opening word) to 4 full loops.
- **3-gram Copy Pointer + greedy BPE (`VOCAB_BASE`):** lets a 768-token vocabulary echo unseen identifiers (`{K}`) verbatim from user input while tokenizing/detokenizing straight from flash with zero CPU.
- **Why 2.40M params stays coherent:** every reply opens with 1 of 45 `<reaction>` tokens and maps into **360 canonical lines** (`8` per intent, `0/45` opening BPE collisions). Almost all model capacity goes into *intent routing + picking a `{K}` word*, not open-ended prose generation.

---

## 2. Expected Failure Modes & Root Causes

| Failure Mode | What You'll See | Architectural / Data Root Cause |
|---|---|---|
| **No real code or logic understanding** | Asks generic debugging questions instead of fixing syntax or math bugs | Closed **360-reply manifold** + `2.40M` ternary params. Trained to map symptoms to questions, not reason over code. |
| **Repetition over long sessions** | Eventually reuses lines on the same topic | Only **8 replies/intent**, and hardware `rw0..rw3` only suppresses the **last 4** opening tokens (and only when `/noise > 0`). |
| **Misrouting unusual phrasing / multi-bug prompts** | Triggers `<confused_lost>` or picks the wrong domain (`~73%` blind, `~79%` wild) | With `d=128`, ternary weights, and `vocab=768`, routing leans on **surface lexical cues** and intent priors. Multi-topic messages fight over a single `<reaction>` token. |
| **Weak cross-turn memory & short context** | Forgets earlier details or loses context on terse follow-ups (*"which board?"*, *"what?"*) | **Shared shallow KV cache** (projected from `embed` + 2 neighbors, not deep hidden states) + **`192`-token ring** (~4–6 turns before overwrite) + no explicit dialogue state machine. |
| **Awkward `{K}` copy-pointer quotes** | Quotes a fragment, filler word, or splits an unfamiliar identifier | `vocab=768` greedy longest-match BPE splits rare words into short pieces, and the **3-gram copy pointer** scores one token at a time over `int4` keys. |
| **Sensitivity to short / OOD / adversarial text** | Occasional off-tone reply on banter or 1-word inputs | Small capacity separates 45 classes simultaneously; small token-distribution imbalances (like the `"^my "` shortcut fixed in v3c) easily tip `<reaction>` margins. |
| **Quantization & early-exit edge cases** | Slight quality drop in `/adapt` vs `/full` (~1–3% on blind/wild) | `int4` KV + `int8` RMSNorm + ternary weights add noise, and early exits (`r = 0, 1`) occasionally commit before deep loops resolve ambiguity. |
| **Flash-bandwidth speed ceiling (~23 tok/s)** | Widening `d` or `ff` slows generation quickly | At 16 MHz Quad-SPI (~8 MB/s), every token streams ~220–275 KiB. Adding *experts* is free for speed; widening `d`, `ff`, or `loops` slows every token linearly. |

---

## 3. Loop Depth Trade-Offs (`/full` vs `/adapt`, and Deeper Loops)

### Current Duck BX: Prefer `/full` (4 loops) when quality beats speed
- **`/full`:** `53.8 ms/tok` (**`~18.6 tok/s`**) — always runs all 4 loops.
- **`/adapt`:** `43.1 ms/tok` (**`~23.2 tok/s`**) — averages `2.49` loops, saving ~100 ms on a 10-token reply.
- Tokens `0` (`<reaction>`) and `1` (opening word) are already locked to 4 full loops even in `/adapt`. Using `/full` avoids the small (~1–3%) early-exit errors on continuation tokens and `{K}` copy spans with almost no UX penalty.

### Why training *rubber-duck chat* for 8–16 loops hits diminishing returns
Each extra loop costs minimal flash (`~544 B/loop`) and zero extra LUTs, and chains another MoE expert (`E9 → E6 → E12 → …`). However, on **chat** specifically:

1. **Shallow shared KV cache bottleneck:** every loop attends to the exact same `int4` K/V table computed once from raw `embed + 2 neighbors`. Looping 12 times refines the current query `x`, never the earlier tokens' K/V representations.
2. **Data, vocab, and width bottleneck:** at 4 loops, `v3c` already scores `92.2%` handwritten (nearly matching the `93.3%` TF-IDF baseline). Blind (`73.3%`) and wild (`78.6%`) misses stem from unseen wording, `vocab=768` fragmentation, and `d=128` capacity — not insufficient sequential depth.
3. **Representation collapse past ~6–8 loops:** reusing shared attention weights across many iterations collapses the residual onto a dominant direction unless you add inter-loop orthogonal mixing such as **Rotate-the-Loop** (`arXiv:2610.14030`, see [future-ideas.md](future-ideas.md#4-deeper-loop-research-note-rotate-the-loop-arxiv261014030)).
4. **Linear Quad-SPI latency:** each loop streams `~38 KiB` (`~7–10 ms/tok` at 16 MHz Quad-SPI):
   - `4 loops` → `~54 ms/tok` (**`~18.6 tok/s`**)
   - `8 loops` → `~85–95 ms/tok` (**`~11 tok/s`**)
   - `16 loops` → `~150–170 ms/tok` (**`~6 tok/s`**)

---

## 4. Where 8–16+ Loops Deliver Big Reasoning Wins

Instead of retraining rubber-duck **chat** for more loops, keep **Duck BX v3** as-is and build a dedicated **reasoning** project on the same TinyFPGA BX. Looped Transformers shine when:
- the entire problem state fits inside `ctx=192` tokens, and
- each additional loop performs one more step of **search, constraint propagation, or state transition**.

| Candidate Demo ("Reasoning BX") | Fits in `ctx=192`? | Why 8–16 Loops Crushes 4 Loops |
|---|---|---|
| **Tiny Chess Tactics / Mate-in-2** | Yes (`64` board tokens + move list) | Each loop propagates attack/defense rays and 1 extra ply of lookahead |
| **Constraint Puzzles** (`4×4`–`6×6` Sudoku, Mazes, Lights Out, Sokoban) | Yes (`16–64` grid tokens) | Classic Looped Transformer showcase: 2 loops fail while 8–16 loops solve cleanly (`+20–40%` accuracy purely from depth) |
| **Algorithmic / Code-Trace Execution** (multi-digit arithmetic, bit-ops, tiny 5-line VM/FSM trace) | Yes (`<100` tokens) | Each loop advances carry propagation or one execution step |
| **Structured EE Fault-Tree Deduction** ("20 Questions" diagnostician) | Mostly (tight clue list) | Eliminates hypotheses across clues — only if trained on genuine multi-step deduction trees |

### Signature Live Demo: Runtime `/loops N`
Expose a serial command `/loops N` on the FPGA and browser emulator: run `/loops 2` and watch the board **fail** the puzzle, then run `/loops 12` on the **exact same weights** and watch it **solve** it. Sharing `core_bias` across loops and adding fixed `90°` signed pair-swap **Rotate-the-Loop** enables test-time depth extrapolation (e.g., train at `1–8` loops, run `/loops 16` on silicon).

---

## 5. Engineering Reuse vs. Surgical Changes (~90% Stays Untouched)

| Keep As-Is (~90%) | Surgical Upgrades for Deep-Loop Reasoning |
|---|---|
| USB CDC serial (`third_party/usb_cdc`), Quad-SPI reader, 2-lane ternary MAC, `32/32` BRAM floorplan, `tools/safe_flash.py`, Verilator harness, web emulator framework & GitHub Pages pipeline | **1. Task, dataset & tokenizer:** exact programmatic puzzle/chess/algorithm generator with verifiable ground-truth answers (replacing chat JSONL) |
| Core quantization/export stack (`duck_net.py`, `duck_fixed.py`, `duck_export.py`) | **2. Deep-loop stability:** `loops = 8–16` + **Rotate-the-Loop** (`2×2` Givens rotations or fixed `90°` swaps in `P_INJ`, `~20–100` LUTs, **0 extra BRAM**) |
| | **3. Minimal RTL & flash-map tweaks:** widen `loop_i` (`2 → 4` bits) and `out_loops` in [rtl/duck_brain.v](../rtl/duck_brain.v); either share `core_bias` across loops (supports arbitrary runtime `/loops N`) or trim `14 → 12–13` experts to fit extra `LOOP_PARAM_BASE` slots |
| | **4. Retrain, export, rebuild & verify:** `duck_train.py` → `duck_export.py` → `fpga/duck_build.sh` (target `clk48 ≥ 36 MHz` at ~88–90% LCs) → `make duck-sim` → `make web-check` |

Recommended approach: leave **Duck BX v3** intact as the shipped proof of concept, and fork/branch a separate **Reasoning BX** experiment when ready to pursue deep-loop puzzle, chess, or algorithmic demos.
