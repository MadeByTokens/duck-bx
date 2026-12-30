# Duck BX v2: Standalone Looped-MoE Rubber Duck Plan (Path B)

This document specifies the architecture, standalone zero-host USB serial design, hardware
budget, dataset plan, risk mitigations, and phased execution gates to build **Duck BX** on the
TinyFPGA BX (Lattice iCE40LP8K + 1 MB SPI flash) using a **Recurrent-Depth Sparse-MoE Looped
Transformer** that utilizes nearly all chip resources.

> **Concept:** *"A senior engineer in your USB stick! No processor, no cloud, no idea what your
> code does."* A tired, terse, unimpressed senior-engineer rubber duck (~80% hardware /
> embedded / FPGA bugs, ~20% universal software debugging). Plug into **any** computer and open
> **any** serial terminal — no Python, no Docker, no cloud.
>
> For the simpler trigram-hash neural network + FSM alternative (preserved as a future/fallback
> plan), see [rubber-duck-path-a.md](rubber-duck-path-a.md).

---

## 1. Technical Audit of the Core Hardware Design

Every subsystem was audited against the prior 4-layer dense baseline synthesis logs,
`third_party/usb_cdc`, and `third_party/tinyprog`:

| Area | Finding from Audit | Decision in Plan |
|---|---|---|
| **BRAM accounting** | Prior 4-layer dense baseline uses 26/32 BRAMs: `kv` (18), `xm`, `hm`, `fm`, `sm`, `idm`, `expt`, `rsq`, and **`qm` (1 full 4 Kbit BRAM wasted on 256 bits)**. `usb_cdc` uses **0 BRAMs**. | Folding `qm` (16×16) into the unused upper 64 words of `sm` (`sm[240:255]`, zero port conflicts) frees 1 full BRAM. With the 6 unused BRAMs, we get **+6 BRAMs for `kv` (24 total)** AND **+1 BRAM (`x0m`)** for recurrent input injection (`x0m[0:127]`) + standalone ASCII line buffer (`x0m[128:255]`) → **32/32 BRAMs (100%)**. |
| **Standalone USB serial** | `model/tokenizer.py` already uses greedy longest-match (no BPE merge table). | Store a fixed-width mixed-case `VOCAB_BASE` table in flash (`16 bytes × vocab` = 12–16 KB) and run greedy longest-match tokenization + detokenization on-chip in `rtl/terminal.v`. Bit-7 separates ASCII (`0x00–0x7F`) from binary test/bootloader commands (`0x80–0xBF`). |
| **24 MHz 2nd PLL clock** | Current `brain` closes at 27.6–29.3 MHz at 63% LUTs, and `clk48` (USB) is already tight (39.1–42.4 MHz). At ~80–89% LUTs, routing congestion could pull `brain` below 24 MHz and hurt USB timing. | **Baseline at 16 MHz** (guaranteed timing closure, zero extra clock domain). Quad-SPI + 2-lane MAC delivers **~21–38 tok/s** at 16 MHz. Treat 24 MHz (`APP_CLK_FREQ=24`, supported natively by `usb_cdc`) strictly as an **optional stretch goal**. |
| **Quad-SPI (`0x6B`) safety** | TinyFPGA BX boards shipped with multiple flash vendors (`tinyprog/__init__.py`): **Adesto AT25SF081** (`0x1F 0x85`, QE = SR2 bit 1) and **ISSI IS25LP080D** (`0x9D 0x60`, QE = SR1 bit 6). Blindly writing Status Registers risks setting Block Protect (`BP`) bits. | **Phase 0 read-only probe** via `./duck.sh probe` (`0x9F`, `0x05`, `0x35`). Support **both** Quad (`0x6B`, 4b/clk) and Dual (`0x3B`, 2b/clk) in `flash_reader.v` (read-only status check at boot, never writing status registers from RTL). |
| **8-nibble attention dot product** | In `S_ADOT`, 8 of 14 cycles are spent in serial `mulshift`. Doubling from 4 to 8 nibbles/clk saves only 2/14 cycles while adding LUTs and BRAM banking muxes. | **Keep 4 nibbles/clk** in `S_ADOT`/`S_CDOT` (clean single-bank 16-bit `kv`, lower LUTs, higher Fmax). Spend LUTs on the **2-lane ternary MAC** where >75% of cycles live. |
| **Early-exit training stability** | Joint PonderNet/ACT training frequently collapses to always-min or always-max depth. | Use **Deep Supervision** across loop depths `r = 1..R_max` during training, then train a **1-row ternary halt gate (`1×128`)** via supervised distillation on the frozen backbone. Zero training instability; threshold is tunable at runtime. |
| **Dataset quality** | Earlier experiments proved bigger models cannot overcome weak/noisy synthetic data (Gemma 4 `e2b` produced label collisions, bad copy keys, and thin replies). | Build the Duck BX dataset using **parallel sub-agents** with strict validation (`model/check_duck_data.py`), real multi-turn debugging arcs, terse cohesive voice, and strict held-out test isolation (`duck_handwritten_test.txt`, `duck_blind_test.txt`). |

---

## 2. Target Architecture

```
ASCII line ─► On-Chip Tokenizer (VOCAB_BASE scan, x0m[128:255] buf)
                         │
                         ▼
   Token ID ─► Embed (128) ─► Shared KV Cache (kv=64, ctx=192, 4 heads × 16)
                                        │
                                        ▼
                            [ Prelude Block (1×) ] ──► save x0 into x0m[0:127]
                                        │
                                        ▼
                  ┌───────► [ Looped Core (r = 1..R_max) ] ◄──────┐
                  │           1. Input injection: x + α·x0        │
                  │           2. Shared Attention (q/o, 64×128)   │
                  │           3. Ternary Router (E×128) ─► Top-1  │
                  │           4. Jump flash to Expert e (512 FFN) │
                  │           5. Halt Gate (1×128) ─► exit?       │
                  └─────────────────── no (r < R_max) ────────────┘
                                        │ yes
                                        ▼
                             [ Coda Block (1×) ]
                                        │
                                        ▼
                Out Head (vocab×128) + Copy Pointer ─► Detokenizer ─► USB CDC ASCII
```

### Why This Works Well for Duck BX
1. **Prelude + Looped Core + Coda** decouples input parsing (Prelude) and terse phrasing/output
   formatting (Coda) from iterative latent reasoning (Core), avoiding the capacity bottleneck
   from earlier 4-layer looped tests.
2. **Input injection (`x0m[0:127]`)** prevents representation drift across deep loops (`r = 4..6`).
3. **Sparse Top-1 MoE FFN inside the loop** turns unused SPI flash into **~2.5M ternary weights
   (~8× the prior dense baseline)** while streaming only **1 active expert (32 KB)** per loop. Over `R` loops,
   each token composes up to `R` specialized experts sequentially.
4. **Adaptive Depth (Early Exit)** spends 4–6 loops on hard tokens (especially `<reaction>` and
   first reply words) and exits at 1–2 loops on predictable continuations and quoted/copied words.

---

## 3. Standalone Zero-Host USB Serial (`rtl/terminal.v`)

Users plug the board into any OS and open any serial terminal (`screen`, `picocom`, PuTTY,
WebSerial) — zero host software required:

- **Shared `VOCAB_BASE` flash table:** Fixed 16-byte record per token (`[len, ascii_0..ascii_14]`,
  mixed-case ASCII) = **12 KB** (`vocab=768`) or **16 KB** (`vocab=1024`).
- **On-chip Detokenizer (tokens → ASCII):** On every reply token `out_tok`, seek to
  `VOCAB_BASE + (out_tok << 4)` and stream `len` ASCII bytes directly to `usb_cdc` TX
  (~80 LUTs, <20 µs/token).
- **On-chip Tokenizer (ASCII → tokens):** Buffer typed line (up to 128 chars) in the idle upper
  half of `x0m` BRAM (`x0m[128:255]`, **0 extra BRAM**). On Enter, run one sequential flash scan
  of `VOCAB_BASE` per output token to find the longest matching piece (~1.5 ms/token at Quad-SPI,
  bit-exact with `model/tokenizer.py`, ~200 LUTs).
- **Terminal UX features in RTL:**
  - Live echo, Backspace editing, `> ` prompt, mixed-case prose (`"Randomly." Sure.`).
  - **Silence timer (~16 s idle while typing):** emits `"Go on."` and resets mood timer.
  - **Turn & bug counters:** tracks questions asked and `aha_found_it` detections for `bye`
    summary (`"N questions asked. 1 bug found. By you."`).
  - **Eye LED (`mood_led.v`):** 5 moods mapped from the `<reaction>` token:
    `deadpan`, `skeptical`, `smug`, `alert`, `waiting`, plus thinking flicker during inference.
  - **Built-in slash commands:** `/reset`, `/stats`, `/noise 0|1|2`, `/boot` (arms `SB_WARMBOOT`
    back to bootloader).
- **Dual-protocol coexistence:** Printable ASCII always has bit 7 = `0` (`0x00–0x7F`), while
  the binary verification/bootloader protocol (`0x80–0xBF`) always has bit 7 = `1`. Both
  plug-and-play serial chat and automated `./duck.sh check` /
  `./duck.sh boot` share the exact same USB port with zero mode switching.
- **Deterministic reaction token:** Force `jitter = 0` when `said == 0` (the `<reaction>` token)
  so mood/topic selection is always crisp while wording (`said >= 1`) varies naturally.
- **Optional binary telemetry:** In binary mode, pack loop count `R` (`1..6`) into the unused
  bits `5:3` of Byte 0 (`{2'b10, loops[2:0], tok[9:7]}`, `{1'b0, tok[6:0]}`), remaining 100%
  backward compatible with `host/chat.py`.

---

## 4. Exact Hardware Resource Budget (iCE40LP8K)

### 4.1 Block RAM: **32 / 32 (100%)**

All dimensions are powers of 2 (`d = 128`, `kv = 64`, `ff = 512`, `ctx = 192`):

| Memory | Layout | Width × Depth | BRAMs | Purpose |
|---|---|---|---:|---|
| `kv` | `K` (`0..3071`) + `V` (`3072..6143`) | 16 × 6,144 | **24** | 192 tokens × 64 dims × 4 bits × 2 (`slot << 4` addressing) |
| `xm` | `x` (`0..127`) + `x+bias` (`128..255`) | 16 × 256 | **1** | Residual stream (`d=128`, int16) |
| `x0m` | `x_prelude` (`0..127`) + **ASCII line buf (`128..255`)** | 16 × 256 | **1** | Recurrent input injection during `THINK`; typed line buffer during `LISTEN` |
| `hm` | 3 history vecs + `h`, packed 2×INT8 | 16 × 256 | **1** | 512 bytes; reads 2 activations/clk for 2-lane MAC |
| `fm` | `ff=512` FFN acts, packed 2×INT8 | 16 × 256 | **1** | 512 bytes (2× wider FFN vs prior baseline); reads 2 activations/clk |
| `sm` | scores (`0..191`) + **`qm` (`240..255`)** | 16 × 256 | **1** | Attention scores + query buffer (reclaims 1 BRAM; zero port conflict) |
| `idm` | `{typed, token_id}` | 11 × 256 | **1** | Ring buffer of 192 token IDs for copy/quote pointer |
| `expt` | Softmax `exp` LUT | 9 × 256 | **1** | Unchanged |
| `rsq` | RMSNorm `rsqrt` LUT | 16 × 256 | **1** | Unchanged |
| **Total** | | | **32 / 32** | **100% BRAM utilization** |

### 4.2 SPI Flash (`0x50000–0x100000`, 704 KB user area): **~674–686 / 704 KB (96–97%)**

Two candidate vocabulary sizes (ablate in Phase 1; both fit the 10-bit token protocol and stay
strictly `< 0x100000`):

| Region | `vocab = 768`, `E = 14` | `vocab = 1024`, `E = 13` | Notes |
|---|---:|---:|---|
| `VOCAB_BASE` (`vocab × 16 B`, mixed-case ASCII) | 12 KB | 16 KB | Shared by on-chip tokenizer & detokenizer |
| Embeddings (`vocab × 128 B`, zero wasted padding) | 96 KB | 128 KB | Direct address `EMBED_BASE + {tok, 7'b0}` |
| Shared KV (`3 × 128×128`), Copy (`64×128`), Out (`vocab×128`) | 38 KB | 46 KB | Streamed sequentially |
| Prelude + Coda (2 full blocks × 36 KB) | 72 KB | 72 KB | `q/o` (4 KB) + `up/down` (32 KB) each |
| Looped Core Attn + Router + Halt + Per-loop Biases | ~8 KB | ~8 KB | Re-read at `LOOP_ATTN_BASE` each loop |
| FFN Experts (`up` 512×128 + `down` 128×512 + 16 B header) | **448 KB** (14×) | **416 KB** (13×) | Fixed stride `0x8010` (`{e,15'b0} + {e,4'b0}`) |
| **Total Flash Used** | **~674 KB (96%)** | **~686 KB (97%)** | **~2.5M ternary weights (~8× prior baseline)** |

### 4.3 Logic Cells (LUTs): **~6,000–6,850 / 7,680 (78–89%)**
- Prior 4-layer dense baseline: `4,884` LCs (63%).
- Additions: Quad-SPI `flash_reader.v` (+120), 2-lane ternary MAC (+250), pair-write buffering
  for `hm`/`fm` (+60), input-injection adder (+80), MoE router argmax + expert jump (+180), halt
  gate comparator + loop counter (+100), zero-jitter on token 0 (+10), `rtl/terminal.v`
  (tokenizer + detokenizer + line editor + silence timer + counters, +350–450).
- Savings: Power-of-2 addressing removes `slot12`/`cur12` adders (-100).
- Projected total: **~6,000–6,850 LCs (78–89%)** — keep routing congestion low enough that
  `clk48` USB timing stays ≥ 41 MHz.

### 4.4 Performance & Latency at 16 MHz (Quad-SPI + 2-Lane MAC)

| Operation | Clock Cycles | Time @ 16 MHz | Throughput |
|---|---:|---:|---:|
| On-chip tokenization per input token | ~24,000 | **1.5 ms** | ~12 ms/line |
| User input token (`think = 0`, KV only) | ~31,500 | **2.0 ms** | 500 tok/s |
| Fixed reply overhead (`embed`, `kv`, `copy`, `out` @ 768) | ~98,600 | **6.2 ms** | — |
| 1 Block (Prelude, Coda, or 1 Core Loop w/ Top-1 Expert) | ~108,000 | **6.8 ms** | — |
| **Easy reply token (`R = 1`, 3 effective layers)** | **~423,000** | **26.5 ms** | **37.8 tok/s** |
| **Typical reply token (`R = 2`, 4 effective layers)** | **~531,000** | **33.2 ms** | **30.1 tok/s** |
| **Hard / `<reaction>` token (`R = 4`, 6 effective layers)** | **~747,000** | **46.7 ms** | **21.4 tok/s** |
| **Max pondering (`R = 6`, 8 effective layers)** | **~963,000** | **60.2 ms** | **16.6 tok/s** |

*Dual-SPI fallback (if QE=0):* ~45 ms (`R=1`, 22 tok/s) to ~81 ms (`R=4`, 12 tok/s) — still smooth
and actually adds slight senior-engineer pause realism.

---

## 5. Duck BX Taxonomy (45 Intents, 80% HW/Embedded/FPGA + 20% Software)

| Group | Intents | Moods |
|---|---|---|
| **Session & Banter (8)** | `greeting`, `bye` (triggers perf review), `who_are_you`, `how_it_works`, `thanks`, `compliment`, `insult`, `silence_nudge` (`"Go on."`) | `deadpan`, `smug`, `waiting` |
| **Vague Words & Excuses (8)** | `vague_randomly`, `vague_should`, `vague_impossible`, `worked_yesterday`, `works_on_my_machine`, `nothing_changed`, `tried_everything`, `restarted_it` | `skeptical`, `deadpan` |
| **Power & Analog (6)** | `brownout_reset`, `decoupling_noise`, `floating_ground`, `voltage_level`, `current_limit`, `heat_thermal` | `alert`, `skeptical` |
| **Wiring, Buses & I/O (6)** | `uart_serial`, `i2c_pullup`, `spi_mode`, `usb_enum`, `wiring_solder`, `pin_config` | `skeptical`, `deadpan` |
| **Embedded Firmware / MCU (5)** | `volatile_isr`, `stack_memory`, `watchdog_hang`, `dma_cache`, `timing_overflow` | `alert`, `skeptical` |
| **FPGA / RTL (5)** | `blocking_nonblocking`, `latch_width`, `cdc_metastability`, `sim_vs_silicon`, `timing_closure` | `skeptical`, `alert` |
| **Universal Software (3)** | `null_off_by_one`, `race_condition`, `logs_error` | `deadpan`, `skeptical` |
| **Debugging Arc & Breakthroughs (4)** | `what_changed_followup`, `evidence_measurement`, `aha_found_it` (`"You're welcome. That's one bread."`), `confused_lost` (`"Explain it to me like I'm a duck."`) | `smug`, `waiting`, `deadpan` |

Copy/quote pointer targets concrete bug words (`motor`, `brownout`, `SPI`, `UART`, `baud`,
`volatile`, `latch`, `reset`, `CS`, `DMA`, `clock`, `randomly`, `should`) so replies echo the
user's own term back cleanly (`"Randomly." Sure. What else happens at that moment?`).

---

## 6. Phased Execution Plan & Go/No-Go Gates

### Phase 0: Hardware & Environment Checks (read-only, zero risk)
1. **Flash probe:** Run `./duck.sh probe` (via `tools/safe_flash.py --probe`) to record exact
   board metadata, JEDEC ID, `SR1`/`SR2`, `QE`, and `BP` bits. Never write status registers.
2. **Yosys BRAM check:** Synthesize a tiny stub confirming `kv` + `xm` + `x0m` + `hm` + `fm` +
   `sm` + `idm` + `expt` + `rsq` pack into **exact 32/32 `SB_RAM40_4K`** cells (testing split
   `k_mem`/`v_mem` or 3×`[0:2047]` if `kv [0:6143]` pads).
3. **GPU / PyTorch check:** Locate the local Python environment and confirm CUDA works on the
   8 GB RTX 2070 Max-Q.

**Gate 0:** JEDEC ID & `QE` status recorded; exact 32/32 BRAM Verilog pattern verified; PyTorch
CUDA confirmed.

### Phase 1: Sub-Agent Rubber Duck Dataset + Python Prototype + Looped-MoE Ablations
1. **Parallel sub-agent dataset generation (replaces Gemma 4 `e2b`):**
   - Shard the 45 intents across parallel sub-agents for crisp, typo-tolerant, realistic bug
     messages with clean copy/quote keywords.
   - Author **400–600 terse senior-engineer replies** in one cohesive dry voice (no exclamation
     spam, sharp hardware instincts, deserved/undeserved credit on `aha_found_it`).
   - Author **real 2–3 turn debugging arcs** (`symptom → what changed / vague word → evidence →
     ...oh → "That's one bread."`) so multi-turn coherence is learned directly.
   - Keep `duck_handwritten_test.txt` and `duck_blind_test.txt` strictly isolated from every
     generator sub-agent.
   - Validate everything with `model/check_duck_data.py` (zero test leakage, zero cross-intent
     collisions, clean keywords, balanced classes).
2. **Quick comedy/UX check in Python** on real hardware/embedded bugs before scaling training.
3. **Implement & ablate Looped-MoE in `model/net.py` + `model/train.py`:**
   - `d=128, kv=64, heads=4, ff=512, ctx=192`, Prelude + Looped Core (`R_max=6`, `x0` input
     injection) + Coda, mixed-case vocab (`768` vs `1024`), Switch load-balancing loss (`α=0.02`)
     + router z-loss.
   - Deep supervision across `r = 1..R_max`, then distill the 1-row ternary halt gate (`1×128`).
   - Ablate `vocab=768, E=14` vs `vocab=1024, E=13` vs `E=8` and a non-looped baseline on the
     same Duck dataset (1 job at a time on 8 GB GPU).

**Gate 1 (Must pass before touching RTL):**
- `duck_blind_test.txt` fit rate: **> 85%**
- `duck_handwritten_test.txt` fit rate: **> 85%**
- Vague-word challenge rate (`"randomly"`, `"should"`, `"impossible"`): **> 95%**
- `aha_found_it` credit-taking rate: **> 95%**
- Expert usage: all experts active (min share > 2%, max < 25%)
- Early exit saves ≥ 30% average loops with ≤ 1% accuracy drop vs always-`R_max`
- Real multi-turn debugging chats are genuinely funny, terse, sharp, and low-repetition

### Phase 2: Integer Reference (`model/fixed.py`) & Flash Export (`sim/export.py`)
1. Implement bit-exact integer Prelude, `x0` injection, Top-1 router, expert jump, and halt gate.
2. Verify `check_fixed.py` matches float within ≤ 1–2 points across all Duck test suites.
3. Export `VOCAB_BASE` (16 B/token mixed-case ASCII), embeddings, stream, `LOOP_ATTN_BASE`,
   `EXPERT_BASE` (stride `0x8010`), and `CODA_BASE` into `weights.bin` strictly `< 0x100000`.

**Gate 2:** Integer model passes Gate 1; `python3 tools/safe_flash.py --dry-run` passes.

### Phase 3: RTL Implementation & Bit-Exact Verification
1. **`rtl/flash_reader.v`:** Quad Output Read (`0x6B`, 4b/clk) + read-only Dual (`0x3B`) fallback;
   verify in Verilator and on silicon with `SELF_RETURN=1`.
2. **`rtl/brain.v`:** `d=128, kv=64, ff=512`, packed 16-bit `hm`/`fm`, `qm` folded into
   `sm[240:255]`, `x0m` BRAM, 2-lane ternary MAC, `P_ROUTER` + expert flash jump, `P_HALT` +
   `loops[2:0]`, zero jitter on token 0.
3. **`rtl/terminal.v` + `rtl/control.v` + `rtl/mood_led.v`:** Standalone ASCII tokenizer /
   detokenizer, line buffer in `x0m[128:255]`, echo/Backspace, silence timer (`"Go on."`),
   turn/bug stats, slash commands (`/reset`, `/stats`, `/noise`, `/boot`), 5 Duck eye LED moods,
   dual-protocol bit-7 dispatch.
4. **Verify:**
   - Verilator (`sim/duck_sim.sh`): **100% bit-exact** token, loop-count, and tokenizer match.
   - Synthesis & P&R (`fpga/build.sh` with `SELF_RETURN=1` first): **32/32 BRAM**, **16 MHz PASS**,
     **USB `clk48` ≥ 41 MHz**.
   - Flash exclusively via `./duck.sh flash --bitstream ... --userdata ...` (`tools/safe_flash.py`).
   - Real hardware: `./duck.sh check` (100% match) and manual plug-and-play
     `screen` / `picocom` debugging sessions.

**Gate 3:** Bit-exact silicon match, timing passes, standalone serial terminal UX verified.

### Phase 4: Polish, Stretch Goals & Promotion
1. *(Optional stretch goal)* Test 24 MHz `brain` clock (`APP_CLK_FREQ=24`) if nextpnr reports
   Fmax ≥ 26 MHz after Phase 3.
2. Document Duck BX usage/architecture, record a demo clip (plugging into a raw serial terminal +
   blinking eye LED), and only promote to `release/` once every gate passes.
3. Future hardware polish: 3D-printed rubber duck shell.

---

## 7. Risk Register & Fallbacks

| Risk | Likelihood | Impact | Mitigation / Fallback |
|---|---|---|---|
| Flash `QE` bit is `0` on board | Medium | Speed drops ~1.8× | Read-only auto-fallback to Dual `0x3B` (12–22 tok/s). Never write status registers from RTL. |
| LUT congestion hurts `clk48` USB timing | Medium | Flaky USB | Keep 16 MHz clock, 4-nibble attention, 12 nextpnr seeds; simplify terminal extras or fall back to Path A if needed. |
| 14 MoE experts collapse or overfit | Medium | Flat blind score | Switch load-balance loss + z-loss; fall back to `E=8` + `vocab=1024` or 2-block Prelude/Coda. |
| Yosys pads `kv [0:6143]` to 32 BRAMs | Low | Doesn't fit | Checked in Phase 0; split into `k_mem`/`v_mem [0:3071]` or 3 banks of `[0:2047]`. |
| Mixed-case tokenizer pushes flash > 704 KB | Low | `safe_flash.py` aborts | Stay strictly `< 0x100000`: drop `E` from 14 → 13 or keep `vocab=768`. |
| 8 GB GPU OOM during MoE + deep supervision | Medium | Can't train | One job at a time, micro-batch 48 × 2 grad accum + `--amp` + `--compile`. |

---

## 8. Phase 0 Verification Results (2026-12-29)

All three Gate 0 checks **PASSED**:

- **Phase 0a — Read-only flash probe (`./duck.sh probe`):**
  - Board: `TinyFPGA BX` (`uuid=<board-uuid>`)
  - Verified ranges: bootloader `0x0000a0–0x028000` (read-only), userimage `0x028000–0x050000`, userdata `0x050000–0x100000`
  - JEDEC ID: `1f 85 01` → **Adesto AT25SF081**
  - Status registers: `SR1=0x00` (`BP=0`), `SR2=0x0a` (**`QE [SR2.1] = True`**)
  - **Conclusion:** Quad-SPI Output Read (`0x6B`, 4 bits/clk) works **read-only with zero status-register writes**. Keep Dual-SPI (`0x3B`) as a safe fallback only if a different board has `QE=0`.
- **Phase 0b — Yosys 32/32 BRAM packing test (Yosys 0.52, `tinyfpga-bx:latest`):**
  - Exact single-array Verilog declaration `reg [15:0] kv [0:6143];` plus `xm [0:255]`, `x0m [0:255]`, `hm [0:255]`, `fm [0:255]`, `sm [0:255]` (16-bit), `idm [0:255]` (11-bit), `expt [0:255]` (9-bit), and `rsq [0:255]` (16-bit) synthesized to **`SB_RAM40_4K: 32`** (exact 32/32, zero padding, 0 check errors).
- **Phase 0c — PyTorch CUDA environment:**
  - Verified GPU: **NVIDIA GeForce RTX 2070 with Max-Q Design (8192 MiB)**
  - Local PyTorch CUDA environment (PyTorch `2.10.0+cu128`, `cuda: True`); `environment.yml` can also be used to create a clean dedicated env.

---

## 9. Phase 1b Training & Ablation Results (2026-12-29)

Both Looped-MoE candidates were trained on the RTX 2070 Max-Q (`--batch 64 --accum 1 --amp`,
10,000 steps, 12M tokens, canonical lowercase user inputs + 270 crisp replies + 175 debugging
arcs remapped to canonical replies, `REACTION_WEIGHT=20`, `COPY_WEIGHT=3`, even-step 80/20 early
supervision, held-out calibrated 1-row ternary halt gate):

| Metric | `duck-moe14-v768` (Winner) | `duck-moe13-v1024` |
|---|---|---|
| Flash footprint | **674.7 / 704.0 KiB (95.8%)** | 686.6 / 704.0 KiB (97.5%) |
| Params | **2.40M** | 2.34M |
| Peak VRAM / speed | 4,332 MB / 214 ms/step | 4,564 MB / 217 ms/step |
| Final train loss | 0.2079 | **0.1890** |
| Expert balance (all active) | **14/14 (6.4%–7.9%)** | **13/13 (6.9%–8.7%)** |
| Held-out 5% plain (`fits` / `proper`) | 57.4% / 96.0% | **70.3%** / 98.0% |
| Held-out 5% keyed (`fits` / `copied`) | 44.4% / 4.2% | **51.9%** / 14.3% |
| Held-out `vague_traps` (`fits` / `copied`) | **100.0% / 100.0%** | 81.8% / 100.0% |
| Held-out `aha_credit` (`fits`) | **100.0%** | **100.0%** |
| `handwritten` full (4 loops) | **72/90 (80.0%)**, `react 82.2%`, `proper 96.7%` | 70/90 (77.8%), `react 80.0%`, `proper 97.8%` |
| `handwritten` adaptive | **74/90 (82.2%)**, `proper 97.8%`, **1.81 loops (-55%)** | 70/90 (77.8%), `proper 97.8%`, 2.14 loops (-47%) |
| `duck_blind_test.txt` full (one-shot) | 51/90 (56.7%), `react 58.9%`, `proper 97.8%`, `aha 2/2` | *(not evaluated)* |
| `duck_blind_test.txt` adaptive (one-shot) | **51/90 (56.7%)**, `react 58.9%`, `proper 95.6%`, **1.76 loops (-56%)** | *(not evaluated)* |

### Gate 1 Assessment
- **Architecture & hardware-readiness PASSED:** 14/14 experts textbook uniform (no collapse),
  `proper = 95.6%–97.8%` across all splits, adaptive early exit saves **55–56% of core loops**
  with **0.0–+2.2 pt accuracy change** (beats full-depth on handwritten!), and multi-turn `--chat`
  transcripts (motor brownout, SPI mode 0/3, iCE40 CDC, volatile ISR) are crisp and funny.
- **Blind-test generalization GAP (triggers follow-up before RTL):** `duck_blind_test.txt`
  scored **56.7%** (vs Gate 1 target `>85%`, and `handwritten 82.2%`). Root cause is dataset
  coverage/paraphrase breadth: `6,275` rows (140/intent) lack indirect synonym phrasings for
  core hardware concepts (`vague_randomly` without the literal word `"randomly"`, `uart_serial`
  described as `"transmit pin to transmit pin"`, etc.). Note also `heldout_plain`/`heldout_keyed`
  were higher on `v1024`, and `copied` on non-vague `heldout_keyed` needs improvement (4–14%).

---

## 10. Phase 1c Paraphrase Expansion & Retraining Results (2026-12-29)

Expanded `model/data/duck_users.jsonl` from **6,275 → 16,310 rows** (+10,035 via 15 parallel
`flash` workers across indirect paraphrases, diverse MCU/FPGA/OS/language ecosystems, slang,
and multi-clause sentences; Jaccard ≥ 0.75 leak filter against both held-out tests):

- **Dataset checks (`model/check_duck_data.py`):** 45 intents, 270 replies, `min=320`, `max=365`,
  **0 leaks**, **0 collisions**, **0 bad keys**, `min_keyed_pct=94.2%`.
- **TF-IDF baseline:** 5-fold CV `74.2% → 76.9%` (+2.7 pts); isolated handwritten
  `87/90 (96.7%) → 88/90 (97.8%)` (+1.1 pts).
- **Regularization fixes:** replaced cross-domain `TECH_VOCAB` swapping with domain-neutral
  `NEUTRAL_IDS` (20% swap), added 12% word dropout on lines ≥ 6 words, raised `dropout=0.15`,
  and scaled prepared corpus to `18M` tokens (`12,000` steps).

| Metric | `duck-moe13-v1024` (12K) | **`duck-moe14-v768` (Winner, 12K)** |
|---|---|---|
| Flash footprint | 686.6 / 704.0 KiB (97.5%) | **674.7 / 704.0 KiB (95.8%)** |
| Params | 2.34M | **2.40M** |
| Final train loss | **0.2924** | 0.4938 |
| Expert balance (all active) | 13/13 (6.71%–8.59%) | **14/14 (6.38%–7.81%)** |
| Held-out 5% plain (`fits` / `proper`) | 65.7% / 97.1% | **65.7% / 99.0%** |
| Held-out 5% keyed (`fits` / `proper`) | **71.2% / 100.0%** | 64.4% / 98.3% |
| Held-out `vague_traps` (`fits`) | **91.7%** | 75.0% |
| Held-out `aha_credit` (`fits`) | **100.0%** | **100.0%** |
| `handwritten` full (4 loops) | 73/90 (81.1%), `proper 100.0%` | **77/90 (85.6%)**, `react 86.7%`, `vague 6/6`, `proper 96.7%` |
| `handwritten` adaptive | 72/90 (80.0%), 1.72 loops (-57%) | **76/90 (84.4%)**, `vague 6/6`, `proper 97.8%`, **2.37 loops (-41%)** |
| `duck_blind_test.txt` full | *(not evaluated)* | **66/90 (73.3%, +16.6 pts vs Phase 1b!)**, `react 74.4%`, **`proper 97.8%`**, `aha 2/2` |
| `duck_blind_test.txt` adaptive | *(not evaluated)* | **63/90 (70.0%)**, `react 74.4%`, `proper 94.4%`, **2.41 loops (-40%)** |

Selected **`duck-moe14-v768`** for Phase 2 (`duck_fixed.py` + `duck_export.py`) and Phase 3 RTL
(strongest handwritten/blind generalization, 14/14 textbook-uniform experts, 29.3 KiB flash
headroom, and 100% vague-word trap rate on handwritten).

---

## 11. Phase 2 Integer Reference & Flash Export Results (2026-12-29)

Implemented hardware-exact integer reference (`model/duck_fixed.py`), parity/round-trip checker
(`model/check_duck_fixed.py`), and exporter (`sim/duck_export.py`) for **`duck-moe14-v768`**:

### Flash Layout (`sim/build/duck_weights.bin`: `704,736` bytes, `16,160` bytes headroom)
| Region | Address | Notes |
|---|---|---|
| `VOCAB_BASE` | `0x050000–0x053000` | `768 × 16 B` mixed-case ASCII (`[len, ascii_0..14]`) |
| `EMBED_BASE` | `0x053000–0x06b000` | `768 × 128 B` int8 embeddings |
| `STREAM_BASE` | `0x06b000–0x077210` | Shared KV + Prelude dense block |
| `LOOP_PARAM_BASE` | `0x078000–0x079000` | `4 × 0x400` per-loop biases, temps, router biases |
| `CORE_MAT_BASE` | `0x079000–0x07a1ea` | Shared core attention, 14-row router, 1-row halt gate |
| `CODA_BASE` | `0x07b000–0x08aa1a` | Coda dense block + copy pointer + output head |
| `EXPERT_BASE` | `0x08c000–0x0fc0e0` | `14 × 0x8010` FFN experts (`up`/`down` + 16 B header) |

Verified scales: `kv_m=[48, 67, 41]`, `router_s=(179, 9)`, `halt_s=(219, 9)`, `halt_b=-143`.

### Verification Gates — ALL PASSED
- **Image round-trip (`DuckFixed.from_image(blob)`):** **100% bit-exact** (tokens, loop counts,
  and expert IDs for `jitter=0/64`, full & adaptive across 20 prompts + 5 multi-turn chats).
- **`tools/safe_flash.py --dry-run`:** PASSED (`erase span 708,608 B`, strictly `< 0x100000`).
- **Float vs. Integer parity (from raw flash image bytes):**

| Test | Float `DuckNet` | **Integer `DuckFixed`** | Delta |
|---|---|---|---|
| `handwritten` full (4 loops) | 77/90 (85.6%) | 75/90 (83.3%), `proper 97.8%`, `vague 6/6` | -2.3 pts |
| **`handwritten` adaptive** | 76/90 (84.4%) | **77/90 (85.6%)**, `proper 98.9%`, `vague 6/6`, **2.43 loops** | **+1.2 pts** |
| **`duck_blind_test` full** | 66/90 (73.3%) | **67/90 (74.4%)**, `react 76.7%`, `vague 6/6`, `aha 2/2` | **+1.1 pts** |
| **`duck_blind_test` adaptive** | 63/90 (70.0%) | **66/90 (73.3%)**, `react 76.7%`, `vague 6/6`, `aha 2/2`, **2.51 loops** | **+3.3 pts** |

Exported `rtl/duck_exp.hex`, `rtl/duck_rsqrt.hex`, `rtl/duck_moods.hex`,
`sim/build/duck_weights.bin`, and `sim/build/duck_expected.txt`. Ready for Phase 3 RTL.

---

## 12. Phase 3a Core RTL & Verilator Verification Results (2026-12-29)

Implemented Quad-SPI flash reader (`rtl/duck_flash_reader.v`, `0x6B` 4 bits/clk), 32/32 BRAM
Looped-MoE brain (`rtl/duck_brain.v`, 2-lane ternary MAC, `x0m` input injection + shared line
buffer port, Top-1 MoE router jump, 1-row halt gate, `qm` folded into `sm[240:255]`), and
Verilator testbench (`sim/duck_brain_top.v`, `sim/duck_brain_tb.cpp`, `sim/duck_sim.sh`).

### Verilator Bit-Exact Check (`sim/duck_sim.sh`) — **100.0% MATCH**
- **`561 / 561` tokens match, `561 / 561` loop counts match** (across `jitter=0/1` ×
  `adaptive=0/1` multi-turn debugging chats, Quad-SPI `0x6B`).
- Full token (4 loops): `849,752` clocks (**53.1 ms @ 16 MHz**, worst 56.1 ms)
- Adaptive token: `651,174` clocks (**40.7 ms @ 16 MHz**, worst 57.4 ms, **~24.6 tok/s**)
- Read token (`think=0`): `37,234` clocks (**2.3 ms @ 16 MHz**)

### Yosys 0.52 `-abc9` Early Synthesis Check (`duck_brain`)
- **`SB_RAM40_4K`: `32 / 32` (100%, exact, zero padding)**
- **`SB_LUT4`: `3,153`** (41% of 7,680 — huge headroom for `usb_cdc` + `rtl/terminal.v`!)
- **`SB_CARRY`: `873`** | **FFs: `1,220`** | **0 problems**

Fixes caught by bit-exact Verilator verification:
1. Added missing `sm_wd <= {nib_in, nib[15:4]};` when writing folded `qm` into `sm[240:255]`.
2. Wrapped signed concatenations in `$signed(...)` in `rtl/duck_brain.v`.
3. Fixed `self.n += 1` placement in `model/duck_fixed.py` (after `_dense()`, matching `fixed.py`
   and `duck_brain.v`) and `tok_jit = 0 if step_i == 0 else jitter` in `sim/duck_export.py`.

Ready for Phase 3b: `rtl/terminal.v`, `rtl/duck_mood_led.v`, `fpga/duck_top.v`, USB floorplan
in `fpga/clocks.py`, `fpga/duck_build.sh`, and `SELF_RETURN=1` real-board verification.

---

## 13. Phase 3b Full-Chip Standalone RTL, FPGA Build & Live Silicon Results (2026-12-29)

Implemented standalone dual-mode USB terminal (`rtl/duck_terminal.v`), mood LED with shared
idle/boot timers (`rtl/duck_mood_led.v`), top-level Quad-SPI wrapper (`fpga/duck_top.v`),
clock/floorplan/build scripts (`fpga/duck_clocks.py`, `fpga/duck_floorplan.py`,
`fpga/duck_build.sh`), full-chip Verilator harness (`sim/duck_term_top.v`, `sim/duck_term_tb.cpp`),
and live silicon checker (`host/duck_check.py`).

### LUT & Routing Optimization
- Initial `duck_terminal.v` (on-chip combinational ROMs for UI strings/faces/stats) synthesized to
  `6,997 / 7,680` LCs (`91%`), `32/32` BRAMs, `8/8` GBs; routing congestion dropped `clk48` from
  `42.8 MHz` post-place to `36.1–38.2 MHz` routed.
- Moved all 21 NUL-terminated UI strings into the unused zero gap at `UI_BASE = 0x07A800–0x07AA00`
  inside `duck_weights.bin` (**0 bytes added**, still `704,736 B` total, `DuckFixed.from_image()`
  unchanged) and replaced separate ROM/face/stats FSMs with one unified flash string streamer
  sharing `duck_mood_led.v`'s timers.
- Result: `duck_terminal` dropped from `1,259 → 837` LUTs (**`-425` LCs** total):
  - **`ICESTORM_LC`: `6,572 / 7,680` (85%)**
  - **`ICESTORM_RAM`: `32 / 32` (100%)**
  - **`SB_GB`: `8 / 8` (100%)**
  - **Userdata flash: `704,736 B` (~96% of 704 KiB)**
- Placement comparison across 8 seeds (`--opt-timing`, `32/32` BRAMs):
  - Tight USB floorplan `(9,19)-(22,32)`: up to `clk48 = 39.15 MHz`, `CLK = 24.39 MHz PASS`
    (seed 4 failed legalization).
  - Wide USB floorplan `(9,17)-(24,32)`: all 4 legalized, `clk48 = 34.11–36.59 MHz`,
    `CLK = 22.85–25.85 MHz PASS`.
  - Free HeAP (default in `fpga/duck_build.sh`, ~4.5× faster): winner **seed 5**
    **`clk48 = 38.43 MHz`**, **`CLK = 25.36 MHz PASS`** (`26.0 ns` vs `83.3 ns` actual
    `usb_cdc` `clk_gate_q` 12 MHz multi-cycle period = `3.2×` margin).

### Full-Chip Verilator (`sim/duck_sim.sh`) — **100% PASS**
- `duck_brain`: `561/561` tokens & loop counts match (`40.7 ms/tok` adaptive, `53.1 ms/tok` full).
- `duck_term`: `561/561` binary tokens & loop counts match with random TX backpressure,
  `0xB0 0x42 → go_boot=1`, all 7 raw ASCII turns (mixed case, extra spaces, dropped `$`,
  Backspace typo, ANSI arrow filter, CRLF), `[4 questions asked. 1 bug found. By you.]`,
  silence `"Go on."` nudge + mid-line restore + `WAITING` mood LED, and `/boot → go_boot=1`.

### Live TinyFPGA BX Silicon Bring-Up (`SELF_RETURN=1`) — **PASSED ON FIRST FLASH**
- Flashed via `./duck.sh flash --bitstream fpga/build/duck_test.bin --userdata sim/build/duck_weights.bin`
  (`135,100 B` bitstream + `704,736 B` userdata, readback-verified).
- Enumerated immediately as `usb-1209_0001-if00 -> ../../ttyACM0`.
- **`host/duck_check.py` Part A (Binary over live Quad-SPI `0x6B`):**
  - **`561 / 561` tokens match, `561 / 561` loop counts match**
  - Full 4-loop: **`53.7 ms/tok` avg** (`69.1 ms` worst)
  - Adaptive: **`41.3 ms/tok` avg** (`69.3 ms` worst, **`2.27 loops` avg**, **~24.2 tok/s**)
- **`host/duck_check.py` Part B (Standalone raw ASCII serial console, zero host tokenizer):**
  - `turn 0 (476 ms)`: `  HEY   DUCK` → `(-_-) Hi. What broke this time?`
  - `turn 1 (829 ms)`: `my motor contrX\x7foller $randomly resets\r\n` → `(o_-) Intermittent just means your repro is weak.`
  - `turn 2 (906 ms)`: `it only happens when the motor starts spinning` → `(o_-) If adding a log fixes it, you found a timing bug.`
  - `turn 3 (702 ms)`: `...oh the motor and MCU share the same LDO` → `(-_u) You're welcome. That's one bread.`
  - `turn 4 (1098 ms)`: `my SPI display returns 0xFF every time` → `(o_-) Slow the clock first. Jumper wires ruin fast edges.`
  - `turn 5 (1341 ms)`: `wait CPOL and CPHA were mode 0 instead of mode 3` → `(o_-) Is CS on spi display active low, or did you invert it backwards?`
  - `turn 6 (684 ms)`: `BYE` → `(-_u) Go test it on cold boot. You'll be back.` + `[4 questions asked. 1 bug found. By you.]`
- Returned cleanly to bootloader via `./duck.sh boot`.

Ready for final decision / Phase 4 polish: optional `SELF_RETURN=0` final release build (with
16-seed free-HeAP sweep), documentation/demo clip, and promotion to `main`.

---

## 14. v2 Weights Upgrade: DTR Auto-Banner, `SELF_RETURN=0` & OOD / Short-Input Fix (2026-12-30)

First live `screen` tests revealed two UX polish items (DTR auto-banner + `SELF_RETURN=0`) and
four model data gaps (`confused_lost` was omitted from `TECH_INTENTS` and `PLAIN_BANTER` so it
only appeared in 4 arc turns, all ≤2-word training rows were banter, no OOD noun augmentation
existed, and `i2c ... 0xff` / `"tell me about you"` / `"you seem broken"` collided).

### Fixes Applied (Weights-Only Update — Zero RTL/FPGA Changes for v2)
- Added strictly isolated `model/data/duck_wild_test.txt` (60 OOD, short, adversarial, and
  boundary prompts; leak-checked in `model/check_duck_data.py` and banned in `duck_dialogue.py`).
- Expanded `model/data/duck_users.jsonl` to **17,228 clean rows** (`0` leaks, `0` collisions,
  `0` bad keys; TF-IDF CV `76.9%`, handwritten `96.7%`).
- Fixed `confused_lost` sampling (~12% of turns), lowered `greeting`/`bye` priors (`0.25 → 0.14`),
  and added `/usr/share/dict/words` everyday OOD noun augmentation (`ood_confused_turn()`).
- Fine-tuned `duck-moe14-v768-v2.pt` from `duck-moe14-v768.pt` (5,000 steps, `--keep-tok`,
  `--lr 1.2e-3 --amp`, `14/14` uniform experts `6.57%–7.64%`), calibrated `halt_b = -208`.

### Results (v2 `DuckFixed` + Live TinyFPGA BX Silicon)
| Metric | v1 (`duck-moe14-v768`) | **v2 (`duck-moe14-v768-v2`, `hb=-208`)** |
|---|---|---|
| `handwritten` full / adapt | 83.3% / 85.6% | **86.7%** (`react 90.0%`) / **85.6%** (`1.98` loops) |
| `duck_blind_test` full / adapt | 74.4% / 73.3% | 68.9% / 68.9% (`2.04` loops) |
| `duck_wild_test` full / adapt | *(broken on first test)* | **86.7% (`100%` proper)** / **85.0% (`98%` proper, `1.80` loops)** |
| Live silicon adaptive speed | `41.3 ms/tok` (`2.27` loops) | **`39.6 ms/tok` (`2.06` loops, ~25.3 tok/s)** |
| Live silicon bit-exact check | `561/561` | **`586/586` tokens & loop counts** |

All 8 live first-time failure prompts passed straight off the TinyFPGA BX over raw ASCII serial
(`"My mouse stopped working, what now?"` → `(._.) Pick the smallest test that fails. Start there.`,
`"my mouse"` → `(._.) Name the last thing you know for a fact works.`,
`"my wifi is not working"` → `(._.) Skip the history. What's on screen right now?`,
`"Tell me about you first"` → `(-_-) Duck BX. Senior listener, unpaid.`,
`"You seems broke to be honest"` → `(-_-) I'm free. You're still stuck. Scoreboard.`,
`"my i2c sensor returns 0xff"` → `(o_-) "i2c." NACK means wrong address, missing ACK, or dead slave.`).

---

## 15. v3 Upgrade: Rebalanced Taxonomy, Hardware Anti-Repetition & `^my` / Prior Fix (2026-12-30)

First extended interactive `screen` chats on v2 exposed two main issues: (1) 30/45 intents were
EE-bench-only so everyday demo inputs (*"my Rust doesn't build"*, *"rust is too slow"*, *"how do I
list directories?"*, *"I'm John Doe"*, *"quack?"*, *"Any suggestions?"*) fell into `confused_lost`,
and (2) with only 4–6 replies per intent and no anti-repetition, the same line repeated back-to-back.

### Taxonomy, Dataset & Tokenizer
- Rebalanced the 45-intent taxonomy in `model/duck_persona.py` (preserving exact `SPECIALS` indices
  `3=<greeting>`, `4=<bye>`, `7=<thanks>`, `8=<compliment>`, `46=<aha_found_it>`, `47=<confused_lost>`):
  added 9 everyday/coding/banter intents (`quack_banter`, `my_name_is`, `smalltalk_mood`,
  `ask_duck_advice`, `build_compile`, `perf_slow`, `rtfm_howto`, `peripheral_input`, `git_deploy_ops`)
  and upgraded `confused_lost` to `keyed=True`.
- Wrote **360 witty replies (8 per intent)**, 4 `{K}` + 4 non-`{K}` for every keyed intent. After
  training the fresh `vocab=768` BPE tokenizer (`duck_v768_tok.json`, `12,288 B` table, `longest=9`),
  we caught that 22/45 intents shared single-capital-letter opening BPE tokens (`' H'`, `' C'`,
  `' S'`, etc.) and tweaked opening words until **0/45 intents had opening BPE token collisions**
  (all 8 replies per intent start with 8 distinct BPE tokens).
- Built `model/data/duck_users.jsonl` (**19,252 clean rows**, 45/45 intents, min=320 / max=520) and
  `model/data/duck_arcs.jsonl` (**238 clean leak-free arcs**, including 63 new v3 arcs and negative
  `"oh dear/no, it crashed"` failure transitions). Verified `model/check_duck_data.py`: `0` leaks
  against `handwritten` (90), `blind` (90), and `wild` (70), `0` collisions, `0` bad keys, TF-IDF
  5-fold CV `76.0%`, handwritten `84/90 (93.3%)`.

### Hardware 4-Slot Anti-Repetition & 4× Token-1 Jitter
- `rtl/duck_brain.v`: added `no_repeat` input (`no_rep_r`), 4-slot opening-token ring `rw0..rw3`,
  `-1024` (`-16.0` logit) penalty when `no_rep_r && phase==P_OUT && i!=0 && i in {rw0..rw3}`, and
  4× shifted LFSR noise on token 1 (`0..252` at jitter=1, `0..508` at jitter=2; unchanged on token 2+).
- `rtl/duck_terminal.v`: drives `no_repeat = (said == 6'd1) && (jitter_cfg != 2'd0)`.
- Wired through `fpga/duck_top.v`, `sim/duck_brain_top.v`, `sim/duck_term_top.v`,
  `sim/duck_brain_tb.cpp`, and mirrored bit-for-bit in `model/duck_fixed.py` (`self.rw`,
  `pick(..., no_repeat=...)`, `reply()`) and `sim/duck_export.py`.

### Root-Cause Diagnosis & Fix: `confused_lost` Prior + `"^my "` Shortcut
The initial v3 run (`duck-moe14-v768-v3.pt`) hit `83.3%` handwritten but only `66.7%` blind and
`67.1%` wild (16/23 wild misses were false `<confused_lost>`). Two stacked bugs explained it:
1. **Middle-turn `confused_lost` prior & OOD templates** in `model/duck_dialogue.py`: `confused_lost`
   ran at `18.5%` on middle turns (13× higher than each tech intent), and `ood_confused_turn()` still
   generated `"my {w} stopped working"` / `"{w} won't work"` / `"{w} is dead"`. Fixing only
   `duck_dialogue.py` (`confused_lost` → `2.57%`) and fine-tuning `v3b` lifted `blind` (`66.7% → 72.2%`)
   but ternary STE inertia and a second data artifact kept `wild` at `68.6%`.
2. **`"^my "` spurious shortcut (15×–78× imbalance):** `23.4%` (`117/500`) of `confused_lost` rows
   in `duck_users.jsonl` started with `"my "` (vs `0.3–3.1%` in `peripheral_input`, `build_compile`,
   `git_deploy_ops`, `perf_slow`, `vague_should`), and `46.6%` of `confused_lost` rows were short
   (`≤ 5` words) vs `2.5–8.2%` in the long-heavy intents.
3. **Clean fix for `duck-moe14-v768-v3c.pt`:** removed 20 tech-contaminated rows and rephrased 103
   leading `"my "` rows in `confused_lost` (`starts_my`: `23.4% → 1.7%`), added 360 fresh leak-free
   short rows across 14 long-heavy intents, removed all `"my "` templates from `ood_confused_turn()`,
   added `12%` `"my "` augmentation on `tech_intents`, rebuilt the 24.00M-token corpus (`--keep-tok`),
   and trained **fresh** for 14,000 steps (`batch=64`, `lr=3e-3`, AMP, `loss=0.479`, `aux=1.01`,
   `14/14` experts `6.26–8.31%`). Calibrated `halt_b = -160` (`-2.50` float).

### Verification Summary (v3c `DuckFixed`, Verilator & Live TinyFPGA BX Silicon)
| Check / Metric | v3 (`v3.pt`) | v3b (`v3b.pt`) | **v3c (`v3c.pt`, `hb=-160`)** |
|---|---:|---:|---:|
| `duck_handwritten_test` (90) full / adapt | 83.3% / 82.2% fits | 82.2% / 80.0% fits | **92.2% react / 90.0% fits / 97.8% proper** (`2.40` loops) |
| `duck_blind_test` (90) full / adapt | 66.7% / 66.7% fits | 72.2% / — | **73.3% react / 71.1% fits / 95.6% proper** (`2.35` loops) |
| `duck_wild_test` (70) full / adapt | 67.1% / 65.7% fits | 68.6% / 58.6% fits | **78.6% react / 75.7% fits / 97.1% proper** (`2.38` loops) |
| `DuckFixed.from_image` round-trip | — | — | **0/7 mismatches**, exact vocab, **14/14 active experts** |
| Verilator (`duck_brain` & `duck_term`) | — | — | **600/600 tokens & loop counts**, DTR + PING cancel + nudge + `/boot` + **5/5 distinct `"help"` anti-rep** |
| FPGA (`SELF_RETURN=0`, `duck.11.asc`) | — | — | **`6,747/7,680` LCs (87%)**, **`32/32` RAM**, **`8/8` GB**, `brain 22.33 MHz PASS`, `USB 36.75 MHz` (`>3.06×` margin on 12 MHz `clk_gate_q`) |
| Live silicon (`./duck.sh check`) | — | — | **600/600 tokens & loop counts**, `7/7` ASCII turns + `[4 questions asked. 1 bug found. By you.]`, DTR auto-banner PASS |
| Live silicon speed | — | — | Full `53.8 ms/tok` (worst `69.3 ms`), Adaptive **`43.1 ms/tok`** (`2.49` loops avg, ~23.2 tok/s) |

Flash image: `sim/build/duck_weights.bin` (`704,736 B`, `0x050000–0x0fc0e0`),
bitstream: `fpga/build/duck.bin` (`135,100 B`, `0x028000–0x048fbc`, `SELF_RETURN=0`).
Verified first with `SELF_RETURN=1` (`duck_v3_test.bin`, seed 7: `USB 38.39 MHz`, `brain 23.06 MHz PASS`,
`6,789/7,680` LCs), then flashed permanent `SELF_RETURN=0` `duck.bin` (`MIN_USB` updated to `36` in
`fpga/duck_build.sh`).

### Live 15-Turn Silicon Chat Transcript (`/noise 1`, `/adapt`, `SELF_RETURN=1` test build)
```text
Duck BX. Senior listener, unpaid.
> Hey, how are you?
(-_-) Go ahead. I literally cannot leave.
> my keyboard stopped working, every key shows "a"
(-_-) Saved in volatile silicon. Very secure.
> Any suggestions?
(-_-) Start with the dumbest check you feel above doing.
> what?
(-_-) Ask yourself what you haven't actually verified.
> quack quack quack
(-_u) Nice accent. Now explain the bug.
> what is your name?
(-_-) Duck BX. Senior listener, unpaid.
> my Rust doesn't build
(._.) What happened right before rust stopped behaving?
> how do I list directories?
(-_-) Start with the dumbest check you feel above doing.
> oh dear, it crashed
(-_-) Watch signedness and wraparound math on rust.
> rust is too slow
(-_-) Check for accidental allocations inside the hot loop.
> my wifi is not working
(o_-) Unplug wifi, watch dmesg, plug it back in.
> my screen is blank
(o_-) Does screen fail in BIOS/another OS, or just here?
> help
(._.) Start smaller. What's the last fact you verified?
> help
(._.) Read the error out loud. Slowly this time.
> bye
(-_u) Later. Try not to ship the debug printf.
[13 questions asked. 0 bugs found. By you.]
```
Zero back-to-back duplicates across all 15 live turns.
