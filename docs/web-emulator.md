# Web Emulator Guide

The **Duck BX browser emulator** runs the exact same model and fixed-point arithmetic as the TinyFPGA BX (`iCE40LP8K`) in pure client-side JavaScript — **no backend, no cloud, no floating-point approximation**.

- **Live site:** [www.madebytokens.com/duck-bx](https://www.madebytokens.com/duck-bx/)
- **Source directory:** [`web/`](../web/)
- **Weights executed:** the exact 689 KiB [`release/duck_weights.bin`](../release/duck_weights.bin) flash image (`704,736` bytes)

---

## File Architecture

| File | Responsibility |
|---|---|
| [web/duck_core.js](../web/duck_core.js) | Bit-exact integer port of `model/duck_fixed.py` and `rtl/duck_brain.v` (flash image unpacker, `EXP`/`RSQRT` tables, shared KV projection, Prelude, 4-loop Top-1 Sparse-MoE core, halt gate, Coda, 3-gram copy pointer, LFSR jitter, `rw0..rw3` anti-repetition ring). |
| [web/duck_terminal.js](../web/duck_terminal.js) | Bit-exact port of `rtl/duck_terminal.v` and `rtl/duck_mood_led.v` (`UI_BASE` string decoder, ANSI/backspace/normalizer, on-chip greedy longest-match flash tokenizer, slash commands, BCD stats review, and 60 fps LED waveform function). |
| [web/app.js](../web/app.js) | UI controller: weight fetching (`./duck_weights.bin` → `../release/duck_weights.bin`), drag-and-drop / file picker, serial console, slash-command chips, silence nudge timer, LED animation loop, and live Silicon X-Ray updates. |
| [web/index.html](../web/index.html) | Zero-dependency page layout (virtual hardware strip, serial console, Silicon X-Ray panel, expectations footer). |
| [web/style.css](../web/style.css) | Dark matte PCB / phosphor-amber & teal responsive styling. |
| [web/verify_emulator.mjs](../web/verify_emulator.mjs) | Node.js verification suite checking LUTs, 600/600 tokens/loops/experts, 7/7 ASCII console turns, and 5/5 anti-repetition. |
| [.github/workflows/pages.yml](../.github/workflows/pages.yml) | CI gate running `node web/verify_emulator.mjs` before assembling `_site/` and deploying to GitHub Pages. |

---

## How Bit-Exact Arithmetic Works in JavaScript

JavaScript numbers are IEEE-754 doubles (exact integers up to `2^53`), and JS bitwise operators truncate to 32-bit signed ints. To match Python (`model/duck_fixed.py`) and Verilog (`rtl/duck_brain.v`) bit-for-bit on every token:

- **Signed rounded right shifts (`mulScalar`):** uses a precomputed `POW2` table with `Math.floor((x * m + POW2[s - 1]) / POW2[s])`, matching floor-toward-`−∞` arithmetic shift `(x * m + (1 << (s - 1))) >> s` without 32-bit overflow.
- **Exact RMSNorm bit-length (`bitLength`):** computes `sumSq` as a 53-bit integer (max `128 × 32768² ≈ 2^37`) and finds `bit_length()` via two-word `Math.clz32` instead of `Math.log2` (avoiding floating-point boundary rounding at powers of 2).
- **Direct flash-layout unpacking (`DuckCore.fromImage`):** parses `VOCAB_BASE`, `EMBED_BASE`, `STREAM_BASE`, `LOOP_PARAM_BASE`, `CORE_MAT_BASE`, `UI_BASE`, `CODA_BASE`, and `EXPERT_BASE` directly from raw bytes:
  - 2-bit MSB-first ternary unpacking (`0→0, 1→1, 2→2, 3→-1`).
  - `kv_stack` shape `(2*KV, 3, D)` split along axis 1 into `kv_w[0..2]` (`128 × 128`).
  - Big-endian signed 16-bit biases (`>i2`).
- **Exact candidate order for LFSR sampling:** copy-pointer candidates are walked oldest-to-newest (`d = count - 1 .. 0`, only `typed` slots), followed by vocabulary tokens `0..767`, advancing the 16-bit LFSR (`0xACE1`, tap `0xB400`) on every candidate identically to `rtl/duck_brain.v`.
- **Exact console & UI decoding:** `formatUiString()` interprets the embedded `0x01..0x06` BCD/plural markers inside `UI_BASE`, `preprocessRawLine()` handles ANSI escapes + backspace + the 126-byte line limit, and `tokenizeFlash()` performs greedy longest-match scanning over tokens `48..767`.

---

## Emulator vs Real Hardware

| Aspect | Browser Emulator | Real TinyFPGA BX (`iCE40LP8K`) |
|---|---|---|
| Weights & math | Exact `duck_weights.bin`, integer bit-exact | Exact `duck_weights.bin`, integer bit-exact |
| Speed | **16 MHz** mode paces each token at `25.0 + 7.2 × loops` ms; **Instant** runs at full JS speed (`~7.7 ms/tok` in Node.js) | `43.1 ms/tok` adaptive (`2.49` avg loops) · `53.8 ms/tok` full 4-loop |
| LFSR stirring | Stirs on submit in interactive mode when `/noise > 0` (off in verification suite and `/noise 0`) | Stirs every idle 16 MHz clock when `/noise > 0` |
| `/boot` | Locks console in virtual bootloader until you click **Power-Cycle** | Executes `SB_WARMBOOT` back into USB bootloader (`1209:2100`) |
| Transport | In-page console (`115200 8N1` styling) | USB CDC serial (works with any terminal, zero host software) |

---

## Using the UI & Silicon X-Ray

- **Virtual Hardware Strip:**
  - Animated **Eye LED** running `evalMoodLed()` at 60 fps with the exact `rtl/duck_mood_led.v` waveforms (`deadpan`, `skeptical`, `smug`, `alert`, `waiting`, and thinking flicker).
  - Live toggles for **Depth** (`Adaptive` / `4 Loops`), **Noise** (`0` / `1` / `2`), **Speed** (`16 MHz` / `Instant`), and **Nudge** (authentic `16.8 s` silence nudge `"(._.) Go on."`).
  - **KV Cache** fill bar (`0–192` tokens) and **Power-Cycle** reset button.
- **Serial Console:**
  - Supports `Enter`, `↑`/`↓` command history, `Ctrl+C`, and clickable chips for every slash command (`/help`, `/reset`, `/adapt`, `/full`, `/noise 0–2`, `/boot`) plus sample debugging prompts.
- **Live Silicon X-Ray** *(collapsible)*:
  - **Last Reaction & Input Tokens:** decoded `<reaction>` tag and exact `<bos>`, `<user>`, greedy-BPE piece, `<doc>` sequence fed to the model.
  - **Output Token Depth & Copy Pointer:** every output token shows its loop depth badge (`1L` green, `2L` cyan, `3L` amber, `4L` rose) and a `COPY` badge whenever the 3-gram copy pointer beats the vocab head. Hover or click any chip to inspect token ID, expert route, halt scores, and raw logit score.
  - **14-Expert Sparse MoE Heatmap (`E0..E13`):** flashes as experts fire during generation and tracks session dispatch counts.
  - **Registers & Telemetry:** `rw0..rw3` anti-repetition ring, current `LFSR` hex state, flash bytes read (per turn & session total), average loops/token, estimated 16 MHz FPGA time vs actual JS wall time, and question/bug counts.
- **Testing Custom Checkpoints:** click **Load .bin** or drag & drop any compatible `duck_weights.bin` onto the page to test a newly trained checkpoint in the browser before flashing real hardware.

---

## Verification, Local Serving & Deployment

### Verify bit-exactness (Node.js 22+)

```sh
make web-check
# or directly:
node web/verify_emulator.mjs
```

Expected output:

```text
LUTs: 256/256 EXP, 256/256 RSQRT, 64/64 MOODS PASS
Binary trace: 600/600 tokens, 600/600 loops, 600/600 expert routes (4632.5 ms, 7.72 ms/tok) PASS
ASCII console: 7/7 turns + perf review PASS
Anti-repetition: 5/5 distinct replies PASS
```

### Run locally

Serve the repo root (ES modules require HTTP, not `file://`):

```sh
python3 -m http.server 8000
# open http://localhost:8000/web/
```

The app tries `./duck_weights.bin` first (GitHub Pages layout) and automatically falls back to `../release/duck_weights.bin` (local repo layout).

### GitHub Pages deployment

[.github/workflows/pages.yml](../.github/workflows/pages.yml) runs automatically on pushes to `main` touching `web/**`, `release/duck_weights.bin`, or the workflow file itself:

1. Runs `node web/verify_emulator.mjs` as a mandatory CI gate.
2. Copies the 5 frontend files (`index.html`, `style.css`, `app.js`, `duck_core.js`, `duck_terminal.js`) and `release/duck_weights.bin` into `_site/`.
3. Uploads and deploys `_site/` via `actions/deploy-pages@v4`.
