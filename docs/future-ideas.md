# TinyFPGA BX Future Ideas, Duck BX v3 Notes & Quick Reference

Ideas and follow-up notes collected after bringing up **Duck BX** (standalone
Recurrent-Depth Sparse-MoE Looped Transformer) on the TinyFPGA BX (`iCE40LP8K`:
7,680 LUTs, 16 KB BRAM, 1 MB Quad-SPI flash, native USB, 31 GPIOs).

Reusable infrastructure already built in this repo:
- `tools/safe_flash.py` — bounds/sync/readback-verified safe flashing
- `third_party/usb_cdc/` — native USB serial with `dtr_o` connect/reconnect detection
- `rtl/duck_flash_reader.v` — Quad-SPI `0x6B` reader (4 bits/clk, read-only)
- Verilator + Yosys + `nextpnr-ice40` Docker build & test pipeline

See also: [looped-moe-plan.md](looped-moe-plan.md) (Path B architecture & results) and
[rubber-duck-path-a.md](rubber-duck-path-a.md) (trigram-hash NN + FSM alternative).

---

## 1. Future TinyFPGA BX Project Ideas

Best fits for `iCE40LP8K` play to **determinism, cycle-level parallelism, and "how does
that fit in 7K gates?"** rather than open-ended chat.

### Plug-and-Play USB Serial Demos (same `./duck.sh` / `screen` UX, higher replayability)
- **Zero-CPU FPGA Chess / Othello / Connect-4 Engine (with trash talk):** Pure-Verilog
  minimax/alpha-beta search + tiny evaluation weights in flash, drawing an ANSI board in
  `screen`. Never repeats nonsense, genuinely beats humans, and showcases hardware search
  parallelism.
- **Zork-Style Text Adventure / Roguelike in Flash:** Mini-dungeon + map + inventory +
  ASCII art streamed from the 1 MB flash with zero CPU (or a tiny ~500-LUT RISC-V/Forth
  core).
- **Hardware Mandelbrot / Conway's Game of Life / Raytracer in `screen`:** Fixed-point
  parallel pipelines computing frames in hardware and streaming ANSI/Unicode art over
  USB serial.
- **Constrained AI Personas where short/quirky wins:** Formats that never trigger GPT-4
  expectations — e.g. **Magic 8-Ball**, **Fortune Cookie**, **Developer Excuse Generator**,
  or **Roast Bot** where a punchy one-liner always lands.

### Hardware-Speed Lab Tools (where FPGAs beat microcontrollers)
- **48–96 MHz USB Logic Analyzer (`sigrok` / `PulseView`):** Uses the 16 KB BRAM as a deep
  capture buffer on 8–16 pins with nanosecond trigger precision.
- **Live SPI / I2C / UART Bus Sniffer & Protocol Trigger:** Passively decodes fast buses
  in real time with zero dropped bits and prints annotated traffic over USB serial.
- **Cycle-Accurate Glitcher / Fault Injector or DDS Waveform Generator:** Sub-20 ns pulse
  shaping or multi-MHz NCO + 1-bit sigma-delta DAC on a GPIO pin.
- **Hardware Frequency Counter / Tachometer / Timing Analyzer:** Pulse/period measurements
  down to ~10 ns resolution.

### Retro Computing, Audio & Video
- **Retro Machine on a USB Stick:** **6502 (Apple I / BASIC)**, **Z80 (CP/M)**, **RISC-V
  (`FemtoRV`)**, or **Forth** booting straight from the 1 MB SPI flash into `screen` —
  optionally driving a resistor-ladder **VGA / composite** output.
- **USB MIDI Chiptune Synth (SID / YM2149 / 4-op FM):** Real multi-voice hardware
  oscillators + filters + 1-bit sigma-delta audio out one pin + RC filter.

### Crypto & Security Toys
- **Ring-Oscillator TRNG** with live entropy/NIST health stats over USB serial.
- **Physical Diceware Passphrase Generator** (word list stored in the 1 MB flash).
- **Hardware SHA-256 / ChaCha20 / Ed25519** coprocessor.

---

## 2. Duck BX v3 Roadmap (Making It Actually Entertaining)

Lessons from live interactive `screen` chats on v2 (`duck-moe14-v768-v2`):
- Even at `/noise 2`, `confused_lost` fired repeatedly and cycled through the same 2–3
  lines (`"Name the last thing you know for a fact works."`, `"Pick the smallest test
  that fails. Start there."`).
- 30/45 intents were hyper-specific EE bench topics, so everyday demo inputs
  (*"my Rust doesn't build"*, *"rust is too slow"*, *"how do I list directories?"*,
  *"I'm John Doe"*, *"Any suggestions?"*, *"quack?"*) all fell into `confused_lost`.
- `"oh dear, it crashed"` misfired `<aha_found_it>` because of `"oh"`.
- Dry, character-driven lines (*"Duck BX. Mostly gates, mild disappointment."*,
  *"I'm the duck. You're the one with the bug."*, *"Oh good, another mystery with zero
  logs."*) landed much better than generic checklist prompts.

Planned v3 improvements (validate comedy in Python before training/flashing):
1. **Rebalance the 45 intents for real demos:**
   - Consolidate overlapping EE bench intents to ~20 sharp ones.
   - Add crowd-pleaser intents: `build_compile`, `perf_slow`, `rtfm_howto` (*"I have 16 KB
     of RAM and you're using me as Google."*), `quack_banter`, `my_name_is`,
     `ask_duck_advice`, and general keyboard/peripheral troubleshooting.
   - Add negative examples for `aha_found_it` (`"oh dear"`, `"oh no"`, `"oh great"`).
2. **Make `confused_lost` keyed (`{K}`) and punchier:** Quote the user's word back with
   drier, funnier replies instead of generic troubleshooting tips.
3. **Hardware anti-repetition mask (~20 LUTs in RTL):** Remember the last 4–8 reply
   opening tokens (or widen token-1 jitter) so the duck never repeats the same line
   back-to-back.
4. **Alternative:** Prototype [Path A](rubber-duck-path-a.md) (trigram-hash NN + stage
   FSM + 300+ unused-tracked lines) if strict zero-repetition beats the Looped-MoE demo
   factor.

---

## 3. Duck BX Quick-Start & Slash Commands

### Connecting (`./duck.sh`)
```bash
./duck.sh          # wake from bootloader if needed and open screen (DTR auto-banner)
./duck.sh check    # run binary bit-exact + standalone raw ASCII silicon check
./duck.sh boot     # reboot Duck BX back into the TinyFPGA BX bootloader (1209:2100)
```

`screen` shortcuts (all start with **`Ctrl+A`**, press and release, then next key):
- **`Ctrl+A` → `k` → `y`**: quit session cleanly
- **`Ctrl+A` → `\` → `y`**: quit all windows and exit `screen`
- **`Ctrl+A` → `[`**: scrollback mode (`Esc` to exit)

### On-Chip Slash Commands (`rtl/duck_terminal.v`)
Handled directly on the FPGA (case-insensitive, matched by the first letter after `/`):

| Command | Reply | Effect |
|---|---|---|
| `/reset` | `[memory cleared]` | Clears the 192-token KV cache/history and resets `questions`/`bugs` counters. |
| `/adapt` *(default)* | `[adaptive depth]` | Early-exit halt gate enabled (~2.06 loops avg, ~40 ms/tok ≈ 25 tok/s). |
| `/full` | `[4 loops fixed]` | Runs all 4 Looped-MoE passes per token (~54 ms/tok ≈ 18.6 tok/s). |
| `/noise 0` | `[noise 0]` | Deterministic greedy decoding. |
| `/noise 1` *(default)* | `[noise 1]` | Light LFSR variety (6-bit jitter; reaction token 0 stays deterministic). |
| `/noise 2` | `[noise 2]` | Higher LFSR variety (7-bit jitter). |
| `/boot` | `[bootloader]` | Warm-boots into the bootloader (`1209:2100`) for reflashing. |
| `/help` | `/reset /adapt /full /noise 0-2 /boot` | Lists commands. |

*(Typing `/noise` without a digit prints the current level; `Ctrl+C` clears the current
input line; ~17 s of silence triggers `(._.) Go on.` and the `WAITING` LED breath. The
installed `SELF_RETURN=0` build stays running indefinitely until `/boot`, reset button,
or unplug.)*

---

## 4. Deeper-Loop Research Note: Rotate the Loop (`arXiv:2610.14030`)

**"Rotate the Loop: Blockwise Conformality for Looped Transformers"**
(Alexey Zemtsov et al., [project page](https://zzmtsvv.github.io/rotate-the-loop-page/))
splits the residual stream into coordinate-aligned blocks (e.g., `2×2` planes) and applies
orthogonal planar (Givens) rotations with group-wise scaling between recurrent iterations,
preserving vector angles and keeping early-loop features readable across many loops instead
of collapsing onto a dominant eigenvector.

- **Not needed for Duck BX v3 (`loops = 4`, 14 MoE experts):** `x0 >>> 1` injection,
  per-loop biases/temperatures/router biases, and 14 distinct FFN experts already prevent
  collapse at depth 4; v3's real bottleneck was dataset balance, comedy writing, and
  anti-repetition.
- **Zero-BRAM fit for a future v4 / deep-loop experiment (`loops = 8–16+`):** runs in-place
  on `xm[0:127]` right inside `P_INJ` in `rtl/duck_brain.v`:
  - *Zero-multiplier variant:* fixed `90°` signed pair swaps
    `(x_{2k}, x_{2k+1}) -> (-x_{2k+1}, x_{2k})` (~20–30 LUTs, 0 multipliers, `+8 µs/loop`).
  - *Learned Givens variant:* 64 int8 `(cos θ_k, sin θ_k)` pairs/loop (`128 B/loop` inside
    existing `LOOP_PARAM_BASE` padding), reusing the shared `mulshift` multiplier
    (`+16 µs/loop` — negligible next to `~10 ms/loop`).
- **Best payoff:** scaling depth (`loops = 8–32`) with fewer unique weights, or stateful
  algorithmic TinyFPGA BX demos (tiny Chess / puzzles / long-horizon state tracking).
