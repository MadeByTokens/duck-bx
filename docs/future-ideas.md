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

---

## 5. Engineering Applications (Electronics, Debugging, Motor Control, Vision & PDM Mics)

The TinyFPGA BX (`iCE40LP8K`: 7,680 LUTs, 16 KiB BRAM, 0 DSPs, 31 × 3.3 V GPIOs, ~100 MHz
internal PLL, 12 Mbps USB, 1 MB flash) beats microcontrollers like STM32 / RP2040 / ESP32
wherever you need **true zero-jitter cycle-accurate parallelism**, **crash-proof hardware
interlocks**, or **many synchronized pins** with zero interrupt latency.

### Electronics & Bench Instrumentation
- **Multi-channel precision pulse / pattern / clock generator:** ~10 ns resolution
  (96–100 MHz PLL), exact phase shifts, burst counts, or arbitrary digital patterns streamed
  from the 1 MB flash to stimulate power stages, ADCs, or logic without a bench AWG.
- **Custom protocol & bus bridge:** adapt 12–16 bit parallel ADCs/DACs, odd-width SPI
  (9-bit / 24-bit), I2S/TDM audio, Manchester, 1-Wire, or 20+ parallel WS2812B LED strips
  into USB serial or standard SPI.
- **Reciprocal frequency, duty-cycle & jitter meter:** simultaneous ~10 ns timing
  measurements across multiple pins with zero timer-capture contention.
- **Multiplier-free DSP front-end (CIC / `ΣΔ` demodulator):** shift-add CIC filters and
  isolated delta-sigma modulator demodulators (e.g., AMC1305 / AMC1306 isolated voltage and
  current sensors) fit effortlessly in LUTs with 0 DSPs.
- **Programmable glue logic & power sequencer:** replace a breadboard of 74xx logic,
  address decoders, debouncers, or hardwired rail power-sequencers / watchdog supervisors.

### Debugging & Reverse Engineering
- **Smart protocol trigger for an oscilloscope:** watch 8–16 bus lines at ~96 MHz, match a
  multi-byte SPI/I2C/UART condition (e.g., specific register write followed by a `<50 ns`
  CS glitch), and fire a crisp 10 ns pulse into `EXT TRIG`.
- **Deterministic fault & glitch injector:** trigger on a bus transaction or edge, wait an
  exact cycle count, and inject a crowbar, clock-skip, or dropped-ACK to stress-test
  firmware recovery and watchdogs reproducibly.
- **Hardware-in-the-loop (HIL) peripheral emulator:** emulate an I2C/SPI sensor or EEPROM
  in real time and inject NACKs, clock stretching, bad CRCs, or out-of-range values over USB.
- **Nanosecond-timestamped multi-bus logger:** sniff 4–8 UART/SPI/IRQ lines against one
  shared hardware clock to capture true causality across multi-MCU systems.

### Motor Control & Robotics
- **3-phase SVPWM / sinusoidal PWM + instant fault shutoff:** 20–100 kHz center-aligned
  PWM with 10 ns dead-time control, wired directly to gate-driver `nFAULT` / over-current
  comparators so all 6 MOSFETs turn off in ~10–20 ns — even if the host MCU crashes or halts
  in a debugger.
- **Multi-axis quadrature encoder + step/dir motion engine:** track 8–12 high-speed
  encoders at MHz pulse rates in parallel while driving 4–6 jitter-free step/dir axes.
- **Fixed-point FOC co-processor (`CORDIC` + shift-add PI):** serial CORDIC (`sin`/`cos`,
  Clarke/Park) + PI current loop in ~1.5K–2.5K LUTs running at 50–100 kHz.
- **PWM-synchronized `ΣΔ` phase-current sensing:** clock and `sinc³`-demodulate 2–3
  isolated current modulators aligned to the center of the PWM carrier.
- **20+ channel DShot / ESC / servo bank:** simultaneous DShot600/1200 TX + bidirectional
  telemetry RX across dozens of motors with sub-microsecond accuracy.

### Image Processing & Displays *(Line-Buffer Streaming Only)*
Hard limits: **16 KiB BRAM** cannot hold a full frame (`160×120` 8-bit is already 19.2 KiB),
**0 DSPs** rules out heavy float CNNs, and **12 Mbps USB** (~800 KB/s) cannot stream raw VGA.
With **3–5 scanline BRAM buffers** (e.g., `3 × 640 B = 1.9 KiB`) off a parallel camera
(OV7670 / HM01B0):
- **Zero-latency 3×3 / 5×5 streaming filters:** Sobel edges, power-of-2 Gaussian blur,
  median, morphological erode/dilate, and adaptive thresholding at full pixel clock.
- **60–120 fps blob / centroid / laser-line tracker:** accumulate bounding boxes and
  `(Σx, Σy, area)` moments on the fly and send ~12 bytes/frame over USB/SPI (line following,
  fiducials, 3D laser-triangulation peak finding).
- **Tiny binary/ternary vision detector:** reuse Duck BX's Quad-SPI ternary streaming pattern
  for low-resolution presence, digit, or gesture detection.
- **High-refresh display drivers:** HUB75 RGB LED matrices with flicker-free 12-bit BCM, or
  procedural framebufferless VGA (`640×480 @ 60 Hz`) / SPI TFT overlays.

### PDM (MEMS) Microphone & Acoustic Applications
PDM MEMS mics (e.g., ST MP34DT01, Knowles SPH0641, Infineon IM69D130) are a natural fit for a
0-DSP `iCE40LP8K`: all mics share **one** 1–4.8 MHz `PDM_CLK` pin, **DDR 2 mics/pin**
(`L/R` tie) lets 31 GPIOs handle **16–32 perfectly phase-locked mics**, and `sinc³`/`sinc⁴`
**CIC decimation** converts 1-bit PDM to 16-bit PCM using pure adders/subtractors (~150–250
LUTs, or time-multiplexed across 16 channels in 1–2 BRAMs):
- **8- to 16-mic beamformer / acoustic camera (DoA):** phase-locked CIC + BRAM delay-and-sum
  beamforming (additions only) streaming a live sound-direction heatmap to pinpoint **PCB
  coil whine, motor bearing noise, or voice direction**.
- **Ultrasonic leak / switching-noise / bat detector:** capture 40–80 kHz (at 3.072–4.8 MHz
  `PDM_CLK`), decimate to 192–384 kSPS, mix with a multiplier-free `±1` heterodyne NCO, and
  output 1-bit sigma-delta audio to hear air leaks, corona discharge, buck whine, or bats.
- **Phase-locked multi-channel USB mic array:** stream 4–8 synchronized `16 kHz` / 16-bit
  channels (or stereo `48 kHz`) over 12 Mbps USB with exact sample-level phase lock.
- **Zero-CPU acoustic anomaly / wake-sound trigger:** energy, Goertzel / Walsh-Hadamard
  bands, or a Duck BX-style Quad-SPI ternary classifier waking a sleeping MCU on stall
  screech, bearing knock, alarm tone, or keyword.
- **Ultra-low-latency ANC sandbox:** PDM in → CIC → fixed-point filter → 1-bit PDM/PWM out
  in tens of microseconds (vs. milliseconds of MCU/OS buffer latency).

### Quick Rule of Thumb (FPGA vs. MCU)
- **Pick an MCU (RP2040 / STM32 / ESP32)** for floating point, large framebuffers, Wi-Fi/BLE,
  or big C/Python stacks.
- **Pick the TinyFPGA BX** for nanosecond determinism, crash-proof hardware motor interlocks,
  many simultaneous encoders/buses, CIC/`ΣΔ`/PDM MEMS arrays, or line-buffered real-time
  camera/display pipelines.

---

## 6. `iCE40LP8K` Lifecycle & Successor Chips / Boards

The **Lattice `iCE40LP8K` silicon itself (`ICE40LP8K-CM81`) is still Active / In Production**
with no EOL, NRND, or Product Discontinuance Notice — what faded out of regular stock was
only the original **TinyFPGA BX** board (a solo open-hardware project whose planned
ECP5-based **TinyFPGA EX** never entered mass production).

- **Longevity roadmap:** Lattice's *Product Longevity* roadmap lists **2035** as the
  **earliest anticipated obsolescence** for the `iCE40` / `iCE40UP` families (with newer
  Nexus/Avant families extending to **2045**). Anything developed in this repo (RTL,
  Quad-SPI weight layout, USB CDC stack, build scripts) can therefore be carried directly
  onto **custom PCBs using the exact same `iCE40LP8K` chip**.
- **Custom-PCB package guide (from Lattice *iCE40 LP/HX* datasheet `FPGA-DS-02029`):**
  The `iCE40LP8K` only ships in **0.4 mm-pitch ucBGA** packages (`CM81` `4×4 mm` on TinyFPGA BX,
  `CM121` `5×5 mm`, `CM225` `7×7 mm`), which require fine-pitch PCB design rules and reflow.
  For much friendlier custom-PCB routing and assembly while keeping the **exact same open-source
  Yosys / `nextpnr-ice40` / IceStorm toolchain**:

  | Part / Package | Pitch & Body | Fabric vs. TinyFPGA BX | PCB / Assembly Friendliness |
  |---|---|---|---|
  | `ICE40LP8K-CM81` / `CM121` / `CM225` | `0.4 mm` ucBGA (`4–7 mm`) | Exact same chip (`7,680` LUTs, `32` BRAMs) | Tight — needs fine-pitch fab / via-in-pad + reflow |
  | `ICE40HX8K-BG121` | **`0.8 mm`** caBGA (`9×9 mm`) | Same `7,680` LUTs & `32` BRAMs, **faster timing** (`--hx8k`, same RTL) | **Budget 4-layer PCB friendly** — standard vias, no microvias |
  | `ICE40HX8K-CT256` | **`0.8 mm`** caBGA (`14×14 mm`) | Same `7,680` LUTs & `32` BRAMs, faster timing, huge I/O count | **Budget 4-layer PCB friendly** — standard 0.8 mm BGA fanout |
  | `ICE40HX8K-CB132` | `0.5 mm` csBGA (`8×8 mm`) | Same `7,680` LUTs & `32` BRAMs, faster timing | Compact mid-pitch BGA (reflow) |
  | `ICE40UP5K-SG48` | **`0.5 mm` QFN-48** (`7×7 mm`) | `5,280` LUTs, **+128 KiB SPRAM**, **8 DSPs** | **No BGA** — easy hot-air / reflow on 2- or 4-layer PCBs |
  | `ICE40HX4K-TQ144` / `HX1K-TQ144` | **`0.5 mm` TQFP-144** (gull-wing) | Smaller LUT tier (same iCE40 flow) | **Hand-solderable** with a standard iron — zero BGA |

Four chips have effectively taken its place in the small/open-source FPGA ecosystem:

| Successor Chip | Compared to TinyFPGA BX (`iCE40LP8K`) | Open-Source Toolchain | Popular Boards |
|---|---|---|---|
| **Lattice `iCE40UP5K`** *(direct in-family successor)* | Fewer LUTs (**5,280** vs 7,680), but **+128 KiB SPRAM** (8× more RAM), **8× 16×16 DSP MACs** (vs 0 DSPs), and hard I2C/SPI | **100% mature** (same Yosys + `nextpnr-ice40` + IceStorm) | **UPduino v3.1**, **Pico-ICE / Pico2-ICE** (RP2040/RP2350), **iCESugar**, **Fomu** |
| **Lattice `ECP5`** *(TinyFPGA EX target)* | **12K–85K LUTs**, dozens of DSPs, abundant BRAM, fast I/O, external SDRAM/DDR | **Mature** (Yosys + `nextpnr-ecp5` + Project Trellis) | **OrangeCrab**, **ULX3S**, **iCESugar-Pro** |
| **Lattice `CrossLink-NX` / `Certus-NX`** *(28 nm FD-SOI Nexus)* | **17K–40K+ LUTs**, large LRAM, 24–64 DSPs, hardened MIPI D-PHY / high-speed I/O | **Growing** (Project Oxide + `nextpnr-nexus`, or Lattice Radiant) | **Certus-NX Versa**, **CrossLink-NX** dev boards |
| **Gowin `GW1N-9` / `GW2A-18`** *(budget favorite)* | **9K–20K LUTs**, DSPs, onboard PSRAM/SDRAM, very low cost | **Usable & improving** (Project Apicula + `nextpnr-himbaechel`, or Gowin EDA) | **Sipeed Tang Nano 9K / 20K** |

**Bottom line for Duck BX–style designs:**
- **`iCE40UP5K`** is the closest drop-in spiritual successor (same toolchain, tiny breadboard
  boards). Its 8 DSPs and 128 KiB SPRAM allow much wider activations/KV cache on-chip, though
  a full Duck BX RTL would need to be trimmed from 6,747 down below 5,280 LUTs.
- **`ECP5-25F` / `ECP5-85F`** is the real leap if you want open-source tools *plus* enough
  LUTs, DSPs, and RAM for larger Transformers, real-time camera pipelines, or soft Linux.
