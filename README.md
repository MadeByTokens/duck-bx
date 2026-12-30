![Duck BX — Standalone Looped-MoE Rubber Duck on TinyFPGA BX](docs/diagrams/duck_bx_header.png)

# Duck BX

**Duck BX** is a standalone **Recurrent-Depth Sparse-MoE Looped Transformer** (2.40M ternary/int8 parameters) running entirely on a **TinyFPGA BX** (Lattice iCE40LP8K, 7,680 logic cells, 16 KiB BRAM, 0 DSPs, 1 MB Quad-SPI flash). Plug it into any computer and open any serial terminal — **no CPU, no Python, no Docker, no cloud**.

> [!NOTE]
> **Manage your expectations:** this is a tongue-in-cheek proof of concept — yes, it really is an autoregressive **Transformer language model** under the hood, just a *tiny* **2.40M-parameter ternary** one (not a general-purpose *Large* Language Model) squeezed into 16 KiB of RAM and 6,747 logic cells. It is trained to ask dry rubber-duck debugging questions (and will occasionally miss the mark). It was built to push the TinyFPGA BX to its limits and serve as a reusable stepping stone for future FPGA experiments — USB CDC, Quad-SPI weight streaming, bit-exact fixed-point RTL, and safe flashing.

```text
Duck BX. Senior listener, unpaid.
> Hey, how are you?
(-_-) Go ahead. I literally cannot leave.
> my wifi is not working
(o_-) Unplug wifi, watch dmesg, plug it back in.
> quack quack quack
(-_u) Nice accent. Now explain the bug.
> help
(._.) Start smaller. What's the last fact you verified?
> help
(._.) Read the error out loud. Slowly this time.
> bye
(-_u) Later. Try not to ship the debug printf.
[13 questions asked. 0 bugs found. By you.]
```

---

## Talk to Duck BX

Plug the TinyFPGA BX into any USB port and open any serial terminal (`115200 8N1`):

```sh
screen /dev/ttyACM0 115200   # any OS / terminal — zero host software required
```

Or use the helper script on Linux (Docker is only needed for flashing, probing, and verification):

```sh
./duck.sh setup    # once: checks permissions and builds the small helper image
./duck.sh install  # once: safely programs release/duck.bin + release/duck_weights.bin
./duck.sh          # wakes from bootloader if needed and opens screen (DTR auto-banner)
./duck.sh check    # verifies 600/600 binary tokens & loops + 7 raw ASCII turns on silicon
./duck.sh probe    # read-only flash JEDEC ID & status register probe
./duck.sh boot     # returns a running board to the bootloader (1209:2100) for reflashing
```

> **Quit `screen`:** press `Ctrl+A`, release, press `k`, then `y`.

### Try It in Your Browser (Bit-Exact Emulator)

No TinyFPGA BX on your desk? Chat with the exact same model directly in your browser at **[www.madebytokens.com/duck-bx](https://www.madebytokens.com/duck-bx/)**. It loads the real **689 KiB `release/duck_weights.bin`** flash image in pure client-side JavaScript (zero backend, zero cloud) and includes a live **Silicon X-Ray** panel showing on-chip flash tokenization, loop depth (`1L–4L`), 3-gram `COPY` hits, the 14-expert MoE heatmap, `rw0..rw3` anti-repetition ring, `LFSR` state, and the emulated `duck_mood_led.v` eye LED. See [docs/web-emulator.md](docs/web-emulator.md) for details.

Run or verify it locally:

```sh
make web-check               # node web/verify_emulator.mjs (600/600 tokens, loops & experts)
python3 -m http.server 8000  # open http://localhost:8000/web/
```

### On-Chip Slash Commands & Eye LED

Handled directly in Verilog (`rtl/duck_terminal.v`, case-insensitive):

| Command | Effect |
|---|---|
| `/reset` | Clears the 192-token KV cache/history and resets the question/bug counters |
| `/adapt` *(default)* | Early-exit halt gate enabled (~2.49 loops avg, ~43.1 ms/tok ≈ **23.2 tok/s**) |
| `/full` | Fixed 4 Looped-MoE passes per token (~53.8 ms/tok ≈ **18.6 tok/s**) |
| `/noise 0` | Deterministic greedy decoding |
| `/noise 1` *(default)* | Light LFSR variety + 4-slot token-1 anti-repetition mask |
| `/noise 2` | Higher LFSR variety + 4-slot token-1 anti-repetition mask |
| `/boot` | Warm-boots into the TinyFPGA BX bootloader (`1209:2100`) |
| `/help` | Prints available commands |

The board LED shows the duck's mood from the `<reaction>` token (`rtl/duck_mood_led.v`):
- **Deadpan** `(-_-)`: single calm blip
- **Skeptical** `(o_-)`: double eyebrow blink
- **Smug** `(-_u)`: quick celebratory bursts
- **Alert** `(O_O)`: urgent glare
- **Waiting** `(._.)`: slow dim breathing PWM (also triggered with `Go on.` after ~17 s of silence)
- **Thinking**: fast flicker during inference

---

## Hardware Primer: What's Inside a TinyFPGA BX?

An **FPGA** (*Field-Programmable Gate Array*) is not a CPU running instructions from memory — it is a grid of blank digital building blocks that you **wire together into a custom chip** by loading a configuration file (a *bitstream*). There is no operating system, no instruction fetch loop, and no processor core here: the Verilog literally becomes the hardware circuit that talks USB, tokenizes text, and runs the neural network directly in gates.

The **TinyFPGA BX** pairs a Lattice **iCE40LP8K** FPGA (a tiny, low-power, fully open-source-supported chip with **16 MHz** crystal and native USB) with an external **1 MB Quad-SPI flash chip** (Adesto AT25SF081) on a breadboard-friendly 1.4″ × 0.7″ PCB:

| Building Block | What It Is (in Plain English) | On iCE40LP8K | Used by Duck BX |
|---|---|---|---|
| **LUT** (*Look-Up Table*) | A tiny programmable truth table (`4` inputs → `1` output) that implements any 4-input Boolean logic function. Chain them together to build adders, multiplexers, state machines, and protocol decoders. | 7,680 (4-input) | **6,747 / 7,680 LCs (87%)** |
| **LC** (*Logic Cell*) | The basic tile of the iCE40 fabric: **1 LUT + 1 flip-flop** (1 bit of fast registered state) + carry-chain logic for fast arithmetic. | 7,680 | **6,747 / 7,680 (87%)** |
| **BRAM** (*Block RAM*) | Dedicated on-chip SRAM blocks (`SB_RAM40_4K`, **4 Kbit = 512 bytes each**) sitting in columns inside the fabric. Fast and dense — much cheaper than building memory out of flip-flops. | 32 (**16 KiB total**) | **32 / 32 (100%)** |
| **DSP** (*Multiply-Accumulate Block*) | Dedicated silicon hardware multipliers. Larger FPGAs have dozens or hundreds; the LP8K has **zero**. That's why Duck BX uses **ternary weights `{-1, 0, +1}`** — multiplication turns into add, subtract, or skip! | **0** | **0** (1 shared serial `mulshift` for rescaling) |
| **PLL & Global Buffers (`SB_GB`)** | A **PLL** multiplies the 16 MHz crystal up to the **48 MHz** clock needed for USB Full-Speed; **Global Buffers** are low-skew highways that distribute clocks and resets cleanly across the whole chip. | 1 PLL · 8 `SB_GB` | **1 PLL · 8 / 8 `SB_GB` (100%)** |
| **SPI Flash** *(external chip)* | Non-volatile storage sitting off-chip on the bottom of the PCB. Holds the bootloader, the FPGA bitstream (`duck.bin`), and Duck BX's 2.40M-parameter model weights + UI strings (`duck_weights.bin`). Read at **4 bits/clock** in Quad-SPI mode (`0x6B`). | 1 MB (`0x100000`) | **97.7%** of 704 KiB userdata (+ bootloader & bitstream) |

**How the iCE40LP8K architecture ties together:** thousands of **LCs** (organized into 8-LC tiles) sit in a 2D sea connected by programmable routing wires, flanked by two vertical columns of **BRAM** blocks, with a **PLL** and I/O pads along the edges (including direct differential USB pins and SPI flash pins). At power-on, the FPGA reads its bitstream from flash, reconfigures all those LUTs, flip-flops, and routing switches in milliseconds, and *becomes* Duck BX.

---

## Architecture

### 1. Full-Chip FPGA SoC (`fpga/duck_top.v`)

Everything runs on the iCE40LP8K with zero processor core: `usb_cdc` bridges the 48 MHz USB domain to the 16 MHz brain and terminal domain, `duck_terminal.v` handles dual-mode ASCII/binary serial framing plus on-chip greedy BPE tokenization and detokenization, `duck_mood_led.v` drives the LED and shared timers, and `duck_flash_reader.v` streams 2 ternary weights per clock from external Quad-SPI flash (`CMD 0x6B`).

![Duck BX v3 Full-Chip FPGA SoC](docs/diagrams/duck_soc_architecture.svg)

### 2. Recurrent-Depth Sparse-MoE Looped Transformer (`rtl/duck_brain.v`)

Input tokens (`think=0`) update the 24-BRAM KV cache in **2.3 ms**. Reply tokens (`think=1`) run through a dense **Prelude** (saving anchor `x0`), iterate **1–4 times** through a shared **Looped Core** with `x0 >>> 1` input injection, a ternary Top-1 router selecting 1 of **14 MoE FFN experts** from flash, and a distilled halt gate for early exit, then pass through a dense **Coda**, parallel **Vocab Head + 3-gram Copy Pointer**, and a **4-slot anti-repetition sampler (`rw0..rw3`)**.

![Recurrent-Depth Sparse-MoE Looped Transformer](docs/diagrams/duck_looped_moe.svg)

### 3. On-Chip 32/32 BRAM Floorplan & 1 MB SPI Flash Map

Every single `SB_RAM40_4K` block on the chip is used (`32/32`, 100%) — folding `qm` into `sm[240:255]` and sharing `x0m[128:255]` with the ASCII line buffer saves two full BRAMs for the KV cache. External flash puts **97.7%** of the 704 KiB userdata area to work (`duck_weights.bin`: `704,736 B`), leaving the bootloader strictly read-only.

![32/32 BRAM Floorplan and 1 MB SPI Flash Map](docs/diagrams/duck_memory_map.svg)

### 4. 2-Lane Ternary MAC & Bit-Exact Verification Chain

Because the iCE40LP8K has no hardware multipliers, ternary weights `{-1, 0, +1}` collapse inner products into two parallel sign-select add/sub lanes fed directly by Quad-SPI (`4 bits/clk`), with a single shared serial `mulshift` executed once per output row. Every stage from PyTorch float to live silicon is verified identically with zero skipped links.

![2-Lane Ternary MAC and Bit-Exact Verification Pipeline](docs/diagrams/duck_verification_pipeline.svg)

### Key Verified Specs (Duck BX v3 — `duck-moe14-v768-v3c`)

| Metric | Value |
|---|---|
| Parameters | **2.40M** ternary/int8 (`d=128`, `kv=64`, `ff=512`, `vocab=768`, `ctx=192`, `14` experts, `4` max loops) |
| Logic Cells / BRAM / Global Buffers / DSPs | **6,747 / 7,680 LCs (87%)** · **32 / 32 BRAMs (100%)** · **8 / 8 GB (100%)** · **0 DSPs** |
| Routed Timing (`release/duck.bin`) | `brain` **22.33 MHz PASS** (≥16 MHz) · `clk48` **36.75 MHz** (>3.0× margin on 12 MHz `clk_gate_q`) |
| Live Silicon Bit-Exact Check | **600 / 600** tokens & loop counts + **7 / 7** raw ASCII turns + **DTR auto-banner PASS** |
| Live Silicon Throughput | **43.1 ms/tok** adaptive (`2.49` avg loops, ~23.2 tok/s) · **53.8 ms/tok** full 4-loop |
| Held-out Evaluation (`DuckFixed` full) | Handwritten **92.2%** react / **90.0%** fits · Blind **73.3%** react · Wild **78.6%** react (`97.1%` proper) |

Regenerate the diagrams cleanly with:

```sh
python3 tools/gen_diagrams.py
python3 tools/gen_header.py --art path/to/your_photo.jpg --shift-crop
```

---

## Permissions

Running `./duck.sh` flashing/verification requires Docker; connecting directly with `screen` requires serial-port access (`dialout`). After adding a group, **log out and back in**:

```sh
tools/permissions.sh --fix docker      # runs: sudo usermod -aG docker <you>
tools/permissions.sh --fix serial      # runs: sudo usermod -aG dialout <you>
```

---

## Toolchain & Safe Flashing

Only Docker and `make` are needed on the host; GTKWave is optional.

```sh
make image       # build the FPGA toolchain Docker image (Yosys, nextpnr-ice40, Verilator)
make duck-sim    # run bit-exact duck_brain + full-chip duck_term Verilator suites
make duck-build  # rebuild release/duck.bin from RTL
make sim         # lint and run example project testbench [PROJECT=blink]
make build       # build example project bitstream [PROJECT=blink]
make info        # read the board's metadata
make probe       # read-only flash JEDEC ID & status register check
make backup      # save the whole 1 MB flash to backups/ (read-only for the board)
make prog        # build, write to the user image area, and start the design
make clean       # delete the project's build directory
```

Flash **only** through the safe wrapper (`./duck.sh install`, `./duck.sh flash`, `make prog`, or `python3 tools/safe_flash.py`), which verifies the iCE40 sync header (`7E AA 99 7E`), flash bounds (including 4 KB sector erase span), live board metadata, and readback before booting.

| Area | Addresses | Policy |
|---|---|---|
| Bootloader (image 0) | `0x00000–0x28000` | **Read-only — never write here** |
| User image (`--bitstream`) | `0x28000–0x50000` | Safe (`release/duck.bin` = `135,100 B`) |
| User data (`--userdata`) | `0x50000–0x100000` | Safe (`release/duck_weights.bin` = `704,736 B`) |

Do not use `tinyprog --update-bootloader`, `--addr`, or `--security`, and never write SPI flash status registers directly.

### New Project

Copy `projects/blink` to `projects/<name>`, keep `top.v`, `top_tb.v`, and `pins.pcf`, and pass `PROJECT=<name>` to `make`. Waveforms: `gtkwave projects/blink/build/top_tb.vcd`.

---

## Learn More

- [Training & dataset pipeline (v3c recipe, augmentations, hygiene gate & halt distillation)](docs/training-and-dataset.md)
- [Web emulator guide (bit-exact JS arithmetic, Silicon X-Ray & GitHub Pages)](docs/web-emulator.md)
- [Architecture limits, loop depth & reasoning ideas](docs/architecture-limits-and-reasoning.md)
- [Looped-MoE architecture plan & v1–v3 results](docs/looped-moe-plan.md)
- [Future TinyFPGA BX ideas, engineering applications (motors, vision, PDM mics), iCE40LP8K successors & Rotate-the-Loop notes](docs/future-ideas.md)
- [Path A alternative: trigram-hash NN + FSM rubber duck](docs/rubber-duck-path-a.md)

Code from other projects is in `third_party/`, with sources and commits listed there.
