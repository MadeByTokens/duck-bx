# AGENTS.md

Operational rules and workflow for agents and developers working in this repository
(**Duck BX** on the TinyFPGA BX, Lattice iCE40LP8K + 1 MB SPI flash).

---

## 1. Hardware & Anti-Bricking Rules (Top Priority)

### Flash layout

| Area | Addresses | Size | Policy |
|---|---|---:|---|
| Bootloader (image 0) | `0x00000–0x28000` | 160 KiB | **FORBIDDEN — never write here** |
| User image (`--bitstream`) | `0x28000–0x50000` | 160 KiB | Safe; verified by `tools/safe_flash.py` |
| User data (`--userdata`) | `0x50000–0x100000` | 704 KiB | Safe; length kept strictly `< 0x100000` |

### Always flash through the safe wrapper
- **Release install:** `./duck.sh install`
- **Dev bitstream / weights:** `./duck.sh flash --bitstream <file.bin> [--userdata <weights.bin>]`
- **Example projects:** `make prog [PROJECT=<name>]`
- **Direct tool:** `python3 tools/safe_flash.py --port /dev/ttyACM0 ...`
- **Read-only flash probe (JEDEC ID + SR1/SR2):** `./duck.sh probe` (or `make probe`)

`tools/safe_flash.py` hard-aborts (never prompts) if a file is missing the iCE40 sync header
(`7E AA 99 7E`), exceeds its flash area (including 4 KB sector erase span), or if live board
metadata does not match the expected TinyFPGA BX layout. Every write is verified by readback
before booting the FPGA.

### Forbidden commands & patterns
- **Never** invoke `tinyprog` directly with `--addr`, `--update-bootloader`, or `--security`.
- **Never** write SPI flash Status Registers (`0x01` / `0x31`) from RTL or without explicit user
  approval and a verified JEDEC ID (different TinyFPGA BX boards shipped with Adesto AT25SF081
  vs. ISSI IS25LP080D, which map `QE` and `BP` differently).
- **Never** overwrite or delete files in `backups/` (`backups/flash-20261228-170258.bin` is the
  verified full 1 MB flash backup).

### Unattended test builds & recovery
- Always build experimental FPGA designs with `SELF_RETURN=1` (`fpga/duck_build.sh <name> 1`) so
  `SB_WARMBOOT` automatically drops back into the bootloader after 67 s without USB activity.
- A broken user bitstream at `0x28000` does **not** brick the board: wait 67 s (`SELF_RETURN=1`)
  or press the physical reset button to re-enter the bootloader.

---

## 2. Everyday Commands Cheat Sheet

| Task | Command |
|---|---|
| First-time Docker helper setup | `./duck.sh setup` |
| Install released Duck BX | `./duck.sh install` |
| Flash a dev build | `./duck.sh flash --bitstream fpga/build/duck_test.bin --userdata sim/build/duck_weights.bin` |
| Offline file safety check | `python3 tools/safe_flash.py --dry-run --bitstream release/duck.bin --userdata release/duck_weights.bin` |
| Read-only flash ID / QE check | `./duck.sh probe` |
| Return running board to bootloader | `./duck.sh boot` |
| Serial chat / verify silicon | `./duck.sh` / `./duck.sh check` |
| Full 1 MB read-only backup | `make backup` |
| Project sim / build / program | `make sim`, `make build`, `make prog` (`PROJECT=blink`) |
| Duck BX Verilator / build | `make duck-sim`, `make duck-build` |

Note: `./duck.sh` mounts the repo read-only inside Docker (`-v "$PWD":/work:ro`), so pass
repo-relative paths to `./duck.sh flash`.

---

## 3. Model & RTL Verification Workflow

- **Bit-exact chain (no skipped links):**
  `model/duck_net.py` (float) → `model/duck_fixed.py` (integer reference,
  `python3 model/check_duck_fixed.py`) → Verilator (`sim/duck_sim.sh` / `make duck-sim`,
  100% match) → real board (`./duck.sh check`).
- **Held-out test hygiene:** Never train on `model/data/duck_handwritten_test.txt`,
  `model/data/duck_blind_test.txt`, or `model/data/duck_wild_test.txt`. Judge candidates by
  reading real multi-turn chats, not blind scores alone.
- **Hardware limits:**
  - Training GPU is 8 GB — run **one** training job at a time.
  - `fpga/duck_build.sh` requires the 16 MHz brain clock to pass, `32/32` BRAMs, and USB
    `clk48` ≥ 36 MHz (`>3.0×` margin on real 12 MHz `clk_gate_q` paths).
- **Architecture & future ideas:** See [docs/looped-moe-plan.md](docs/looped-moe-plan.md) for the
  Recurrent-Depth Sparse-MoE Looped Transformer plan and v1–v3 results,
  [docs/rubber-duck-path-a.md](docs/rubber-duck-path-a.md) for Path A, and
  [docs/future-ideas.md](docs/future-ideas.md) for TinyFPGA BX project ideas, Rotate-the-Loop
  notes, and the `./duck.sh` / slash-command reference.

---

## 4. Git & Release Rules

- Commit locally only unless the user explicitly asks to push; do not open PRs unprompted.
- Never mention AI/assistant names or add `Co-Authored-By` trailers in commit messages. Do not
  pass `-S`, `--gpg-sign`, or `--author` to `git commit` — use the user's native git identity.
- Do not overwrite `release/` until a candidate passes every acceptance gate.
