#!/usr/bin/env python3
"""Generate 4 GitHub-safe SVG 1.1 architecture diagrams for Duck BX v3 in docs/diagrams/."""
from pathlib import Path
from xml.sax.saxutils import escape

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "diagrams"

FONT_SANS = "DejaVu Sans, -apple-system, BlinkMacSystemFont, Segoe UI, Helvetica, Arial, sans-serif"
FONT_MONO = "DejaVu Sans Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# Palette (dark-slate datasheet canvas; crisp in both GitHub Light and Dark mode)
BG = "#0D1117"
PANEL = "#131922"
PANEL_ALT = "#161E29"
BORDER = "#30363D"
BORDER_LIGHT = "#444C56"
TEXT = "#F0F6FC"
MUTED = "#9CA3AF"
DIM = "#6E7681"

COLORS = {
    "cyan":    ("#38BDF8", "#0C2D48", "#7DD3FC"),
    "indigo":  ("#818CF8", "#1E1B4B", "#C7D2FE"),
    "amber":   ("#FBBF24", "#3B2606", "#FDE68A"),
    "emerald": ("#34D399", "#063B27", "#A7F3D0"),
    "rose":    ("#FB7185", "#3B0D1D", "#FECDD3"),
    "slate":   ("#64748B", "#1E293B", "#CBD5E1"),
}


def svg_header(w, h, extra_defs=""):
    arrows = []
    for name, (stroke, _, _) in COLORS.items():
        arrows.append(
            f'<marker id="arr-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{stroke}"/></marker>'
        )
    arrows.append(
        '<marker id="arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#9CA3AF"/></marker>'
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    {''.join(arrows)}
    <pattern id="hatch-rose" width="10" height="10" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
      <rect width="10" height="10" fill="#3B0D1D"/>
      <line x1="0" y1="0" x2="0" y2="10" stroke="#FB7185" stroke-width="2" stroke-opacity="0.28"/>
    </pattern>
    <linearGradient id="bg-grad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0F1520"/>
      <stop offset="100%" stop-color="{BG}"/>
    </linearGradient>
    {extra_defs}
  </defs>
  <rect x="0.75" y="0.75" width="{w - 1.5}" height="{h - 1.5}" rx="14" fill="url(#bg-grad)" stroke="{BORDER}" stroke-width="1.5"/>
"""


def title_bar(w, title, subtitle, badges=None):
    parts = [
        f'<text x="30" y="39" font-family="{FONT_SANS}" font-size="20" font-weight="700" fill="{TEXT}">{escape(title)}</text>',
        f'<text x="30" y="61" font-family="{FONT_MONO}" font-size="11.5" fill="{MUTED}">{escape(subtitle)}</text>',
        f'<line x1="30" y1="74" x2="{w - 30}" y2="74" stroke="{BORDER}" stroke-width="1"/>',
    ]
    if badges:
        rx = w - 30
        for label, cname in reversed(badges):
            stroke, fill, fg = COLORS[cname]
            bw = int(len(label) * 7.2 + 22)
            bx = rx - bw
            parts.append(
                f'<rect x="{bx}" y="22" width="{bw}" height="24" rx="12" fill="{fill}" stroke="{stroke}" stroke-width="1.1"/>'
                f'<text x="{bx + bw / 2}" y="38" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.5" font-weight="700" fill="{fg}">{escape(label)}</text>'
            )
            rx = bx - 8
    return "\n  ".join(parts)


def box(x, y, w, h, title, lines=None, color="indigo", rx=9, header_h=None, title_size=12.5, line_size=10.5, mono_lines=False, stroke_width=1.4, dashed=False, center=True, fill_override=None):
    stroke, fill, fg = COLORS[color]
    fill_use = fill_override if fill_override else fill
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill_use}" stroke="{stroke}" stroke-width="{stroke_width}"{dash}/>']
    if header_h:
        out.append(f'<line x1="{x}" y1="{y + header_h}" x2="{x + w}" y2="{y + header_h}" stroke="{stroke}" stroke-width="1" stroke-opacity="0.45"/>')
    lines = lines or []
    tx = x + w / 2 if center else x + 13
    anchor = "middle" if center else "start"
    if not lines:
        out.append(f'<text x="{tx}" y="{y + h / 2 + title_size * 0.36:.1f}" text-anchor="{anchor}" font-family="{FONT_SANS}" font-size="{title_size}" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
    else:
        if header_h:
            ty = y + header_h / 2 + title_size * 0.36
            out.append(f'<text x="{tx}" y="{ty:.1f}" text-anchor="{anchor}" font-family="{FONT_SANS}" font-size="{title_size}" font-weight="700" fill="{fg}">{escape(title)}</text>')
            body_y0 = y + header_h
            body_h = h - header_h
            step = line_size * 1.45
            total_lh = len(lines) * step
            start_y = body_y0 + (body_h - total_lh) / 2 + line_size * 0.9
        else:
            step = line_size * 1.42
            total_h = title_size + 5 + len(lines) * step
            ty = y + (h - total_h) / 2 + title_size * 0.85
            out.append(f'<text x="{tx}" y="{ty:.1f}" text-anchor="{anchor}" font-family="{FONT_SANS}" font-size="{title_size}" font-weight="700" fill="{TEXT}">{escape(title)}</text>')
            start_y = ty + 6 + line_size * 0.95
        ff = FONT_MONO if mono_lines else FONT_SANS
        for i, ln in enumerate(lines):
            ly = start_y + i * step
            ln_fill = fg if (ln.startswith("•") and not mono_lines) else "#E6EDF3"
            out.append(f'<text x="{tx}" y="{ly:.1f}" text-anchor="{anchor}" font-family="{ff}" font-size="{line_size}" fill="{ln_fill}">{escape(ln)}</text>')
    return "\n  ".join(out)


def arrow(path_d, color="muted", width=1.8, dashed=False, both=False, label=None, lx=0, ly=0, lsize=9.5, lcolor=None, lbg=BG, anchor="middle"):
    stroke = COLORS[color][0] if color in COLORS else MUTED
    marker_id = f"arr-{color}" if color in COLORS else "arr-muted"
    dash = ' stroke-dasharray="5,4"' if dashed else ""
    ms = f' marker-start="url(#{marker_id})"' if both else ""
    out = [f'<path d="{path_d}" fill="none" stroke="{stroke}" stroke-width="{width}" marker-end="url(#{marker_id})"{ms}{dash} stroke-linejoin="round" stroke-linecap="round"/>']
    if label:
        lf = lcolor if lcolor else (COLORS[color][2] if color in COLORS else MUTED)
        lw = len(label) * lsize * 0.62 + 10
        lh = lsize + 6
        if anchor == "middle":
            rx = lx - lw / 2
        elif anchor == "start":
            rx = lx - 4
        else:
            rx = lx - lw + 4
        out.append(f'<rect x="{rx:.1f}" y="{ly - lsize - 1:.1f}" width="{lw:.1f}" height="{lh:.1f}" rx="4" fill="{lbg}" fill-opacity="0.92"/>')
        out.append(f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="{lsize}" fill="{lf}">{escape(label)}</text>')
    return "\n  ".join(out)


def chip_label(x, y, text, color="slate", size=9.8):
    stroke, fill, fg = COLORS[color]
    w = len(text) * size * 0.63 + 16
    return (
        f'<rect x="{x}" y="{y}" width="{w:.1f}" height="{size + 9:.1f}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + size + 2:.1f}" text-anchor="middle" font-family="{FONT_MONO}" font-size="{size}" font-weight="700" fill="{fg}">{escape(text)}</text>'
    )


def footer(w, h, left_text, right_text=""):
    parts = [
        f'<line x1="30" y1="{h - 36}" x2="{w - 30}" y2="{h - 36}" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="30" y="{h - 16}" font-family="{FONT_MONO}" font-size="10.2" fill="{DIM}">{escape(left_text)}</text>',
    ]
    if right_text:
        parts.append(
            f'<text x="{w - 30}" y="{h - 16}" text-anchor="end" font-family="{FONT_MONO}" font-size="10.2" fill="{DIM}">{escape(right_text)}</text>'
        )
    return "\n  ".join(parts)


# =============================================================================
# 1. Full-Chip FPGA SoC Architecture (duck_top.v)
# =============================================================================
def gen_soc():
    w, h = 1140, 660
    s = [svg_header(w, h)]
    s.append(title_bar(
        w,
        "Duck BX v3 — Full-Chip FPGA SoC (fpga/duck_top.v)",
        "Standalone zero-CPU Looped-MoE rubber duck · Lattice iCE40LP8K + 1 MB Quad-SPI Flash · Plug into any serial terminal",
        [("6,747/7,680 LCs (87%)", "indigo"), ("32/32 BRAMs (100%)", "emerald"), ("0 DSPs", "amber")],
    ))

    # External Left: Host PC / USB + 16 MHz Oscillator
    s.append(box(28, 128, 148, 120, "Host Computer", ["USB CDC Serial", "screen / picocom /", "PuTTY / WebSerial", "No Python / No Docker"], color="cyan", title_size=12, line_size=9.8))
    s.append(box(28, 304, 148, 76, "16 MHz Crystal", ["Board pin CLK", "Direct brain clock"], color="slate", title_size=11.5, line_size=9.8, mono_lines=True))
    s.append(box(28, 434, 148, 76, "Board LED", ["Eye mood indicator", "5 moods + flicker"], color="amber", title_size=11.5, line_size=9.8))

    # FPGA Boundary
    s.append(f'<rect x="206" y="96" width="706" height="500" rx="12" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.6" stroke-dasharray="8,5"/>')
    s.append(f'<text x="224" y="118" font-family="{FONT_MONO}" font-size="11" font-weight="700" fill="{TEXT}">Lattice iCE40LP8K (fpga/duck_top.v) · 8/8 Global Buffers · SELF_RETURN=0</text>')

    # 48 MHz USB Domain Box
    s.append(f'<rect x="224" y="132" width="174" height="176" rx="9" fill="#0A1B2A" stroke="{COLORS["cyan"][0]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    s.append(f'<text x="236" y="150" font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="{COLORS["cyan"][2]}">48 MHz Domain (36.8 MHz*)</text>')
    s.append(box(238, 160, 146, 132, "usb_cdc", [
        "VID:PID 1209:0001",
        "Full-Speed CDC ACM",
        "USE_APP_CLK = 1",
        "rx/tx CDC FIFOs",
        "dtr_o connect edge",
        "USBP / USBN / USBPU",
    ], color="cyan", header_h=24, title_size=11.5, line_size=9.3, mono_lines=True))

    # PLL
    s.append(box(238, 326, 146, 62, "SB_PLL40_CORE", ["16 MHz → 48 MHz", "POR reset (256 clk)"], color="slate", title_size=10.8, line_size=9.4, mono_lines=True))

    # Warmboot
    s.append(box(238, 514, 146, 62, "SB_WARMBOOT", ["go_boot → Image 0", "TinyFPGA bootloader"], color="rose", title_size=10.8, line_size=9.2, mono_lines=True))

    # 16 MHz Domain Box
    s.append(f'<rect x="418" y="132" width="476" height="444" rx="9" fill="#111622" stroke="{COLORS["indigo"][0]}" stroke-width="1.2" stroke-dasharray="4,3"/>')
    s.append(f'<text x="430" y="150" font-family="{FONT_MONO}" font-size="9.5" font-weight="700" fill="{COLORS["indigo"][2]}">16 MHz Domain (routed 22.33 MHz PASS)</text>')

    # duck_terminal.v
    s.append(box(436, 164, 210, 218, "duck_terminal.v", [
        "• Bit 7 = 0: ASCII Console",
        "  On-chip BPE tok / detok",
        "  Line edit, Backspace, ANSI",
        "  DTR auto-banner (~197 ms)",
        "  /reset /adapt /full /boot",
        "  /noise 0-2 · /help",
        "  17s nudge · bye stats",
        "• Bit 7 = 1: Binary Mode",
        "  600/600 verify · 0xB0 boot",
    ], color="amber", header_h=26, title_size=12, line_size=9.5, center=False))

    # duck_mood_led.v
    s.append(box(436, 412, 188, 94, "duck_mood_led.v", [
        "Comb LUT: duck_moods.hex",
        "deadpan · skeptical · smug",
        "alert · waiting · thinking",
        "Shared tick_idle / tick_boot",
    ], color="amber", header_h=24, title_size=11.3, line_size=9.1, mono_lines=False, fill_override="#291B07"))

    # duck_brain.v
    s.append(box(678, 164, 198, 248, "duck_brain.v", [
        "2.40M-param Looped-MoE",
        "d=128 · kv=64 · ff=512",
        "vocab=768 · ctx=192",
        "14 Experts · 4 Max Loops",
        "32/32 BRAMs (16 KiB)",
        "Shared mulshift (0 DSP)",
        "Halt gate (halt_b=-160)",
        "4-slot rw0..rw3 anti-rep",
        "16-bit LFSR jitter",
        "x0m[128:255] ← lbuf port",
    ], color="indigo", header_h=26, title_size=12, line_size=9.5))

    # Arbiter Mux + Flash Reader
    s.append(box(678, 444, 198, 44, "Quad-SPI Arbiter Mux", ["term_fl_use = ready & !tok_valid"], color="slate", title_size=10.2, line_size=8.7, mono_lines=True))
    s.append(box(678, 504, 198, 58, "duck_flash_reader.v", ["CMD 0x6B Quad Output Read", "4 bits/clk = 2 weights/clk"], color="emerald", header_h=20, title_size=10.8, line_size=9.2, mono_lines=True))

    # External Right: 1 MB SPI Flash
    s.append(box(942, 434, 170, 144, "1 MB SPI Flash", [
        "AT25SF081 (read-only)",
        "0x00000 Bootloader (RO)",
        "0x28000 duck.bin (135K)",
        "0x50000 Weights (705K)",
        "0x7A800 UI Strings (flash)",
        "0x8C000 14× MoE Experts",
    ], color="emerald", header_h=26, title_size=12, line_size=9.1, mono_lines=True))

    # Arrows: External <-> USB
    s.append(arrow("M 176 188 L 238 188", color="cyan", both=True, label="D+/D−", lx=207, ly=180, lsize=9))
    s.append(arrow("M 176 342 L 238 342", color="slate", label="16M", lx=207, ly=334, lsize=9))
    s.append(arrow("M 311 326 L 311 292", color="cyan", label="clk48", lx=311, ly=313, lsize=8.8))

    # USB <-> Terminal
    s.append(arrow("M 384 202 L 436 202", color="cyan", label="rx", lx=410, ly=194, lsize=8.8))
    s.append(arrow("M 436 232 L 384 232", color="cyan", label="tx", lx=410, ly=224, lsize=8.8))
    s.append(arrow("M 384 264 L 436 264", color="cyan", dashed=True, label="dtr_o", lx=410, ly=256, lsize=8.5))

    # Terminal <-> Brain
    s.append(arrow("M 646 206 L 678 206", color="indigo", label="tok", lx=662, ly=197, lsize=8.3))
    s.append(arrow("M 678 242 L 646 242", color="indigo", label="out", lx=662, ly=233, lsize=8.3))
    s.append(arrow("M 646 282 L 678 282", color="amber", dashed=True, label="ctrl", lx=662, ly=273, lsize=8.1))
    s.append(arrow("M 646 322 L 678 322", color="emerald", both=True, label="lbuf", lx=662, ly=313, lsize=8.1))

    # Terminal <-> Mood LED
    s.append(arrow("M 504 382 L 504 412", color="amber", label="mood", lx=480, ly=401, lsize=8.3))
    s.append(arrow("M 556 412 L 556 382", color="slate", dashed=True, label="ticks", lx=583, ly=401, lsize=8.3))

    # Mood LED -> External LED
    s.append(arrow("M 436 472 L 176 472", color="amber", label="LED PWM", lx=311, ly=464, lsize=9))

    # Terminal -> Warmboot
    s.append(arrow("M 436 358 L 408 358 L 408 545 L 384 545", color="rose", dashed=True, label="go_boot", lx=311, ly=507, lsize=8.5))

    # Terminal & Brain -> Flash Mux
    s.append(arrow("M 636 382 L 636 466 L 678 466", color="emerald", label="VOCAB/UI", lx=652, ly=438, lsize=8.0, anchor="middle"))
    s.append(arrow("M 777 412 L 777 444", color="emerald", label="weights", lx=811, ly=432, lsize=8.5))
    s.append(arrow("M 777 488 L 777 504", color="emerald"))

    # Flash Reader <-> External SPI Flash
    s.append(arrow("M 876 533 L 942 533", color="emerald", both=True, label="QSPI", lx=909, ly=525, lsize=8.8))

    # Clock line to 16 MHz domain
    s.append(arrow("M 176 362 L 216 362 L 216 400 L 418 400", color="slate", dashed=True, width=1.2, label="16 MHz", lx=311, ly=394, lsize=8.3))

    s.append(footer(
        w, h,
        "*usb_cdc runs on 4-cycle clk_gate_q (12 MHz = 83.3 ns): routed clk48 36.75 MHz has >3.06x real timing margin.",
        "Duck BX v3 · TinyFPGA BX · duck_top.v",
    ))
    s.append("</svg>\n")
    return "\n  ".join(s)


# =============================================================================
# 2. Recurrent-Depth Sparse-MoE Looped Transformer (duck_brain.v)
# =============================================================================
def gen_looped_moe():
    w, h = 1140, 700
    s = [svg_header(w, h)]
    s.append(title_bar(
        w,
        "Recurrent-Depth Sparse-MoE Looped Transformer (rtl/duck_brain.v)",
        "duck-moe14-v768-v3c · 2.40M ternary/int8 params · Prelude → Looped Core (1–4×, Top-1 of 14 Experts) → Coda",
        [("43.1 ms/tok (~23.2 tok/s)", "emerald"), ("2.49 avg loops", "indigo"), ("14/14 experts active", "amber")],
    ))

    # Top Input Row
    s.append(box(32, 102, 134, 72, "Token ID", ["0..767 (10-bit)", "0:BOS 1:USR 2:DOC", "3..47: <reaction>"], color="cyan", title_size=11.5, line_size=9.1, mono_lines=True))
    s.append(box(202, 102, 162, 72, "Embed + RMSNorm", ["EMBED_BASE (int8 × 8)", "rsq LUT → int8 (1/32)"], color="indigo", title_size=11.5, line_size=9.3, mono_lines=True))
    s.append(box(408, 102, 198, 72, "Shared KV Proj", ["3× ternary (now + 2 prev)", "Write int4 K, V @ slot<<4"], color="indigo", title_size=11.5, line_size=9.3, mono_lines=True))
    s.append(box(642, 102, 212, 72, "KV Cache (24 BRAMs)", ["ctx=192 × kv=64 int4", "4 heads × 16 (2 local)"], color="emerald", title_size=11.5, line_size=9.3, mono_lines=True))
    s.append(box(892, 102, 216, 72, "think = 0 Fast Path", ["User input prompt tokens", "KV update only · 2.3 ms/tok", "Skips Prelude / Core / Coda"], color="slate", title_size=11.2, line_size=9.2))

    s.append(arrow("M 166 138 L 202 138", color="cyan"))
    s.append(arrow("M 364 138 L 408 138", color="indigo"))
    s.append(arrow("M 606 138 L 642 138", color="emerald"))
    s.append(arrow("M 854 138 L 892 138", color="slate", dashed=True, label="done", lx=873, ly=130, lsize=8.4))

    # Prelude + x0m save
    s.append(box(202, 206, 290, 68, "Prelude Block (1× Dense)", ["Attn (4h×16, q/o) + FFN (128 → 512 → 128)", "Streamed from STREAM_BASE (0x06B000)"], color="indigo", header_h=22, title_size=11.5, line_size=9.4))
    s.append(box(534, 206, 186, 68, "x0m[0:127] (1 BRAM)", ["Saved x0 prelude output", "Anchor for deep loops"], color="emerald", header_h=22, title_size=11, line_size=9.3))

    s.append(arrow("M 283 174 L 283 206", color="indigo", label="think=1", lx=315, ly=195, lsize=8.5))
    s.append(arrow("M 492 240 L 534 240", color="emerald", label="save x0", lx=513, ly=231, lsize=8.3))

    # Highlighted Looped Core Container
    s.append(f'<rect x="32" y="314" width="1076" height="164" rx="12" fill="#13182A" stroke="{COLORS["amber"][0]}" stroke-width="1.8"/>')
    s.append(chip_label(692, 303, "LOOPED CORE  ·  r = 0 .. 3  (up to 4 iterations per token)", color="amber", size=10.0))

    # 5 stages inside Looped Core
    s.append(box(54, 340, 166, 90, "1. Input Inject", ["P_INJ  (when r ≥ 1)", "x ← sat16(x + x0>>>1)", "Anchored to x0m"], color="indigo", header_h=24, title_size=11, line_size=8.9, mono_lines=True))
    s.append(box(248, 340, 178, 90, "2. Shared Core Attn", ["Shared ternary q / o", "Per-loop bias[r] &", "temp[r] (LOOP_PARAM)", "Uses 24-BRAM KV"], color="indigo", header_h=24, title_size=11, line_size=9.1))
    s.append(box(454, 340, 178, 90, "3. Top-1 Router", ["Ternary 14 × 128", "+ router_bias[r]", "argmax → expert e", "Seek 0x8C000 + e·0x8010"], color="amber", header_h=24, title_size=11, line_size=9.0))
    s.append(box(662, 340, 206, 90, "4. Expert e (1 of 14)", ["Only 1× 32 KiB streamed!", "FFN: 128 → 512 ReLU → 128", "Balanced: 6.3% – 8.3%", "Total pool: 448.2 KiB"], color="emerald", header_h=24, title_size=11, line_size=9.1))
    s.append(box(898, 340, 186, 90, "5. Halt Gate", ["P_HALT: 1×128 + b > 0", "halt_b = −160 (−2.50)", "Active when said ≥ 2", "Early exit ~2.49 loops"], color="rose", header_h=24, title_size=11, line_size=9.1))

    s.append(arrow("M 220 385 L 248 385", color="indigo"))
    s.append(arrow("M 426 385 L 454 385", color="amber"))
    s.append(arrow("M 632 385 L 662 385", color="emerald"))
    s.append(arrow("M 868 385 L 898 385", color="rose"))

    # Loop-back arrow inside Core container
    s.append(arrow("M 991 430 L 991 458 L 137 458 L 137 430", color="amber", width=1.9, label="no  &  r < 3   →   loop_i = loop_i + 1  (reuse core_attn + route new expert)", lx=563, ly=453, lsize=9.3, lbg="#13182A"))

    # Prelude -> Core (clean open left path)
    s.append(arrow("M 202 240 L 100 240 L 100 340", color="indigo", label="x = x0", lx=148, ly=233, lsize=8.6))
    # x0m -> P_INJ (clean horizontal corridor y=296)
    s.append(arrow("M 627 274 L 627 296 L 166 296 L 166 340", color="emerald", dashed=True, label="x0 >>> 1", lx=454, ly=291, lsize=8.6))

    # KV Cache dashed read line routed cleanly around right of x0m (NO text crossing!)
    s.append(arrow("M 748 174 L 748 282 L 337 282 L 337 340", color="emerald", dashed=True, width=1.3, label="K/V read", lx=748, ly=228, lsize=8.4))

    # Bottom Output Row
    s.append(box(32, 514, 210, 96, "Coda Block (1× Dense)", ["Attn (4h×16) + FFN (512)", "CODA_BASE (0x07B000)", "Decouples phrasing from core"], color="indigo", header_h=24, title_size=11.5, line_size=9.3))
    s.append(box(274, 514, 214, 43, "Vocab Head (768 × 128)", ["Ternary logits (unit 1/64)"], color="indigo", title_size=10.8, line_size=9.0, mono_lines=True))
    s.append(box(274, 567, 214, 43, "Copy / Quote Pointer", ["64×128 + 3-gram idm match"], color="emerald", title_size=10.8, line_size=9.0, mono_lines=True))
    s.append(box(522, 514, 304, 96, "Sampler + 4-Slot Anti-Repetition", [
        "said = 0:  jitter = 0  (<reaction> deterministic)",
        "said = 1:  rw0..rw3 penalty −1024 + 4× LFSR",
        "said ≥ 2:  normal LFSR jitter (0 / 64 / 128)",
        "0/45 opening BPE token collisions per intent",
    ], color="amber", header_h=24, title_size=11.3, line_size=9.2, center=False))
    s.append(box(860, 514, 248, 96, "Detokenizer → USB TX", [
        "VOCAB_BASE + (out_tok << 4)",
        "Streams mixed-case ASCII bytes",
        "0: <bos> ends reply  ·  limit 40",
        "Sets eye mood LED on said = 0",
    ], color="cyan", header_h=24, title_size=11.5, line_size=9.3, center=False))

    # Halt Gate Exit -> Coda
    s.append(arrow("M 1030 428 L 1030 494 L 137 494 L 137 514", color="rose", width=1.9, label="yes  or  r = 3   (exit loop, record loops_used)", lx=583, ly=489, lsize=9.2))
    s.append(arrow("M 242 544 L 274 535", color="indigo"))
    s.append(arrow("M 242 574 L 274 588", color="emerald"))
    s.append(arrow("M 488 535 L 522 545", color="indigo"))
    s.append(arrow("M 488 588 L 522 577", color="emerald"))
    s.append(arrow("M 826 562 L 860 562", color="cyan"))

    # Fixed-point Legend Strip
    s.append(f'<rect x="32" y="625" width="1076" height="30" rx="6" fill="{PANEL_ALT}" stroke="{BORDER}" stroke-width="1"/>')
    s.append(
        f'<text x="570" y="644" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">'
        f'Fixed-Point Formats:  x, x0: int16 (1/256)   ·   h, emb: int8 (1/32)   ·   Q, K, V: int4 (1/4)   ·   weights: 2b ternary {{-1, 0, +1}}   ·   logits/halt: 1/64'
        f'</text>'
    )

    s.append(footer(w, h, "Source: rtl/duck_brain.v, model/duck_net.py, model/duck_fixed.py", "600/600 tokens & loop counts match on live silicon"))
    s.append("</svg>\n")
    return "\n  ".join(s)


# =============================================================================
# 3. 32/32 BRAM Floorplan & 1 MB SPI Flash Map
# =============================================================================
def gen_memory_map():
    w, h = 1140, 650
    s = [svg_header(w, h)]
    s.append(title_bar(
        w,
        "Hardware Resource Map: 32/32 BRAMs & 1 MB Quad-SPI Flash",
        "Every single on-chip memory block and 97.7% of the 704 KiB userdata flash area put to work",
        [("16 KiB BRAM (100%)", "emerald"), ("688.2 / 704 KiB Userdata", "amber")],
    ))

    # ---- Panel A: 32/32 BRAM Grid
    s.append(f'<rect x="28" y="96" width="760" height="236" rx="10" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.2"/>')
    s.append(f'<text x="46" y="120" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{TEXT}">On-Chip Block RAM — 32 / 32 SB_RAM40_4K Cells (16 KiB, 100%)</text>')
    s.append(f'<text x="46" y="138" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">Power-of-2 addressing (slot &lt;&lt; 4) · qm folded into sm[240:255] · lbuf shares x0m[128:255]</text>')

    # 32 BRAM cells in 4 rows x 8 cols
    cell_specs = (
        [("kv.K", "cyan")] * 12
        + [("kv.V", "indigo")] * 12
        + [
            ("xm", "amber"),
            ("x0m*", "emerald"),
            ("hm", "amber"),
            ("fm", "amber"),
            ("sm*", "rose"),
            ("idm", "slate"),
            ("expt", "cyan"),
            ("rsq", "indigo"),
        ]
    )
    gx0, gy0, cw, ch, gap = 46, 152, 86, 36, 5
    for idx, (lbl, cname) in enumerate(cell_specs):
        r, c = divmod(idx, 8)
        cx = gx0 + c * (cw + gap)
        cy = gy0 + r * (ch + gap)
        stroke, fill, fg = COLORS[cname]
        s.append(f'<rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
        s.append(f'<text x="{cx + cw / 2}" y="{cy + 16}" text-anchor="middle" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="{fg}">{escape(lbl)}</text>')
        s.append(f'<text x="{cx + cw / 2}" y="{cy + 29}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8" fill="{MUTED}">BRAM {idx:02d}</text>')

    s.append(f'<text x="46" y="320" font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">*x0m[0:127]=x0, [128:255]=ASCII lbuf (0 extra BRAM)   ·   *sm[0:191]=scores, [200:213]=router_bias, [240:255]=qm</text>')

    # ---- Right Card: Utilization Bars
    s.append(f'<rect x="808" y="96" width="304" height="236" rx="10" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.2"/>')
    s.append(f'<text x="826" y="120" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{TEXT}">iCE40LP8K Utilization</text>')
    s.append(f'<text x="826" y="138" font-family="{FONT_MONO}" font-size="9.6" fill="{MUTED}">duck.bin (seed 11, SELF_RETURN=0)</text>')

    bars = [
        ("Logic Cells", "6,747 / 7,680", 6747 / 7680, "indigo", "87%"),
        ("Block RAM", "32 / 32", 1.0, "emerald", "100%"),
        ("Global Buffers", "8 / 8", 1.0, "cyan", "100%"),
        ("DSPs (none on chip)", "0 / 0", 0.0, "amber", "0"),
    ]
    by = 158
    for label, detail, frac, cname, pct in bars:
        stroke, fill, fg = COLORS[cname]
        s.append(f'<text x="826" y="{by}" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="{TEXT}">{escape(label)}</text>')
        s.append(f'<text x="1094" y="{by}" text-anchor="end" font-family="{FONT_MONO}" font-size="10" fill="{fg}">{escape(detail)} ({escape(pct)})</text>')
        s.append(f'<rect x="826" y="{by + 6}" width="268" height="12" rx="6" fill="#0D1117" stroke="{BORDER}" stroke-width="1"/>')
        if frac > 0:
            s.append(f'<rect x="827" y="{by + 7}" width="{266 * frac:.1f}" height="10" rx="5" fill="{stroke}"/>')
        by += 36

    s.append(f'<text x="826" y="306" font-family="{FONT_MONO}" font-size="9.5" fill="{COLORS["emerald"][2]}">CLK brain: 22.33 MHz  (PASS ≥16 MHz)</text>')
    s.append(f'<text x="826" y="321" font-family="{FONT_MONO}" font-size="9.5" fill="{COLORS["cyan"][2]}">USB clk48: 36.75 MHz  (&gt;3.0× @ 12 MHz)</text>')

    # ---- Panel B: External 1 MB SPI Flash Map (exact byte scale!)
    s.append(f'<rect x="28" y="352" width="1084" height="248" rx="10" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.2"/>')
    s.append(f'<text x="46" y="376" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{TEXT}">External 1 MB SPI Flash (0x000000 – 0x100000) — Drawn to Exact Byte Scale</text>')
    s.append(f'<text x="46" y="394" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">Adesto AT25SF081 · All writes verified by tools/safe_flash.py with readback · Bootloader area is forbidden</text>')

    bar_x, bar_w, bar_y, bar_h = 46, 1048, 412, 48
    total_flash = 0x100000
    top_segs = [
        (0x000000, 0x028000, "rose",    "Bootloader (RO)", "160 KiB", True),
        (0x028000, 0x050000, "cyan",    "duck.bin (135.1K)", "160 KiB slot", False),
        (0x050000, 0x0FC0E0, "emerald", "duck_weights.bin — Model, Vocab & UI Strings (704,736 B = 688.2 KiB / 704 KiB = 97.7%)", "0x050000–0x0FC0E0", False),
        (0x0FC0E0, 0x100000, "slate",   "", "", False),
    ]
    for a0, a1, cname, t1, t2, hatch in top_segs:
        sx = bar_x + (a0 / total_flash) * bar_w
        sw = ((a1 - a0) / total_flash) * bar_w
        stroke, fill, fg = COLORS[cname]
        f_attr = 'url(#hatch-rose)' if hatch else fill
        s.append(f'<rect x="{sx:.1f}" y="{bar_y}" width="{sw:.1f}" height="{bar_h}" fill="{f_attr}" stroke="{stroke}" stroke-width="1.3"/>')
        if t1:
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{bar_y + 21}" text-anchor="middle" font-family="{FONT_SANS}" font-size="10.8" font-weight="700" fill="{TEXT}">{escape(t1)}</text>')
        if t2:
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{bar_y + 37}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.0" fill="{fg}">{escape(t2)}</text>')

    # Hex ticks along top bar
    for addr, label, anchor in [
        (0x000000, "0x000000", "start"),
        (0x028000, "0x028000", "middle"),
        (0x050000, "0x050000", "middle"),
        (0x0FC0E0, "0x0FC0E0", "end"),
        (0x100000, "1 MB", "end"),
    ]:
        tx = bar_x + (addr / total_flash) * bar_w
        ty = bar_y + bar_h + (14 if addr != 0x0FC0E0 else 26)
        s.append(f'<line x1="{tx:.1f}" y1="{bar_y + bar_h}" x2="{tx:.1f}" y2="{bar_y + bar_h + 6}" stroke="{MUTED}" stroke-width="1"/>')
        s.append(f'<text x="{tx:.1f}" y="{ty}" text-anchor="{anchor}" font-family="{FONT_MONO}" font-size="9" fill="{MUTED}">{label}</text>')

    # Zoom connector trapezoid
    ux0 = bar_x + (0x050000 / total_flash) * bar_w
    ux1 = bar_x + (0x0FC0E0 / total_flash) * bar_w
    zy, zh = 512, 54
    s.append(f'<polygon points="{ux0:.1f},{bar_y + bar_h} {ux1:.1f},{bar_y + bar_h} {bar_x + bar_w},{zy} {bar_x},{zy}" fill="#34D399" fill-opacity="0.06" stroke="#34D399" stroke-width="0.9" stroke-opacity="0.45" stroke-dasharray="4,3"/>')
    s.append(f'<text x="{bar_x + bar_w / 2}" y="{zy - 8}" text-anchor="middle" font-family="{FONT_MONO}" font-size="9.6" font-weight="700" fill="{COLORS["emerald"][2]}">Zoom: duck_weights.bin (0x050000 – 0x0FC0E0 · 704,736 bytes · exact byte scale)</text>')

    # Zoomed userdata regions
    u0, u1 = 0x050000, 0x0FC0E0
    ud_span = u1 - u0
    ud_segs = [
        (0x050000, 0x053000, "cyan",    "V", "12K", "VOCAB"),
        (0x053000, 0x06B000, "indigo",  "EMBED", "96 KiB", "0x053000"),
        (0x06B000, 0x078000, "cyan",    "STREAM", "52 KiB", "0x06B000"),
        (0x078000, 0x07B000, "rose",    "L", "12K", "LOOP+UI"),
        (0x07B000, 0x08C000, "indigo",  "CODA+OUT", "68 KiB", "0x07B000"),
        (0x08C000, 0x0FC0E0, "amber",   "14 × Sparse MoE FFN Experts (stride 0x8010 = 32,784 B each)", "448.2 KiB  ·  0x08C000–0x0FC0E0", "EXPERT_BASE"),
    ]
    for a0, a1, cname, t1, t2, below in ud_segs:
        sx = bar_x + ((a0 - u0) / ud_span) * bar_w
        sw = ((a1 - a0) / ud_span) * bar_w
        stroke, fill, fg = COLORS[cname]
        s.append(f'<rect x="{sx:.1f}" y="{zy}" width="{sw:.1f}" height="{zh}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')
        if sw > 24:
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{zy + 23}" text-anchor="middle" font-family="{FONT_SANS}" font-size="{10.8 if sw > 120 else 9.0}" font-weight="700" fill="{TEXT}">{escape(t1)}</text>')
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{zy + 39}" text-anchor="middle" font-family="{FONT_MONO}" font-size="{9.0 if sw > 120 else 7.6}" fill="{fg}">{escape(t2)}</text>')
        else:
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{zy + 31}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" font-weight="700" fill="{fg}">{escape(t1)}</text>')
        if below:
            s.append(f'<text x="{sx + sw / 2:.1f}" y="{zy + zh + 15}" text-anchor="middle" font-family="{FONT_MONO}" font-size="8.2" fill="{MUTED}">{escape(below)}</text>')

    # Sub-tick divider lines inside 14 experts
    e_x0 = bar_x + ((0x08C000 - u0) / ud_span) * bar_w
    e_w = ((0x0FC0E0 - 0x08C000) / ud_span) * bar_w
    for k in range(1, 14):
        ex = e_x0 + (k / 14) * e_w
        s.append(f'<line x1="{ex:.1f}" y1="{zy + 45}" x2="{ex:.1f}" y2="{zy + zh}" stroke="{COLORS["amber"][0]}" stroke-width="0.7" stroke-opacity="0.55"/>')

    s.append(footer(w, h, "Free userdata tail: 0x0FC0E0–0x100000 (15.8 KiB) · LOOP_PARAM 0x078000 (4K) · CORE_MAT 0x079000 (6K) · UI_BASE 0x07A800 (2K)", "Source: model/duck_fixed.py"))
    s.append("</svg>\n")
    return "\n  ".join(s)


# =============================================================================
# 4. 2-Lane Ternary Quad-SPI MAC & Bit-Exact Verification Chain
# =============================================================================
def gen_pipeline():
    w, h = 1140, 560
    s = [svg_header(w, h)]
    s.append(title_bar(
        w,
        "2-Lane Ternary MAC & Bit-Exact Verification Pipeline",
        "Streaming 2 ternary weights per clock with zero DSPs — proven identical from PyTorch to live TinyFPGA BX silicon",
        [("2 weights / clk @ 16 MHz", "emerald"), ("600/600 silicon match", "cyan")],
    ))

    # ---- Panel A: 2-Lane Ternary MAC (S_MRUN)
    s.append(f'<rect x="28" y="96" width="1084" height="222" rx="10" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.2"/>')
    s.append(f'<text x="46" y="121" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{TEXT}">Zero-Multiplier 2-Lane Ternary MAC (rtl/duck_brain.v · state S_MRUN)</text>')
    s.append(f'<text x="46" y="139" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">No DSP blocks on iCE40LP8K: weights ∈ {{-1, 0, +1}} turn dot products into sign-select add/sub; 1 shared serial mulshift per row</text>')

    # Inputs
    s.append(box(48, 160, 194, 58, "Quad-SPI Flash (0x6B)", ["4 bits / clk: fl_data[3:0]", "2 packed ternary weights"], color="emerald", title_size=11.2, line_size=9.1, mono_lines=True))
    s.append(box(48, 238, 194, 58, "BRAM Pair Read (hm/fm)", ["16 bits / clk: xin_pair", "x_lo[7:0], x_hi[15:8]"], color="cyan", title_size=11.2, line_size=9.1, mono_lines=True))

    # Decode boxes
    s.append(box(282, 160, 176, 58, "Lane 0 Decode", ["w0 = fl_data[3:2]", "01:+x_lo · 11:−x_lo · 00:0"], color="amber", title_size=11, line_size=9.0, mono_lines=True))
    s.append(box(282, 238, 176, 58, "Lane 1 Decode", ["w1 = fl_data[1:0]", "01:+x_hi · 11:−x_hi · 00:0"], color="amber", title_size=11, line_size=9.0, mono_lines=True))

    # Add/Accum
    s.append(box(504, 182, 182, 92, "18-bit Accumulator", ["acc ← acc", "  + t0_add + t1_add", "2 MACs per clock", "(0 multipliers)"], color="indigo", header_h=24, title_size=11.2, line_size=9.2, mono_lines=True))

    # Shared mulshift
    s.append(box(734, 182, 184, 92, "Shared mulshift.v", ["Once per output row:", "r = (acc × m) >>> s", "Reused by RMSNorm,", "Attn & Copy Pointer"], color="rose", header_h=24, title_size=11.2, line_size=9.1))

    # Row output
    s.append(box(958, 182, 134, 92, "Row Output", ["sat4  → K/V/Q", "sat8  → fm/hm", "sat16 → x", "score → out"], color="emerald", header_h=24, title_size=11.2, line_size=9.2, mono_lines=True))

    s.append(arrow("M 242 183 L 282 183", color="emerald"))
    s.append(arrow("M 242 203 L 267 203 L 267 254 L 282 254", color="emerald"))
    s.append(arrow("M 242 273 L 282 273", color="cyan"))
    s.append(arrow("M 242 253 L 253 253 L 253 199 L 282 199", color="cyan"))
    s.append(arrow("M 458 189 L 484 189 L 484 214 L 504 214", color="amber"))
    s.append(arrow("M 458 267 L 484 267 L 484 242 L 504 242", color="amber"))
    s.append(arrow("M 686 228 L 734 228", color="indigo", label="row end", lx=710, ly=218, lsize=8.2))
    s.append(arrow("M 918 228 L 958 228", color="rose", label="done", lx=938, ly=218, lsize=8.3))

    # ---- Panel B: Bit-Exact Verification Chain
    s.append(f'<rect x="28" y="338" width="1084" height="170" rx="10" fill="{PANEL}" stroke="{BORDER_LIGHT}" stroke-width="1.2"/>')
    s.append(f'<text x="46" y="363" font-family="{FONT_SANS}" font-size="13.5" font-weight="700" fill="{TEXT}">Bit-Exact Verification Chain — Zero Skipped Links</text>')
    s.append(f'<text x="46" y="381" font-family="{FONT_MONO}" font-size="9.8" fill="{MUTED}">Every stage must match the previous stage identically before flashing permanent SELF_RETURN=0 silicon</text>')

    stages = [
        ("1. PyTorch Float",   "model/duck_net.py",   ["2.40M params", "loss 0.479", "14/14 MoE"],          "indigo"),
        ("2. Integer Ref",     "model/duck_fixed.py", ["hw: 92.2% react", "bl: 73.3% react", "wi: 78.6%"],  "indigo"),
        ("3. Flash Export",    "sim/duck_export.py",  ["704,736 B image", "0/7 round-trip", "duck_exp/rsq"], "amber"),
        ("4. Verilator Sim",   "sim/duck_sim.sh",     ["600/600 match", "5/5 anti-rep", "DTR + /boot"],     "cyan"),
        ("5. P&R + Timing",    "fpga/duck_build.sh",  ["6,747 LCs (87%)", "32/32 BRAMs", "22.3 MHz PASS"],  "amber"),
        ("6. Safe Flash",      "tools/safe_flash.py", ["sync + bounds", "RO bootloader", "readback OK"],    "rose"),
        ("7. Live Silicon",    "./duck.sh check",     ["600/600 match", "7/7 raw ASCII", "43.1 ms/tok"],    "emerald"),
    ]
    sx0, sw, sg, sy, sh = 46, 134, 18, 398, 92
    for idx, (st_title, st_file, st_lines, cname) in enumerate(stages):
        sx = sx0 + idx * (sw + sg)
        s.append(box(sx, sy, sw, sh, st_title, [st_file] + st_lines, color=cname, header_h=24, title_size=10.3, line_size=8.6, mono_lines=True))
        if idx < len(stages) - 1:
            s.append(arrow(f"M {sx + sw} {sy + sh / 2} L {sx + sw + sg} {sy + sh / 2}", color=cname, width=1.8))

    s.append(footer(w, h, "Every v3 artifact verified end-to-end: DuckFixed.from_image == Verilator == TinyFPGA BX silicon", "Duck BX v3 · TinyFPGA BX"))
    s.append("</svg>\n")
    return "\n  ".join(s)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "duck_soc_architecture.svg": gen_soc(),
        "duck_looped_moe.svg": gen_looped_moe(),
        "duck_memory_map.svg": gen_memory_map(),
        "duck_verification_pipeline.svg": gen_pipeline(),
    }
    for fname, content in outputs.items():
        p = OUT_DIR / fname
        p.write_text(content, encoding="utf-8")
        print(f"wrote {p} ({len(content):,} bytes)")


if __name__ == "__main__":
    main()
