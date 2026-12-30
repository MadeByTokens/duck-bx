#!/usr/bin/env python3
"""Composite a crisp 1280x420 Duck BX README hero banner over PCB/duck artwork.

Usage:
  python3 tools/gen_header.py --art path/to/artwork.png
  python3 tools/gen_header.py --art my_real_tinyfpga_bx_photo.jpg --out docs/diagrams/duck_bx_header.png
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 420
SCALE = 2  # render at 2x and downsample with LANCZOS for razor-sharp typography & rounded edges
SW, SH = W * SCALE, H * SCALE

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
BG = (13, 17, 23, 255)         # #0D1117
CARD_BG = (19, 25, 34, 235)    # #131922
BORDER = (48, 54, 61, 255)     # #30363D
TEXT = (240, 246, 252, 255)    # #F0F6FC
SUB = (203, 213, 225, 255)     # #CBD5E1
MUTED = (156, 163, 175, 255)   # #9CA3AF

PILL_COLORS = {
    "indigo":  ((129, 140, 248, 255), (30, 27, 75, 230),   (199, 210, 254, 255)),
    "emerald": ((52, 211, 153, 255),  (6, 59, 39, 230),    (167, 243, 208, 255)),
    "cyan":    ((56, 189, 248, 255),  (12, 45, 72, 230),   (125, 211, 252, 255)),
    "amber":   ((251, 191, 36, 255),  (59, 38, 6, 230),    (253, 230, 138, 255)),
}


def font(name, size):
    return ImageFont.truetype(str(FONT_DIR / name), int(size * SCALE))


def cover_crop(img: Image.Image, target_w: int, target_h: int, focus_x: float = 0.5, focus_y: float = 0.5) -> Image.Image:
    iw, ih = img.size
    scale = max(target_w / iw, target_h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = int(round((nw - target_w) * focus_x))
    y0 = int(round((nh - target_h) * focus_y))
    x0 = max(0, min(nw - target_w, x0))
    y0 = max(0, min(nh - target_h, y0))
    return resized.crop((x0, y0, x0 + target_w, y0 + target_h))


def build_header(art_path: Path, out_path: Path, art_x: int = 440, focus_x: float = 0.58, focus_y: float = 0.5, shift_crop: bool = False):
    canvas = Image.new("RGBA", (SW, SH), BG)

    # ---- Right-side PCB + rubber duck artwork with smooth horizontal alpha feather
    art = Image.open(art_path).convert("RGBA")
    if shift_crop:
        # Place cropped full-right portion spanning [art_x..W]
        pw = (W - art_x) * SCALE
        cropped = cover_crop(art, pw, SH, focus_x=focus_x, focus_y=focus_y)
        px0 = art_x * SCALE
        f0 = float(px0)
        f1 = float(px0 + 180 * SCALE)
    else:
        # Fit artwork to full banner height (no vertical cropping of duck or PCB!) and right-align
        iw, ih = art.size
        scale = SH / ih
        nw = int(round(iw * scale))
        cropped = art.resize((nw, SH), Image.Resampling.LANCZOS)
        px0 = SW - nw
        f0 = float(px0)
        f1 = float(px0 + 230 * SCALE)

    arr = np.array(cropped, dtype=np.float32)
    h_px, w_px, _ = arr.shape
    xs = np.arange(w_px, dtype=np.float32) + px0

    # Smooth smoothstep fade from solid #0D1117 on the left into full artwork on the right
    t = np.clip((xs - f0) / max(1.0, f1 - f0), 0.0, 1.0)
    alpha_x = t * t * (3.0 - 2.0 * t)  # smoothstep

    # Subtle right/top/bottom vignette so the card blends cleanly into the border
    ys = np.arange(h_px, dtype=np.float32)[:, None]
    edge_y = np.minimum(ys / (34.0 * SCALE), (h_px - 1 - ys) / (34.0 * SCALE))
    edge_y = np.clip(edge_y, 0.0, 1.0)
    vig_y = 0.78 + 0.22 * (edge_y * edge_y * (3.0 - 2.0 * edge_y))

    edge_r = np.clip((SW - 1 - xs) / (30.0 * SCALE), 0.0, 1.0)
    vig_r = 0.84 + 0.16 * edge_r

    arr[:, :, 3] = 255.0 * alpha_x[None, :] * vig_y * vig_r[None, :]
    feathered = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    canvas.alpha_composite(feathered, (px0, 0))

    # Very subtle cyan-indigo ambient glow behind the left title area
    glow = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    gy, gx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    d = ((gx - 220 * SCALE) / (360 * SCALE)) ** 2 + ((gy - 120 * SCALE) / (210 * SCALE)) ** 2
    ga = np.exp(-d * 1.8) * 18.0
    g_arr = np.zeros((SH, SW, 4), dtype=np.uint8)
    g_arr[:, :, 0] = 56
    g_arr[:, :, 1] = 189
    g_arr[:, :, 2] = 248
    g_arr[:, :, 3] = np.clip(ga, 0, 255).astype(np.uint8)
    glow = Image.fromarray(g_arr, mode="RGBA")
    canvas.alpha_composite(glow)

    draw = ImageDraw.Draw(canvas)

    # ---- Left-side Typography (x = 52 px)
    x0 = 52 * SCALE

    # Eyebrow tag
    f_eye = font("DejaVuSansMono-Bold.ttf", 12)
    draw.text((x0, 46 * SCALE), "TINYFPGA BX  ·  LATTICE iCE40LP8K", font=f_eye, fill=(56, 189, 248, 255))

    # Title: "Duck BX" + crisp amber "v3" pill
    f_title = font("DejaVuSans-Bold.ttf", 58)
    title_str = "Duck BX"
    draw.text((x0, 68 * SCALE), title_str, font=f_title, fill=TEXT)
    tb = draw.textbbox((x0, 68 * SCALE), title_str, font=f_title)
    vx = tb[2] + 16 * SCALE
    vy = 85 * SCALE
    vw, vh = 48 * SCALE, 28 * SCALE
    ps, pf, pfg = PILL_COLORS["amber"]
    draw.rounded_rectangle((vx, vy, vx + vw, vy + vh), radius=14 * SCALE, fill=pf, outline=ps, width=int(1.4 * SCALE))
    f_v = font("DejaVuSansMono-Bold.ttf", 14.5)
    vb = draw.textbbox((0, 0), "v3", font=f_v)
    draw.text((vx + (vw - (vb[2] - vb[0])) / 2 - vb[0], vy + (vh - (vb[3] - vb[1])) / 2 - vb[1]), "v3", font=f_v, fill=pfg)

    # Subtitle + secondary mono tagline
    f_sub = font("DejaVuSans-Bold.ttf", 20.5)
    draw.text((x0, 146 * SCALE), "A senior engineer in your USB stick.", font=f_sub, fill=SUB)

    f_tag = font("DejaVuSansMono.ttf", 13.5)
    draw.text((x0, 181 * SCALE), "No CPU  ·  No Python  ·  No Docker  ·  No Cloud", font=f_tag, fill=MUTED)

    # Mini live-silicon terminal snippet card (aligned flush with bottom pill row)
    cx, cy, cw, ch = x0, 224 * SCALE, 555 * SCALE, 84 * SCALE
    draw.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=10 * SCALE, fill=CARD_BG, outline=BORDER, width=int(1.4 * SCALE))
    # Subtle left amber accent strip
    draw.rounded_rectangle((cx, cy, cx + 6 * SCALE, cy + ch), radius=3 * SCALE, fill=(251, 191, 36, 255))
    f_term = font("DejaVuSansMono.ttf", 14)
    f_term_b = font("DejaVuSansMono-Bold.ttf", 14)
    draw.text((cx + 22 * SCALE, cy + 16 * SCALE), "> ", font=f_term_b, fill=(56, 189, 248, 255))
    pb = draw.textbbox((cx + 22 * SCALE, cy + 16 * SCALE), "> ", font=f_term_b)
    draw.text((pb[2], cy + 16 * SCALE), "my wifi is not working", font=f_term, fill=TEXT)
    draw.text((cx + 22 * SCALE, cy + 46 * SCALE), "(o_-) ", font=f_term_b, fill=(251, 191, 36, 255))
    eb = draw.textbbox((cx + 22 * SCALE, cy + 46 * SCALE), "(o_-) ", font=f_term_b)
    draw.text((eb[2], cy + 46 * SCALE), "Unplug wifi, watch dmesg, plug it back in.", font=f_term, fill=(167, 243, 208, 255))

    # Bottom semantic spec pills
    pills = [
        ("2.40M Looped-MoE", "indigo"),
        ("32/32 BRAMs", "emerald"),
        ("87% LCs · 0 DSPs", "cyan"),
        ("23.2 tok/s · 600/600", "amber"),
    ]
    f_pill = font("DejaVuSansMono-Bold.ttf", 11.5)
    px = x0
    py = 338 * SCALE
    ph = 30 * SCALE
    for label, cname in pills:
        ps, pf, pfg = PILL_COLORS[cname]
        lb = draw.textbbox((0, 0), label, font=f_pill)
        pw = (lb[2] - lb[0]) + 22 * SCALE
        draw.rounded_rectangle((px, py, px + pw, py + ph), radius=15 * SCALE, fill=pf, outline=ps, width=int(1.2 * SCALE))
        draw.text((px + 11 * SCALE - lb[0], py + (ph - (lb[3] - lb[1])) / 2 - lb[1]), label, font=f_pill, fill=pfg)
        px += pw + 10 * SCALE

    # ---- Outer rounded-card clip mask & crisp #30363D border
    mask = Image.new("L", (SW, SH), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, SW - 1, SH - 1), radius=20 * SCALE, fill=255)

    out_rgba = Image.new("RGBA", (SW, SH), (0, 0, 0, 0))
    out_rgba.paste(canvas, (0, 0), mask)
    od = ImageDraw.Draw(out_rgba)
    od.rounded_rectangle((1, 1, SW - 2, SH - 2), radius=20 * SCALE, outline=BORDER, width=int(1.8 * SCALE))

    final = out_rgba.resize((W, H), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, optimize=True)
    print(f"wrote {out_path} ({W}x{H}, {out_path.stat().st_size:,} bytes)")


def build_social(art_path: Path, out_path: Path):
    """Build a full-bleed 1280x640 (2:1) GitHub Social Preview (og:image) card."""
    sw, sh = 1280 * SCALE, 640 * SCALE
    canvas = Image.new("RGBA", (sw, sh), BG)

    # ---- Right-aligned PCB + rubber duck artwork scaled to full 640px height
    art = Image.open(art_path).convert("RGBA")
    iw, ih = art.size
    sc = sh / ih
    nw = int(round(iw * sc))
    cropped = art.resize((nw, sh), Image.Resampling.LANCZOS)
    px0 = sw - nw

    arr = np.array(cropped, dtype=np.float32)
    h_px, w_px, _ = arr.shape
    xs = np.arange(w_px, dtype=np.float32) + px0
    f0 = 460.0 * SCALE
    f1 = 690.0 * SCALE
    t = np.clip((xs - f0) / max(1.0, f1 - f0), 0.0, 1.0)
    alpha_x = t * t * (3.0 - 2.0 * t)
    arr[:, :, 3] = 255.0 * alpha_x[None, :]
    feathered = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    canvas.alpha_composite(feathered, (px0, 0))

    # Subtle cyan-indigo ambient glow behind the left title area
    gy, gx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    d = ((gx - 260 * SCALE) / (400 * SCALE)) ** 2 + ((gy - 180 * SCALE) / (280 * SCALE)) ** 2
    ga = np.exp(-d * 1.8) * 18.0
    g_arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    g_arr[:, :, 0] = 56
    g_arr[:, :, 1] = 189
    g_arr[:, :, 2] = 248
    g_arr[:, :, 3] = np.clip(ga, 0, 255).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(g_arr, mode="RGBA"))

    draw = ImageDraw.Draw(canvas)
    x0 = 68 * SCALE

    # Subtle accent bar along the very top edge
    draw.rectangle((0, 0, sw, 4 * SCALE), fill=(56, 189, 248, 190))

    # Eyebrow tag
    f_eye = font("DejaVuSansMono-Bold.ttf", 14.5)
    draw.text((x0, 74 * SCALE), "MADEBYTOKENS / DUCK-BX  ·  iCE40LP8K", font=f_eye, fill=(56, 189, 248, 255))

    # Display title: "Duck BX" + amber "v3" pill
    f_title = font("DejaVuSans-Bold.ttf", 76)
    draw.text((x0, 108 * SCALE), "Duck BX", font=f_title, fill=TEXT)
    tb = draw.textbbox((x0, 108 * SCALE), "Duck BX", font=f_title)
    vx = tb[2] + 20 * SCALE
    vy = 132 * SCALE
    vw, vh = 60 * SCALE, 36 * SCALE
    ps, pf, pfg = PILL_COLORS["amber"]
    draw.rounded_rectangle((vx, vy, vx + vw, vy + vh), radius=18 * SCALE, fill=pf, outline=ps, width=int(1.6 * SCALE))
    f_v = font("DejaVuSansMono-Bold.ttf", 18)
    vb = draw.textbbox((0, 0), "v3", font=f_v)
    draw.text((vx + (vw - (vb[2] - vb[0])) / 2 - vb[0], vy + (vh - (vb[3] - vb[1])) / 2 - vb[1]), "v3", font=f_v, fill=pfg)

    # Subtitle & tagline
    f_sub = font("DejaVuSans-Bold.ttf", 25)
    draw.text((x0, 210 * SCALE), "A senior engineer in your USB stick.", font=f_sub, fill=SUB)

    f_tag = font("DejaVuSansMono.ttf", 15.5)
    draw.text((x0, 252 * SCALE), "No CPU  ·  No Python  ·  No Docker  ·  No Cloud", font=f_tag, fill=MUTED)

    # Live-silicon terminal snippet card
    cx, cy, cw, ch = x0, 308 * SCALE, 556 * SCALE, 104 * SCALE
    draw.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=12 * SCALE, fill=CARD_BG, outline=BORDER, width=int(1.6 * SCALE))
    draw.rounded_rectangle((cx, cy, cx + 7 * SCALE, cy + ch), radius=3 * SCALE, fill=(251, 191, 36, 255))
    f_term = font("DejaVuSansMono.ttf", 15.5)
    f_term_b = font("DejaVuSansMono-Bold.ttf", 15.5)
    draw.text((cx + 24 * SCALE, cy + 20 * SCALE), "> ", font=f_term_b, fill=(56, 189, 248, 255))
    pb = draw.textbbox((cx + 24 * SCALE, cy + 20 * SCALE), "> ", font=f_term_b)
    draw.text((pb[2], cy + 20 * SCALE), "my wifi is not working", font=f_term, fill=TEXT)
    draw.text((cx + 24 * SCALE, cy + 56 * SCALE), "(o_-) ", font=f_term_b, fill=(251, 191, 36, 255))
    eb = draw.textbbox((cx + 24 * SCALE, cy + 56 * SCALE), "(o_-) ", font=f_term_b)
    draw.text((eb[2], cy + 56 * SCALE), "Unplug wifi, watch dmesg, plug it back in.", font=f_term, fill=(167, 243, 208, 255))

    # 2x2 grid of bold semantic spec pills
    rows = [
        [("2.40M Looped-MoE", "indigo"), ("32/32 BRAMs (16 KiB)", "emerald")],
        [("87% LCs · 0 DSPs", "cyan"),   ("23.2 tok/s · 600/600", "amber")],
    ]
    f_pill = font("DejaVuSansMono-Bold.ttf", 13.5)
    py = 448 * SCALE
    ph = 38 * SCALE
    for row in rows:
        px = x0
        for label, cname in row:
            ps, pf, pfg = PILL_COLORS[cname]
            lb = draw.textbbox((0, 0), label, font=f_pill)
            pw = (lb[2] - lb[0]) + 28 * SCALE
            draw.rounded_rectangle((px, py, px + pw, py + ph), radius=19 * SCALE, fill=pf, outline=ps, width=int(1.4 * SCALE))
            draw.text((px + 14 * SCALE - lb[0], py + (ph - (lb[3] - lb[1])) / 2 - lb[1]), label, font=f_pill, fill=pfg)
            px += pw + 12 * SCALE
        py += ph + 14 * SCALE

    final = canvas.convert("RGB").resize((1280, 640), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, optimize=True)
    sz = out_path.stat().st_size
    print(f"wrote {out_path} (1280x640 RGB, {sz:,} bytes, {sz / 1024:.1f} KiB)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--art", required=True, help="Path to PCB + rubber duck image")
    ap.add_argument("--out", default=None, help="Output PNG path")
    ap.add_argument("--social", action="store_true", help="Build full-bleed 1280x640 GitHub Social Preview (og:image)")
    ap.add_argument("--focus-x", type=float, default=0.55)
    ap.add_argument("--focus-y", type=float, default=0.50)
    ap.add_argument("--shift-crop", action="store_true", help="Crop/place artwork strictly on right half (useful for centered real photos)")
    ap.add_argument("--art-x", type=int, default=520, help="Left X pixel when --shift-crop is set")
    a = ap.parse_args()
    if a.social:
        out = Path(a.out or "docs/diagrams/duck_bx_social_preview.png")
        build_social(Path(a.art), out)
    else:
        out = Path(a.out or "docs/diagrams/duck_bx_header.png")
        build_header(Path(a.art), out, art_x=a.art_x, focus_x=a.focus_x, focus_y=a.focus_y, shift_crop=a.shift_crop)


if __name__ == "__main__":
    main()
