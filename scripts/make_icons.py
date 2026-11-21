"""Build Cadence app icons from the approved mascot logo.

Usage::

    python -m scripts.make_icons            # or: python scripts/make_icons.py

Reads ``cadence/assets/cadence_logo.png`` (the approved mascot on its white
canvas), auto-crops the outer white background around the rounded squircle,
and writes:

    cadence/assets/cadence_icon.png   512x512 transparent
    cadence/assets/cadence.ico        multi-res (16,24,32,48,64,128,256)

If the source logo is not present yet, a faithful 5-bar acoustic squircle
emblem is rendered instead so the app remains fully wired. Drop the approved
``cadence_logo.png`` in place and re-run to swap it in — nothing else changes.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parents[1] / "cadence" / "assets"
SOURCE = ASSETS / "cadence_logo.png"
ICON_PNG = ASSETS / "cadence_icon.png"
ICON_ICO = ASSETS / "cadence.ico"
ICON_SIZES = [16, 24, 32, 48, 64, 128, 256]

# Brand palette (matches ui/theme.py warm-cream tokens)
GOLD = (185, 138, 60, 255)
INK = (28, 26, 23, 255)
CREAM = (250, 248, 244, 255)


def _render_fallback_emblem(size: int = 1024) -> Image.Image:
    """Draw a rounded-squircle acoustic emblem as a transparent RGBA image."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = int(size * 0.06)
    radius = int(size * 0.24)
    # Warm cream squircle face with a subtle ink rim
    d.rounded_rectangle(
        (pad, pad, size - pad, size - pad),
        radius=radius,
        fill=CREAM,
        outline=INK,
        width=max(2, int(size * 0.006)),
    )
    # 5-bar acoustic wave, centered, symmetric heights
    heights = [0.24, 0.38, 0.52, 0.38, 0.24]
    bar_w = int(size * 0.06)
    gap = int(size * 0.045)
    total = len(heights) * bar_w + (len(heights) - 1) * gap
    start_x = (size - total) // 2
    cy = size // 2
    for i, h in enumerate(heights):
        bh = int(size * h)
        x = start_x + i * (bar_w + gap)
        d.rounded_rectangle(
            (x, cy - bh // 2, x + bar_w, cy + bh // 2),
            radius=bar_w // 2,
            fill=GOLD,
        )
    return img


def _remove_outer_white(img: Image.Image, thresh: int = 18) -> Image.Image:
    """Flood-fill the white canvas from all four corners to transparent.

    Leaves interior whites (highlights inside the mascot) intact.
    """
    img = img.convert("RGBA")
    # Composite any existing alpha over white so the flood fill sees a clean canvas.
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img).convert("RGB")

    magic = (255, 0, 255)
    w, h = img.size
    for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        ImageDraw.floodfill(img, corner, magic, thresh=thresh)

    out = img.convert("RGBA")
    px = out.load()
    mw, mh = out.size
    for y in range(mh):
        for x in range(mw):
            r, g, b, _ = px[x, y]
            if (r, g, b) == magic:
                px[x, y] = (0, 0, 0, 0)
    return out


def _fit_square(img: Image.Image, target: int = 512, margin_ratio: float = 0.04) -> Image.Image:
    """Crop to the visible bbox, then pad/scale into a transparent square."""
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)
    inner = int(target * (1 - 2 * margin_ratio))
    img.thumbnail((inner, inner), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (target, target), (0, 0, 0, 0))
    canvas.paste(img, ((target - img.width) // 2, (target - img.height) // 2), img)
    return canvas


def build() -> int:
    ASSETS.mkdir(parents=True, exist_ok=True)

    if SOURCE.is_file():
        print(f"[make_icons] source: {SOURCE.name} ({SOURCE.stat().st_size} bytes)")
        img = Image.open(SOURCE)
        if img.mode not in ("RGBA", "LA"):
            img = img.convert("RGBA")
        img = _remove_outer_white(img)
        used = "approved logo"
    else:
        print(f"[make_icons] WARNING: {SOURCE.name} not found — using built-in emblem fallback")
        img = _render_fallback_emblem(1024)
        used = "built-in fallback emblem"

    icon = _fit_square(img, 512)
    icon.save(ICON_PNG, format="PNG")

    # ICO wants the largest frame plus every requested resolution.
    frames = [icon.resize((s, s), Image.Resampling.LANCZOS) for s in ICON_SIZES]
    frames[-1].save(
        ICON_ICO,
        format="ICO",
        sizes=[(s, s) for s in ICON_SIZES],
        append_images=frames[:-1],
    )

    print(f"[make_icons] built from {used}")
    print(f"[make_icons] wrote {ICON_PNG.relative_to(ASSETS.parents[1])} ({ICON_PNG.stat().st_size} bytes)")
    print(f"[make_icons] wrote {ICON_ICO.relative_to(ASSETS.parents[1])} ({ICON_ICO.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(build())
