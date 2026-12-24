#!/usr/bin/env python3
"""Draw the neutral placeholder app icon deterministically: a charcoal tile with a white play triangle.

    engine/.venv/bin/python scripts/make_placeholder_icon.py

Writes resources/app-icon.png (1024 px), resources/app-icon.svg (same drawing as vectors), and
build/icon.png, build/icon.ico, build/icon.icns. Needs Pillow (the engine venv has it). The drawing is
original and carries no brand: replace the files with your own artwork whenever you like; every other file
refers to these names only.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1024
SUPERSAMPLE = 4
TILE = (28, 31, 38, 255)
MARK = (250, 250, 250, 255)
CORNER_RADIUS = 230
# Play triangle, as fractions of the tile: left edge, right tip, half height around the centre line.
TRIANGLE = ((0.38, 0.28), (0.38, 0.72), (0.70, 0.50))
ICO_SIZES = [(s, s) for s in (16, 24, 32, 48, 64, 128, 256)]


def draw(size: int) -> Image.Image:
    scale = size * SUPERSAMPLE
    image = Image.new("RGBA", (scale, scale), (0, 0, 0, 0))
    painter = ImageDraw.Draw(image)
    painter.rounded_rectangle((0, 0, scale - 1, scale - 1), radius=CORNER_RADIUS * scale // SIZE, fill=TILE)
    painter.polygon([(x * scale, y * scale) for x, y in TRIANGLE], fill=MARK)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def svg() -> str:
    points = " ".join(f"{x * SIZE:g},{y * SIZE:g}" for x, y in TRIANGLE)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}" width="{SIZE}" height="{SIZE}">\n'
        f'  <rect width="{SIZE}" height="{SIZE}" rx="{CORNER_RADIUS}" fill="#{TILE[0]:02x}{TILE[1]:02x}{TILE[2]:02x}"/>\n'
        f'  <polygon points="{points}" fill="#{MARK[0]:02x}{MARK[1]:02x}{MARK[2]:02x}"/>\n'
        "</svg>\n"
    )


def main() -> None:
    master = draw(SIZE)
    (ROOT / "resources").mkdir(exist_ok=True)
    master.save(ROOT / "resources/app-icon.png")
    master.save(ROOT / "build/icon.png")
    master.save(ROOT / "build/icon.ico", sizes=ICO_SIZES)
    master.save(ROOT / "build/icon.icns")
    (ROOT / "resources/app-icon.svg").write_text(svg(), encoding="utf-8")
    print("wrote resources/app-icon.png, resources/app-icon.svg, build/icon.png, build/icon.ico, build/icon.icns")


if __name__ == "__main__":
    main()
