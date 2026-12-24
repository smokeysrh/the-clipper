"""Hook card and watermark renderer for the Shorts, driven by a theme folder.

clip_job.py runs this inside the engine venv (the only Python with Pillow), with the same clean environment as
copy_llm.py:

    env -i HOME=... PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        <engine checkout>/engine/.venv/bin/python -B brand_card.py < request.json

stdin is one JSON object, stdout one JSON object. Every op takes the optional `themeDir` (a folder holding
`theme.json`; absent or empty means the shipped `themes/default`) and `fontsDir` (where a theme's font is looked for
when the theme folder does not hold it, normally the engine's own `assets/fonts`):

  {"op": "fit", "titles": ["...", ...]}
      -> {"results": [{"ok": true, "fontPx": 90, "lines": [...], "box": [x0, y0, x1, y1]} |
                      {"ok": false, "reason": "too long" | "glyph", "detail": "..."}]}
  {"op": "card", "title": "...", "out": "card.png"}
      -> {"ok": true, "x": .., "y": .., "w": .., "h": .., "fontPx": .., "lines": [...], "box": [...]}
         (a cropped RGBA PNG; overlay it at x, y)
  {"op": "watermark", "out": "wm.png"}
      -> {"w": .., "h": .., "logoX": .., "logoY": .., "logoW": .., "logoH": ..}
         (overlay it so the logo's top-left lands where you want: x - logoX, y - logoY). A theme with no logo gets a
         2 x 2 transparent PNG (`"empty": true`), so the overlay step needs no special case and nothing is drawn.
         The legacy `"logo": "<png>"` field still overrides the theme's logo.
  {"op": "theme"}
      -> {"ok": true, "name": .., "accent": "#rrggbb", "ink": "#rrggbb", "font": "<path>", "logo": "<path>" | null,
          "captionPreset": ".."}   (what a job's start-up check prints; a bad theme is the error below)

A problem with the request or the theme answers {"error": "<plain English>"} with exit 2. The `fit` and `card` ops
share `layout_card`, so the copy check and the card never disagree about whether a title fits or how big it is drawn.

The hook card is stacked accent bars skewed 10 degrees with ink text in the theme's face, uppercase, 108 px down to
72 px, at most 3 lines in 880 px, left edge x=64, bottom edge anchored at y=630, soft ink shadow. The watermark is the
theme's logo, 270 px wide, no plate, a soft ink halo, 75% opacity. Geometry is fixed (the engine composes the footage
around it); a theme changes colours, the face and the logo. `themes/README.md` has the file format.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

sys.dont_write_bytecode = True

# ---- themes
THEME_FILE = "theme.json"
DEFAULT_THEME_DIR = Path(__file__).resolve().parent / "themes" / "default"
THEME_KEYS = {"name", "description", "license", "colors", "font", "logo", "captionPreset"}
COLOR_KEYS = {"accent", "ink"}
HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")
PLAIN_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# ---- frame and hook card geometry (px of the 1080x1920 clip)
FRAME_W, FRAME_H = 1080, 1920
CARD_LEFT = 64
CARD_BOTTOM = 630            # the card's bottom edge; the footage band starts at 656
CARD_TOP_LIMIT = 300         # a card never reaches above this (the watermark sits above it)
CARD_MAX_TEXT_W = 880
CARD_MAX_LINES = 3
CARD_START_PX = 108
CARD_MIN_PX = 72
CARD_STEP_PX = 2
CARD_PAD_X, CARD_PAD_Y, CARD_GAP = 30, 14, 10
CARD_SKEW_DEG = 10
CARD_SHADOW = (0.5, 16, 10)  # opacity, blur, y offset
CARD_RIGHT_LIMIT = FRAME_W - CARD_LEFT + 24   # the sheared bars may overhang the side margin by this much
CROP_MARGIN = 60             # transparent margin kept around the card and watermark (shadow, halo)

# ---- watermark
WM_WIDTH = 270
WM_OPACITY = 0.75
WM_HALO = (6, 18, 14, 0.72)  # grow, corner radius, blur, opacity
EMPTY_MARK_PX = 2            # the transparent stand-in for a theme with no logo


class ThemeError(Exception):
    """The theme folder cannot be used. The message is plain English and names the file and the fix."""


@dataclass(frozen=True)
class Theme:
    name: str
    accent: tuple[int, int, int]
    ink: tuple[int, int, int]
    font: Path
    logo: Path | None
    caption_preset: str


@dataclass(frozen=True)
class CardLayout:
    lines: list[str]
    font_px: int
    bar_h: int
    card_h: int
    widths: list[int]
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 of the sheared bars


def parse_color(value: object, where: str) -> tuple[int, int, int]:
    if not isinstance(value, str) or not HEX_COLOR.fullmatch(value):
        raise ThemeError(f"{where} must be a colour written like #FFFFFF (six hex digits), not {value!r}")
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)


def inside(folder: Path, name: object, where: str) -> Path:
    """A file named by the theme, which must sit in the theme's own folder (no paths, no `..`)."""
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name.startswith("."):
        raise ThemeError(f"{where} must be a plain file name inside the theme folder, not {name!r}")
    return folder / name


def load_theme(theme_dir: str | Path | None = None, fonts_dir: str | Path | None = None) -> Theme:
    """Read and check `<theme_dir>/theme.json` (the shipped default when no folder is given). The font is looked for in
    the theme folder first and then in `fonts_dir`; a logo, when named, must be in the theme folder."""
    folder = Path(theme_dir) if theme_dir else DEFAULT_THEME_DIR
    path = folder / THEME_FILE
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ThemeError(f"the theme folder {folder} has no {THEME_FILE}: point the theme setting at a folder that does "
                         f"(the shipped ones are themes/default and themes/night-plate), or leave it empty") from None
    except (OSError, ValueError) as error:
        raise ThemeError(f"{path} can't be read as JSON ({type(error).__name__})") from None
    if not isinstance(raw, dict):
        raise ThemeError(f"{path} must hold one JSON object")
    unknown = sorted(set(raw) - THEME_KEYS)
    if unknown:
        raise ThemeError(f"{path} has unknown key(s): {', '.join(unknown)} (allowed: {', '.join(sorted(THEME_KEYS))})")
    colors = raw.get("colors")
    if not isinstance(colors, dict) or set(colors) != COLOR_KEYS:
        raise ThemeError(f"{path}: colors must be an object with exactly accent and ink, each like #FFFFFF")
    accent = parse_color(colors["accent"], f"{path}: colors.accent")
    ink = parse_color(colors["ink"], f"{path}: colors.ink")
    font_name = inside(folder, raw.get("font"), f"{path}: font").name
    font = folder / font_name
    if not font.is_file():
        font = Path(fonts_dir) / font_name if fonts_dir else font
    if not font.is_file():
        where = f"the theme folder or {fonts_dir}" if fonts_dir else "the theme folder"
        raise ThemeError(f"{path}: the font {font_name} is not in {where}; copy a .ttf or .otf you may use there")
    logo = None
    if raw.get("logo"):
        logo = inside(folder, raw["logo"], f"{path}: logo")
        if not logo.is_file():
            raise ThemeError(f"{path}: the logo {raw['logo']} is not in the theme folder (leave logo empty for no watermark)")
    preset = raw.get("captionPreset", "")
    if not isinstance(preset, str) or (preset and not PLAIN_WORD.fullmatch(preset)):
        raise ThemeError(f"{path}: captionPreset must be the engine's caption preset name (one word), or left out")
    return Theme(str(raw.get("name") or folder.name), accent, ink, font, logo, preset)


def hex_color(color: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*color)


def card_font(theme: Theme, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(theme.font), size)


def rgba(color: tuple[int, int, int], alpha: float = 1.0) -> tuple[int, int, int, int]:
    return (color[0], color[1], color[2], round(255 * alpha))


def cap_height(font: ImageFont.FreeTypeFont) -> int:
    return -font.getbbox("H", anchor="ls")[1]


def wrap_balanced(text: str, font: ImageFont.FreeTypeFont, max_w: int, max_lines: int) -> list[str] | None:
    """Fewest lines that fit max_w, then the narrowest width that keeps that count (balanced)."""
    words = text.split()

    def greedy(width: int) -> list[str]:
        lines, current = [], ""
        for word in words:
            trial = f"{current} {word}".strip()
            if current and font.getlength(trial) > width:
                lines.append(current)
                current = word
            else:
                current = trial
        lines.append(current)
        return lines

    base = greedy(max_w)
    if len(base) > max_lines or any(font.getlength(line) > max_w for line in base):
        return None
    low, high = 1, max_w
    while low < high:
        mid = (low + high) // 2
        trial = greedy(mid)
        if len(trial) == len(base) and all(font.getlength(line) <= mid for line in trial):
            high = mid
        else:
            low = mid + 1
    return greedy(high)


def glyph_pixels(font: ImageFont.FreeTypeFont, char: str) -> bytes:
    size = round(font.size * 2)
    image = Image.new("L", (size, size), 0)
    ImageDraw.Draw(image).text((size // 4, size // 4), char, font=font, fill=255)
    return image.tobytes()


def missing_glyphs(font: ImageFont.FreeTypeFont, text: str) -> list[str]:
    """Characters the face has no glyph for: they would draw as its .notdef box (U+FFFF has none)."""
    notdef = glyph_pixels(font, "\uffff")
    return sorted({c for c in text if not c.isspace() and glyph_pixels(font, c) == notdef})


def display_text(title: str) -> str:
    return " ".join(title.split()).upper()


def layout_card(theme: Theme, title: str) -> CardLayout | str:
    """The card for `title`, or the reason it cannot be drawn: "empty", "glyph:<chars>" or "too long"."""
    text = display_text(title)
    if not text:
        return "empty"
    probe = card_font(theme, CARD_START_PX)
    missing = missing_glyphs(probe, text)
    if missing:
        return "glyph:" + "".join(missing)
    for size in range(CARD_START_PX, CARD_MIN_PX - 1, -CARD_STEP_PX):
        font = card_font(theme, size)
        lines = wrap_balanced(text, font, CARD_MAX_TEXT_W, CARD_MAX_LINES)
        if not lines:
            continue
        bar_h = cap_height(font) + 2 * CARD_PAD_Y
        card_h = len(lines) * bar_h + (len(lines) - 1) * CARD_GAP
        widths = [round(font.getlength(line)) for line in lines]
        overhang = round(card_h / 2 * math.tan(math.radians(CARD_SKEW_DEG)))
        top = CARD_BOTTOM - card_h
        box = (CARD_LEFT - overhang, top, CARD_LEFT + max(widths) + 2 * CARD_PAD_X + overhang, CARD_BOTTOM)
        if top < CARD_TOP_LIMIT or box[2] > CARD_RIGHT_LIMIT:
            continue  # too tall or too wide for the zone at this size; a smaller size may still fit
        return CardLayout(lines, size, bar_h, card_h, widths, box)
    return "too long"


def shear_x(image: Image.Image, degrees: float, pivot_y: float) -> Image.Image:
    """Skew horizontally (CSS skewX(-deg)): content moves right toward the top."""
    k = math.tan(math.radians(degrees))
    return image.transform(image.size, Image.AFFINE, (1, k, -k * pivot_y, 0, 1, 0), Image.BICUBIC)


def blurred_shadow(layer: Image.Image, color: tuple[int, int, int], opacity: float, blur: int,
                   dx: int = 0, dy: int = 0) -> Image.Image:
    alpha = layer.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda v: round(v * opacity))
    shadow = Image.new("RGBA", layer.size, rgba(color))
    shadow.putalpha(alpha)
    return ImageChops.offset(shadow, dx, dy) if dx or dy else shadow


def crop_to_content(image: Image.Image) -> tuple[Image.Image, int, int]:
    """Trim a transparent layer to its content plus CROP_MARGIN; returns (image, x, y) of its top-left."""
    left, top, right, bottom = image.getchannel("A").point(lambda v: 255 if v else 0).getbbox()
    box = (max(0, left - CROP_MARGIN), max(0, top - CROP_MARGIN),
           min(image.width, right + CROP_MARGIN), min(image.height, bottom + CROP_MARGIN))
    return image.crop(box), box[0], box[1]


def render_card(theme: Theme, title: str, out: Path) -> dict:
    layout = layout_card(theme, title)
    if isinstance(layout, str):
        return {"ok": False, "reason": layout}
    font = card_font(theme, layout.font_px)
    cap_h = cap_height(font)
    top = CARD_BOTTOM - layout.card_h
    layer = Image.new("RGBA", (FRAME_W, FRAME_H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for index, line in enumerate(layout.lines):
        y = top + index * (layout.bar_h + CARD_GAP)
        draw.rectangle([CARD_LEFT, y, CARD_LEFT + layout.widths[index] + 2 * CARD_PAD_X, y + layout.bar_h],
                       fill=rgba(theme.accent))
        draw.text((CARD_LEFT + CARD_PAD_X, y + CARD_PAD_Y + cap_h), line, font=font, fill=rgba(theme.ink), anchor="ls")
    layer = shear_x(layer, CARD_SKEW_DEG, top + layout.card_h / 2)
    opacity, blur, offset = CARD_SHADOW
    composed = blurred_shadow(layer, theme.ink, opacity, blur, 0, offset)
    composed.alpha_composite(layer)
    cropped, x, y = crop_to_content(composed)
    cropped.save(out, "PNG")
    return {"ok": True, "x": x, "y": y, "w": cropped.width, "h": cropped.height, "fontPx": layout.font_px,
            "lines": layout.lines, "box": list(layout.box)}


def render_watermark(logo_png: Path | None, out: Path, ink: tuple[int, int, int]) -> dict:
    """The theme's logo, only downscaled (Lanczos), never recoloured, over a soft ink halo. With no logo: a transparent
    stand-in the overlay step lays down without drawing anything."""
    if logo_png is None:
        Image.new("RGBA", (EMPTY_MARK_PX, EMPTY_MARK_PX), (0, 0, 0, 0)).save(out, "PNG")
        return {"w": EMPTY_MARK_PX, "h": EMPTY_MARK_PX, "logoX": 0, "logoY": 0, "logoW": EMPTY_MARK_PX,
                "logoH": EMPTY_MARK_PX, "empty": True}
    source = Image.open(logo_png).convert("RGBA")
    bounds = source.getchannel("A").getbbox()
    if bounds is None:
        raise ThemeError(f"the logo {logo_png.name} is fully transparent")
    source = source.crop(bounds)
    logo = source.resize((WM_WIDTH, round(source.height * WM_WIDTH / source.width)), Image.LANCZOS)
    grow, radius, blur, halo_opacity = WM_HALO
    margin = CROP_MARGIN
    canvas = (logo.width + 2 * margin, logo.height + 2 * margin)
    halo = Image.new("RGBA", canvas, (0, 0, 0, 0))
    ImageDraw.Draw(halo).rounded_rectangle(
        [margin - grow, margin - grow, margin + logo.width + grow, margin + logo.height + grow],
        radius=radius, fill=rgba(ink))
    group = blurred_shadow(halo, ink, halo_opacity, blur)
    group.alpha_composite(logo, (margin, margin))
    group.putalpha(group.getchannel("A").point(lambda v: round(v * WM_OPACITY)))
    group.save(out, "PNG")
    return {"w": group.width, "h": group.height, "logoX": margin, "logoY": margin,
            "logoW": logo.width, "logoH": logo.height}


def fit_result(theme: Theme, title: str) -> dict:
    layout = layout_card(theme, title)
    if isinstance(layout, str):
        reason, _, detail = layout.partition(":")
        return {"ok": False, "reason": reason, "detail": detail}
    return {"ok": True, "fontPx": layout.font_px, "lines": layout.lines, "box": list(layout.box)}


def theme_summary(theme: Theme) -> dict:
    return {"ok": True, "name": theme.name, "accent": hex_color(theme.accent), "ink": hex_color(theme.ink),
            "font": str(theme.font), "logo": str(theme.logo) if theme.logo else None, "captionPreset": theme.caption_preset}


def main() -> int:
    request = json.load(sys.stdin)
    op = request.get("op")
    try:
        theme = load_theme(request.get("themeDir"), request.get("fontsDir"))
        if op == "fit":
            reply = {"results": [fit_result(theme, str(title)) for title in request["titles"]]}
        elif op == "card":
            reply = render_card(theme, str(request["title"]), Path(request["out"]))
        elif op == "watermark":
            logo = Path(request["logo"]) if request.get("logo") else theme.logo
            reply = render_watermark(logo, Path(request["out"]), theme.ink)
        elif op == "theme":
            reply = theme_summary(theme)
        else:
            json.dump({"error": f"unknown op {op!r}"}, sys.stdout)
            return 2
    except ThemeError as error:
        json.dump({"error": str(error)}, sys.stdout)
        return 2
    except KeyError as error:
        json.dump({"error": f"the {op} request is missing {error.args[0]!r}"}, sys.stdout)
        return 2
    json.dump(reply, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
