"""Themes: an optional look (caption style plus the colours a styled shot draws) loaded from `assets/themes/<id>/theme.json`.

The engine's own look is neutral. A theme is data, not code: a folder with one `theme.json`, read and checked here, so
adding a look never means editing the engine. `get_caption_preset` and `get_available_presets` in `config` list the
themes found next to the built-in presets.

theme.json
    id            the preset id (the folder name; lower-case letters, digits and hyphens)
    name          the label shown in the preset list
    description   one line for the preset list
    preview_colors   {"primary": "#RRGGBB", "highlight": "#RRGGBB"}
    caption       CaptionStyle fields to override (unknown names, wrong types and bad colours are refused)
    seam_color, inset_border_color   optional "#RRGGBB" (the line between stacked panels, the inset webcam's border)

`caption.font_name` must be a face shipped in assets/fonts.
"""

import json
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional

from clip_engine.config import CaptionStyle

THEMES_ENV = "THE_CLIPPER_THEMES_DIR"
THEME_FILE = "theme.json"
ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")
# CaptionStyle is a plain class whose annotated class attributes are its fields.
CAPTION_FIELDS = tuple(CaptionStyle.__annotations__)
# Fields that hold a colour: checked as #RRGGBB.
COLOR_FIELDS = frozenset(name for name in CAPTION_FIELDS if name.endswith("_color"))
LOOK_FIELDS = ("seam_color", "inset_border_color")
KNOWN_KEYS = frozenset({"id", "name", "description", "preview_colors", "caption", *LOOK_FIELDS})
REQUIRED_KEYS = ("id", "name", "description", "preview_colors", "caption")


class ThemeError(ValueError):
    """A theme file that is missing, unreadable or not valid. The message names the file and the problem."""


@dataclass(frozen=True)
class Theme:
    id: str
    name: str
    description: str
    preview_colors: dict[str, str]
    caption: dict[str, Any] = field(default_factory=dict)
    seam_color: Optional[str] = None
    inset_border_color: Optional[str] = None

    def caption_style(self) -> CaptionStyle:
        """A fresh CaptionStyle: the engine defaults, the theme's overrides, and the theme's look colours."""
        style = CaptionStyle()
        for key, value in self.caption.items():
            setattr(style, key, value)
        style.seam_color = self.seam_color
        style.inset_border_color = self.inset_border_color
        return style

    def preset_entry(self) -> dict:
        """The theme as an entry of `get_available_presets()`."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "preview_colors": dict(self.preview_colors),
        }


def themes_dir() -> str:
    """Where themes live: `THE_CLIPPER_THEMES_DIR` when set, else `assets/themes` beside the engine package."""
    override = os.environ.get(THEMES_ENV)
    if override:
        return override
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "themes")


def _check_color(where: str, key: str, value: object) -> None:
    if not isinstance(value, str) or not COLOR_PATTERN.match(value):
        raise ThemeError(f"{where}: {key} must be a #RRGGBB colour, got {value!r}")


def _check_caption(where: str, caption: object) -> dict[str, Any]:
    if not isinstance(caption, dict):
        raise ThemeError(f"{where}: caption must be an object")
    types = set(CAPTION_FIELDS)
    default = CaptionStyle()
    for key, value in caption.items():
        if key not in types or key in LOOK_FIELDS:
            raise ThemeError(f"{where}: caption has an unknown field {key!r}")
        if key in COLOR_FIELDS:
            if value is not None:
                _check_color(where, f"caption.{key}", value)
            continue
        current = getattr(default, key)
        # bool is an int subclass: check it first so 1 is not a flag and True is not a size.
        if isinstance(current, bool):
            ok = isinstance(value, bool)
        elif isinstance(current, int):
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(current, float):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif isinstance(current, str):
            ok = isinstance(value, str)
        else:  # an Optional field whose default is None (anchor_y, top_limit)
            ok = value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))
        if not ok:
            raise ThemeError(f"{where}: caption.{key} has the wrong type ({type(value).__name__})")
    return dict(caption)


def parse_theme(raw: object, where: str, folder_id: Optional[str] = None) -> Theme:
    """Check one decoded theme.json and build the Theme. `folder_id` (the folder name) must equal `id`."""
    if not isinstance(raw, dict):
        raise ThemeError(f"{where}: the file must hold one JSON object")
    for key in REQUIRED_KEYS:
        if key not in raw:
            raise ThemeError(f"{where}: missing {key!r}")
    for key in raw:
        if key not in KNOWN_KEYS:
            raise ThemeError(f"{where}: unknown key {key!r}")
    theme_id = raw["id"]
    if not isinstance(theme_id, str) or not ID_PATTERN.match(theme_id):
        raise ThemeError(f"{where}: id must be lower-case words joined by hyphens, got {theme_id!r}")
    if folder_id is not None and theme_id != folder_id:
        raise ThemeError(f"{where}: id {theme_id!r} does not match its folder {folder_id!r}")
    for key in ("name", "description"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise ThemeError(f"{where}: {key} must be a non-empty string")
    preview = raw["preview_colors"]
    if not isinstance(preview, dict) or set(preview) != {"primary", "highlight"}:
        raise ThemeError(f"{where}: preview_colors needs exactly primary and highlight")
    for key, value in preview.items():
        _check_color(where, f"preview_colors.{key}", value)
    for key in LOOK_FIELDS:
        if raw.get(key) is not None:
            _check_color(where, key, raw[key])
    return Theme(
        id=theme_id,
        name=raw["name"],
        description=raw["description"],
        preview_colors=dict(preview),
        caption=_check_caption(where, raw["caption"]),
        seam_color=raw.get("seam_color"),
        inset_border_color=raw.get("inset_border_color"),
    )


def load_themes(directory: Optional[str] = None) -> dict[str, Theme]:
    """Every theme under `directory` (default `themes_dir()`), by id. A missing folder is no themes; a bad theme raises."""
    root = directory or themes_dir()
    if not os.path.isdir(root):
        return {}
    found: dict[str, Theme] = {}
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name, THEME_FILE)
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as error:
            raise ThemeError(f"{path}: cannot read the theme ({error})") from error
        theme = parse_theme(raw, path, folder_id=name)
        found[theme.id] = theme
    return found


@lru_cache(maxsize=4)
def _cached(directory: str) -> dict[str, Theme]:
    return load_themes(directory)


def available_themes() -> dict[str, Theme]:
    """The themes next to the engine (or under THE_CLIPPER_THEMES_DIR), read once per folder."""
    return _cached(themes_dir())


def get_theme(theme_id: str) -> Optional[Theme]:
    return available_themes().get(theme_id)
