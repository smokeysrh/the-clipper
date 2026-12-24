"""Themes (clip_engine.themes): loading, validation, the shipped example theme, and the colours a styled shot draws.

The shipped theme is also the example in docs/themes.md; the last class pins that the engine's own look is neutral
without it.
"""

import asyncio
import copy
import json
import os

import pytest

from clip_engine import themes
from clip_engine.config import CaptionStyle, get_available_presets, get_caption_preset
from clip_engine.services.layout_analyzer import Box, ClipLayoutPlan, Emphasis, LayoutType, ShotLayout, ShotStyle
from clip_engine.services.layout_renderer import DEFAULT_LOOK, ShotLook, build_layout_graph

SHIPPED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "themes")
GOOD = {
    "id": "plain-test",
    "name": "Plain test",
    "description": "A theme for a test.",
    "preview_colors": {"primary": "#FFFFFF", "highlight": "#00FF00"},
    "caption": {"font_size": 90, "uppercase": False, "highlight_color": "#00FF00", "anchor_y": 1400},
    "seam_color": "#102030",
    "inset_border_color": "#AABBCC",
}


def write_theme(root, raw, folder=None):
    folder = folder or raw["id"]
    path = root / folder
    path.mkdir(parents=True, exist_ok=True)
    (path / "theme.json").write_text(json.dumps(raw), encoding="utf-8")
    return path


def variant(**changes):
    raw = copy.deepcopy(GOOD)
    for key, value in changes.items():
        if value is KeyError:
            del raw[key]
        else:
            raw[key] = value
    return raw


class TestLoading:
    def test_a_good_theme_loads_and_builds_a_caption_style(self, tmp_path):
        write_theme(tmp_path, GOOD)
        theme = themes.load_themes(str(tmp_path))["plain-test"]
        style = theme.caption_style()
        assert isinstance(style, CaptionStyle)
        assert (style.font_size, style.uppercase, style.highlight_color, style.anchor_y) == (90, False, "#00FF00", 1400)
        assert (style.seam_color, style.inset_border_color) == ("#102030", "#AABBCC")
        assert style.max_words_per_line == CaptionStyle().max_words_per_line, "fields the theme leaves out keep the default"

    def test_each_style_is_a_fresh_object(self, tmp_path):
        write_theme(tmp_path, GOOD)
        theme = themes.load_themes(str(tmp_path))["plain-test"]
        first = theme.caption_style()
        first.font_size = 1
        first.max_words_per_line = 9  # a field the theme does not set
        second = theme.caption_style()
        assert second is not first
        assert (second.font_size, second.max_words_per_line) == (90, CaptionStyle().max_words_per_line)

    def test_a_missing_folder_is_no_themes(self, tmp_path):
        assert themes.load_themes(str(tmp_path / "nowhere")) == {}

    def test_a_folder_without_a_theme_file_is_skipped(self, tmp_path):
        (tmp_path / "notes").mkdir()
        assert themes.load_themes(str(tmp_path)) == {}

    def test_look_colours_are_optional(self, tmp_path):
        write_theme(tmp_path, variant(seam_color=KeyError, inset_border_color=KeyError))
        style = themes.load_themes(str(tmp_path))["plain-test"].caption_style()
        assert (style.seam_color, style.inset_border_color) == (None, None)

    def test_the_theme_dir_can_be_pointed_elsewhere(self, tmp_path, monkeypatch):
        write_theme(tmp_path, GOOD)
        monkeypatch.setenv(themes.THEMES_ENV, str(tmp_path))
        assert themes.themes_dir() == str(tmp_path)
        assert "plain-test" in themes.load_themes()


class TestRefusals:
    @pytest.mark.parametrize("raw, fragment", [
        (variant(id=KeyError), "missing 'id'"),
        (variant(caption=KeyError), "missing 'caption'"),
        (variant(colour="#FFFFFF"), "unknown key 'colour'"),
        (variant(id="Plain_Test"), "id must be"),
        (variant(name=" "), "name must be"),
        (variant(description=3), "description must be"),
        (variant(preview_colors={"primary": "#FFFFFF"}), "needs exactly primary and highlight"),
        (variant(preview_colors={"primary": "#FFFFFF", "highlight": "green"}), "#RRGGBB"),
        (variant(seam_color="0x102030"), "seam_color must be a #RRGGBB"),
        (variant(inset_border_color="#12345"), "inset_border_color must be a #RRGGBB"),
        (variant(caption=[]), "caption must be an object"),
        (variant(caption={"fontsize": 90}), "unknown field 'fontsize'"),
        (variant(caption={"seam_color": "#102030"}), "unknown field 'seam_color'"),
        (variant(caption={"font_size": "90"}), "wrong type"),
        (variant(caption={"font_size": True}), "wrong type"),
        (variant(caption={"uppercase": 1}), "wrong type"),
        (variant(caption={"shadow_opacity": "0.4"}), "wrong type"),
        (variant(caption={"primary_color": "white"}), "#RRGGBB"),
        (variant(caption={"anchor_y": "low"}), "wrong type"),
    ])
    def test_a_bad_theme_is_refused_with_the_reason(self, tmp_path, raw, fragment):
        write_theme(tmp_path, raw, folder="plain-test")
        with pytest.raises(themes.ThemeError, match=fragment):
            themes.load_themes(str(tmp_path))

    def test_the_id_must_match_the_folder(self, tmp_path):
        write_theme(tmp_path, GOOD, folder="other-name")
        with pytest.raises(themes.ThemeError, match="does not match its folder"):
            themes.load_themes(str(tmp_path))

    def test_a_file_that_is_not_json_is_refused(self, tmp_path):
        (tmp_path / "plain-test").mkdir()
        (tmp_path / "plain-test" / "theme.json").write_text("{ nope", encoding="utf-8")
        with pytest.raises(themes.ThemeError, match="cannot read the theme"):
            themes.load_themes(str(tmp_path))

    def test_a_file_that_is_not_an_object_is_refused(self, tmp_path):
        (tmp_path / "plain-test").mkdir()
        (tmp_path / "plain-test" / "theme.json").write_text("[]", encoding="utf-8")
        with pytest.raises(themes.ThemeError, match="one JSON object"):
            themes.load_themes(str(tmp_path))


class TestPresetsListThemes:
    @pytest.fixture(autouse=True)
    def own_themes(self, tmp_path, monkeypatch):
        write_theme(tmp_path, GOOD)
        monkeypatch.setenv(themes.THEMES_ENV, str(tmp_path))
        themes._cached.cache_clear()
        yield
        themes._cached.cache_clear()

    def test_a_theme_is_listed_after_the_built_in_presets(self):
        listed = [p["id"] for p in get_available_presets()]
        assert listed[-1] == "plain-test" and listed[0] == "pop"
        assert get_available_presets()[-1]["preview_colors"] == GOOD["preview_colors"]

    def test_a_theme_resolves_by_id(self):
        assert get_caption_preset("plain-test").font_size == 90

    def test_a_built_in_preset_wins_over_a_theme_of_the_same_id(self, tmp_path):
        write_theme(tmp_path, variant(id="pop", name="Pop again"))
        themes._cached.cache_clear()
        assert get_caption_preset("pop").font_size == CaptionStyle().font_size

    def test_an_unknown_id_names_the_themes_too(self):
        with pytest.raises(ValueError, match="plain-test"):
            get_caption_preset("nope")


class TestShippedTheme:
    def test_the_example_theme_is_valid_and_listed(self):
        loaded = themes.load_themes(SHIPPED)
        assert "night-plate" in loaded
        assert "night-plate" in [p["id"] for p in get_available_presets()]

    def test_every_shipped_theme_uses_a_font_that_ships(self):
        fonts = os.path.join(os.path.dirname(SHIPPED), "fonts")
        shipped = " ".join(sorted(os.listdir(fonts)))
        for theme in themes.load_themes(SHIPPED).values():
            family = theme.caption.get("font_name")
            assert family is None or family.replace(" ", "") in shipped.replace("-", ""), (theme.id, family)


def styled_plan():
    """One STACK shot and one INSET shot: the two that draw a seam or an inset border."""
    cam = Box(0.7, 0.6, 0.25, 0.3)
    stack = ShotLayout(0, 2000, LayoutType.SCREEN_CAM, cam_box=cam, shot_style=ShotStyle.STACK, emphasis=Emphasis.BOTH)
    inset = ShotLayout(2000, 4000, LayoutType.SCREEN_CAM, cam_box=cam, shot_style=ShotStyle.INSET, emphasis=Emphasis.BOTH)
    return ClipLayoutPlan([stack, inset], 1920, 1080)


class TestShotLook:
    def test_the_default_look_is_neutral_and_not_a_brand_colour(self):
        assert (DEFAULT_LOOK.seam_color, DEFAULT_LOOK.inset_border_color) == ("0x1C1C1E", "0xFFFFFF")

    def test_a_graph_draws_the_default_colours(self):
        graph = build_layout_graph(styled_plan(), 1080, 1920)
        assert "color=0x1C1C1E:t=fill" in graph and "color=0xFFFFFF" in graph

    def test_a_graph_draws_the_looks_colours_and_not_the_defaults(self):
        graph = build_layout_graph(styled_plan(), 1080, 1920, look=ShotLook("0x102030", "0xAABBCC"))
        assert "color=0x102030:t=fill" in graph and "color=0xAABBCC" in graph
        assert "0x1C1C1E" not in graph and "0xFFFFFF" not in graph

    def test_a_caption_style_carries_its_colours_to_the_look(self):
        style = CaptionStyle()
        style.seam_color, style.inset_border_color = "#102030", "#aabbcc"
        assert ShotLook.from_caption_style(style) == ShotLook("0x102030", "0xAABBCC")
        assert ShotLook.from_caption_style(CaptionStyle()) == DEFAULT_LOOK
        assert ShotLook.from_caption_style(None) == DEFAULT_LOOK

    @pytest.mark.parametrize("bad", ["red", "#12", "0x102030", "#10203G", "a102030", "#102030;drawbox"])
    def test_a_colour_that_could_leave_the_filter_graph_is_refused(self, bad):
        style = CaptionStyle()
        style.seam_color = bad
        with pytest.raises(ValueError, match="#RRGGBB"):
            ShotLook.from_caption_style(style)

    def test_the_night_plate_theme_draws_its_own_seam_and_border(self):
        look = ShotLook.from_caption_style(get_caption_preset("night-plate"))
        graph = build_layout_graph(styled_plan(), 1080, 1920, look=look)
        assert "color=0x110F2E:t=fill" in graph and "color=0xFBA102" in graph


class _Stop(Exception):
    """Raised by the spy once it has seen the graph call."""


class TestRenderingServicePassesTheLook:
    def render_edit_seeing(self, monkeypatch, caption_style):
        """The `look` the render hands to build_layout_graph for a request with this caption style."""
        from types import SimpleNamespace

        from clip_engine.services import rendering_service
        from clip_engine.services.rendering_service import RenderingService, RenderRequest

        seen = {}

        def spy(*args, **kwargs):
            seen.update(kwargs)
            raise _Stop

        async def no_audio(_path):
            return False

        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        monkeypatch.setattr(rendering_service, "build_layout_graph", spy)
        service = RenderingService()
        monkeypatch.setattr(service, "_has_audio", no_audio)
        request = RenderRequest(
            video_path="in.mp4", output_path="out.mp4", start_time_ms=0, end_time_ms=1000, source_width=1920, source_height=1080,
            caption_style=caption_style,
        )
        with pytest.raises(_Stop):
            asyncio.run(service._render_edit(
                request, styled_plan(), SimpleNamespace(keeps=None), 0, 1000, 1080, 1920, False,
            ))
        return seen["look"]

    def test_the_captions_theme_colours_reach_the_graph(self, monkeypatch):
        style = CaptionStyle()
        style.seam_color, style.inset_border_color = "#102030", "#AABBCC"
        assert self.render_edit_seeing(monkeypatch, style) == ShotLook("0x102030", "0xAABBCC")

    def test_a_request_without_a_theme_gets_the_neutral_look(self, monkeypatch):
        assert self.render_edit_seeing(monkeypatch, CaptionStyle()) == DEFAULT_LOOK
