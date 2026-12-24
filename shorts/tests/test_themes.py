"""Themes: the look of the hook card, the watermark and the captions comes from a folder with a theme.json.

Real brand_card.py runs in the engine venv (Pillow lives only there), as the job runs it. No network, no model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from stream_fixtures import SHORTS, state
from theme_fixtures import make_logo_theme, use_theme

import clip_job

THEMES = SHORTS / "themes"
PROBE = Path(__file__).resolve().parent / "theme_probe.py"
TITLE = "The deploy finally went green"


def helper(request: dict) -> tuple[int, dict]:
    """One brand_card.py op exactly as clip_job.run_brand_helper runs it; (exit code, reply)."""
    request = {"fontsDir": str(clip_job.BRAND_FONTS), **request}
    done = subprocess.run([str(clip_job.ENGINE_PYTHON), str(clip_job.BRAND_HELPER)], input=json.dumps(request),
                          env=state.child_env(), capture_output=True, text=True, timeout=120)
    return done.returncode, json.loads(done.stdout)


def colour_counts(png: Path, *colours: str) -> list[int]:
    """How many pixels of a PNG are exactly each colour (#rrggbb, opaque), counted in the engine venv."""
    done = subprocess.run([str(clip_job.ENGINE_PYTHON), str(PROBE), str(png), *colours], env=state.child_env(),
                          capture_output=True, text=True, timeout=120)
    return json.loads(done.stdout)


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-theme-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def theme(self, **changes) -> Path:
        """A copy of the default theme with some theme.json fields changed (a field set to None is removed)."""
        folder = self.tmp / f"theme-{len(list(self.tmp.glob('theme-*')))}"
        shutil.copytree(THEMES / "default", folder)
        data = json.loads((folder / "theme.json").read_text(encoding="utf-8"))
        data.update(changes)
        data = {key: value for key, value in data.items() if value is not None}
        (folder / "theme.json").write_text(json.dumps(data), encoding="utf-8")
        return folder


class ShippedThemesTest(unittest.TestCase):
    def test_the_default_theme_is_neutral(self):
        code, reply = helper({"op": "theme"})
        self.assertEqual(code, 0, reply)
        self.assertEqual((reply["name"], reply["accent"], reply["ink"], reply["logo"], reply["captionPreset"]),
                         ("default", "#ffffff", "#111111", None, "pop"))
        self.assertTrue(reply["font"].endswith("Anton-Regular.ttf"))

    def test_the_night_plate_theme_is_an_example_with_its_own_font_and_no_logo(self):
        code, reply = helper({"op": "theme", "themeDir": str(THEMES / "night-plate")})
        self.assertEqual(code, 0, reply)
        self.assertEqual((reply["name"], reply["accent"], reply["ink"], reply["logo"], reply["captionPreset"]),
                         ("night-plate", "#fba102", "#0e0e12", None, "night-plate"))
        self.assertEqual(Path(reply["font"]), THEMES / "night-plate" / "ShortsSans-Card.ttf")

    def test_the_default_card_is_white_bars_and_the_night_plate_card_is_amber_bars(self):
        for folder, bars, other in (("default", "#ffffff", "#fba102"), ("night-plate", "#fba102", "#ffffff")):
            with self.subTest(folder), tempfile.TemporaryDirectory(prefix="shorts-card-") as scratch:
                png = Path(scratch) / "card.png"
                code, reply = helper({"op": "card", "themeDir": str(THEMES / folder), "title": TITLE, "out": str(png)})
                self.assertEqual((code, reply["ok"]), (0, True), reply)
                have, absent = colour_counts(png, bars, other)
                self.assertGreater(have, 20000, "the bars are drawn in the theme's accent")
                self.assertEqual(absent, 0, "and in no other theme's")

    def test_a_card_never_changes_where_it_sits_whatever_the_theme(self):
        results = {}
        for folder in ("default", "night-plate"):
            with tempfile.TemporaryDirectory(prefix="shorts-card-") as scratch:
                _, reply = helper({"op": "card", "themeDir": str(THEMES / folder), "title": TITLE, "out": str(Path(scratch) / "c.png")})
                results[folder] = (reply["y"] + reply["h"], reply["x"] > 0)
        self.assertEqual(results["default"][0], results["night-plate"][0], "the card's bottom edge is fixed by the engine's composition")

    def test_with_no_theme_named_the_default_is_used(self):
        self.assertEqual(helper({"op": "theme", "themeDir": ""})[1]["name"], "default")
        self.assertEqual(helper({"op": "theme", "themeDir": None})[1]["name"], "default")


class WatermarkTest(TempCase):
    def test_a_theme_with_no_logo_draws_nothing_and_says_so(self):
        out = self.tmp / "mark.png"
        code, reply = helper({"op": "watermark", "themeDir": str(THEMES / "default"), "out": str(out)})
        self.assertEqual((code, reply.get("empty"), reply["w"], reply["h"]), (0, True, 2, 2))
        self.assertEqual(colour_counts(out, "#000000", "#ffffff"), [0, 0], "fully transparent: no pixel of any colour")

    def test_a_theme_logo_is_scaled_to_270_pixels_and_haloed_in_the_ink_colour(self):
        theme = make_logo_theme(self.tmp)
        out = self.tmp / "mark.png"
        code, reply = helper({"op": "watermark", "themeDir": str(theme), "out": str(out)})
        self.assertEqual((code, reply["logoW"], reply["logoH"]), (0, 270, 43))
        self.assertNotIn("empty", reply)
        self.assertGreater(reply["w"], 270)  # the halo margin

    def test_a_logo_that_is_fully_transparent_is_refused_in_words(self):
        theme = self.theme(logo="clear.png")
        subprocess.run([str(clip_job.ENGINE_BIN / "ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black@0.0:s=400x80,format=rgba",
                        "-frames:v", "1", str(theme / "clear.png")], check=True, env=state.child_env(), capture_output=True)
        code, reply = helper({"op": "watermark", "themeDir": str(theme), "out": str(self.tmp / "m.png")})
        self.assertEqual(code, 2)
        self.assertIn("fully transparent", reply["error"])


class BadThemeTest(TempCase):
    def assert_refused(self, theme_dir: Path | str, text: str, op: str = "theme") -> None:
        code, reply = helper({"op": op, "themeDir": str(theme_dir), "title": TITLE, "out": str(self.tmp / "x.png")})
        self.assertEqual(code, 2, reply)
        self.assertIn(text, reply["error"])

    def test_every_way_a_theme_can_be_wrong_is_a_plain_sentence_naming_the_file_and_the_fix(self):
        self.assert_refused(self.tmp / "no-such-theme", "has no theme.json")
        self.assert_refused(self.theme(colors={"accent": "white", "ink": "#111111"}), "colors.accent must be a colour written like #FFFFFF")
        self.assert_refused(self.theme(colors={"accent": "#FFFFFF"}), "exactly accent and ink")
        self.assert_refused(self.theme(font="Missing-Font.ttf"), "the font Missing-Font.ttf is not in")
        self.assert_refused(self.theme(font="../Anton-Regular.ttf"), "plain file name inside the theme folder")
        self.assert_refused(self.theme(font=None), "plain file name inside the theme folder")
        self.assert_refused(self.theme(logo="missing.png"), "the logo missing.png is not in the theme folder")
        self.assert_refused(self.theme(logo="/etc/hostname"), "plain file name inside the theme folder")
        self.assert_refused(self.theme(captionPreset="two words"), "captionPreset must be the engine's caption preset name")
        self.assert_refused(self.theme(surprise=1), "unknown key(s): surprise")

    def test_a_theme_json_that_is_not_json_or_not_an_object_is_refused(self):
        broken = self.theme()
        (broken / "theme.json").write_text("{", encoding="utf-8")
        self.assert_refused(broken, "can't be read as JSON")
        listed = self.theme()
        (listed / "theme.json").write_text("[]", encoding="utf-8")
        self.assert_refused(listed, "must hold one JSON object")

    def test_a_bad_theme_stops_every_op_not_only_the_theme_check(self):
        bad = self.theme(font="Missing-Font.ttf")
        for op in ("fit", "card", "watermark"):
            with self.subTest(op):
                code, reply = helper({"op": op, "themeDir": str(bad), "titles": [TITLE], "title": TITLE, "out": str(self.tmp / "x.png")})
                self.assertEqual(code, 2, reply)
                self.assertIn("Missing-Font.ttf", reply["error"])

    def test_a_title_the_themes_font_cannot_draw_is_refused_by_the_fit_check(self):
        code, reply = helper({"op": "fit", "themeDir": str(THEMES / "default"), "titles": ["plain title", "snowman \u2603 title", ""]})
        self.assertEqual(code, 0)
        self.assertEqual([item.get("reason") for item in reply["results"]], [None, "glyph", "empty"])
        self.assertIn("\u2603", reply["results"][1]["detail"])


class JobPlumbingTest(TempCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, clip_job, "THEME_DIR", "")
        self.addCleanup(setattr, clip_job, "THEME_CAPTION_PRESET", "pop")

    def test_the_default_job_uses_the_default_theme_and_the_pop_captions(self):
        clip_job.configure_theme({})
        self.assertEqual((clip_job.THEME_DIR, clip_job.THEME_CAPTION_PRESET), ("", "pop"))
        config = clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)
        self.assertEqual(config["caption_preset"], "pop")

    def test_a_configured_theme_sets_the_caption_preset_the_engine_is_asked_for(self):
        clip_job.configure_theme({"theme": str(THEMES / "night-plate")})
        self.assertEqual(clip_job.THEME_CAPTION_PRESET, "night-plate")
        self.assertEqual(clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)["caption_preset"], "night-plate")

    def test_a_relative_theme_path_is_under_the_shorts_folder(self):
        clip_job.configure_theme({"theme": "themes/night-plate"})
        self.assertEqual(Path(clip_job.THEME_DIR), clip_job.HERE / "themes" / "night-plate")

    def test_every_brand_request_carries_the_theme(self):
        use_theme(self, {"theme": str(THEMES / "night-plate")})
        self.assertEqual(clip_job.run_brand_helper({"op": "theme"})["name"], "night-plate")
        self.assertEqual(clip_job.title_fit_problems(["Short title"]), [None])

    def test_a_bad_theme_stops_the_job_before_any_work_with_the_sentence(self):
        with self.assertRaisesRegex(clip_job.JobError, r"the hook card renderer failed: .*no theme\.json"):
            clip_job.configure_theme({"theme": str(self.tmp / "missing")})

    def test_a_night_plate_theme_needs_the_engines_night_plate_face_and_the_default_does_not(self):
        clip_job.configure_theme({"theme": str(THEMES / "night-plate")})
        clip_job.require_brand_look()  # the engine under test has the face
        clip_job.THEME_CAPTION_PRESET = "pop"
        from unittest import mock

        with mock.patch.object(clip_job, "BRAND_FONTS", self.tmp / "no-fonts"):
            clip_job.require_brand_look()  # the neutral default needs nothing from the engine's fonts folder
            clip_job.THEME_CAPTION_PRESET = "night-plate"
            with self.assertRaisesRegex(clip_job.JobError, "ShortsSans-Caption.ttf"):
                clip_job.require_brand_look()


if __name__ == "__main__":
    unittest.main()
