"""Tests for the hook card and watermark stage (brand_card.py, clip_job.brand_clips), the title-fit copy
check, the hookSeconds clamp, the watermark rule per layout, and resuming the overlay after a crash.

The engine's FFmpeg and the real Pillow helper (engine venv) run here; the model and the humanizer are replaced
by fakes, as in test_clip_job.py. They need an engine checkout (see AGENTS.md) whose fonts folder has the face the
night-plate theme's captions use. The watermark tests use a throwaway theme with a generated logo (theme_fixtures.py),
because no shipped theme has a logo.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import frame_tools as ft
from stream_fixtures import make_config, make_video, state
from theme_fixtures import make_logo_theme, themed_config, use_theme
from test_clip_job import SID, SOURCE, Crash, fake_copy_writer, tagged

import clip_job

TITLE = "Why our dinos eat jerky instead of daily meat runs"
FOOTAGE_TOPS = {"talking head / stacked panels (footage fills the top)": 0, "16:9 stream in a letterbox band": 656,
                "4:3 source (higher band)": 555, "21:9 source (lower band)": 728}
SPARK = ft.SPARK
CARD_ZONE = (0, 300, 1040, 631)
MARK_BOX_TOP = (40, 200, 311, 244)      # the line lockup (270 x 43) when footage starts at the top
MARK_BOX_BAND = (40, 692, 311, 736)     # ... and in a 16:9 letterbox band
QUIET_ZONE = (300, 1000, 1000, 1300)    # nothing is drawn here: only encoder noise differs from the source
CAPTION_TOP_LIMIT = int(0.45 * 1920)    # night-plate captions: a moved caption never goes above this (the engine)
WM_HALO_REACH = 6 + 2 * 14              # halo grow + blur radius spread around the lockup, px
LOGO_HEIGHT = 43


class HookSecondsTest(unittest.TestCase):
    def test_the_model_value_is_clamped_to_7_seconds_and_half_the_clip(self):
        for asked, duration, expected in [
            (4, 40, 7), (4.5, 40, 7), (1, 40, 7), (0, 40, 7), (-3, 40, 7), (2, 40, 7),   # at least 7 s
            (7, 40, 7), (8, 40, 8), (12.5, 40, 12.5),                                    # above the floor is kept
            (30, 40, 20), (20, 40, 20), (99, 51, 25.5), (8, 15, 7.5),                    # at most half the clip
            (9, 12, 6), (5, 10, 5), (None, 12, 6),                                       # half the clip under 7 s: half wins
            (None, 40, 7), (None, 15, 7), (None, 8, 4)]:                                 # missing: 7 s, or half if shorter
            with self.subTest(asked=asked, duration=duration):
                self.assertAlmostEqual(clip_job.clamp_hook_seconds(asked, duration), expected)

    def test_a_value_that_is_not_a_real_number_counts_as_missing(self):
        for asked in ("7", "", [], {}, True, False, float("nan"), float("inf"), float("-inf")):
            with self.subTest(asked=asked):
                self.assertAlmostEqual(clip_job.clamp_hook_seconds(asked, 30), 7)
                self.assertAlmostEqual(clip_job.clamp_hook_seconds(asked, 6), 3)

    def test_the_ledger_keeps_the_clamped_value_per_clip(self):
        tmp = Path(tempfile.mkdtemp(prefix="shorts-hook-test-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        cfg = make_config(tmp)[0]
        media = Path(cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        clips = []
        for rank in range(1, 6):
            clips.append({"key": f"k-{rank:02d}", "videoPath": str(media / f"k-{rank:02d}.mp4"), "startMs": 0, "endMs": 51000,
                          "durationMs": 51000, "score": 80, "transcript": "words", "onVideoTitle": "", "title": None,
                          "content": None, "slopScore": None, "copyNote": None, "copyAttempts": 0, "scheduledFor": None,
                          "recordId": None, "hookSeconds": None, "brand": {"state": "pending"}, "held": None})
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=clips)
        asked = {0: 99, 1: 0.5, 2: None, 3: "soon", 4: 8.5}
        writer, _calls = fake_copy_writer([{i: ("Kibble farm", "Three tries and it works.", value) for i, value in asked.items()}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(cfg, SID)
        saved = state.read_ledger(cfg)["sources"][SID]["clips"]
        # 99 asked on a 51 s clip: half is 25.5, a planned hook stops at the card-safe 9.9 s
        self.assertEqual([c["hookSeconds"] for c in saved], [9.9, 7.0, 7.0, 7.0, 8.5])
        self.assertEqual({c["onVideoTitle"] for c in saved}, {"Kibble farm"}, "the on-video title is the approved title")


class TitleFitCopyCheckTest(unittest.TestCase):
    """A title the hook card card cannot draw in 3 lines at 72 px is a copy-rule failure, like any other."""

    LONG = "Why we keep feeding the dinos jerky and what happens to the tame count when the server restarts"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-fit-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        self.cfg = make_config(self.tmp)[0]
        media = Path(self.cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        clips = [{"key": "k-01", "videoPath": str(media / "k-01.mp4"), "startMs": 0, "endMs": 51000, "durationMs": 51000,
                  "score": 80, "transcript": "words", "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                  "copyNote": None, "copyAttempts": 0, "scheduledFor": None, "recordId": None, "hookSeconds": None,
                  "brand": {"state": "pending"}, "held": None}]
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=clips)

    def run_copy(self, titles):
        writer, calls = fake_copy_writer([{"*": (title, "Three tries and it works.", 4)} for title in titles])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(self.cfg, SID)
        return state.read_ledger(self.cfg)["sources"][SID]["clips"][0], calls

    def test_the_fixture_title_really_is_too_long_for_the_card_and_a_normal_one_is_not(self):
        self.assertLessEqual(len(self.LONG), clip_job.TITLE_MAX_CHARS, "it passes the 100-character limit by itself")
        self.assertEqual(clip_job.title_fit_problems([self.LONG, TITLE]), ["title too long for the hook card", None])

    def test_an_over_long_title_is_sent_back_with_that_message_and_costs_one_of_the_three_tries(self):
        clip, calls = self.run_copy([self.LONG, "Why our dinos eat jerky"])
        self.assertEqual(len(calls), 2)
        self.assertIn("Write 5 new ones that fix this:", calls[1]["prompt"])
        self.assertIn(": title too long for the hook card", calls[1]["prompt"])
        self.assertIn(json.dumps(self.LONG), calls[1]["prompt"])
        self.assertEqual((clip["title"], clip["copyAttempts"], clip["held"]), ("Why our dinos eat jerky", 2, None))
        log = (state.logs_dir(self.cfg) / f"{SID}.copy.log").read_text(encoding="utf-8")
        self.assertIn("k-01: title too long for the hook card (humanizer 8)", log)
        self.assertIn("k-01: passes (humanizer 8)", log)

    def test_a_title_that_never_fits_is_held_after_the_third_try_never_queued(self):
        clip, calls = self.run_copy([self.LONG] * 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertIn("title too long for the hook card", clip["held"]["why"])
        self.assertEqual(clip["copyAttempts"], 3)
        self.assertEqual(clip["brand"], {"state": "pending"}, "a held clip is never branded")

    def test_a_character_the_card_font_cannot_draw_is_also_a_failure_so_the_card_never_shows_a_box(self):
        problems = clip_job.title_fit_problems(["Dino 😀 farm", "Café résumé: it’s fine"])
        self.assertIn("can't draw", problems[0] or "")
        self.assertIsNone(problems[1])

    def test_the_check_and_the_card_never_disagree(self):
        rng = random.Random(2595)
        words = ("dinos jerky tame egg run base wyvern server lag rebuild farm kibble pen raptor mantis surprise "
                 "floating names find tip turn off daily meat instead why our eat Antidisestablishmentarianism "
                 "WWW MMM supercalifragilistic i a of").split()
        corpus = [" ".join(rng.choice(words) for _ in range(rng.randint(1, 18)))[:100].strip() for _ in range(30)]
        corpus += [TITLE, self.LONG, "Egg run surprise: a mantis egg we'd never seen",
                   "Pro tip: turn off floating names so you can find your tame"]
        verdicts = clip_job.title_fit_problems(corpus)
        fonts = str(clip_job.BRAND_FONTS)
        with tempfile.TemporaryDirectory(prefix="shorts-card-") as out:
            for index, (title, problem) in enumerate(zip(corpus, verdicts)):
                card = clip_job.run_brand_helper({"op": "card", "fontsDir": fonts, "title": title, "out": f"{out}/{index}.png"})
                self.assertEqual(bool(card["ok"]), problem is None, f"{title!r}: check says {problem!r}, card says {card}")
                if card["ok"]:
                    # the whole approved title is on the card, nothing dropped, in at most 3 lines
                    self.assertEqual(" ".join(card["lines"]), " ".join(title.split()).upper())
                    self.assertLessEqual(len(card["lines"]), 3)
                    self.assertTrue(72 <= card["fontPx"] <= 108)
                    x0, y0, x1, y1 = card["box"]
                    self.assertTrue(y0 >= 300 and y1 == 630 and x0 >= 0 and x1 <= 1040, card["box"])
        self.assertGreaterEqual(sum(v is None for v in verdicts), 8, "the corpus must exercise cards that fit")
        self.assertGreaterEqual(sum(v is not None for v in verdicts), 3, "and titles that do not")


class WatermarkRuleTest(unittest.TestCase):
    def test_the_corner_rule_per_layout(self):
        self.assertEqual(clip_job.watermark_y(0), 200, "full-frame and stacked footage: under the platform header")
        self.assertEqual(clip_job.watermark_y(656), 692, "16:9 in a band: 36 px inside the band's corner")
        self.assertEqual(clip_job.watermark_y(728), 764, "a lower band (21:9) moves with it")
        self.assertEqual(clip_job.watermark_y(555), 674, "a higher band (4:3) would put it inside the card's rows: kept below them")

    def test_it_never_meets_the_hook_card_or_the_moved_captions_on_any_layout(self):
        card_top, card_bottom = 300, 630  # the card's rows: brand_card.CARD_TOP_LIMIT .. CARD_BOTTOM
        for name, top in FOOTAGE_TOPS.items():
            y = clip_job.watermark_y(top)
            reach = y - WM_HALO_REACH, y + LOGO_HEIGHT + WM_HALO_REACH
            with self.subTest(layout=name):
                self.assertTrue(reach[1] <= card_top or reach[0] >= card_bottom, f"watermark rows {reach} meet the card rows")
                self.assertLessEqual(reach[1], CAPTION_TOP_LIMIT, "watermark rows reach the captions' protected band")
                self.assertGreaterEqual(y, 200, "never inside the platform header")

    def test_the_runs_follow_the_shots_and_merge_equal_neighbours(self):
        shot = lambda start, top: {"start_ms": start, "end_ms": start + 1000, "layout": "x", "footage_top": top}  # noqa: E731
        mark = {"logoX": 60, "logoY": 60, "logoW": 270, "logoH": 43}  # what brand_card answers for the real lockup
        runs = lambda shots: clip_job.watermark_runs(shots, 7.0, mark)  # noqa: E731
        self.assertEqual(runs([shot(0, 656)]), [(0.0, 692)])
        self.assertEqual(runs([shot(0, 0), shot(8000, 656), shot(15500, 0)]), [(0.0, 200), (8.0, 692), (15.5, 200)])
        self.assertEqual(runs([shot(0, 0), shot(4000, 0), shot(9000, 656)]), [(0.0, 200), (9.0, 692)])

    def test_missing_or_malformed_shot_data_falls_back_to_the_spot_that_is_safe_everywhere(self):
        mark = {"logoX": 60, "logoY": 60, "logoW": 270, "logoH": 43}
        for raw in (None, [], "x", [{"start_ms": 0}], [{"start_ms": "0", "footage_top": 0}], [{"start_ms": 500, "footage_top": 656}],
                    [{"start_ms": 0, "footage_top": -5}], [None]):
            with self.subTest(raw=raw):
                self.assertEqual(clip_job.watermark_runs(raw, 7.0, mark), [(0.0, 200)])


class BrandAssetsTest(unittest.TestCase):
    def test_no_logo_file_ships_in_the_repository(self):
        shipped = [path for path in clip_job.HERE.rglob("*") if path.is_file() and "emoji" not in path.parts
                   and path.suffix.lower() in (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")]
        self.assertEqual(shipped, [], "pictures are the emoji set's own; a logo is the user's and lives outside the repository")

    def test_each_shipped_theme_names_a_font_it_ships_or_the_engine_has(self):
        for name in ("default", "night-plate"):
            with self.subTest(name):
                theme = json.loads((clip_job.HERE / "themes" / name / "theme.json").read_text(encoding="utf-8"))
                font = theme["font"]
                self.assertTrue((clip_job.HERE / "themes" / name / font).is_file() or (clip_job.BRAND_FONTS / font).is_file(), font)
                self.assertEqual(theme["logo"], "", "no logo in a shipped theme")

    def test_a_font_a_theme_ships_comes_with_its_licence(self):
        folder = clip_job.HERE / "themes" / "night-plate"
        fonts = [path.name for path in folder.glob("*.ttf")]
        self.assertEqual(fonts, ["ShortsSans-Card.ttf"])
        self.assertIn("SIL OPEN FONT LICENSE", (folder / "ShortsSans-OFL.txt").read_text(encoding="utf-8").upper())

    def test_the_card_reads_the_same_caption_font_libass_uses_when_the_theme_wants_night_plate(self):
        theme = json.loads((clip_job.HERE / "themes" / "night-plate" / "theme.json").read_text(encoding="utf-8"))
        self.assertEqual(theme["captionPreset"], "night-plate")
        self.assertTrue((clip_job.BRAND_FONTS / "ShortsSans-Caption.ttf").is_file(),
                        f"ShortsSans-Caption.ttf missing under {clip_job.BRAND_FONTS}: the engine's night-plate captions need it")


def make_flat_video(path: Path, seconds: float) -> Path:
    """A 1080x1920 H.264 clip of one flat colour with a sine track, tagged BT.709/TV like the engine's output. Flat, so
    re-encoding it adds no noise and any pixel that changes is the overlay."""
    subprocess.run([ft.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x3C6496:s=1080x1920:r=5",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", str(seconds), "-c:v", clip_job.h264_encoder(clip_job.ENGINE_BIN / "ffmpeg"),
                    "-g", "5", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv", "-c:a", "aac", "-shortest", str(path)],
                   check=True, env=state.child_env(), capture_output=True)
    return path


class OverlayStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-brand-videos-"))
        cls.source = make_flat_video(cls.videos / "flat-20s.mp4", 20)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-brand-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = themed_config(self, self.tmp)  # the shipped themes have no logo; the watermark tests need one
        self.media = Path(self.cfg["mediaRoot"]) / SID
        self.media.mkdir(parents=True)

    def seed(self, count=1, shots=None, hook=8.0, **overrides) -> list[dict]:
        clips = []
        for rank in range(1, count + 1):
            key = f"k-{rank:02d}"
            video = self.media / f"{key}.mp4"
            shutil.copy(self.source, video)
            clip = {"key": key, "videoPath": str(video), "startMs": 0, "endMs": 20000, "durationMs": 20000, "score": 80,
                    "transcript": "words", "onVideoTitle": TITLE, "title": TITLE, "content": tagged("Words."), "slopScore": 8,
                    "copyNote": None, "copyAttempts": 1, "scheduledFor": None, "recordId": None, "hookSeconds": hook,
                    "footageShots": shots, "brand": {"state": "pending"}, "held": None, **overrides}
            clips.append(clip)
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=clips)
        return clips

    def entry(self) -> dict:
        return state.read_ledger(self.cfg)["sources"][SID]

    def brand(self):
        clip_job.brand_clips(self.cfg, SID)

    @staticmethod
    def shots(*pairs):
        return [{"start_ms": start, "end_ms": start + 1, "layout": "x", "footage_top": top} for start, top in pairs]

    def spark_in_card_zone(self, frame) -> int:
        return ft.count_near(frame, CARD_ZONE, SPARK, 8)

    # -- what the viewer sees ----------------------------------------------------------

    def test_card_on_from_the_first_second_off_after_hook_seconds_watermark_throughout_audio_copied(self):
        self.seed(shots=self.shots((0, 0)), hook=8.0)
        self.brand()
        video = self.media / "k-01.mp4"
        ref = self.source
        info = clip_job.probe(video)
        self.assertEqual((info["codec"], info["width"], info["height"]), ("h264", 1080, 1920))
        self.assertAlmostEqual(info["duration"], clip_job.probe(ref)["duration"], delta=0.1)
        before, after = ft.frame_rgb(video, 1.0), ft.frame_rgb(video, 8.6)
        self.assertGreater(self.spark_in_card_zone(before), 8000, "the hook card card is on at 1 s, in the locked marigold #FBA102")
        self.assertLess(self.spark_in_card_zone(after), 50, "the card is off after hookSeconds")
        self.assertGreater(self.spark_in_card_zone(ft.frame_rgb(video, 7.6)), 8000, "still on just before hookSeconds")
        for seconds, frame in ((1.0, before), (8.6, after), (15.0, ft.frame_rgb(video, 15.0))):
            source = ft.frame_rgb(ref, seconds)
            self.assertGreater(ft.mean_abs_diff(frame, source, MARK_BOX_TOP), 8, f"the watermark is drawn at {seconds}s")
            self.assertLess(ft.mean_abs_diff(frame, source, QUIET_ZONE), 2.5, f"nothing else changed at {seconds}s")
        self.assertEqual(ft.audio_md5(video), ft.audio_md5(ref), "audio is stream-copied, packet for packet")
        done = self.entry()["clips"][0]
        self.assertEqual((done["brand"]["state"], done["hookSeconds"]), ("done", 8.0))
        self.assertEqual(sorted(p.name for p in self.media.iterdir()), ["k-01.mp4"], "no base or partial file is left")

    def test_a_short_ask_still_keeps_the_card_on_at_6_5_seconds(self):
        # hooks stay up at least 7 s. A 20 s clip whose copy asked for 2 s gets 7 s; the frame at 6.5 s
        # shows the card, and it is gone shortly after 7 s.
        hook = clip_job.clamp_hook_seconds(2, 20)
        self.assertEqual(hook, 7.0)
        self.seed(shots=self.shots((0, 0)), hook=hook)
        self.brand()
        video = self.media / "k-01.mp4"
        self.assertGreater(self.spark_in_card_zone(ft.frame_rgb(video, 6.5)), 8000, "the card is on at 6.5 s")
        self.assertLess(self.spark_in_card_zone(ft.frame_rgb(video, 7.6)), 50, "and off after 7 s")

    def test_the_card_stays_for_the_clamped_time_not_the_raw_ask(self):
        # a 20 s clip: 99 s asked is clamped to 10 s at the copy stage; the overlay trusts the ledger's clamped value
        self.seed(shots=self.shots((0, 0)), hook=clip_job.clamp_hook_seconds(99, 20))
        self.brand()
        video = self.media / "k-01.mp4"
        self.assertGreater(self.spark_in_card_zone(ft.frame_rgb(video, 9.4)), 8000)
        self.assertLess(self.spark_in_card_zone(ft.frame_rgb(video, 10.6)), 50)

    def test_the_watermark_follows_the_footage_when_the_layout_changes_mid_clip(self):
        self.seed(shots=self.shots((0, 0), (8000, 656)), hook=8.0)
        self.brand()
        video, ref = self.media / "k-01.mp4", self.source
        early, late = ft.frame_rgb(video, 5.0), ft.frame_rgb(video, 12.0)
        source_early, source_late = ft.frame_rgb(ref, 5.0), ft.frame_rgb(ref, 12.0)
        self.assertGreater(ft.mean_abs_diff(early, source_early, MARK_BOX_TOP), 8)
        self.assertLess(ft.mean_abs_diff(early, source_early, MARK_BOX_BAND), 3)
        self.assertGreater(ft.mean_abs_diff(late, source_late, MARK_BOX_BAND), 8)
        self.assertLess(ft.mean_abs_diff(late, source_late, MARK_BOX_TOP), 3)

    # -- resuming ----------------------------------------------------------------------

    def run_clean_reference(self) -> Path:
        """The same clip branded in an undisturbed run (the encoder is deterministic): what a correct resume must equal."""
        reference = self.tmp / "reference.mp4"
        other = tempfile.mkdtemp(prefix="shorts-brand-ref-")
        self.addCleanup(shutil.rmtree, other, True)
        cfg = themed_config(self, Path(other))
        media = Path(cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        shutil.copy(self.source, media / "k-01.mp4")
        clip = {"key": "k-01", "videoPath": str(media / "k-01.mp4"), "title": TITLE, "hookSeconds": 8.0,
                "footageShots": self.shots((0, 0)), "brand": {"state": "pending"}, "held": None}
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
        clip_job.brand_clips(cfg, SID)
        shutil.copy(media / "k-01.mp4", reference)
        return reference

    def assert_same_picture_as_a_clean_run(self, reference: Path):
        video = self.media / "k-01.mp4"
        for seconds in (1.0, 6.0):
            self.assertLess(ft.mean_abs_diff(ft.frame_rgb(video, seconds), ft.frame_rgb(reference, seconds), (0, 150, 1080, 760), step=2),
                            0.2, f"the frame at {seconds}s differs from an undisturbed run: the overlay was laid twice")

    def test_a_crash_while_encoding_leaves_the_source_render_alone_and_the_retry_finishes_once(self):
        self.seed(shots=self.shots((0, 0)), hook=8.0)
        real = clip_job.render_overlay

        def die_mid_encode(base, card_png, mark_png, graph, target, *_fx):
            Path(target).write_bytes(b"half a file")
            raise Crash()

        with mock.patch.object(clip_job, "render_overlay", die_mid_encode), self.assertRaises(Crash):
            self.brand()
        names = sorted(p.name for p in self.media.iterdir())
        self.assertIn("k-01.base.mp4", names, "the engine render is kept under its own name")
        self.assertEqual(self.entry()["clips"][0]["brand"], {"state": "pending"})
        calls = []
        with mock.patch.object(clip_job, "render_overlay", lambda *args: (calls.append(args[0].name), real(*args))[1]):
            self.brand()
        self.assertEqual(calls, ["k-01.base.mp4"], "the retry renders from the pristine file")
        self.assertEqual(sorted(p.name for p in self.media.iterdir()), ["k-01.mp4"])
        self.assert_same_picture_as_a_clean_run(self.run_clean_reference())

    def test_a_crash_after_the_new_file_is_in_place_but_before_the_ledger_never_doubles_the_overlay(self):
        self.seed(shots=self.shots((0, 0)), hook=8.0)
        with mock.patch.object(state, "ledger_update", side_effect=Crash), self.assertRaises(Crash):
            self.brand()
        self.assertEqual(self.entry()["clips"][0]["brand"], {"state": "pending"}, "the ledger never heard it was done")
        self.assertTrue((self.media / "k-01.base.mp4").exists())
        self.brand()  # the retry: renders again from the base, replacing the finished-but-unrecorded file
        self.assertEqual(self.entry()["clips"][0]["brand"]["state"], "done")
        self.assert_same_picture_as_a_clean_run(self.run_clean_reference())

    def test_a_crash_after_the_ledger_says_done_costs_nothing_the_retry_only_sweeps_the_base_file(self):
        self.seed(shots=self.shots((0, 0)), hook=8.0)
        original, tripped = Path.unlink, []

        def flaky(path, *args, **kwargs):
            if path.name.endswith(clip_job.BASE_SUFFIX) and not tripped:
                tripped.append(path)
                raise Crash()
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "unlink", flaky), self.assertRaises(Crash):
            self.brand()
        self.assertEqual(self.entry()["clips"][0]["brand"]["state"], "done")
        finished = sha256((self.media / "k-01.mp4").read_bytes()).hexdigest()
        renders = []
        with mock.patch.object(clip_job, "render_overlay", lambda *args: renders.append(args)):
            self.brand()
        self.assertEqual(renders, [], "a clip the ledger calls done is never rendered again")
        self.assertEqual(sha256((self.media / "k-01.mp4").read_bytes()).hexdigest(), finished)
        self.assertEqual(sorted(p.name for p in self.media.iterdir()), ["k-01.mp4"])

    def test_a_full_rerun_renders_each_clip_once(self):
        self.seed(count=2, shots=self.shots((0, 0)), hook=8.0)
        real, renders = clip_job.render_overlay, []
        with mock.patch.object(clip_job, "render_overlay", lambda *args: (renders.append(args[0].name), real(*args))[1]):
            self.brand()
            self.brand()
            self.brand()
        self.assertEqual(renders, ["k-01.base.mp4", "k-02.base.mp4"])

    def test_held_clips_and_clips_from_before_this_card_are_never_touched(self):
        self.seed(count=3, shots=self.shots((0, 0)))
        with state.ledger_update(self.cfg) as ledger:
            clips = ledger["sources"][SID]["clips"]
            clips[0]["held"] = {"what": "copy", "why": "the caption scores 33 on the humanizer"}
            del clips[1]["brand"]  # a clip the engine already burned its own card into
        before = {c["key"]: sha256(Path(c["videoPath"]).read_bytes()).hexdigest() for c in self.entry()["clips"]}
        self.brand()
        after = {c["key"]: sha256(Path(c["videoPath"]).read_bytes()).hexdigest() for c in self.entry()["clips"]}
        self.assertEqual((after["k-01"], after["k-02"]), (before["k-01"], before["k-02"]))
        self.assertNotEqual(after["k-03"], before["k-03"])
        self.assertEqual(sorted(p.name for p in self.media.iterdir()), ["k-01.mp4", "k-02.mp4", "k-03.mp4"])

    def test_a_title_the_card_cannot_draw_holds_the_clip_and_restores_its_file(self):
        self.seed(title=TitleFitCopyCheckTest.LONG)
        before = sha256((self.media / "k-01.mp4").read_bytes()).hexdigest()
        self.brand()
        clip = self.entry()["clips"][0]
        self.assertEqual(clip["held"], {"what": "copy", "why": "title too long for the hook card"})
        self.assertEqual(sha256((self.media / "k-01.mp4").read_bytes()).hexdigest(), before)
        self.assertEqual(sorted(p.name for p in self.media.iterdir()), ["k-01.mp4"])

    def test_an_encoder_failure_is_a_retry_not_a_silent_unbranded_clip(self):
        self.seed()
        real = clip_job.run_tool

        def encoder_dies(cmd, timeout, env=None):  # only the overlay pass fails; ffprobe still reads the files
            if "-filter_complex" in [str(part) for part in cmd]:
                return subprocess.CompletedProcess(cmd, 1, "", "Error: boom\nlast line")
            return real(cmd, timeout, env)

        with mock.patch.object(clip_job, "run_tool", encoder_dies):
            with self.assertRaises(clip_job.JobError) as caught:
                self.brand()
        self.assertEqual(caught.exception.reason, "adding the title card failed (ffmpeg: last line)")
        self.assertFalse(caught.exception.skip)
        self.assertEqual(self.entry()["clips"][0]["brand"], {"state": "pending"})


class FootageShotsPlumbingTest(unittest.TestCase):
    def test_collect_clips_reads_each_clips_shots_by_clip_index(self):
        shots = [{"start_ms": 0, "end_ms": 9000, "layout": "screen", "footage_top": 656}]
        output = {"clips": [{"clip_index": 0, "s3_url": "file:///x/clip_00.mp4", "start_time_ms": 1000, "end_time_ms": 3000,
                             "virality_score": 0.5},
                            {"clip_index": 1, "s3_url": "file:///x/clip_01.mp4", "start_time_ms": 4000, "end_time_ms": 6000,
                             "virality_score": 0.4}],
                  "metrics": {"clip_layouts": [{"clip_index": 1, "footage_shots": shots}, {"clip_index": 0, "footage_shots": None}]}}
        found = clip_job.collect_clips(output, 0, 0.0)
        self.assertEqual([c["footageShots"] for c in found], [None, shots])
        self.assertIsNone(clip_job.collect_clips({"clips": output["clips"]}, 0, 0.0)[0]["footageShots"], "an older engine sends none")

    def test_an_engine_without_the_brand_look_stops_the_job_before_any_model_call(self):
        # An older engine would ignore title_card and burn its own card in under ours.
        cfg = {"dataDir": "/nonexistent"}
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, mock.patch.object(clip_job, "BRAND_FONTS", Path(empty)), \
                mock.patch.object(clip_job, "THEME_CAPTION_PRESET", "night-plate"):  # that preset needs the engine's own face
            with mock.patch.object(clip_job, "probe", side_effect=clip_job.JobError("probe was reached")), \
                    self.assertRaises(clip_job.JobError) as caught:
                clip_job.clip_source(cfg, "yt-x", Path("/nonexistent.mp4"))
        self.assertIn("doesn't have the Shorts brand look yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry after the fork is installed must work")

    def test_the_pipeline_asks_for_the_themes_captions_and_no_planner_card(self):
        for theme, preset in (("default", "pop"), ("night-plate", "night-plate")):
            with self.subTest(theme):
                use_theme(self, {"theme": str(clip_job.HERE / "themes" / theme)})
                config = clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)
                self.assertEqual((config["caption_preset"], config.get("title_card")), (preset, False))
                self.assertEqual(config["contract_version"], 2, "title_card is an optional field: no contract bump")


if __name__ == "__main__":
    unittest.main()
