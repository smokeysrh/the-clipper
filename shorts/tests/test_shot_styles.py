"""Tests for the job switching shot styles on, and the watermark follows each shot's reported geometry.

The composing itself (CUT / STACK / INSET) lives in the engine (docs/shot-styles.md) and is tested there. Here:
the job asks for it and refuses an engine that cannot do it; the placement rule keeps the watermark clear of the hook
card, the caption band, faces and the inset and falls back to today's spot for any shot without usable geometry; the
mark fades between positions in the one ffmpeg pass; real renders measure where it lands.

`fixtures/shot_styles_footage.json` is the fork's own footage_shots for a STACK, INSET, CUT camera, INSET, CUT screen
sequence (stand-in source, real engine geometry). No network, no model call.
"""

from __future__ import annotations

import copy
import json
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import audio_tools as at
import frame_tools as ft
from stream_fixtures import make_config, state
from theme_fixtures import make_logo_theme, themed_config, use_theme
from test_brand import TITLE, make_flat_video
from test_clip_job import SID, SOURCE, tagged
from test_effects import BED_HZ, WORD_A, WORD_A_HZ, fx_config, make_fx_source

import clip_job

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "shot_styles_footage.json"
# What brand_card.render_watermark answers for the real asset: the lockup is 270 x 43 inside a 60 px margin.
MARK = {"w": 390, "h": 163, "logoX": 60, "logoY": 60, "logoW": 270, "logoH": 43}
HOOK = 7.0
# Independent of clip_job's constants on purpose: the frame the rule has to respect.
LOGO_W, LOGO_H, HALO, MARK_X = 270, 43, 34, 40
HEADER_Y, CARD_TOP, CARD_BOTTOM, CAPTION_TOP = 200, 300, 640, 1240


def fixture_shots() -> list[dict]:
    return copy.deepcopy(json.loads(FIXTURE.read_text(encoding="utf-8"))["footage_shots"])


def shot(start, style, top, panels, inset=None, faces=()):
    return {"start_ms": start, "end_ms": start + 3000, "layout": "screen_cam", "footage_top": top,
            "footage_bottom": top + 700, "shot_style": style, "panels": panels, "inset": inset, "faces": [list(f) for f in faces]}


def stack_shot(start=0, cam_y=840, faces=(), inset=None):
    return shot(start, "stack", 300, [[0, 300, 1080, cam_y - 300], [0, cam_y, 1080, 1330 - cam_y]], inset, faces)


def runs(shots, hook=HOOK):
    return clip_job.watermark_runs(shots, hook, MARK)


def footprint(y):
    return MARK_X - HALO, y - HALO, MARK_X + LOGO_W + HALO, y + LOGO_H + HALO


def overlaps(a, b):
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


class ShotStylesCapabilityTest(unittest.TestCase):
    def test_the_job_sends_shot_styles_on_every_bridge_job(self):
        config = clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)
        self.assertIs(config.get("shot_styles"), True)
        self.assertEqual((config["contract_version"], config["aspect_ratio"]), (2, "9:16"), "the option is optional and 9:16 only")

    def test_an_engine_without_shot_styles_stops_the_job_before_any_model_call(self):
        # An older engine ignores shot_styles, frames every shot the classic way and reports no geometry.
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "SHOT_STYLES", Path(empty) / "shot_styles.py"), \
                mock.patch.object(clip_job, "require_brand_look"), mock.patch.object(clip_job, "require_caption_masking"), \
                mock.patch.object(clip_job, "require_picker"), \
                mock.patch.object(clip_job, "probe", side_effect=clip_job.JobError("probe was reached")) as probe, \
                self.assertRaises(clip_job.JobError) as caught:
            clip_job.clip_source({"dataDir": "/nonexistent"}, "yt-x", Path("/nonexistent.mp4"))
        self.assertIn("doesn't have shot styles yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry after the fork is installed must work")
        probe.assert_not_called()

    def test_the_engine_checkout_under_test_has_shot_styles(self):
        self.assertTrue(clip_job.SHOT_STYLES.is_file(), f"{clip_job.SHOT_STYLES} missing: run with SHORTS_ENGINE_DIR=<an engine checkout that has it>")


class EngineRecordTest(unittest.TestCase):
    """The rule reads what the installed fork really reports, not only the fixture."""

    PROBE = Path(__file__).resolve().parent / "engine_stack_probe.py"

    def test_the_forks_footage_records_are_usable_and_a_stacks_camera_is_its_second_panel(self):
        done = subprocess.run([str(clip_job.ENGINE_PYTHON), "-B", str(self.PROBE)], input=json.dumps({"engine": str(clip_job.ENGINE_DIR / "engine")}),
                              env=state.child_env(), capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr[-500:])
        records = json.loads(done.stdout)
        self.assertEqual(sorted(records), ["cut_camera", "inset", "stack"])
        for style, record in records.items():
            with self.subTest(style=style):
                self.assertTrue(clip_job.has_style_geometry(record), record)
                self.assertEqual(record["shot_style"], style)
        stack = records["stack"]["panels"]
        self.assertGreater(stack[clip_job.STACK_CAMERA_PANEL][1], stack[0][1], "the camera is the panel under the screen")
        self.assertIsNotNone(records["inset"]["inset"])


class PlacementRuleTest(unittest.TestCase):
    def test_the_forks_own_geometry_places_the_mark_per_shot(self):
        # STACK: camera panel's top-left (a face is centred); INSET and CUT screen: the free strip under the header;
        # CUT camera: the band's top-left corner. The two strip shots in a row are one run.
        self.assertEqual(runs(fixture_shots()), [(0.0, 876), (5.0, 200), (9.0, 676), (14.0, 200)])

    def test_every_run_is_clear_of_faces_inset_card_and_captions_whatever_the_footage(self):
        rng = random.Random(2602)
        for trial in range(400):
            hook = rng.choice([0.0, 7.0, 12.0, 60.0])
            shots = fixture_shots()
            for item in shots:
                item["faces"] = [[x, y, x + rng.randint(40, 400), y + rng.randint(40, 500)]
                                 for x, y in ((rng.randint(0, 1000), rng.randint(300, 1250)) for _ in range(rng.randint(0, 3)))]
            placed = runs(shots, hook)
            for item in shots:
                start = item["start_ms"] / 1000
                y = [run_y for run_start, run_y in placed if run_start <= start][-1]  # the run this shot belongs to
                box = footprint(y)
                with self.subTest(trial=trial, start=start, y=y):
                    self.assertGreaterEqual(y, HEADER_Y)
                    self.assertLessEqual(box[3], CAPTION_TOP)
                    for face in item["faces"]:
                        self.assertFalse(overlaps(box, face), f"the mark at y={y} covers the face {face}")
                    if item["inset"]:
                        x, iy, w, h = item["inset"]
                        self.assertFalse(overlaps(box, (x, iy, x + w, iy + h)))
                    if start < hook:
                        self.assertFalse(overlaps(box, (0, CARD_TOP, 1080, CARD_BOTTOM)), "the mark meets the hook card's rows")

    def test_a_face_in_the_camera_corner_sends_the_mark_to_the_free_strip(self):
        self.assertEqual(runs([stack_shot(faces=[(0, 880, 300, 1100)])]), [(0.0, 200)])
        cut = shot(0, "cut_camera", 640, [[0, 640, 1080, 680]], faces=[(0, 700, 330, 1000)])
        self.assertEqual(runs([cut]), [(0.0, 200)])
        self.assertEqual(runs([shot(0, "cut_camera", 640, [[0, 640, 1080, 680]], faces=[(500, 700, 800, 1000)])]), [(0.0, 676)],
                         "a face away from the corner leaves the corner free")

    def test_the_camera_inset_is_avoided(self):
        self.assertEqual(runs([stack_shot(inset=[0, 840, 500, 200])]), [(0.0, 200)])
        self.assertEqual(runs([stack_shot(inset=[600, 840, 300, 200])]), [(0.0, 876)], "an inset elsewhere does not matter")

    def test_the_hook_cards_rows_are_avoided_only_while_the_card_can_be_up(self):
        # a camera band that starts at y 300 would put the corner (y 336) inside the card's rows
        high = lambda start: shot(start, "cut_camera", 300, [[0, 300, 1080, 680]])  # noqa: E731
        self.assertEqual(runs([high(0)]), [(0.0, 200)], "card up from 0 s")
        plain = shot(0, "inset", 300, [[0, 300, 1080, 1030], [40, 900, 400, 400]], inset=[34, 894, 412, 412])
        self.assertEqual(runs([plain, high(8000)]), [(0.0, 200), (8.0, 336)], "after the card is gone the corner is free")
        self.assertEqual(runs([plain, high(8000)], hook=9.0), [(0.0, 200)], "a longer card keeps it clear")

    def test_the_caption_band_is_never_entered(self):
        self.assertEqual(runs([stack_shot(cam_y=1250)]), [(0.0, 200)], "a corner at y 1286 would sit on the captions' plate")

    def test_a_screen_picture_gets_the_strip_never_a_corner_of_text(self):
        for item in (shot(0, "cut_screen", 640, [[0, 640, 1080, 680]]),
                     shot(0, "inset", 300, [[0, 300, 1080, 1030], [40, 900, 400, 400]], inset=[34, 894, 412, 412])):
            with self.subTest(style=item["shot_style"]):
                self.assertEqual(runs([item], hook=0.0), [(0.0, 200)])

    def test_a_shot_without_usable_geometry_keeps_todays_default(self):
        panels = [[0, 656, 1080, 608]]
        good = shot(0, "cut_camera", 656, panels)
        bad = {
            "no shot_style (letterbox, talking head, classic stack)": {**good, "shot_style": None},
            "an unknown style": {**good, "shot_style": "wobble"},
            "a stack with one panel": {**good, "shot_style": "stack"},
            "an inset shot without an inset": {**good, "shot_style": "inset", "panels": [[0, 300, 1080, 1030], [40, 900, 400, 400]]},
            "no panels": {k: v for k, v in good.items() if k != "panels"},
            "panels that are not rectangles": {**good, "panels": [[0, 656, 1080]]},
            "a rectangle with float pixels": {**good, "panels": [[0, 656.5, 1080, 608]]},
            "an empty rectangle": {**good, "panels": [[0, 656, 0, 608]]},
            "a stack whose camera panel has float pixels": {**good, "shot_style": "stack", "panels": [[0, 300, 1080, 540], [0, 840.5, 1080, 490]]},
            "no faces": {k: v for k, v in good.items() if k != "faces"},
            "faces that are not a list": {**good, "faces": "none"},
            "a face that is not a box": {**good, "faces": [[1, 2, 3]]},
            "a face with a bool corner": {**good, "faces": [[True, 700, 330, 1000]]},
            "an inset that is not a rectangle": {**good, "inset": "x"},
        }
        for name, item in bad.items():
            with self.subTest(name):
                self.assertEqual(runs([item]), [(0.0, 692)], "the old rule: 36 px inside a band that starts at 656")
                self.assertEqual(runs([{**item, "footage_top": 0}]), [(0.0, 200)])

    def test_a_styled_shot_next_to_a_plain_one_each_use_their_own_rule(self):
        plain = {"start_ms": 9000, "end_ms": 12000, "layout": "screen", "footage_top": 656}
        self.assertEqual(runs([stack_shot(), plain]), [(0.0, 876), (9.0, 692)])


class FadeGraphTest(unittest.TestCase):
    CARD = {"x": 10, "y": 20}
    FADE = re.compile(r"fade=t=(in|out):st=([\d.]+):d=([\d.]+):alpha=1")

    def test_one_run_keeps_todays_graph_exactly(self):
        today = ("[1:v]format=yuva420p[card];[2:v]format=yuva420p[mark];"
                 "[0:v][mark]overlay=x=-20:y='(200)-60':format=yuv420[marked];"
                 "[marked][card]overlay=x=10:y=20:format=yuv420:enable='lt(t,7.000)'[out]")
        self.assertEqual(clip_job.overlay_graph(self.CARD, MARK, 7.0, "200"), today)
        self.assertEqual(clip_job.overlay_graph(self.CARD, MARK, 7.0, "200", None, [(0.0, 200)], 20.0), today)

    def test_each_run_fades_out_before_the_cut_and_the_next_fades_in_after_it(self):
        graph = clip_job.overlay_graph(self.CARD, MARK, 7.0, "876", None, [(0.0, 876), (5.0, 200), (9.0, 676)], 24.0)
        pieces = {name: body for name, body in re.findall(r"\[m(\d)\]((?:fade=[^;\[]+,?)+)\[w\d\]", graph)}
        fades = {index: self.FADE.findall(body) for index, body in pieces.items()}
        self.assertEqual(fades["0"], [("out", "4.800", "0.200")], "the first run is on from 0 s: no fade-in")
        self.assertEqual(fades["1"], [("in", "5.000", "0.200"), ("out", "8.800", "0.200")])
        self.assertEqual(fades["2"], [("in", "9.000", "0.200")], "the last run stays to the end: no fade-out")
        self.assertIn("loop=loop=-1:size=1,trim=duration=25.000", graph, "the one-frame logo is held a little past the clip")
        for y, label in ((876, "k0"), (200, "k1"), (676, "marked")):
            self.assertIn(f":y={y - MARK['logoY']}:format=yuv420:shortest=1[{label}]", graph, "and every overlay ends with the clip")
        self.assertTrue(graph.endswith("[marked][card]overlay=x=10:y=20:format=yuv420:enable='lt(t,7.000)'[out]"))

    def test_a_short_run_fades_for_at_most_half_its_length(self):
        graph = clip_job.overlay_graph(self.CARD, MARK, 7.0, "200", None, [(0.0, 200), (1.0, 876), (1.2, 200)], 5.0)
        middle = self.FADE.findall(re.search(r"\[m1\]([^;]+)\[w1\]", graph).group(1))
        self.assertEqual(middle, [("in", "1.000", "0.100"), ("out", "1.100", "0.100")])

    def test_the_card_and_emoji_stages_follow_the_mark_unchanged(self):
        resolved = {"emoji": [{"time": 10.0, "emoji": "😂", "file": "x.png"}], "covers": [], "effects": []}
        with mock.patch.object(clip_job.clip_fx, "emoji_chain", return_value="[carded]EMOJI[out]") as chain:
            graph = clip_job.overlay_graph(self.CARD, MARK, 7.0, "200", resolved, [(0.0, 200), (6.0, 692)], 20.0)
        chain.assert_called_once_with(resolved, "carded", clip_job.FIRST_FX_INPUT, "out")
        self.assertIn("[marked][card]overlay=x=10:y=20:format=yuv420:enable='lt(t,7.000)'[carded];[carded]EMOJI[out]", graph)


def flat_video(path: Path, seconds: float) -> Path:
    """A 1080x1920 30 fps H.264 clip of one flat colour with a sine track, BT.709/TV tagged: any pixel that changes is
    the overlay, and 30 fps gives frames inside a 0.2 s fade."""
    subprocess.run([ft.ffmpeg_path(), "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x3C6496:s=1080x1920:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", str(seconds), "-c:v", clip_job.h264_encoder(clip_job.ENGINE_BIN / "ffmpeg"),
                    "-g", "30", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                    "-color_range", "tv", "-c:a", "aac", "-shortest", str(path)],
                   check=True, env=state.child_env(), capture_output=True)
    return path


class SlowSourceTest(unittest.TestCase):
    def test_the_output_has_exactly_the_clips_frames_on_a_5_fps_source(self):
        # ffmpeg wrote two extra frames (0.4 s) when the logo stream ended exactly at the end of a 5 fps clip
        with tempfile.TemporaryDirectory(prefix="shorts-slow-source-") as folder:
            work = Path(folder)
            base = make_flat_video(work / "flat-6s.mp4", 6)
            use_theme(self, {"theme": str(make_logo_theme(work))})
            card = clip_job.run_brand_helper({"op": "card", "title": TITLE, "out": str(work / "card.png")})
            mark = clip_job.run_brand_helper({"op": "watermark", "out": str(work / "mark.png")})
            graph = clip_job.overlay_graph(card, mark, 3.0, "200", None, [(0.0, 200), (3.0, 692)], 6.0)
            target = work / "out.mp4"
            clip_job.render_overlay(base, work / "card.png", work / "mark.png", graph, target)
            counts = []
            for video in (base, target):
                done = clip_job.run_tool([clip_job.ENGINE_BIN / "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", video], 60)
                counts.append(int(done.stdout.strip()))
        self.assertEqual(counts[1], counts[0])


class MovingMarkWithEffectsTest(unittest.TestCase):
    """The audio work and emoji of  ride the same pass: a moving mark must not change them."""

    def test_a_covered_word_and_an_emoji_render_with_the_mark_moving(self):
        with tempfile.TemporaryDirectory(prefix="shorts-logo-fx-") as folder:
            tmp = Path(folder)
            # the effects source's audio (steady bed, two tone "words") under a flat picture, so a changed pixel is an overlay
            source = tmp / "source.mp4"
            subprocess.run([ft.ffmpeg_path(), "-v", "error", "-y", "-i", str(flat_video(tmp / "flat.mp4", 20)),
                            "-i", str(make_fx_source(tmp / "tones.mp4", 20)), "-map", "0:v", "-map", "1:a", "-c", "copy", str(source)],
                           check=True, env=state.child_env(), capture_output=True)
            cfg = fx_config(tmp)
            cfg["theme"] = str(make_logo_theme(tmp))
            use_theme(self, cfg)
            media = Path(cfg["mediaRoot"]) / SID
            media.mkdir(parents=True)
            video = media / "k-01.mp4"
            shutil.copy(source, video)
            cover = {"startMs": round((WORD_A[0] - 0.05) * 1000), "endMs": round((WORD_A[1] + 0.08) * 1000), "kind": "hard", "word": "x",
                     "mode": "silent", "sound": None}
            shots = [stack_shot(0, faces=[(414, 894, 666, 1185)]), shot(8000, "cut_screen", 640, [[0, 640, 1080, 680]])]
            clip = {"key": "k-01", "videoPath": str(video), "startMs": 0, "endMs": 20000, "durationMs": 20000, "score": 80,
                    "transcript": "words", "onVideoTitle": TITLE, "title": TITLE, "content": tagged("Words."), "slopScore": 8,
                    "copyNote": None, "copyAttempts": 1, "scheduledFor": None, "recordId": None, "hookSeconds": 7.0,
                    "footageShots": shots, "brand": {"state": "pending"}, "held": None,
                    "fx": {"covers": [cover], "effects": [], "emoji": [{"atMs": 10000, "emoji": "😂"}]}}
            with state.ledger_update(cfg) as ledger:
                state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
            clip_job.brand_clips(cfg, SID)
            done = state.read_ledger(cfg)["sources"][SID]["clips"][0]
            self.assertEqual(done["brand"]["watermarkRuns"], [[0.0, 876], [8.0, 200]])
            self.assertEqual(clip_job.probe(video)["audio"], "aac", "re-encoded once, as before")
            out, original = at.decode(video), at.decode(source)
            self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.02, WORD_A[1] - 0.02), -50, "the covered word is gone")
            self.assertAlmostEqual(at.tone_db(out, BED_HZ, 15.0, 15.5), at.tone_db(original, BED_HZ, 15.0, 15.5), delta=0.6)
            changed = lambda seconds, box: ft.mean_abs_diff(ft.frame_rgb(video, seconds), ft.frame_rgb(source, seconds), box, step=2)  # noqa: E731
            self.assertGreater(changed(4.0, logo_box(876)), 8, "the mark is in the camera corner while the stack is on")
            self.assertGreater(changed(12.0, logo_box(200)), 8, "and in the strip after the cut to the screen")
            self.assertLess(changed(12.0, logo_box(876)), 3)
            self.assertGreater(changed(10.8, (720, 370, 920, 570)), 8, "the emoji pops in as before")


def logo_box(y):
    return MARK_X, y, MARK_X + LOGO_W, y + LOGO_H


class StyledOverlayTest(unittest.TestCase):
    """Real renders through brand_clips: where the mark lands, the fade, and that nothing else changed."""

    SHOTS = [stack_shot(0, faces=[(414, 894, 666, 1185)]),
             shot(6000, "cut_screen", 640, [[0, 640, 1080, 680]]),
             shot(12000, "cut_camera", 640, [[0, 640, 1080, 680]], faces=[(384, 761, 707, 1134)])]

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-logo-videos-"))
        cls.source = flat_video(cls.videos / "flat-20s.mp4", 20)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-logo-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = themed_config(self, self.tmp)
        media = Path(self.cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        self.video = media / "k-01.mp4"
        shutil.copy(self.source, self.video)
        clip = {"key": "k-01", "videoPath": str(self.video), "startMs": 0, "endMs": 20000, "durationMs": 20000, "score": 80,
                "transcript": "words", "onVideoTitle": TITLE, "title": TITLE, "content": tagged("Words."), "slopScore": 8,
                "copyNote": None, "copyAttempts": 1, "scheduledFor": None, "recordId": None, "hookSeconds": 8.0,
                "footageShots": self.SHOTS, "brand": {"state": "pending"}, "held": None}
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
        with mock.patch.object(clip_job, "watermark_runs", wraps=clip_job.watermark_runs) as self.rule:
            clip_job.brand_clips(self.cfg, SID)

    def strength(self, seconds, y):
        """How much of the mark shows in its box at `seconds`: mean change from the flat source, in the units of the
        video's own pixels."""
        return ft.mean_abs_diff(ft.frame_rgb(self.video, seconds), ft.frame_rgb(self.source, seconds), logo_box(y), step=2)

    def test_the_mark_sits_in_each_shots_spot_and_nowhere_else(self):
        for seconds, spot in ((3.0, 876), (9.0, 200), (16.0, 676)):
            with self.subTest(seconds=seconds):
                for y in (876, 200, 676):
                    shown = self.strength(seconds, y)
                    if y == spot:
                        self.assertGreater(shown, 8, f"the mark is at y={y} at {seconds}s")
                    else:
                        self.assertLess(shown, 3, f"and not at y={y}")

    def test_it_fades_out_before_a_cut_and_in_after_it_never_on_the_other_shots_footage(self):
        full_old, full_new = self.strength(3.0, 876), self.strength(9.0, 200)
        self.assertGreater(full_old, 8)
        self.assertGreater(0.75 * full_old, self.strength(5.9, 876), "half faded just before the cut (6.0 s)")
        self.assertLess(0.25 * full_old, self.strength(5.9, 876))
        self.assertLess(self.strength(6.0, 876), 0.1 * full_old, "gone at the cut")
        self.assertLess(self.strength(6.0, 200), 0.1 * full_new, "and not yet at the new spot")
        self.assertLess(self.strength(6.1, 876), 0.1 * full_old, "the old spot stays empty after the cut")
        self.assertGreater(0.75 * full_new, self.strength(6.1, 200), "half faded in just after the cut")
        self.assertLess(0.25 * full_new, self.strength(6.1, 200))
        self.assertGreater(self.strength(7.0, 200), 0.9 * full_new, "fully on a moment later")

    def test_nothing_else_changes_and_the_audio_is_still_copied_exactly(self):
        for seconds in (3.0, 9.0, 16.0):
            changed = ft.mean_abs_diff(ft.frame_rgb(self.video, seconds), ft.frame_rgb(self.source, seconds), (300, 1000, 1000, 1300))
            self.assertLess(changed, 2.5, f"only encoder noise differs outside the overlays at {seconds}s")
        self.assertEqual(ft.audio_md5(self.video), ft.audio_md5(self.source), "audio is stream-copied, packet for packet")
        self.assertAlmostEqual(clip_job.probe(self.video)["duration"], clip_job.probe(self.source)["duration"], delta=0.1)

    def test_the_rule_is_told_how_long_the_hook_card_stays_and_gets_the_engines_shots(self):
        (call,) = self.rule.call_args_list
        self.assertEqual((call.args[0], call.args[1]), (self.SHOTS, 8.0))

    def test_the_ledger_records_where_the_mark_went(self):
        brand = state.read_ledger(self.cfg)["sources"][SID]["clips"][0]["brand"]
        self.assertEqual((brand["state"], brand["watermarkRuns"]), ("done", [[0.0, 876], [6.0, 200], [12.0, 676]]))


if __name__ == "__main__":
    unittest.main()
