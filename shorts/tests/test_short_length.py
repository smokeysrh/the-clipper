"""a Short runs 30 s or less, measured on the rendered file after the pause cuts.

The planner's aim lives in the engine fork and is tested there (engine/tests/test_clip_length.py). Here: the job
asks for it and refuses an engine that cannot do it, the limits (15 s minimum unchanged), the note a dropped render
leaves in the report, a re-cut held to the same 30 s, and the title-card pass never making the queued file
longer than the render that was checked. The clipping stage itself (a render over 30 s is never
queued, the note in the ledger, the skip when nothing is left) is in test_clip_job.py next to the other clipping tests.

No network, no model call.
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_fixtures import make_video, state
from test_clip_job import SID, SOURCE, tagged
from test_effects import fx_config, make_fx_source
from test_recut import RecutHarness

import clip_fx
import clip_job


def moment(seconds: float) -> dict:
    return {"startMs": 1000, "endMs": 1000 + round(seconds * 1000), "durationMs": round(seconds * 1000), "score": 70}


def silent_cover(start_s: float, end_s: float) -> dict:
    """One covered word in silent mode: audio work, so the brand pass re-encodes the audio."""
    return {"startMs": round(start_s * 1000), "endMs": round(end_s * 1000), "kind": "hard", "word": "x", "mode": "silent",
            "sound": None}


class LengthLimitTest(unittest.TestCase):
    def test_a_short_runs_15_to_30_seconds(self):
        self.assertEqual((clip_job.MIN_CLIP_SECONDS, clip_job.MAX_CLIP_SECONDS), (15.0, 30.0),
                         "lowers the maximum from 90 s; the 15 s minimum is unchanged")
        self.assertEqual(clip_job.RECUT_MIN_SECONDS, 5.0, "a re-cut may still be shorter than a planned Short")

    def test_the_job_asks_the_planner_for_a_finished_short_of_30_seconds_or_less(self):
        config = clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)
        self.assertEqual(config.get("max_finished_seconds"), 30)
        self.assertIs(type(config.get("max_finished_seconds")), int, "the bridge takes whole seconds only")
        self.assertNotIn("duration_ranges", config, "the bridge refuses the two together")
        self.assertEqual(config["contract_version"], 2, "an optional field: no contract bump")


class ClipLengthCapabilityTest(unittest.TestCase):
    """An older engine ignores `max_finished_seconds` and plans clips of up to 90 s, which the job would then drop, so a
    planned run stops before any model call when the fork lacks the cap."""

    REST = ("require_brand_look", "require_caption_masking", "require_picker", "require_shot_styles",
            "require_shot_direction", "require_speech_activity")

    def test_an_engine_without_the_cap_stops_a_planned_run_before_any_model_call(self):
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "CLIP_LENGTH", Path(empty) / "clip_length.py"), \
                mock.patch.object(clip_job, "probe", side_effect=clip_job.JobError("probe was reached")) as probe:
            for name in self.REST:
                patch = mock.patch.object(clip_job, name)
                patch.start()
                self.addCleanup(patch.stop)
            with self.assertRaises(clip_job.JobError) as caught:
                clip_job.clip_source({"dataDir": "/nonexistent"}, "yt-x", Path("/nonexistent.mp4"))
        self.assertIn("doesn't aim for 30 s Shorts yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry after the fork is installed must work")
        probe.assert_not_called()

    def test_the_engine_checkout_under_test_has_the_cap(self):
        self.assertTrue(clip_job.CLIP_LENGTH.is_file(),
                        f"{clip_job.CLIP_LENGTH} missing: run with SHORTS_ENGINE_DIR=<an engine that has it>")


class TooLongNoteTest(unittest.TestCase):
    """The report line and the review queue's status say how many renders ran over the limit and were dropped."""

    def entry(self, *seconds, clips=None) -> dict:
        entry = {"state": "queued", "title": "Stream 1", "shorts": 2, "clips": clips or []}
        if seconds:
            entry["tooLong"] = {"limitSeconds": 30.0, "moments": [moment(s) for s in seconds]}
        return entry

    def test_one_and_several(self):
        self.assertEqual(state.held_text(self.entry(31.2)), "1 more ran over 30 seconds and was dropped")
        self.assertEqual(state.held_text(self.entry(31.2, 57.0)), "2 more ran over 30 seconds and were dropped")
        self.assertEqual(state.report_line(self.entry(57.0)),
                         '2 shorts from "Stream 1" are ready in the review queue; 1 more ran over 30 seconds and was dropped.')

    def test_it_comes_after_the_other_reasons_and_without_a_note_nothing_changes(self):
        held = [{"key": "a", "held": {"what": state.OVER_LIMIT, "limit": 8, "why": "x"}}, {"key": "b", "held": {"what": "copy", "why": "y"}}]
        self.assertEqual(state.held_text(self.entry(44.5, clips=held)),
                         "1 held because its copy didn't pass the checks and 1 more passed but was over the 8-per-stream "
                         "limit and 1 more ran over 30 seconds and was dropped")
        self.assertEqual(state.held_text(self.entry(clips=held)),
                         "1 held because its copy didn't pass the checks and 1 more passed but was over the 8-per-stream limit")
        self.assertEqual(state.held_text({"clips": [], "tooLong": {"limitSeconds": 30.0, "moments": []}}), "")


class RecutLengthTest(RecutHarness):
    """A re-cut is a rendered Short too: one over 30 s is refused, and nothing it made stays."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.too_long = make_video(cls.videos / "long.mp4", 31)

    def test_a_recut_that_runs_over_30_seconds_is_refused_and_nothing_stays(self):
        with mock.patch.object(clip_job, "run_bridge", side_effect=lambda *a, **k: self.fake_bridge(*a, **k, render=self.too_long)):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertIn("a Short is 1080x1920 H.264 between 5 and 30 s", caught.exception.reason)
        self.assertRegex(caught.exception.reason, r" of 31\.\d s; ")
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name])
        self.assertEqual(self.post()["videoPath"], str(self.old_path), "the draft still plays its old video")

    def test_a_30_second_recut_with_audio_work_stays_30_seconds_after_its_title_card(self):
        # The re-cut path brands its render too (clip_job.brand_clip). A 30.000 s render whose
        # covered word re-encodes the audio came out at 30.016 s; the file the draft plays must stay at 30 s or less.
        render = make_fx_source(self.videos / "thirty.mp4", 30)
        self.assertEqual(clip_job.probe(render)["duration"], 30.0, "the render the re-cut checks is 30.000 s")
        self.cfg["effects"] = fx_config(self.tmp)["effects"]
        covers = clip_fx.find_covers([{"word": "shit", "startMs": 2000, "endMs": 2400}], frozenset({"shit"}), frozenset(), 30_000)
        found = {"covers": covers, "expected": 1, "found": 1, "expectedFlagged": 0, "foundFlagged": 0}
        with mock.patch.object(clip_job, "run_bridge", side_effect=lambda *a, **k: self.fake_bridge(*a, **k, render=render)), \
                mock.patch.object(clip_job, "clip_covers", return_value=found):
            self.run_recut()
        clip = self.clip()
        self.assertEqual((clip["brand"]["state"], clip["brand"]["fx"]["covers"]), ("done", 1), "the audio was re-encoded")
        self.assertEqual(self.post()["videoPath"], clip["videoPath"])
        self.assertLessEqual(clip_job.probe(Path(clip["videoPath"]))["duration"], clip_job.MAX_CLIP_SECONDS)


class BrandedLengthTest(unittest.TestCase):
    """select_clips checks the engine render; the brand pass then re-encodes it. The file
    that is queued must not run longer than the render that was checked."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-length-videos-"))
        cls.thirty = make_fx_source(cls.videos / "thirty.mp4", 30)  # 48 kHz stereo AAC, like the engine's output

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def test_a_30_second_render_with_audio_work_is_still_30_seconds_after_the_brand_pass(self):
        self.assertEqual(clip_job.probe(self.thirty)["duration"], 30.0, "the render select_clips kept is 30.000 s")
        tmp = Path(tempfile.mkdtemp(prefix="shorts-length-brand-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg = fx_config(tmp)
        video = Path(cfg["mediaRoot"]) / SID / "k-01.mp4"
        video.parent.mkdir(parents=True)
        shutil.copy(self.thirty, video)
        clip = {"key": "k-01", "videoPath": str(video), "startMs": 0, "endMs": 30_000, "durationMs": 30_000, "score": 80,
                "transcript": "words", "onVideoTitle": "Thirty seconds flat", "title": "Thirty seconds flat",
                "content": tagged("Words."), "slopScore": 8, "copyNote": None, "copyAttempts": 1, "scheduledFor": None,
                "recordId": None, "hookSeconds": 7.0, "footageShots": None, "brand": {"state": "pending"}, "held": None,
                "fx": {"covers": [silent_cover(1.95, 2.48)], "effects": [], "emoji": []}}
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
        clip_job.brand_clips(cfg, SID)
        saved = state.read_ledger(cfg)["sources"][SID]["clips"][0]
        self.assertEqual((saved["brand"]["state"], saved["brand"]["fx"]["covers"]), ("done", 1), "the audio was re-encoded")
        result = clip_job.probe(video)
        self.assertEqual(result["audio"], "aac")
        self.assertLessEqual(result["duration"], clip_job.MAX_CLIP_SECONDS,
                             "the queued file is never longer than the 30 s render that was checked")


if __name__ == "__main__":
    unittest.main()
