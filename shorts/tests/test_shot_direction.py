"""every Short is edited so the picture follows the words, and the opening stays below the hook card.

The editing itself (the director call, the beats, the moves, the card-safe composition) lives in the engine fork
(docs/shot-direction.md) and is tested there. Here: the job asks for it on both paths (a planned run and a re-cut),
refuses an engine that cannot do it before any model call is spent, and the watermark rule follows the geometry a
card-safe shot reports. No network, no model call.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import stream_fixtures  # noqa: F401  (puts scripts/shorts on sys.path, as in the sibling modules)
import clip_job
import recut
from test_clip_job import LIBRARY  # the tracked hashtag library


def config(**kwargs):
    return clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8, **kwargs)


class DirectionOptionsTest(unittest.TestCase):
    def test_every_job_asks_for_the_director_and_a_card_safe_opening(self):
        asked = config()
        self.assertIs(asked.get("director"), True)
        self.assertEqual(asked.get("card_safe_seconds"), clip_job.CARD_SAFE_SECONDS)
        self.assertEqual(asked["contract_version"], 2, "both fields are optional; the contract version does not move")

    def test_a_recut_job_asks_for_it_too(self):
        asked = config(recut={"pieces_ms": [[1000, 9000]]})
        self.assertIs(asked.get("director"), True)
        self.assertEqual(asked.get("card_safe_seconds"), clip_job.CARD_SAFE_SECONDS)

    def test_a_recut_keeps_exactly_its_hook_below_the_card_and_a_planned_run_keeps_the_default(self):
        self.assertEqual(clip_job.card_safe_for_hook(9.1), 9.2)
        self.assertEqual(clip_job.card_safe_for_hook(7.45), 7.55)
        self.assertEqual(clip_job.card_safe_for_hook(3), 7.1, "the hook is never shorter than the 7 s floor")
        self.assertEqual(clip_job.card_safe_for_hook(99), clip_job.MAX_CARD_SAFE_SECONDS)
        for missing in (None, 0, -1, "9", True, float("nan"), float("inf")):
            with self.subTest(hook=missing):
                self.assertEqual(clip_job.card_safe_for_hook(missing), clip_job.CARD_SAFE_SECONDS)
        self.assertEqual(clip_job.bridge_config("j", Path("/v.mp4"), Path("/o"), Path("/c"), 8, card_safe_seconds=9.5)["card_safe_seconds"], 9.5)
        self.assertEqual(clip_job.bridge_config("j", Path("/v.mp4"), Path("/o"), Path("/c"), 8)["card_safe_seconds"], clip_job.CARD_SAFE_SECONDS)

    def test_the_card_safe_span_covers_the_shortest_hook_and_stays_inside_the_engines_bound(self):
        self.assertGreaterEqual(clip_job.CARD_SAFE_SECONDS, clip_job.HOOK_MIN_SECONDS)
        self.assertLessEqual(clip_job.CARD_SAFE_SECONDS, clip_job.MAX_CARD_SAFE_SECONDS)
        self.assertEqual(clip_job.MAX_CARD_SAFE_SECONDS, 30, "bridge_runner.MAX_CARD_SAFE_SECONDS")

    def test_a_planned_hook_never_outlasts_the_footage_composed_below_the_card(self):
        # After the card the footage fills the frame (a face from the top), so a planned hook past the
        # span the render kept below the card would sit over the eyes. The cap and the margin stay inside the span.
        self.assertLessEqual(clip_job.PLANNED_HOOK_MAX_SECONDS + clip_job.CARD_SAFE_MARGIN_SECONDS, clip_job.CARD_SAFE_SECONDS)
        self.assertGreaterEqual(clip_job.PLANNED_HOOK_MAX_SECONDS, clip_job.HOOK_MIN_SECONDS)
        for asked, duration, expected in ((15, 60, clip_job.PLANNED_HOOK_MAX_SECONDS), (9.1, 60, 9.1), (40, 90, 9.9),
                                          (8, 15, 7.5), (None, 60, 7.0)):
            with self.subTest(asked=asked, duration=duration):
                self.assertAlmostEqual(clip_job.clamp_hook_seconds(asked, duration, clip_job.PLANNED_HOOK_MAX_SECONDS), expected)
        self.assertAlmostEqual(clip_job.clamp_hook_seconds(15, 60), 15, msg="without the cap: the creator's half the clip")
        _system, prompt = clip_job.copy_prompt("voice", "Stream", [{"key": "k", "durationMs": 60_000, "transcript": "x"}], {},
                                               library=LIBRARY)
        self.assertIn("so hookSeconds can be from 7 to 9.9)", prompt)

    def test_the_planned_copy_stage_saves_the_capped_hook(self):
        clip = {"key": "k", "durationMs": 60_000}
        copy = {"title": "T", "caption": "T\n#AIAgents #AgenticAI #BuildInPublic", "score": 10, "hookAsked": 20, "hard": False,
                "problems": [], "targets": {"tiktok": {"content": "Hook\nSearch\n#AIAgents #AgenticAI #BuildInPublic"}}}
        result = clip_job.build_copy_result({}, "sid", clip, copy, 1, frames={}, covers={}, assets=None, picks={}, runners={})
        self.assertEqual(result["hookSeconds"], clip_job.PLANNED_HOOK_MAX_SECONDS)

    def test_the_planner_and_layout_calls_keep_the_configured_model_and_effort(self):
        asked = config()
        self.assertEqual(asked["llm_cli_model"], clip_job.MODEL)
        self.assertEqual(asked["llm_cli_vision_model"], clip_job.MODEL, "the director call runs on the vision route")
        self.assertEqual(clip_job.MODEL, "claude-opus-5-5")
        self.assertEqual(asked["llm_backend"], "claude-cli", "no paid or metered API")


class DirectionCapabilityTest(unittest.TestCase):
    def stop_if_reached(self, *args, **kwargs):
        raise clip_job.JobError("probe was reached")

    def test_an_engine_without_the_director_stops_a_planned_run_before_any_model_call(self):
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "SHOT_DIRECTION", Path(empty) / "director.py"), \
                mock.patch.object(clip_job, "require_brand_look"), mock.patch.object(clip_job, "require_caption_masking"), \
                mock.patch.object(clip_job, "require_picker"), mock.patch.object(clip_job, "require_shot_styles"), \
                mock.patch.object(clip_job, "probe", side_effect=self.stop_if_reached) as probe, \
                self.assertRaises(clip_job.JobError) as caught:
            clip_job.clip_source({"dataDir": "/nonexistent"}, "yt-x", Path("/nonexistent.mp4"))
        self.assertIn("doesn't have shot direction yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry after the fork is installed must work")
        probe.assert_not_called()

    def test_an_engine_without_the_director_stops_a_recut_before_the_lock_or_any_render(self):
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "SHOT_DIRECTION", Path(empty) / "director.py"), \
                mock.patch.object(clip_job, "require_brand_look"), mock.patch.object(clip_job, "require_caption_masking"), \
                mock.patch.object(clip_job, "require_picker"), mock.patch.object(clip_job, "require_shot_styles"), \
                mock.patch.object(clip_job, "run_bridge") as run_bridge, \
                self.assertRaises(clip_job.JobError) as caught:
            recut.recut({"dataDir": "/nonexistent"}, "k-01", ["0:10-0:20"])
        self.assertIn("doesn't have shot direction yet", caught.exception.reason)
        run_bridge.assert_not_called()

    def test_the_engine_checkout_under_test_has_the_director(self):
        self.assertTrue(clip_job.SHOT_DIRECTION.is_file(),
                        f"{clip_job.SHOT_DIRECTION} missing: run with SHORTS_ENGINE_DIR=<an engine that has it>")


class CardSafeWatermarkTest(unittest.TestCase):
    """A card-safe shot reports a footage_top of 640, so the mark sits below the card rows with no new rule."""

    def test_the_mark_follows_a_card_safe_shots_footage_top_and_clears_the_card(self):
        self.assertEqual(clip_job.watermark_y(640), 676)
        self.assertGreaterEqual(clip_job.watermark_y(640), clip_job.WM_CLEAR_OF_CARD_Y)
        self.assertEqual(clip_job.watermark_y(300), clip_job.WM_CLEAR_OF_CARD_Y, "a stack under the card still clears it")


if __name__ == "__main__":
    unittest.main()
