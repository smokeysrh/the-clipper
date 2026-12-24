"""jump cuts in a Short and re-cutting a queued Short from the creator's notes.

The cutting itself (planner skips, word and audio cut points, the render that joins the pieces) lives in the engine
fork and is tested there (engine/tests/test_jump_cuts.py, test_shorts_jump_cuts.py). Here: the notes are read right
(times on the recording and on the Short), the job asks the engine for the re-cut and refuses an engine that cannot, what
the engine reports about its jumps reaches the ledger, and the notes, and the re-cut replaces exactly one
draft (the same queue record, the same slot) and puts everything back when a step fails.

No network, no model call: the engine run and the humanizer are replaced by fakes, as in test_clip_job.py; the queue is
fake_queue.FakeQueue; the brand step is the real one (the engine's FFmpeg and the Pillow helper).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from fake_queue import FakeQueue
from stream_fixtures import make_config, make_video, state
from test_clip_job import Crash, tagged

import clip_job
import recut

SID = "file-recording1234"
KEY = "20261213T142828Z-04"
RECORD = "501"
OLD_TITLE = "My AI made me the intern"


def keeps_timeline() -> dict:
    """A Short made from the stream's 100.0-106.0 s, a jump over 106.0-125.0 s, and 125.0-134.0 s."""
    return {"windowStartMs": 100_000, "keepsMs": [[0, 6000], [25_000, 34_000]], "speed": 1.0}


class NotesTest(unittest.TestCase):
    def test_times_are_seconds_minutes_or_hours(self):
        for text, ms in (("63.5", 63_500), ("1:03.5", 63_500), ("1:03:05.5", 3_785_500), ("0", 0), (" 7 ", 7000)):
            with self.subTest(text=text):
                self.assertEqual(recut.parse_time(text), ms)

    def test_a_time_that_is_not_one_is_refused_in_plain_words(self):
        for text in ("", "abc", "1:2:3:4", "-5", "1.2.3", "1:xx"):
            with self.subTest(text=text), self.assertRaises(clip_job.JobError) as caught:
                recut.parse_time(text)
            self.assertIn("is not a time", caught.exception.reason)

    def test_a_piece_is_from_to_and_may_end_at_the_end(self):
        self.assertEqual(recut.parse_piece("3785.5-3790"), (3_785_500, 3_790_000))
        self.assertEqual(recut.parse_piece("12-end"), (12_000, None))
        for text in ("12", "12-", "-12", "12-5", "5-5", "a-b", "1-2-3"):
            with self.subTest(text=text), self.assertRaises(clip_job.JobError):
                recut.parse_piece(text)

    def test_times_on_the_short_map_back_to_the_recording_through_its_timeline(self):
        line = keeps_timeline()
        # in the first stretch, then after the jump
        self.assertEqual(recut.clip_to_source(line, 4000, "start"), 104_000)
        self.assertEqual(recut.clip_to_source(line, 7000, "start"), 126_000)
        # at the join itself: a piece that ENDS there ends where the first stretch ends, one that STARTS there starts
        # where the next one does
        self.assertEqual(recut.clip_to_source(line, 6000, "end"), 106_000)
        self.assertEqual(recut.clip_to_source(line, 6000, "start"), 125_000)
        self.assertEqual(recut.clip_to_source(line, 15_000, "end"), 134_000)
        self.assertEqual(recut.clip_to_source(line, 99_000, "end"), 134_000, "past the end is the end")

    def test_the_mapping_is_the_inverse_of_the_clock_the_ledger_already_uses(self):
        line = {"windowStartMs": 1000, "keepsMs": [[0, 3000], [9000, 12_000], [20_000, 21_500]], "speed": 1.0}
        clock = clip_job.short_clock({"window_start_source_ms": 1000, "keeps_ms": line["keepsMs"], "speed": 1.0})
        for source_ms in (1000, 2500, 3999, 10_200, 12_900, 21_300, 22_500):
            with self.subTest(source_ms=source_ms):
                self.assertAlmostEqual(recut.clip_to_source(line, clock(source_ms), "end"), source_ms, delta=1)

    def test_a_faster_short_plays_more_of_the_stream_per_second(self):
        line = {"windowStartMs": 0, "keepsMs": [[0, 20_000]], "speed": 2.0}
        self.assertEqual(recut.clip_to_source(line, 5000, "start"), 10_000)

    def test_pieces_in_clip_times_need_the_timeline_the_ledger_kept(self):
        clip = {"key": KEY, "durationMs": 15_000, "timeline": keeps_timeline()}
        self.assertEqual(recut.resolve_pieces(clip, ["0-6", "7-end"], "clip"), [(100_000, 106_000), (126_000, 134_000)])
        with self.assertRaises(clip_job.JobError) as caught:
            recut.resolve_pieces({"key": KEY, "durationMs": 15_000}, ["0-6"], "clip")
        self.assertIn("before the ledger kept its timeline", caught.exception.reason)
        self.assertIn("--times source", caught.exception.reason)

    def test_pieces_in_recording_times_are_taken_as_they_are(self):
        clip = {"key": KEY, "durationMs": 15_000}
        self.assertEqual(recut.resolve_pieces(clip, ["3780.2-3785.55", "3805.05-3815.4"], "source"),
                         [(3_780_200, 3_785_550), (3_805_050, 3_815_400)])

    def test_pieces_must_play_in_stream_order_and_be_few(self):
        clip = {"key": KEY, "durationMs": 15_000}
        for texts in ([], ["30-40", "10-20"], ["10-30", "20-40"], [f"{i * 10}-{i * 10 + 5}" for i in range(recut.MAX_PIECES + 1)]):
            with self.subTest(texts=texts), self.assertRaises(clip_job.JobError):
                recut.resolve_pieces(clip, texts, "source")

    def test_end_means_nothing_on_the_recordings_clock(self):
        with self.assertRaises(clip_job.JobError) as caught:
            recut.resolve_pieces({"key": KEY, "durationMs": 1}, ["10-end"], "source")
        self.assertIn("only means something", caught.exception.reason)


class PicksFollowTheirWordTest(unittest.TestCase):
    OLD = [{"word": w, "startMs": 1000 * i, "endMs": 1000 * i + 800} for i, w in enumerate(
        ["Oh,", "I'm", "the", "intern?", "Bro,", "is", "he", "making", "fun", "of", "me"])]
    NEW = [{"word": w, "startMs": 500 * i, "endMs": 500 * i + 400} for i, w in enumerate(
        ["Oh,", "I'm", "the", "intern?", "Bro,", "is", "he", "making", "fun", "of", "me"][4:])]

    def test_a_time_on_a_kept_word_moves_with_it(self):
        # "making" (old 7.0-7.8 s) is the 4th word of the new Short (1.5-1.9 s); 0.2 s into the word stays 0.2 s in
        self.assertEqual(recut.remap_ms(self.OLD, self.NEW, 7200), 1700)

    def test_a_word_that_was_cut_out_has_nowhere_to_go(self):
        self.assertIsNone(recut.remap_ms(self.OLD, self.NEW, 2000))  # "the"
        self.assertIsNone(recut.remap_ms([], self.NEW, 100))
        self.assertIsNone(recut.remap_ms(self.OLD, [], 100))

    def test_a_pick_far_from_every_word_is_dropped(self):
        words = [{"word": "a", "startMs": 0, "endMs": 400}, {"word": "b", "startMs": 9000, "endMs": 9400}]
        self.assertIsNone(recut.remap_ms(words, words, 5000))

    def test_the_old_shorts_effects_and_emoji_become_picks_on_the_new_clock(self):
        plan = {"covers": [], "coverMode": "sound", "effects": [{"atMs": 8000, "name": "rimshot"}],
                "emoji": [{"atMs": 7100, "emoji": "😭"}, {"atMs": 1000, "emoji": "😂"}]}
        picks, lost = recut.carried_picks(plan, self.OLD, self.NEW)
        self.assertEqual(lost, 1)
        self.assertEqual(picks["cover_mode"], "sound")
        self.assertEqual(picks["emoji"], [{"time": 1.6, "emoji": "😭"}])
        self.assertEqual(picks["effects"], [{"time": 2.0, "effect": "rimshot"}])

    def test_no_old_plan_carries_nothing(self):
        self.assertEqual(recut.carried_picks(None, [], []), ({"effects": [], "emoji": []}, 0))


class EngineRecordTest(unittest.TestCase):
    """What the engine reports about its jumps (picker.skip_source_ms, window_start_source_ms, keeps_ms) reaches the
    ledger fields, the words and the notes."""

    PICKER = {"kind": "laughter", "opening": "x", "payoff_text": "it's not nice", "payoff_ms": 15_000,
              "window_start_source_ms": 100_000, "keeps_ms": [[0, 6000], [25_000, 34_000]], "speed": 1.0,
              "skip_source_ms": [[106_000, 125_000]]}

    def output(self, tmp: Path, picker=None) -> dict:
        words = [{"word": w, "start_time_ms": s, "end_time_ms": s + 300} for w, s in (
            ("intro", 100_500), ("setup", 102_000), ("flat", 110_000), ("middle", 115_000), ("part", 120_000),
            ("bro", 126_000), ("payoff", 131_000))]
        transcript = tmp / "transcript.json"
        transcript.write_text(json.dumps({"segments": [{"start_time_ms": 100_000, "end_time_ms": 134_000, "text": "all",
                                                         "words": words}]}), encoding="utf-8")
        return {"clips": [{"clip_index": 0, "s3_url": "file:///x/clip_00.mp4", "start_time_ms": 100_000, "end_time_ms": 134_000,
                           "virality_score": 0.5}],
                "transcript_url": str(transcript),
                "metrics": {"clip_layouts": [{"clip_index": 0, "footage_shots": None, "picker": self.PICKER if picker is None else picker}]}}

    def clip(self, picker=None, offset=0.0) -> dict:
        with tempfile.TemporaryDirectory(prefix="shorts-engine-record-") as tmp:
            (found,) = clip_job.collect_clips(self.output(Path(tmp), picker), 0, offset)
        return found

    def test_the_jumps_and_the_timeline_are_kept(self):
        found = self.clip()
        self.assertEqual(found["skipsMs"], [[106_000, 125_000]])
        self.assertEqual(found["joinSeconds"], [6.0])
        self.assertEqual(found["timeline"], keeps_timeline())

    def test_the_stream_clock_includes_the_part_offset(self):
        found = self.clip(offset=21_000.0)
        self.assertEqual(found["skipsMs"], [[21_106_000, 21_125_000]])
        self.assertEqual(found["timeline"]["windowStartMs"], 21_100_000)

    def test_words_said_inside_a_jump_are_not_in_the_shorts_words(self):
        found = self.clip()
        self.assertEqual(found["transcript"], "intro setup bro payoff")
        self.assertNotIn("flat", found["timedTranscript"])
        self.assertIn("bro", found["timedTranscript"])

    def test_a_short_without_jumps_is_exactly_what_it_was(self):
        picker = {**self.PICKER, "skip_source_ms": [], "keeps_ms": [[0, 34_000]]}
        found = self.clip(picker)
        self.assertEqual((found["skipsMs"], found["joinSeconds"]), ([], []))
        self.assertIn("flat", found["transcript"])

    def test_an_engine_without_jump_cuts_leaves_no_trace(self):
        picker = {key: value for key, value in self.PICKER.items() if key != "skip_source_ms"}
        self.assertEqual(self.clip(picker)["skipsMs"], [])
        self.assertEqual(self.clip({})["timeline"], None)

    def test_a_malformed_jump_list_is_ignored_not_trusted(self):
        for bad in ("soon", [[5]], [[10, 5]], [["a", "b"]], [[1, 2], [1.5, 3]], [[0, 1]] * 9, [[-5, 1]]):
            with self.subTest(bad=bad):
                self.assertEqual(clip_job.picker_skips({"skip_source_ms": bad}), [])

    def test_a_short_made_of_pieces_names_each_one_in_its_notes(self):
        clip = {"key": "k", "startMs": 100_000, "endMs": 134_000, "score": 66, "onVideoTitle": "T", "skipsMs": [[106_000, 125_000]],
                "copyNote": None, "runnersUp": []}
        notes = clip_job.clip_notes({"title": "Stream"}, clip)
        self.assertIn("1:40–1:46 + 2:05–2:14", notes)
        self.assertEqual(clip_job.clip_pieces(clip), [(100_000, 106_000), (125_000, 134_000)])

    def test_a_short_without_jumps_keeps_its_one_span_in_the_notes(self):
        clip = {"key": "k", "startMs": 100_000, "endMs": 134_000, "score": 66, "onVideoTitle": "T", "copyNote": None, "runnersUp": []}
        self.assertIn("1:40–2:14", clip_job.clip_notes({"title": "Stream"}, clip))
        self.assertEqual(clip_job.clip_pieces({**clip, "skipsMs": [[1, 2], "junk", [0, 5]]}), [(100_000, 134_000)])

    def test_the_job_config_carries_a_re_cut_only_when_asked(self):
        plain = clip_job.bridge_config("j", Path("/v.mp4"), Path("/o"), Path("/c"), 8)
        self.assertNotIn("recut", plain)
        asked = clip_job.bridge_config("j", Path("/v.mp4"), Path("/o"), Path("/c"), 8, recut={"pieces_ms": [[1000, 9000]]})
        self.assertEqual((asked["recut"], asked["max_clips"], asked["llm_cli_model"]), ({"pieces_ms": [[1000, 9000]]}, 1, "claude-opus-5-5"))
        self.assertEqual(asked["contract_version"], 2)

    def test_an_engine_without_jump_cuts_stops_a_re_cut_before_anything_is_rendered(self):
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "JUMP_CUTS", Path(empty) / "jump_cuts.py"), \
                self.assertRaises(clip_job.JobError) as caught:
            clip_job.require_jump_cuts()
        self.assertIn("doesn't have jump cuts yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip)


class RecutHarness(unittest.TestCase):
    """The whole re-cut: a queued draft in, the same draft with a new video out."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-recut-videos-"))
        cls.recording = make_video(cls.videos / "recording.mp4", 30, "1920x1080")
        cls.old_file = make_video(cls.videos / "old.mp4", 20)
        cls.new_file = make_video(cls.videos / "new.mp4", 17)
        cls.too_short = make_video(cls.videos / "tiny.mp4", 3)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-recut-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = make_config(self.tmp)[0]
        self.media = Path(self.cfg["mediaRoot"]) / SID
        self.media.mkdir(parents=True)
        self.old_path = self.media / f"{KEY}.mp4"
        shutil.copy(self.old_file, self.old_path)
        self.posts = [{"id": RECORD, "platform": "shorts", "postType": "short", "status": "draft", "title": OLD_TITLE,
                       "content": tagged(OLD_TITLE, "agents"), "slopScore": 10, "scheduledFor": "2099-01-01T17:00:00.000Z",
                       "videoPath": str(self.old_path), "shortTargets": ["youtube", "tiktok"], "sourceUrl": "file:recording.mp4",
                       "updatedAt": "2026-12-13T14:43:10.000Z", "notes": "old notes"},
                      {"id": "502", "platform": "shorts", "status": "draft", "title": "Another", "videoPath": "/other.mp4"}]
        self.queue = FakeQueue(posts=self.posts, media_root=Path(self.cfg["mediaRoot"])).start()
        self.addCleanup(self.queue.stop)
        self.cfg["queue"] = {"kind": "http", "url": self.queue.url, "path": ""}
        self.old_clip = {
            "key": KEY, "videoPath": str(self.old_path), "startMs": 100_000, "endMs": 130_000, "durationMs": 20_000, "score": 66,
            "transcript": "old words", "timedTranscript": "[0.1] old words", "timedClock": "short", "onVideoTitle": OLD_TITLE,
            "title": OLD_TITLE, "content": tagged(OLD_TITLE, "agents"), "slopScore": 10, "copyNote": None, "copyAttempts": 1,
            "runnersUp": ["Runner one", "Runner two"], "scheduledFor": "2099-01-01T17:00:00.000Z", "recordId": RECORD,
            "hookSeconds": 8.7, "footageShots": None, "brand": {"state": "done", "hookSeconds": 8.7}, "punchlineSeconds": 19.0,
            "punchlineText": "old line", "momentKind": "laughter", "opening": "old opening", "held": None, "timeline": None, "skipsMs": [], "joinSeconds": []}
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, str(self.recording), "Stream A").update(state="queued", clips=[
                self.old_clip, {"key": "other-01", "videoPath": "/x.mp4", "recordId": "502", "title": "Another", "held": None}])
        self.lines: list[str] = []
        self.runs: list[dict] = []
        self.patches = [
            mock.patch.object(clip_job, "run_bridge", side_effect=self.fake_bridge),
            mock.patch.object(clip_job, "score_text", return_value=(5, [])),
            mock.patch.object(clip_job, "write_claude_wrapper", return_value=Path("/claude")),
        ]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def fake_bridge(self, cfg, sid, index, video, claude, max_clips=None, recut=None, card_safe_seconds=None, render=None):
        """The engine: one Short from the pieces, with the picker record a real run reports."""
        self.runs.append({"video": Path(video), "recut": recut, "sid": sid, "card_safe_seconds": card_safe_seconds})
        out = state.work_dir(cfg, sid) / "out"
        out.mkdir(parents=True, exist_ok=True)
        rendered = out / "clip_00.mp4"
        shutil.copy(render or self.new_file, rendered)
        pieces = recut["pieces_ms"]
        skips = [[a[1], b[0]] for a, b in zip(pieces, pieces[1:])]
        keeps = [[0, pieces[0][1] - pieces[0][0]]] + [[b[0] - pieces[0][0], b[1] - pieces[0][0]] for b in pieces[1:]]
        transcript = out / "transcript.json"
        words = [{"word": w, "start_time_ms": pieces[0][0] + 100 + 400 * i, "end_time_ms": pieces[0][0] + 400 + 400 * i}
                 for i, w in enumerate(["bro", "is", "he", "making", "fun", "of", "me"])]
        transcript.write_text(json.dumps({"segments": [{"start_time_ms": pieces[0][0], "end_time_ms": pieces[-1][1], "text": "t",
                                                         "words": words}]}), encoding="utf-8")
        return {"clips": [{"clip_index": 0, "s3_url": rendered.as_uri(), "start_time_ms": pieces[0][0], "end_time_ms": pieces[-1][1],
                           "virality_score": 1.0}], "transcript_url": str(transcript),
                "metrics": {"clip_layouts": [{"clip_index": 0, "footage_shots": [
                    {"start_ms": 0, "end_ms": 17_000, "layout": "screen", "footage_top": 656, "footage_bottom": 1264}],
                    "picker": {"payoff_ms": 16_000, "window_start_source_ms": pieces[0][0], "keeps_ms": keeps, "speed": 1.0,
                               "skip_source_ms": skips}}]}}

    def entry(self) -> dict:
        return state.read_ledger(self.cfg)["sources"][SID]

    def clip(self) -> dict:
        return next(c for c in self.entry()["clips"] if c["key"] == KEY)

    def post(self) -> dict:
        return next(p for p in self.queue.posts if p["id"] == RECORD)

    def run_recut(self, pieces=("3-9", "20-28"), **kwargs) -> str:
        return recut.recut(self.cfg, KEY, list(pieces), out=self.lines.append, **kwargs)



class RecutJobTest(RecutHarness):
    # -- the happy path ------------------------------------------------------------------------

    def test_the_draft_is_replaced_in_place_with_the_new_video(self):
        line = self.run_recut()
        post, clip = self.post(), self.clip()
        new_path = self.media / f"{KEY}.recut1.mp4"
        self.assertTrue(new_path.is_file())
        self.assertEqual((post["videoPath"], clip["videoPath"]), (str(new_path), str(new_path)))
        self.assertEqual((post["id"], post["status"], post["scheduledFor"]), (RECORD, "draft", "2099-01-01T17:00:00.000Z"),
                         "the same record in the same slot")
        self.assertEqual((post["title"], post["content"]), (OLD_TITLE, tagged(OLD_TITLE, "agents")))
        self.assertIn("0:03–0:09 + 0:20–0:28", post["notes"])
        self.assertIn("recut1", post["videoPath"])
        self.assertEqual(clip["brand"]["state"], "done")
        self.assertIn(RECORD, line)
        self.assertEqual([r["method"] for r in self.queue.requests if r["method"] != "GET"], ["PUT"], "no POST, no DELETE")

    def test_the_engine_is_asked_for_exactly_the_pieces_in_milliseconds(self):
        self.run_recut(pieces=("3.5-9", "20-28.25"))
        (run,) = self.runs
        self.assertEqual(run["recut"], {"pieces_ms": [[3500, 9000], [20_000, 28_250]]})
        self.assertEqual(run["video"], self.recording)

    def test_the_old_video_and_the_old_record_are_kept_and_the_ledger_says_what_was_replaced(self):
        self.run_recut()
        self.assertTrue(self.old_path.is_file(), "the old file stays where it was")
        (history,) = self.clip()["recuts"]
        self.assertEqual((history["n"], history["pieces"], history["from"]["videoPath"], history["from"]["title"]),
                         (1, [[3000, 9000], [20_000, 28_000]], str(self.old_path), OLD_TITLE))
        backup = json.loads(Path(history["backup"]).read_text(encoding="utf-8"))
        self.assertEqual((backup["clip"]["videoPath"], backup["post"]["videoPath"]), (str(self.old_path), str(self.old_path)))

    def test_the_new_clip_record_is_what_the_engine_reported(self):
        self.run_recut()
        clip = self.clip()
        self.assertEqual((clip["startMs"], clip["endMs"]), (3000, 28_000))
        self.assertEqual(clip["skipsMs"], [[9000, 20_000]])
        self.assertEqual(clip["joinSeconds"], [6.0])
        self.assertEqual(clip["timeline"]["keepsMs"], [[0, 6000], [17_000, 25_000]])
        self.assertAlmostEqual(clip["durationMs"], 17_000, delta=300)
        self.assertEqual(clip["punchlineSeconds"], 16.0)
        self.assertIsNone(clip["punchlineText"], "the old line is not this Short's")
        self.assertEqual(clip["transcript"], "bro is he making fun of me")
        self.assertEqual((clip["score"], clip["scheduledFor"], clip["recordId"]),
                         (66, "2099-01-01T17:00:00.000Z", RECORD), "identity and slot are not touched")
        self.assertIn("re-cut from the creator's notes", clip["copyNote"])

    def test_other_shorts_are_not_touched(self):
        before = json.dumps(self.entry()["clips"][1], sort_keys=True)
        other = json.dumps(self.queue.posts[1], sort_keys=True)
        self.run_recut()
        self.assertEqual(json.dumps(self.entry()["clips"][1], sort_keys=True), before)
        self.assertEqual(json.dumps(self.queue.posts[1], sort_keys=True), other)

    def test_the_hook_card_is_drawn_on_the_new_video(self):
        self.run_recut(hook_seconds=7)
        clip = self.clip()
        self.assertEqual(clip["hookSeconds"], 7.0)
        self.assertEqual(clip["brand"]["hookSeconds"], 7.0)
        self.assertEqual(clip["brand"]["cardLines"], ["MY AI MADE", "ME THE INTERN"])

    def test_the_hook_card_time_is_kept_and_clamped_to_half_the_new_clip(self):
        self.run_recut()
        self.assertEqual(self.clip()["hookSeconds"], 8.5, "the old 8.7 s is more than half of a 17 s Short")

    def test_the_engine_is_told_how_long_the_card_stays_so_the_footage_starts_below_it(self):
        self.run_recut(hook_seconds=9.1)
        self.assertEqual(self.runs[-1]["card_safe_seconds"], 9.2, "the asked hook plus a few frames of rounding")

    def test_without_an_asked_hook_the_old_records_hook_sets_the_card_safe_span(self):
        self.run_recut()
        self.assertEqual(self.runs[-1]["card_safe_seconds"], 8.8, "the old record's 8.7 s hook plus the margin")

    def test_a_second_re_cut_numbers_its_file_and_keeps_both_histories(self):
        self.run_recut()
        self.run_recut(pieces=("4-9", "21-28"))
        self.assertEqual([h["n"] for h in self.clip()["recuts"]], [1, 2])
        self.assertTrue((self.media / f"{KEY}.recut2.mp4").is_file())

    # -- a new title ----------------------------------------------------------------------------

    def test_a_new_title_goes_through_the_same_checks_and_the_old_one_becomes_a_runner_up(self):
        self.run_recut(title="Don't let three years pass")
        post, clip = self.post(), self.clip()
        self.assertEqual((post["title"], clip["title"], clip["onVideoTitle"]), ("Don't let three years pass",) * 3)
        self.assertEqual(post["content"], tagged(OLD_TITLE, "agents"), "a new title never rewrites the description")
        self.assertEqual(clip["runnersUp"], [OLD_TITLE, "Runner one"])
        self.assertEqual(clip["brand"]["cardLines"], ["DON'T LET THREE", "YEARS PASS"])

    def test_a_new_title_passes_its_checks_whatever_the_drafts_description_looks_like(self):
        # The probe caption used to take the second hashtag from the old description's last line, so a one-line
        # description, three tags or a tag outside the list failed every title. Card
        # the probe's tag line is a fixed valid set from the library, whatever the draft's description holds.
        title = "Can AI one shot a whole business? Watch this"
        for content in ("Roasted by my own AI. What job title would yours give you?",
                        "One line\n#BuildInPublic #AIAgents #Extra", "One line\n#BuildInPublic #MyOwnTag", "", None):
            with self.subTest(content=content):
                fields = recut.new_copy(self.cfg, title)
                self.assertEqual((fields["title"], fields["onVideoTitle"]), (title, title))
                self.assertIsInstance(fields["slopScore"], (int, float))
        # End to end: the ledger and the draft both carry the one-line description.
        with state.ledger_update(self.cfg) as ledger:
            next(c for c in ledger["sources"][SID]["clips"] if c["key"] == KEY)["content"] = self.DESCRIPTION.split("\n")[0]
        self.post()["content"] = self.DESCRIPTION.split("\n")[0]
        self.run_recut(title=title)
        self.assertEqual((self.post()["title"], self.clip()["onVideoTitle"]), (title, title))
        self.assertEqual(self.post()["content"], self.DESCRIPTION.split("\n")[0])

    # -- the description and a title changed in the review queue --------------------

    DESCRIPTION = "Roasted by my own AI. What job title would yours give you?\n#AIAgents #AgenticAI #BuildInPublic"

    def put_bodies(self) -> list[dict]:
        return [r["body"] for r in self.queue.requests if r["method"] == "PUT"]

    def test_the_drafts_own_description_survives_a_re_cut_with_or_without_a_new_title(self):
        for title in (None, "Don't let three years pass"):
            with self.subTest(title=title):
                self.post()["content"] = self.DESCRIPTION          # a description set in the review queue after queueing
                if title is None:
                    self.post()["title"] = self.clip()["title"]
                self.run_recut(title=title)
                self.assertEqual(self.post()["content"], self.DESCRIPTION)
                self.assertEqual(self.clip()["content"], self.DESCRIPTION, "the ledger takes the draft's description over")
                self.assertNotIn("content", self.put_bodies()[-1], "the re-cut never sends a description")

    def test_without_a_new_title_the_put_leaves_the_title_alone(self):
        self.run_recut()
        body = self.put_bodies()[-1]
        self.assertNotIn("title", body)
        self.assertNotIn("slopScore", body)
        self.assertEqual(self.post()["title"], OLD_TITLE)

    def test_a_title_changed_in_the_review_queue_is_carried_over_only_when_asked(self):
        self.post()["title"] = "Can AI one shot a whole business? Watch this"
        for dry_run in (None, self.tmp / "dry"):
            with self.subTest(dry_run=dry_run), self.assertRaises(clip_job.JobError) as caught:
                self.run_recut(dry_run=dry_run)
            self.assertIn('re-cut with --title "Can AI one shot a whole business? Watch this"', caught.exception.reason)
        self.assertEqual(self.runs, [], "stopped before any render: the card would have contradicted the post")
        self.run_recut(title="Can AI one shot a whole business? Watch this")
        post, clip = self.post(), self.clip()
        self.assertEqual((post["title"], clip["onVideoTitle"]), ("Can AI one shot a whole business? Watch this",) * 2)
        self.assertEqual(post["content"], tagged(OLD_TITLE, "agents"))
        self.assertEqual(clip["brand"]["cardLines"][0].split()[0], "CAN")

    def test_a_title_that_fails_a_copy_rule_changes_nothing(self):
        for title, why in (("Fix it at 5pm", "clock time"), ("x" * 120, "characters"), ("#bad", "has a #")):
            with self.subTest(title=title):
                with self.assertRaises(clip_job.JobError) as caught:
                    self.run_recut(title=title)
                self.assertIn(why, caught.exception.reason)
                self.assertEqual(self.clip()["videoPath"], str(self.old_path))
                self.assertEqual(self.post()["videoPath"], str(self.old_path))
                self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name], "no half-made file is left")

    def test_a_title_that_cannot_fit_the_hook_card_changes_nothing(self):
        """both copy engines check a title's card fit in check_candidate now, so a re-cut's title probe is
        the one caller of check_copy left; its card-fit failure stops the re-cut like a copy rule does. The card
        renderer's answer is stubbed: what matters here is what the probe does with it, not the fonts."""
        too_long = "the title can't fit the hook card"
        with mock.patch.object(clip_job, "title_fit_problems", return_value=[too_long]):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut(title="A title the card cannot draw")
        self.assertIn(too_long, caught.exception.reason)
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual(self.post()["videoPath"], str(self.old_path))
        self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name], "no half-made file is left")

    def test_the_same_title_is_not_a_change(self):
        self.run_recut(title=OLD_TITLE)
        self.assertEqual(self.clip()["runnersUp"], ["Runner one", "Runner two"])

    # -- what it will not touch ------------------------------------------------------------------

    def test_only_a_draft_can_be_re_cut(self):
        for status in ("scheduled", "posted", "approved"):
            self.post()["status"] = status
            with self.subTest(status=status), self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
            self.assertIn(f"it is {status}, not a draft", caught.exception.reason)
        self.assertEqual(self.runs, [], "nothing was rendered")
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))

    def test_a_post_that_shows_another_video_is_not_this_short(self):
        self.post()["videoPath"] = "/somewhere/else.mp4"
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn("not the file the ledger holds", caught.exception.reason)
        self.assertEqual(self.runs, [])

    def test_an_unknown_or_ambiguous_key_is_refused(self):
        with self.assertRaises(clip_job.JobError):
            recut.recut(self.cfg, "no-such-key", ["3-9"], out=self.lines.append)
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, "other-source", "/x.mp4").update(clips=[{"key": KEY}])
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn("names 2 shorts", caught.exception.reason)

    def test_a_held_short_was_never_queued_and_has_nothing_to_replace(self):
        with state.ledger_update(self.cfg) as ledger:
            ledger["sources"][SID]["clips"][0]["held"] = {"what": "copy", "why": "x"}
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn("is held", caught.exception.reason)

    def test_a_recording_that_is_a_link_cannot_be_re_cut(self):
        with state.ledger_update(self.cfg) as ledger:
            ledger["sources"][SID]["source"] = "https://www.youtube.com/watch?v=AAAAAAAAAAA"
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn("not on this machine", caught.exception.reason)

    def test_a_piece_past_the_end_of_the_recording_is_refused(self):
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut(pieces=("3-9", "20-90"))
        self.assertIn("past the end of the recording", caught.exception.reason)

    def test_another_clip_job_running_means_nothing_starts(self):
        with state.flock(state.job_lock_path(self.cfg)):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertTrue(caught.exception.reason.startswith("Another clip job"))
        self.assertEqual(self.runs, [])

    def test_a_short_that_is_too_short_to_be_one_is_refused_and_nothing_stays(self):
        with mock.patch.object(clip_job, "run_bridge", side_effect=lambda *a, **k: self.fake_bridge(*a, **k, render=self.too_short)):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertIn("between 5 and 30 s", caught.exception.reason)
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name])

    # -- failing halfway --------------------------------------------------------------------------

    def test_a_queue_that_refuses_puts_the_old_record_back(self):
        self.post()["updatedAt"] = "changed since I looked"
        with mock.patch.object(clip_job, "queue_get", side_effect=lambda cfg: [{**self.post(), "updatedAt": "2026-12-13T14:43:10.000Z"}]):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertIn("HTTP 409", caught.exception.reason)
        clip = self.clip()
        self.assertEqual((clip["videoPath"], clip["brand"], clip["title"], clip.get("recuts")),
                         (str(self.old_path), {"state": "done", "hookSeconds": 8.7}, OLD_TITLE, None), "the ledger is as it was")
        self.assertEqual(self.post()["videoPath"], str(self.old_path))

    def test_a_crash_in_the_brand_step_leaves_the_old_record_in_the_ledger(self):
        with mock.patch.object(clip_job, "brand_clip", side_effect=Crash("power")):
            with self.assertRaises(Crash):
                self.run_recut()
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual(self.post()["videoPath"], str(self.old_path))

    def test_an_engine_failure_changes_nothing(self):
        with mock.patch.object(clip_job, "run_bridge", side_effect=clip_job.JobError("The engine failed: the chosen pieces can't make a Short")):
            with self.assertRaises(clip_job.JobError):
                self.run_recut()
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual([r["method"] for r in self.queue.requests if r["method"] != "GET"], [])

    # -- undoing one ------------------------------------------------------------------------------

    def test_undo_puts_the_ledger_record_and_the_post_back(self):
        ledger_before = json.dumps(self.clip(), sort_keys=True)
        post_before = {key: self.post()[key] for key in ("title", "content", "slopScore", "notes", "videoPath", "sourceUrl")}
        self.run_recut(title="Don't let three years pass")
        line = recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("plays", line)
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), ledger_before)
        self.assertEqual({key: self.post()[key] for key in post_before}, post_before)
        self.assertTrue((self.media / f"{KEY}.recut1.mp4").is_file(), "the re-cut's video is kept")

    def test_undo_with_nothing_to_undo_says_so(self):
        with self.assertRaises(clip_job.JobError) as caught:
            recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("has not been re-cut", caught.exception.reason)

    def test_undo_will_not_touch_a_post_that_is_no_longer_a_draft(self):
        self.run_recut()
        self.post()["status"] = "scheduled"
        with self.assertRaises(clip_job.JobError) as caught:
            recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("not a draft", caught.exception.reason)
        self.assertEqual(len(self.clip()["recuts"]), 1)

    def test_undo_twice_goes_back_one_re_cut_at_a_time(self):
        self.run_recut()
        first = self.clip()["videoPath"]
        self.run_recut(pieces=("4-9", "21-28"))
        recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual(self.clip()["videoPath"], first)
        self.assertEqual(len(self.clip()["recuts"]), 1)
        recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertNotIn("recuts", self.clip())

    # -- posts without updatedAt (real drafts can have none) -----------

    def put_guards(self) -> list[dict]:
        return [{k: v for k, v in r["body"].items() if k.startswith("expected")} for r in self.queue.posts_by_method("PUT")]

    def test_a_draft_without_updated_at_is_re_cut_and_put_back_on_the_status_check_alone(self):
        del self.post()["updatedAt"]
        post_before = {key: self.post()[key] for key in ("title", "content", "slopScore", "notes", "videoPath", "sourceUrl")}
        self.run_recut()
        self.assertEqual(self.post()["videoPath"], str(self.media / f"{KEY}.recut1.mp4"))
        recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual({key: self.post()[key] for key in post_before}, post_before)
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))
        self.assertEqual(self.put_guards(), [{"expectedStatus": "draft"}] * 2, "no null expectedUpdatedAt is sent")

    def test_a_null_updated_at_is_left_out_too(self):
        self.post()["updatedAt"] = None
        self.run_recut()
        self.assertEqual(self.put_guards(), [{"expectedStatus": "draft"}])

    def test_a_draft_with_updated_at_still_sends_it(self):
        self.run_recut()
        recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual(self.put_guards(), [{"expectedStatus": "draft", "expectedUpdatedAt": "2026-12-13T14:43:10.000Z"}] * 2)

    def test_without_updated_at_a_post_that_left_draft_is_still_refused(self):
        del self.post()["updatedAt"]
        self.post()["status"] = "scheduled"
        with mock.patch.object(clip_job, "queue_get", side_effect=lambda cfg: [{**self.post(), "status": "draft"}]):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertIn("HTTP 409", caught.exception.reason)
        self.assertEqual((self.clip()["videoPath"], self.clip().get("recuts")), (str(self.old_path), None), "the ledger is as it was")
        self.assertEqual(self.post()["videoPath"], str(self.old_path))

    def test_without_updated_at_undo_still_refuses_a_post_that_left_draft(self):
        del self.post()["updatedAt"]
        self.run_recut()
        self.post()["status"] = "approved"
        with mock.patch.object(clip_job, "queue_get", side_effect=lambda cfg: [{**self.post(), "status": "draft"}]):
            with self.assertRaises(clip_job.JobError) as caught:
                recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("HTTP 409", caught.exception.reason)
        self.assertEqual(len(self.clip()["recuts"]), 1, "the ledger still holds the re-cut")
        self.assertEqual(self.post()["videoPath"], str(self.media / f"{KEY}.recut1.mp4"))

    # -- the dry run ------------------------------------------------------------------------------

    def test_a_dry_run_renders_into_its_folder_and_changes_nothing_else(self):
        ledger_before = (Path(self.cfg["dataDir"]) / "streams.json").read_text(encoding="utf-8")
        folder = self.tmp / "dry"
        line = self.run_recut(dry_run=folder)
        self.assertTrue((folder / f"{KEY}.recut1.mp4").is_file())
        self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name], "not in the media root")
        self.assertEqual((Path(self.cfg["dataDir"]) / "streams.json").read_text(encoding="utf-8"), ledger_before)
        self.assertEqual([r["method"] for r in self.queue.requests if r["method"] != "GET"], [])
        self.assertTrue(line.startswith("Dry run, nothing was changed."))

    def test_a_dry_run_works_on_a_post_that_is_no_longer_a_draft(self):
        self.post()["status"] = "scheduled"
        self.run_recut(dry_run=self.tmp / "dry")  # looking is allowed; applying is not


class RecoveryTest(RecutHarness):
    """A failed or interrupted re-cut never leaves a file that a later re-cut would pick up, the
    draft never ends up pointing at a deleted video, and every half-finished state has a way back."""

    def put_fails(self, applied: bool, error: BaseException | None = None):
        """the review queue's PUT: applied or not, and then the answer is lost (a timeout on the way back)."""
        real = urllib.request.urlopen

        def urlopen(request, *args, **kwargs):
            if getattr(request, "get_method", lambda: "GET")() != "PUT":
                return real(request, *args, **kwargs)
            if applied:
                real(request, *args, **kwargs).close()
            raise error or TimeoutError("timed out")

        return mock.patch.object(urllib.request, "urlopen", side_effect=urlopen)

    def render_of(self, seconds: int) -> Path:
        path = self.tmp / f"render-{seconds}s.mp4"
        return path if path.is_file() else make_video(path, seconds)

    def bridge_renders(self, render: Path):
        return mock.patch.object(clip_job, "run_bridge", side_effect=lambda *a, **k: self.fake_bridge(*a, **k, render=render))

    def assert_plays_what_the_ledger_says(self):
        clip = self.clip()
        self.assertEqual(self.post()["videoPath"], clip["videoPath"])
        played = clip_job.probe(Path(clip["videoPath"]))["duration"] * 1000
        self.assertAlmostEqual(played, clip["durationMs"], delta=500, msg="the queued video is not the cut the ledger describes")

    # -- a failed brand step leaves nothing behind ------------------------------------------

    def test_a_failed_title_card_render_leaves_no_file_and_the_next_re_cut_queues_its_own_video(self):
        real = clip_job.render_overlay
        calls = []

        def fails_once(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise clip_job.JobError("adding the title card failed (ffmpeg: boom)")
            return real(*args, **kwargs)

        with mock.patch.object(clip_job, "render_overlay", side_effect=fails_once):
            with self.assertRaises(clip_job.JobError):
                self.run_recut()
            self.assertEqual([p.name for p in self.media.iterdir()], [self.old_path.name], "no render, base or partial file stays")
            with self.bridge_renders(self.render_of(9)):
                self.run_recut(pieces=("4-9", "21-25"))
        self.assert_plays_what_the_ledger_says()
        self.assertAlmostEqual(self.clip()["durationMs"], 9000, delta=500)

    def test_a_base_file_left_by_a_killed_run_is_never_branded_in_place_of_the_new_render(self):
        stale = self.media / f"{KEY}.recut1{clip_job.BASE_SUFFIX}"
        shutil.copy(self.new_file, stale)  # 17 s: what a run killed inside the brand step left
        with self.bridge_renders(self.render_of(9)):
            self.run_recut(pieces=("4-9", "21-25"))
        self.assert_plays_what_the_ledger_says()
        self.assertTrue(stale.is_file(), "a file this run did not make is not deleted")
        self.assertNotIn(".recut1", self.clip()["videoPath"])

    def test_a_reused_dry_run_folder_shows_the_new_cut_not_an_old_leftover(self):
        folder = self.tmp / "dry"
        folder.mkdir()
        shutil.copy(self.new_file, folder / f"{KEY}.recut1{clip_job.BASE_SUFFIX}")
        with self.bridge_renders(self.render_of(9)):
            line = self.run_recut(pieces=("4-9", "21-25"), dry_run=folder)
        shown = Path(line.rsplit(" -> ", 1)[1])
        self.assertAlmostEqual(clip_job.probe(shown)["duration"], 9.0, delta=0.5)

    # -- a re-cut straight after --undo -------------------------------------------------------

    def test_a_re_cut_after_undo_takes_the_next_free_file_and_renders_once(self):
        self.run_recut()
        recut.undo(self.cfg, KEY, out=self.lines.append)
        with self.bridge_renders(self.render_of(9)):
            self.run_recut(pieces=("4-9", "21-25"))
        self.assertEqual(len(self.runs), 2, "one render per re-cut, none wasted")
        clip = self.clip()
        self.assertTrue(clip["videoPath"].endswith(f"{KEY}.recut2.mp4"))
        self.assertEqual([h["n"] for h in clip["recuts"]], [2])
        self.assertTrue((self.media / f"{KEY}.recut1.mp4").is_file(), "the undone re-cut's video is kept")
        self.assert_plays_what_the_ledger_says()
        recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual((self.clip()["videoPath"], self.post()["videoPath"]), (str(self.old_path),) * 2)

    # -- the PUT's answer is lost -------------------------------------------------------------

    def test_a_put_that_was_applied_but_whose_answer_was_lost_is_a_finished_re_cut(self):
        with self.put_fails(applied=True):
            line = self.run_recut()
        self.assertIn("now plays the new video", line)
        clip = self.clip()
        self.assertTrue(clip["videoPath"].endswith(".recut1.mp4"))
        self.assertTrue(Path(clip["videoPath"]).is_file())
        self.assert_plays_what_the_ledger_says()
        self.assertEqual(len(clip["recuts"]), 1)

    def test_a_put_that_never_arrived_puts_the_ledger_back_and_keeps_the_render(self):
        before = json.dumps(self.clip(), sort_keys=True)
        with self.put_fails(applied=False, error=ConnectionResetError("reset")):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), before)
        self.assertEqual(self.post()["videoPath"], str(self.old_path))
        self.assertTrue((self.media / f"{KEY}.recut1.mp4").is_file(), "never deleted while the PUT's outcome was unknown")
        self.assertIn(f"{KEY}.recut1.mp4", caught.exception.reason)

    def test_a_server_error_is_not_taken_for_a_refusal(self):
        error = urllib.error.HTTPError(self.queue.url, 502, "Bad Gateway", {}, None)
        with self.put_fails(applied=True, error=error):
            self.run_recut()
        self.assert_plays_what_the_ledger_says()
        self.assertTrue(Path(self.post()["videoPath"]).is_file())

    def test_when_the_review_queue_cannot_be_read_back_the_ledger_keeps_the_re_cut_and_undo_repairs_it(self):
        before = json.dumps(self.clip(), sort_keys=True)
        real_get = clip_job.queue_get
        reads = []

        def first_read_only(cfg):
            reads.append(1)
            if len(reads) > 1:
                raise clip_job.JobError("the review queue couldn't be reached")
            return real_get(cfg)

        with self.put_fails(applied=False), mock.patch.object(clip_job, "queue_get", side_effect=first_read_only):
            with self.assertRaises(recut.OutcomeUnknown) as caught:
                self.run_recut()
        self.assertIn("--undo", caught.exception.reason)
        clip = self.clip()
        self.assertTrue(clip["videoPath"].endswith(".recut1.mp4"), "the ledger holds the re-cut it may have queued")
        self.assertTrue(Path(clip["videoPath"]).is_file())
        line = recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("only the ledger", line)
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), before)
        self.assertEqual(self.post()["videoPath"], str(self.old_path))

    def test_undo_repairs_a_ledger_left_ahead_of_the_queue_by_a_kill_before_the_put(self):
        before = json.dumps(self.clip(), sort_keys=True)
        post_before = json.dumps(self.post(), sort_keys=True)
        # a kill runs no handler, so it is made here by a PUT that never happens: the ledger holds the new video, the
        # queue still shows the old one
        with mock.patch.object(recut, "queue_put"):
            self.run_recut()
        self.assertTrue(self.clip()["videoPath"].endswith(".recut1.mp4"))
        self.assertEqual(self.post()["videoPath"], str(self.old_path))
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn("--undo", caught.exception.reason, "a re-cut on that state points at the way back")
        with mock.patch.object(recut, "queue_put") as put:
            recut.undo(self.cfg, KEY, out=self.lines.append)
        put.assert_not_called()
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), before)
        self.assertEqual(json.dumps(self.post(), sort_keys=True), post_before)

    def test_undo_refuses_a_post_that_shows_neither_video(self):
        self.run_recut()
        self.post()["videoPath"] = "/somewhere/else.mp4"
        with self.assertRaises(clip_job.JobError) as caught:
            recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertIn("neither", caught.exception.reason)
        self.assertEqual(len(self.clip()["recuts"]), 1)


PAIR = "601"  # the clip's TikTok record, next to RECORD (now its YouTube record)
TIKTOK_WORDS = ("The bot took the intern job before lunch\nhow to stop an AI agent from taking over your tasks\n"
                "#AIAgents #AgenticAI #BuildInPublic #AICoding")
PINNED = "Would you let your AI run the standup?"
PUT_BACK = ("title", "content", "slopScore", "notes", "videoPath", "sourceUrl")  # recut.PUT_BACK_FIELDS


class RecutPairTest(RecutHarness):
    """a Short queued with a record per Target (YouTube and TikTok, one video file) is re-cut on both records
    together or on neither: the same new video, source link and title on each, each keeping its own words and slot, and
    no state where the two play different videos is left behind. An old single draft is RecutJobTest's case."""

    def setUp(self):
        super().setUp()
        youtube = self.post()
        youtube["shortTargets"] = ["youtube"]
        self.queue.posts.append({**youtube, "id": PAIR, "shortTargets": ["tiktok"], "content": TIKTOK_WORDS,
                                 "scheduledFor": "2099-01-01T17:10:00.000Z", "notes": "old TikTok notes"})
        with state.ledger_update(self.cfg) as ledger:
            clip = next(c for c in ledger["sources"][SID]["clips"] if c["key"] == KEY)
            clip.update(recordId=None, tiktokContent=TIKTOK_WORDS, pinnedComment=PINNED,
                        records={"youtube": {"id": RECORD, "scheduledFor": youtube["scheduledFor"]},
                                 "tiktok": {"id": PAIR, "scheduledFor": "2099-01-01T17:10:00.000Z"}})

    def tiktok(self) -> dict:
        return next(p for p in self.queue.posts if p["id"] == PAIR)

    def both(self) -> list[dict]:
        return [self.post(), self.tiktok()]

    def test_both_records_get_the_same_new_video_and_title_and_keep_their_own_words_and_slots(self):
        line = self.run_recut(title="Don't let three years pass")
        new_path = str(self.media / f"{KEY}.recut1.mp4")
        youtube, tiktok = self.both()
        self.assertEqual([(p["videoPath"], p["title"], p["status"]) for p in (youtube, tiktok)],
                         [(new_path, "Don't let three years pass", "draft")] * 2)
        self.assertEqual(youtube["sourceUrl"], tiktok["sourceUrl"])
        self.assertEqual((youtube["content"], tiktok["content"]), (tagged(OLD_TITLE, "agents"), TIKTOK_WORDS),
                         "each record keeps its own words")
        self.assertEqual((youtube["scheduledFor"], tiktok["scheduledFor"]),
                         ("2099-01-01T17:00:00.000Z", "2099-01-01T17:10:00.000Z"), "and its own slot")
        self.assertIn(f"{clip_job.PINNED_COMMENT_NOTE}{PINNED}", youtube["notes"])
        self.assertNotIn(clip_job.PINNED_COMMENT_NOTE, tiktok["notes"])
        puts = self.queue.posts_by_method("PUT")
        self.assertEqual([put["body"]["id"] for put in puts], [RECORD, PAIR])
        self.assertTrue(all("content" not in put["body"] for put in puts), "a re-cut never sends a post's words")
        clip = self.clip()
        self.assertEqual((clip["videoPath"], clip["content"], clip["tiktokContent"]),
                         (new_path, tagged(OLD_TITLE, "agents"), TIKTOK_WORDS))
        self.assertEqual(state.record_ids(clip), [RECORD, PAIR])
        self.assertTrue(self.old_path.is_file(), "the video both drafts played stays where it was")
        self.assertTrue(line.startswith(f"Re-cut {RECORD} and {PAIR}: "))
        self.assertIn("Both drafts in the review queue now play the new video and are titled", line)

    def test_one_record_that_is_no_longer_a_draft_stops_the_re_cut_of_both_before_anything_is_rendered(self):
        self.tiktok()["status"] = "scheduled"
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_recut()
        self.assertIn(f"post {PAIR} can't be re-cut: it is scheduled, not a draft", caught.exception.reason)
        self.assertIn("a re-cut changes every record of the clip together", caught.exception.reason)
        self.assertEqual(self.runs, [], "nothing was rendered")
        self.assertEqual([r["method"] for r in self.queue.requests if r["method"] != "GET"], [])
        self.assertEqual([p["videoPath"] for p in self.both()] + [self.clip()["videoPath"]], [str(self.old_path)] * 3)

    def test_a_put_refused_on_the_second_record_puts_the_first_back_so_both_play_the_old_video(self):
        before = json.dumps(self.clip(), sort_keys=True)
        youtube_before = {key: self.post()[key] for key in PUT_BACK}
        self.tiktok()["updatedAt"] = "changed since I looked"
        with mock.patch.object(clip_job, "queue_get",  # copies, as a real read gives: the queue's own posts change on PUT
                               side_effect=lambda cfg: [dict(self.post()), {**self.tiktok(), "updatedAt": "2026-12-13T14:43:10.000Z"}]):
            with self.assertRaises(recut.RenderKept) as caught:
                self.run_recut()
        self.assertIn(f"post {RECORD} already played the re-cut and was put back", caught.exception.reason)
        self.assertEqual([p["videoPath"] for p in self.both()], [str(self.old_path)] * 2, "never out of step")
        self.assertEqual({key: self.post()[key] for key in PUT_BACK}, youtube_before)
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), before, "the ledger is as it was")
        self.assertEqual([put["body"]["id"] for put in self.queue.posts_by_method("PUT")], [RECORD, PAIR, RECORD])
        self.assertTrue((self.media / f"{KEY}.recut1.mp4").is_file(), "the unused render is kept, as its reason says")

    def test_undo_puts_both_drafts_and_the_ledger_back(self):
        ledger_before = json.dumps(self.clip(), sort_keys=True)
        posts_before = [{key: post[key] for key in PUT_BACK} for post in self.both()]
        self.run_recut(title="Don't let three years pass")
        line = recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual(line, f"Put back {RECORD} and {PAIR}: the drafts in the review queue play {self.old_path.name} again.")
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), ledger_before)
        self.assertEqual([{key: post[key] for key in PUT_BACK} for post in self.both()], posts_before)

    def test_a_re_cut_that_reached_only_the_youtube_record_is_finished_by_undo(self):
        """The TikTok PUT's answer is lost and the review queue can't be read back: it is not known what the TikTok draft
        plays, so the ledger keeps the re-cut; --undo then puts back the record that plays it and then the ledger."""
        before = json.dumps(self.clip(), sort_keys=True)
        real_open, real_get, lost = urllib.request.urlopen, clip_job.queue_get, []

        def urlopen(request, *args, **kwargs):
            if getattr(request, "get_method", lambda: "GET")() == "PUT" and json.loads(request.data)["id"] == PAIR:
                lost.append(PAIR)
                raise TimeoutError("timed out")
            return real_open(request, *args, **kwargs)

        def queue_get(cfg):
            if lost:
                raise clip_job.JobError("the review queue couldn't be reached")
            return real_get(cfg)

        with mock.patch.object(urllib.request, "urlopen", side_effect=urlopen), \
                mock.patch.object(clip_job, "queue_get", side_effect=queue_get):
            with self.assertRaises(recut.OutcomeUnknown) as caught:
                self.run_recut()
        self.assertIn("the clip's drafts may not all play the same video now", caught.exception.reason)
        self.assertIn("Run --undo", caught.exception.reason)
        new_path = str(self.media / f"{KEY}.recut1.mp4")
        self.assertEqual([p["videoPath"] for p in self.both()], [new_path, str(self.old_path)])
        self.assertEqual(self.clip()["videoPath"], new_path, "the ledger holds the re-cut for --undo")
        line = recut.undo(self.cfg, KEY, out=self.lines.append)
        self.assertEqual(line, f"Put back {RECORD} and {PAIR}: the drafts in the review queue play {self.old_path.name} "
                               f"again (post {PAIR} already did).")
        self.assertEqual([p["videoPath"] for p in self.both()], [str(self.old_path)] * 2)
        self.assertEqual(json.dumps(self.clip(), sort_keys=True), before)


class EffectsTest(RecutHarness):
    """With sound and emoji on, the hard words are placed again on the new audio and the old picks move with their words."""

    def setUp(self):
        super().setUp()
        self.cfg["effects"] = {**self.cfg["effects"], "enabled": True}
        for patch in (mock.patch.object(clip_job, "clip_covers", return_value={"covers": [], "expected": 0, "found": 0,
                                                                                  "expectedFlagged": 0, "foundFlagged": 0}),):
            patch.start()
            self.addCleanup(patch.stop)

    def words(self, video: Path, tag: str) -> list[dict]:
        old = [("I'm", 0), ("the", 400), ("intern", 800), ("Bro", 3000), ("is", 3400), ("he", 3800), ("making", 4200), ("fun", 4600)]
        new = [("Bro", 9000), ("is", 9400), ("he", 9800), ("making", 10_200), ("fun", 10_600)]
        return [{"word": w, "startMs": s, "endMs": s + 350} for w, s in (old if tag == "old" else new)]

    def test_an_emoji_on_a_kept_word_moves_with_it_and_one_on_a_cut_word_is_dropped(self):
        with state.ledger_update(self.cfg) as ledger:
            ledger["sources"][SID]["clips"][0]["fx"] = {"covers": [], "effects": [], "emoji": [
                {"atMs": 4300, "emoji": "😭"}, {"atMs": 900, "emoji": "😂"}]}
        with mock.patch.object(recut, "whisper_words", side_effect=lambda cfg, sid, video, tag: self.words(video, tag)):
            self.run_recut(pieces=("3-9", "20-28"))
        clip = self.clip()
        self.assertEqual([pop["emoji"] for pop in clip["fx"]["emoji"]], ["😭"])
        self.assertEqual(clip["fx"]["emoji"][0]["atMs"], 10_300, "making: 10.2 s + 0.1 s into the word")
        self.assertIn("1 sound or emoji pick(s) were not carried over", clip["copyNote"])
        self.assertEqual(clip["brand"]["fx"]["emoji"], 1)

    def test_the_old_plan_never_survives_when_nothing_carries(self):
        with state.ledger_update(self.cfg) as ledger:
            ledger["sources"][SID]["clips"][0]["fx"] = {"covers": [], "effects": [], "emoji": [{"atMs": 900, "emoji": "😂"}]}
        with mock.patch.object(recut, "whisper_words", side_effect=lambda cfg, sid, video, tag: self.words(video, tag)):
            self.run_recut()
        self.assertNotIn("fx", self.clip())

    def test_a_flagged_word_that_cannot_be_covered_stops_the_re_cut(self):
        bad = {"covers": [], "expected": 1, "found": 0, "expectedFlagged": 1, "foundFlagged": 0}
        with mock.patch.object(clip_job, "clip_covers", return_value=bad):
            with self.assertRaises(clip_job.JobError) as caught:
                self.run_recut()
        self.assertIn("flagged word", caught.exception.reason)
        self.assertEqual(self.clip()["videoPath"], str(self.old_path))


class CommandLineTest(unittest.TestCase):
    def test_a_failure_prints_one_plain_line_and_says_nothing_changed(self):
        tmp = Path(tempfile.mkdtemp(prefix="shorts-recut-cli-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg, path = make_config(tmp)
        printed: list[str] = []
        with mock.patch("builtins.print", side_effect=lambda *a: printed.append(" ".join(map(str, a)))), \
                mock.patch.object(clip_job, "require_brand_look"), mock.patch.object(clip_job, "require_caption_masking"):
            code = recut.main(["--clip", "nope", "--piece", "1-9", "--config", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(len(printed), 1)
        self.assertIn("Nothing was changed.", printed[0])
        self.assertIn("no short with the key nope", printed[0])

    def test_an_unknown_outcome_does_not_say_nothing_was_changed(self):
        tmp = Path(tempfile.mkdtemp(prefix="shorts-recut-cli-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        _cfg, path = make_config(tmp)
        printed: list[str] = []
        with mock.patch("builtins.print", side_effect=lambda *a: printed.append(" ".join(map(str, a)))), \
                mock.patch.object(recut, "recut", side_effect=recut.OutcomeUnknown("check the draft; run --undo if it still plays the old video")):
            code = recut.main(["--clip", KEY, "--piece", "1-9", "--config", str(path)])
        self.assertEqual(code, 1)
        self.assertEqual(len(printed), 1)
        self.assertNotIn("Nothing was changed", printed[0])
        self.assertIn("--undo", printed[0])


if __name__ == "__main__":
    unittest.main()
