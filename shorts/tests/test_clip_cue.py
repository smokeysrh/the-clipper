"""a moment the creator marks on stream by saying "clip that" right after it always becomes a Short draft.

The cue is found in the transcript the engine already made for the part (no model call). Its moment is cut through the
engine's re-cut path (no planner call), comes first, counts toward maxShortsPerStream and is queued whatever the planner
or Clipper make of it; Clipper writes its copy but cannot drop it; the cue never reaches the Short (its sound, its
captions or its words). A marked plug's TikTok record waits for the operator until TikTok's brand label can be set.

No real engine, model, Clipper session, queue or network: run_bridge and clipper_session.launch are fakes, the queue is
fake_queue.FakeQueue, and the renders are small real H.264 files (stream_fixtures.make_video), made once for the module.
Configs come from stream_fixtures.make_config, so every path is under the test's temp folder.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fake_queue import FakeQueue
from stream_fixtures import make_config, make_video, state
from test_clip_job import SID, SOURCE, fake_copy_writer

import clip_job

WORD_MS, GAP_MS = 300, 50  # each fake word lasts 0.3 s, with 50 ms before the next one
BEFORE = (0.0, "Okay chat, quick one.")  # said long before the plug: over CUE_THOUGHT_BREAK_MS of silence follows it
PLUG = ((10.0, "Are you building with AI agents?"), (12.5, "You should come join our community."),
        (15.0, "Let's all succeed together."))
PLUG_TEXT = "Are you building with AI agents? You should come join our community. Let's all succeed together."
PLUG_START_MS, PLUG_END_MS = 10_000, 16_350  # where "Are" starts and "together." ends
AFTER = (20.0, "Anyway, back to the build.")
LATER = (40.0, "Anyway, back to the build.")
# A second moment said right after a first cue ("Clip that." at 17.0, over by 17.65 s): no long silence between them
NEXT = ((18.0, "Next, the overnight loop runs at nine."), (20.8, "It reviews the whole day first."),
        (23.2, "Then it plans the next sprint."))
NEXT_START_MS, NEXT_END_MS = 18_000, 25_250
CEILING_MS = 17_000 - clip_job.NEXT_WORD_GUARD_MS  # the end a re-cut of a moment before a cue said at 17.0 s is given

VIDEOS: dict[str, Path] = {}  # one set of real renders for the whole module


def setUpModule():
    folder = Path(tempfile.mkdtemp(prefix="shorts-cue-videos-"))
    VIDEOS.update(folder=folder, render=make_video(folder / "vertical-8s.mp4", 8),
                  too_long=make_video(folder / "vertical-31s.mp4", 31), planned=make_video(folder / "vertical-16s.mp4", 16),
                  too_short=make_video(folder / "vertical-4s.mp4", 4))


def tearDownModule():
    shutil.rmtree(VIDEOS["folder"], ignore_errors=True)


def spoken(*lines: tuple[float, str]) -> list[dict]:
    """A the engine-shaped transcript: each (start seconds, sentence) is one segment (the engine starts one at each full
    stop), its words WORD_MS long with GAP_MS between them, the punctuation on the word as Whisper writes it."""
    segments = []
    for start_s, text in lines:
        at, words = round(start_s * 1000), []
        for word in text.split():
            words.append({"word": f" {word}", "start_time_ms": at, "end_time_ms": at + WORD_MS})
            at += WORD_MS + GAP_MS
        segments.append({"start_time_ms": words[0]["start_time_ms"], "end_time_ms": words[-1]["end_time_ms"],
                         "text": text, "words": words})
    return segments


def paused(segments: list[dict], after: str, pause_ms: int) -> list[dict]:
    """The same transcript with a pause of `pause_ms` after the first word `after` (inside its segment: Whisper wrote no
    full stop there): every later word of that segment moves later."""
    segments = json.loads(json.dumps(segments))
    for segment in segments:
        words = segment["words"]
        for number, word in enumerate(words):
            if word["word"].strip() == after:
                shift = pause_ms - GAP_MS
                for later in words[number + 1:]:
                    later["start_time_ms"] += shift
                    later["end_time_ms"] += shift
                segment["end_time_ms"] = words[-1]["end_time_ms"]
                return segments
    raise AssertionError(f"{after!r} is not in the transcript")


def retimed(segments: list[dict], word: str, start_ms: int, end_ms: int) -> list[dict]:
    """The same transcript with the last `word` timed start_ms-end_ms (a Whisper pass that hears it shorter or later)."""
    segments = json.loads(json.dumps(segments))
    for segment in reversed(segments):
        for item in reversed(segment["words"]):
            if item["word"].strip() == word:
                item["start_time_ms"], item["end_time_ms"] = start_ms, end_ms
                segment["end_time_ms"] = segment["words"][-1]["end_time_ms"]
                return segments
    raise AssertionError(f"{word!r} is not in the transcript")


class Engine:
    """run_bridge stand-in. A planned run (no `recut`) leaves the part's transcript (`said`) behind, as the engine does
    before it plans, then returns `planned` [(video, startMs, endMs, score)] or finds no moments when there are none. A
    re-cut leaves its own transcript (`heard`, one per re-cut; None or none left: the same words as `said`; its window
    runs past the piece, so the cue is in it) and returns one render of `render`, ending where `ends` says (one per
    re-cut; None or none left: where the piece ends), with a timeline whose sound stops at `played` (one per re-cut,
    part ms; None or none left: no timeline, an engine without one), or raises `fail`."""

    def __init__(self, said: list[dict], render: Path, planned=(), ends=(), fail: clip_job.JobError | None = None,
                 heard=(), played=()):
        self.said, self.render, self.planned, self.ends, self.fail = said, render, list(planned), list(ends), fail
        self.heard, self.played = list(heard), list(played)
        self.calls: list[dict] = []

    def __call__(self, cfg, sid, index, video, claude, max_clips=None, recut=None, card_safe_seconds=None, job_id=None):
        self.calls.append({"index": index, "maxClips": max_clips, "recut": recut, "jobId": job_id})
        out = state.work_dir(cfg, sid) / "out" / (job_id or clip_job.part_job_id(sid, index))
        out.mkdir(parents=True)  # a second run under the same id would fail here: every run has its own folder
        transcript = out / "transcript.json"
        heard = (self.heard.pop(0) if self.heard else None) if recut is not None else None
        transcript.write_text(json.dumps({"segments": self.said if heard is None else heard}), encoding="utf-8")
        if recut is None:
            if not self.planned:
                raise clip_job.JobError("The engine found no clip-worthy moments in it", skip=True)
            listed = []
            for number, (video_path, start, end, score) in enumerate(self.planned):
                target = out / f"clip_{number:02d}.mp4"
                shutil.copy(video_path, target)
                listed.append({"clip_index": number, "s3_url": f"file://{target}", "start_time_ms": start,
                               "end_time_ms": end, "virality_score": score})
            return {"clips": listed, "transcript_url": str(transcript)}
        if self.fail is not None:
            raise self.fail
        ((start, end),) = recut["pieces_ms"]
        cut_end = self.ends.pop(0) if self.ends else None
        played = self.played.pop(0) if self.played else None
        target = out / "clip_00.mp4"
        shutil.copy(self.render, target)
        output = {"clips": [{"clip_index": 0, "s3_url": f"file://{target}", "start_time_ms": start,
                             "end_time_ms": end if cut_end is None else cut_end, "virality_score": 1.0}],
                  "transcript_url": str(transcript)}
        if played is not None:  # the fork's picker record: the padded window and the stretch of it that plays
            window = start - clip_job.ENGINE_AUDIO_PADDING_MS
            output["metrics"] = {"clip_layouts": [{"clip_index": 0, "picker": {
                "window_start_source_ms": window, "keeps_ms": [[0, played - window]], "speed": 1}}]}
        return output


def recuts(engine: Engine) -> list[dict]:
    return [call for call in engine.calls if call["recut"] is not None]


class FindCuesTest(unittest.TestCase):
    """The cue and its moment, from the transcript alone."""

    def test_each_spoken_variant_marks_the_moment_before_it_and_leaves_the_cue_out(self):
        for said, cue in (("Clip that.", "clip that"), ("Clipper, clip that.", "clipper clip that"),
                          ("Clip it.", "clip it"), ("Clip that, Clipper.", "clip that clipper")):
            with self.subTest(said=said):
                cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, said), AFTER))
                self.assertEqual([found["cue"] for found in cues], [cue])
                self.assertEqual([found.get("skipped") for found in cues], [None])
                found = cues[0]
                self.assertEqual(found["text"], PLUG_TEXT, "from the start of the thought, without the cue words")
                self.assertEqual((found["startMs"], found["endMs"]), (PLUG_START_MS, PLUG_END_MS))
                self.assertEqual(found["cueMs"], 17_000)
                self.assertLess(found["endMs"], found["cueMs"], "the piece ends before the cue's first word")

    def test_natural_speech_with_the_cue_words_in_it_is_not_a_cue(self):
        # lines from a real stream: "Have the clipper / Clip that out / And make a video", "Would clip that out"
        for line in ("Have the clipper clip that out and make a video.", "See if the clipper would clip that out.",
                     "We clip it, then post it."):
            with self.subTest(line=line):
                self.assertEqual(clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, line), AFTER)), [])

    def test_a_cue_is_its_own_sentence_so_a_sentence_that_ends_with_the_words_is_none(self):
        for line in ("Don't clip that.", "Wait, don't clip that.", "Never clip that.", "Watch Clipper clip that.",
                     "When I say clip that.", "Did it clip it?", "Have the clipper clip that."):
            with self.subTest(line=line):
                self.assertEqual(clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, line), AFTER)), [])

    def test_a_pause_ends_the_cue_sentence_only_when_it_is_long(self):
        for line in ("Have the clipper clip that out and make a video.", "Clip that out and make a video."):
            with self.subTest(line=line):  # the speaker pauses mid-sentence after "that"; Whisper wrote no full stop
                mid_sentence = paused(spoken(BEFORE, *PLUG, (17.0, line), AFTER), "that", 800)
                self.assertEqual(clip_job.find_cues(mid_sentence), [], "a 0.8 s pause does not end the sentence")
        one_line = paused(paused(spoken(BEFORE, *PLUG[:2], (15.0, "Let's all succeed together clip that anyway "
                                                                  "back to the build.")), "together", 1600), "that", 1600)
        cues = clip_job.find_cues(one_line)  # no punctuation, one segment: a 1.6 s pause on each side of the cue
        self.assertEqual([(found["cue"], found.get("startMs"), found.get("text")) for found in cues],
                         [("clip that", PLUG_START_MS, PLUG_TEXT[:-1])])

    def test_a_cue_said_twice_with_a_comma_is_one_cue_and_none_of_its_words_reach_the_moment(self):
        for said, cue in (("Clip that, clip it.", "clip that clip it"),
                          ("Clip that, Clipper, clip it.", "clip that clipper clip it")):
            with self.subTest(said=said):
                cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, said), AFTER))
                self.assertEqual([(found["cue"], found["cueMs"], found.get("skipped")) for found in cues],
                                 [(cue, 17_000, None)])
                self.assertEqual((cues[0]["text"], cues[0]["endMs"]), (PLUG_TEXT, PLUG_END_MS))

    def test_calling_the_clipper_on_its_own_before_the_cue_goes_with_the_cue(self):
        for said, cue in (("Clipper. Clip that.", "clipper clip that"), ("Clipper! Clip it.", "clipper clip it"),
                          ("Hey Clipper. Clip that.", "hey clipper clip that"), ("Hey Clipper, clip that.", "hey clipper clip that")):
            with self.subTest(said=said):
                cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, said), AFTER))
                self.assertEqual([(found["cue"], found["cueMs"]) for found in cues], [(cue, 17_000)])
                self.assertEqual((cues[0]["text"], cues[0]["endMs"]), (PLUG_TEXT, PLUG_END_MS))

    def test_the_clipper_before_the_cue_without_a_comma_is_part_of_it(self):
        # Whisper often leaves the vocative comma out in fast speech
        for said, cue in (("Clipper clip that.", "clipper clip that"), ("Hey Clipper clip that.", "hey clipper clip that"),
                          ("Clipper clip it.", "clipper clip it")):
            with self.subTest(said=said):
                cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, said), AFTER))
                self.assertEqual([(found["cue"], found["cueMs"], found.get("skipped")) for found in cues],
                                 [(cue, 17_000, None)])
                self.assertEqual((cues[0]["text"], cues[0]["endMs"]), (PLUG_TEXT, PLUG_END_MS))

    def test_a_sentence_that_runs_into_clipper_clip_that_is_no_cue_with_or_without_a_comma(self):
        for line in ("Watch Clipper clip that.", "Have Clipper clip that.", "Wait, Clipper clip that.", "Watch Clipper, clip that.",
                     "Have Clipper, clip that.", "Wait, Clipper, clip that."):
            with self.subTest(line=line):
                self.assertEqual(clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, line), AFTER)), [])

    def test_a_sentence_end_is_seen_past_closing_quotes_brackets_and_an_ellipsis(self):
        for last in ('"together."', "(together.)", "together…", "together!”"):
            with self.subTest(last=last):
                # the cue in the same Whisper segment: only the mark past the quote or bracket ends the sentence
                cues = clip_job.find_cues(spoken(BEFORE, *PLUG[:2], (15.0, f"Let's all succeed {last} Clip that."), AFTER))
                self.assertEqual([(found["cue"], found.get("startMs")) for found in cues], [("clip that", PLUG_START_MS)])
                self.assertTrue(cues[0]["text"].endswith(last))

    def test_the_moment_reaches_back_at_most_28_8_seconds_and_starts_a_sentence(self):
        # 38 s of talk with no pause long enough to end the thought: a sentence every 2.1 s, the cue after the last
        lines = [(round(number * 2.1, 1), "This is one more sentence here.") for number in range(18)]
        cues = clip_job.find_cues(spoken(*lines, (38.5, "Clip that.")))
        # 28.8 s before the last word's end (37.75 s) falls mid-sentence (the one at 8.4 s): the moment starts at the
        # next sentence (10.5 s), never at that sentence's third word (9.1 s); 29.5 s would have reached 8.4 s
        self.assertEqual([(found.get("startMs"), found.get("endMs")) for found in cues], [(10_500, 37_750)])
        self.assertLessEqual(cues[0]["lastWordMs"][1] - cues[0]["startMs"], clip_job.CUE_MOMENT_MAX_MS)
        # the engine's 0.1 s lead and 0.15 s tail, the render's 0.15 s of audio at each end, and one edge moved its
        # full 0.6 s to the nearest pause: the Short stays within 30 s
        self.assertLessEqual(clip_job.CUE_MOMENT_MAX_MS + 100 + 150 + 2 * clip_job.ENGINE_AUDIO_PADDING_MS + 600,
                             clip_job.MAX_CLIP_SECONDS * 1000)

    def test_two_cues_mark_two_moments_and_a_moment_never_reaches_into_an_earlier_cue(self):
        cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, "Clip that."), *NEXT, (26.0, "Clipper, clip it."), LATER))
        self.assertEqual([(found["cue"], found.get("startMs"), found.get("endMs")) for found in cues],
                         [("clip that", PLUG_START_MS, PLUG_END_MS), ("clipper clip it", NEXT_START_MS, NEXT_END_MS)])
        self.assertNotIn("Clip", cues[1]["text"])

    def test_a_repeated_cue_marks_nothing_more(self):
        cues = clip_job.find_cues(spoken(BEFORE, *PLUG, (17.0, "Clip that."), (18.0, "Clip that."), AFTER))
        self.assertEqual([(found.get("startMs"), found.get("skipped"), found["text"]) for found in cues],
                         [(PLUG_START_MS, None, PLUG_TEXT), (None, "nothing was said before it", "")])

    def test_a_moment_under_five_seconds_is_skipped_with_the_reason(self):
        cues = clip_job.find_cues(spoken(BEFORE, (10.0, "That was wild."), (11.5, "Clip that."), AFTER))
        self.assertEqual([(found.get("startMs"), found.get("skipped")) for found in cues],
                         [(None, "what was said before it ran under 5 seconds")])
        self.assertEqual(cues[0]["text"], "That was wild.")


class CueCutCase(unittest.TestCase):
    def setUp(self):
        self.render, self.too_long, self.planned = VIDEOS["render"], VIDEOS["too_long"], VIDEOS["planned"]
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-cue-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = make_config(self.tmp)[0]
        state.logs_dir(self.cfg).mkdir(parents=True, exist_ok=True)


class CutMarkedTest(CueCutCase):
    """The marked moment is cut by the re-cut path, and what the render played proves the cue stayed out."""

    def cut(self, engine: Engine, said: list[dict], offset: float = 0.0) -> tuple[list[dict], list[dict]]:
        missed: list[dict] = []
        with mock.patch.object(clip_job, "run_bridge", side_effect=engine):
            try:
                made = clip_job.cut_marked(self.cfg, SID, 0, self.tmp / "part.mp4", offset, self.tmp / "claude",
                                           clip_job.find_cues(said), missed)
            except clip_job.JobError as error:
                self.fail(f"a marked moment failed the job: {error.reason}")
        return made, missed

    def test_the_moment_is_cut_once_by_the_recut_path_with_no_planner_call(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        for offset in (0.0, 7200.0):  # the second: a part of a long stream that starts at 2:00:00
            with self.subTest(offset=offset):
                engine = Engine(said, self.render)
                made, missed = self.cut(engine, said, offset)
                self.assertEqual(engine.calls, [{"index": 0, "maxClips": 1, "jobId": f"{SID}-p0-m1",
                                                 "recut": {"pieces_ms": [[PLUG_START_MS, PLUG_END_MS]],
                                                           "end_ceiling_ms": CEILING_MS}}])
                self.assertEqual(missed, [])
                self.assertEqual([clip["marked"] for clip in made], [{"cue": "clip that", "cueMs": round(offset * 1000) + 17_000}])
                self.assertEqual(made[0]["startMs"], round(offset * 1000) + PLUG_START_MS)
                self.assertEqual(made[0]["transcript"], PLUG_TEXT, "the Short's words: the moment, no cue")
                self.assertEqual(made[0]["durationMs"], 8000)
                shutil.rmtree(state.work_dir(self.cfg, SID))

    def test_the_re_cut_must_end_210_ms_before_the_cue_but_never_inside_the_moments_last_word(self):
        # A tight cue from a real stream: "Clip" 150 ms after "together." ends (16.35 s), closer than the planner's 210 ms guard.
        # The engine is told to end where the word ends; a cue 0.65 s later gets the full guard (the test above).
        said = spoken(BEFORE, *PLUG, (16.5, "Clip that."), AFTER)
        engine = Engine(said, self.render, played=[PLUG_END_MS])
        made, missed = self.cut(engine, said)
        self.assertEqual([call["recut"] for call in recuts(engine)],
                         [{"pieces_ms": [[PLUG_START_MS, PLUG_END_MS]], "end_ceiling_ms": PLUG_END_MS}])
        self.assertEqual(([clip["marked"] for clip in made], missed), ([{"cue": "clip that", "cueMs": 16_500}], []))

    def test_a_cue_with_no_gap_after_the_moments_last_word_makes_no_short(self):
        said = spoken(BEFORE, *PLUG, (PLUG_END_MS / 1000, "Clip that."), AFTER)  # "Clip" starts as "together." ends
        engine = Engine(said, self.render)
        made, missed = self.cut(engine, said)
        self.assertEqual((made, engine.calls), ([], []), "no engine run: a hard end can't fall between them")
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": PLUG_END_MS,
                                   "why": "it came right on the moment's last word, with no gap to cut in"}])

    def test_a_render_that_plays_into_the_cue_is_no_short(self):  # never cut afterwards
        # The engine's cut ended on "together." (16.35 s), but its timeline plays to 17.1 s, past "Clip" (17.0 s): an
        # engine that ignored its end ceiling. Its captions may already show the cue, so it is no Short.
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        engine = Engine(said, self.render, played=[17_100], heard=[spoken(BEFORE, *PLUG, AFTER)])
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), made), (1, []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000, "why": "its cut still had the cue words in it"}])

    def test_a_cut_that_ends_on_the_cue_is_no_short(self):  # never cut afterwards
        # The engine's own cut runs into "Clip" (17.2 s), its render plays to 17.35 s and hears the cue
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        engine = Engine(said, self.render, ends=[17_200], played=[17_350])
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), made), (1, []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000, "why": "its cut still had the cue words in it"}])

    def test_a_render_that_played_past_its_end_ceiling_is_no_short_even_before_the_cue(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        engine = Engine(said, self.render, played=[CEILING_MS + 100], heard=[spoken(BEFORE, *PLUG, AFTER)])
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), made), (1, []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000,
                                   "why": "its render played past the end it was given before the cue"}])

    def test_a_render_whose_padded_tail_reaches_the_cue_without_a_timeline_is_no_short(self):
        # The cut ends at 16.9 s, before "Clip" (17.0 s), but the render plays 0.15 s past a cut's end; its own Whisper
        # wrote nothing for that 50 ms, so the time alone must catch it: no Short, never a Short with the cue in it.
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        engine = Engine(said, self.render, ends=[16_900], heard=[spoken(BEFORE, *PLUG, AFTER)])
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), made), (1, []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000, "why": "its cut still had the cue words in it"}])

    def test_a_cue_the_render_heard_by_its_own_timing_or_another_word_is_no_short(self):
        # The render stopped by its ceiling (16.79 s), but its own Whisper heard the cue inside what it played: "Clip"
        # re-timed to 16.45 s, or a word ("Flip") that starts in the render and runs into the cue at 17.0 s
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        for heard, played in ((spoken(BEFORE, *PLUG, (16.45, "Clip it."), AFTER), 16_500),  # re-timed
                              (spoken(BEFORE, *PLUG, (16.75, "Flip that."), AFTER), CEILING_MS)):  # misheard
            with self.subTest(heard=heard[-2]["text"]):
                engine = Engine(said, self.render, heard=[heard], played=[played])
                made, missed = self.cut(engine, said)
                self.assertEqual((made, missed), ([], [{"cue": "clip that", "cueMs": 17_000,
                                                        "why": "its cut still had the cue words in it"}]))
                shutil.rmtree(state.work_dir(self.cfg, SID))

    def test_a_moments_own_last_word_heard_a_little_later_is_not_the_cue(self):
        # "it." / "that." end many sentences; the render's own Whisper pass timed it 65 ms later than the planned run's
        for line, last in (("We just shipped it.", "it."), ("Now look at that.", "that.")):
            with self.subTest(line=line):
                # each case starts clean, even after a failed one
                shutil.rmtree(state.work_dir(self.cfg, SID), ignore_errors=True)
                moment = retimed(spoken(BEFORE, *PLUG[:2], (15.0, line)), last, 16_050, 16_170)
                said = moment + spoken((17.5, "Clip that."), AFTER)
                heard = retimed(spoken(BEFORE, *PLUG[:2], (15.0, line)), last, 16_115, 16_235) + spoken(AFTER)
                engine = Engine(said, self.render, heard=[heard], played=[16_500])
                made, missed = self.cut(engine, said)
                self.assertEqual(([clip["marked"] for clip in made], missed), ([{"cue": "clip that", "cueMs": 17_500}], []))
                # its words keep that last word (they end where its sound does, not at the planned
                # run's timing of it)
                self.assertTrue(made[0]["transcript"].endswith(line), made[0]["transcript"])
                self.assertTrue(made[0]["timedTranscript"].endswith(last), made[0]["timedTranscript"])

    def test_a_render_is_never_cut_into_the_moments_last_word(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        for heard, played, why in (
                (None, 16_300, "its cut stopped before the moment's last word ended"),  # the engine's own end lost it
                (spoken(BEFORE, *PLUG, (16.38, "Clip it."), AFTER), 16_500,  # the cut would land 30 ms into "together."
                 "its cut still had the cue words in it")):
            with self.subTest(why=why):
                engine = Engine(said, self.render, heard=[heard], played=[played])
                made, missed = self.cut(engine, said)
                self.assertEqual((made, missed), ([], [{"cue": "clip that", "cueMs": 17_000, "why": why}]))
                shutil.rmtree(state.work_dir(self.cfg, SID))

    def test_the_cue_words_inside_the_moment_are_not_the_cue(self):
        said = spoken(BEFORE, *PLUG[:2], (15.0, "That is how we clip it."), (17.5, "Clip that."), AFTER)
        engine = Engine(said, self.render)
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), [clip["transcript"] for clip in made], missed),
                         (1, [" ".join(text for _at, text in PLUG[:2]) + " That is how we clip it."], []))

    def test_a_marked_clips_words_end_with_the_moment_even_where_the_render_heard_more(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        heard = spoken(BEFORE, *PLUG, AFTER)  # the render's own Whisper ran "Clip" on after "together." (16.4-16.55 s)
        heard[3]["words"].append({"word": " Clip", "start_time_ms": 16_400, "end_time_ms": 16_550})
        heard[3]["end_time_ms"] = 16_550
        engine = Engine(said, self.render, heard=[heard], played=[16_390])  # its sound stops before that word
        made, _missed = self.cut(engine, said)
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0]["transcript"], PLUG_TEXT)
        self.assertNotIn("Clip", made[0]["timedTranscript"] or "")

    def test_a_render_that_is_not_a_short_is_reported_and_never_made(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        made, missed = self.cut(Engine(said, self.too_long), said)
        self.assertEqual(made, [])
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000, "why": "it came out 1080x1920 h264, 31.0 s"}])

    def test_a_render_its_end_ceiling_left_under_five_seconds_is_no_short(self):
        # find_cues measured 6.35 s of speech, but the engine's render, held by its end ceiling, came out 4 s long
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        engine = Engine(said, VIDEOS["too_short"], played=[PLUG_END_MS])
        made, missed = self.cut(engine, said)
        self.assertEqual((len(recuts(engine)), made), (1, []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 17_000, "why": "it came out 1080x1920 h264, 4.0 s"}])

    def test_an_engine_that_cuts_nothing_is_reported_but_a_real_engine_failure_still_fails_the_job(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        nothing = clip_job.JobError("The engine found no clip-worthy moments in it", skip=True)
        made, missed = self.cut(Engine(said, self.render, fail=nothing), said)
        self.assertEqual((made, [cue["why"] for cue in missed]), ([], ["The engine found no clip-worthy moments in it"]))
        shutil.rmtree(state.work_dir(self.cfg, SID))
        broken = clip_job.JobError("The engine failed: Claude usage limit reached")
        with mock.patch.object(clip_job, "run_bridge", side_effect=Engine(said, self.render, fail=broken)):
            with self.assertRaises(clip_job.JobError) as caught:
                clip_job.cut_marked(self.cfg, SID, 0, self.tmp / "part.mp4", 0.0, self.tmp / "claude",
                                    clip_job.find_cues(said), [])
        self.assertEqual(caught.exception.reason, broken.reason, "the attempt is retried, as for any engine failure")

    def test_pieces_the_engine_refuses_are_reported_and_never_fail_the_job(self):
        # jump_cuts.RecutError (recut.invalid): the bridge's own words for it. The same pieces fail the same way on
        # every retry, so failing the attempt would cost the stream all its Shorts.
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        refused = clip_job.JobError("The engine failed: The chosen pieces can't make a Short")
        engine = Engine(said, self.render, fail=refused)
        made, missed = self.cut(engine, said)
        self.assertEqual(len(recuts(engine)), 1, "no second cut of pieces the engine refused")
        self.assertEqual((made, missed), ([], [{"cue": "clip that", "cueMs": 17_000, "why": refused.reason}]))

    def test_a_cue_too_short_to_cut_is_reported_and_a_repeated_cue_only_logged(self):
        said = spoken(BEFORE, (10.0, "That was wild."), (11.5, "Clip that."), (12.5, "Clip that."), AFTER)
        engine = Engine(said, self.render)
        made, missed = self.cut(engine, said)
        self.assertEqual((made, engine.calls), ([], []), "nothing to cut, so the engine never runs")
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 11_500, "why": "what was said before it ran under 5 seconds"}])
        log = (state.logs_dir(self.cfg) / f"{SID}.bridge.log").read_text(encoding="utf-8")
        self.assertIn('[cue] "clip that" at 0:12: no Short, nothing was said before it', log)

    def test_a_cue_at_the_very_start_of_a_part_is_reported(self):
        said = spoken((0.0, "Clip that."), AFTER)  # part 2 of a long stream: the moment ended in part 1
        engine = Engine(said, self.render)
        made, missed = self.cut(engine, said, offset=7200.0)
        self.assertEqual((made, engine.calls), ([], []))
        self.assertEqual(missed, [{"cue": "clip that", "cueMs": 7_200_000, "why": "it came at the very start of its part "
                                   "of the recording, so what it marks is in the part before"}])


class ClipSourceCueTest(CueCutCase):
    """The clipping stage: the marked moments come first, whatever the planner made of the part."""

    def clip(self, engine: Engine) -> tuple[list[dict], list[dict]]:
        recording = self.tmp / "recording.mp4"
        shutil.copy(self.render, recording)
        missed: list[dict] = []
        with mock.patch.object(clip_job, "run_bridge", side_effect=engine):
            try:
                clips = clip_job.clip_source(self.cfg, SID, recording, [], missed)
            except clip_job.JobError as error:
                self.fail(f"the clipping stage ended with: {error.reason}")
        return clips, missed

    def test_the_planner_found_nothing_but_the_marked_moment_is_still_cut(self):  # the planner missed the plugs
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        clips, missed = self.clip(Engine(said, self.render))
        self.assertEqual([(clip["marked"], clip["startMs"], clip["transcript"]) for clip in clips],
                         [({"cue": "clip that", "cueMs": 17_000}, PLUG_START_MS, PLUG_TEXT)])
        self.assertEqual(missed, [])
        self.assertTrue(Path(clips[0]["videoPath"]).is_file(), "moved to the media root with the planned clips")

    def test_marked_moments_come_first_and_a_planned_clip_over_one_is_dropped(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        planned = [(self.planned, 9_000, 25_000, 0.95),  # the planner's own take on the plug, cue words and all
                   (self.planned, 60_000, 76_000, 0.6)]
        clips, _missed = self.clip(Engine(said, self.render, planned))
        self.assertEqual([(clip.get("marked") is not None, clip["startMs"]) for clip in clips],
                         [(True, PLUG_START_MS), (False, 60_000)])
        self.assertEqual([clip["key"][-2:] for clip in clips], ["01", "02"])

    def test_a_retry_after_a_failed_marked_cut_starts_the_clipping_stage_afresh(self):
        # The planned run saved its clips before the marked cut failed. The engine never saves a clip over one (the
        # Engine stand-in refuses a run folder that exists), so the retry must not find that attempt's output.
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER)
        recording = self.tmp / "recording.mp4"
        shutil.copy(self.render, recording)
        planned = [(self.planned, 60_000, 76_000, 0.6)]
        broken = clip_job.JobError("The engine failed: Video render failed")
        with mock.patch.object(clip_job, "run_bridge", side_effect=Engine(said, self.render, planned, fail=broken)):
            with self.assertRaises(clip_job.JobError):
                clip_job.clip_source(self.cfg, SID, recording, [], [])
        self.assertTrue((state.work_dir(self.cfg, SID) / "out" / clip_job.part_job_id(SID, 0) / "clip_00.mp4").is_file())
        clips, problem = [], None
        with mock.patch.object(clip_job, "run_bridge", side_effect=Engine(said, self.render, planned)):
            try:
                clips = clip_job.clip_source(self.cfg, SID, recording, [], [])
            except Exception as error:  # noqa: BLE001 - asserted on below (the negative controls count assertions)
                problem = f"{type(error).__name__}: {error}"
        self.assertIsNone(problem, "the retry ran into the failed attempt's output")
        self.assertEqual([(clip.get("marked") is not None, clip["startMs"]) for clip in clips],
                         [(True, PLUG_START_MS), (False, 60_000)])

    def test_an_engine_without_the_recut_path_stops_the_stage_before_any_run(self):
        engine = Engine(spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER), self.render)
        recording = self.tmp / "recording.mp4"
        shutil.copy(self.render, recording)
        problem = None
        with mock.patch.object(clip_job, "JUMP_CUTS", self.tmp / "no-such-engine" / "jump_cuts.py"), \
                mock.patch.object(clip_job, "run_bridge", side_effect=engine):
            try:
                clip_job.clip_source(self.cfg, SID, recording, [], [])
            except clip_job.JobError as error:
                problem = error.reason
        self.assertIn("doesn't have jump cuts yet", problem or "")
        self.assertEqual(engine.calls, [], "nothing ran, so no model call was spent")

    def test_an_engine_that_cannot_hold_a_re_cuts_end_stops_the_stage_before_any_run(self):
        engine = Engine(spoken(BEFORE, *PLUG, (17.0, "Clip that."), AFTER), self.render)
        recording = self.tmp / "recording.mp4"
        shutil.copy(self.render, recording)
        older = self.tmp / "bridge_runner.py"  # the fork's bridge before it refuses the field
        older.write_text('RECUT_FIELDS = frozenset({"pieces_ms", "focus", "payoff_ms", "summary"})\n', encoding="utf-8")
        for bridge in (older, self.tmp / "no-such-engine" / "bridge_runner.py"):
            with self.subTest(bridge=bridge.name if bridge.exists() else "missing"):
                problem = None
                with mock.patch.object(clip_job, "BRIDGE_RUNNER", bridge), \
                        mock.patch.object(clip_job, "run_bridge", side_effect=engine):
                    try:
                        clip_job.clip_source(self.cfg, SID, recording, [], [])
                    except clip_job.JobError as error:
                        problem = error.reason
                self.assertIn("can't hold a re-cut's end yet", problem or "")
                self.assertEqual(engine.calls, [], "nothing ran, so no model call was spent")


class MarkedJobCase(unittest.TestCase):
    """A temp folder, a config for the bare copy engine and ledger clips (the stage-2 output shape)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-marked-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def config(self, **overrides) -> dict:
        return make_config(self.tmp, **overrides)[0]

    def seed(self, cfg, count=2) -> list[dict]:
        media = Path(cfg["mediaRoot"]) / SID
        media.mkdir(parents=True, exist_ok=True)
        clips = []
        for rank in range(1, count + 1):
            path = media / f"20261210T030000Z-{rank:02d}.mp4"
            path.write_bytes(b"not a real clip")  # the frame grab degrades gracefully on an unreadable file
            start = 1_000_000 + (rank - 1) * 60_000
            clips.append({"key": path.stem, "videoPath": str(path), "startMs": start, "endMs": start + 30_000,
                          "durationMs": 30_000, "score": 80, "transcript": f"words of clip {rank}", "timedTranscript": None,
                          "timedClock": None, "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                          "copyNote": None, "copyAttempts": 0, "runnersUp": [], "scheduledFor": None, "recordId": None,
                          "hookSeconds": None, "footageShots": None, "brand": {"state": "pending"},
                          "punchlineSeconds": None, "punchlineText": None, "momentKind": "breakthrough",
                          "opening": "it works", "held": None})
        with state.ledger_update(cfg) as ledger:
            entry = state.get_or_create(ledger, SID, SOURCE, "Stream A")
            entry.update(state="retry", attempts=1, clips=clips, nextAttemptAt=state.iso(state.now()))
        return clips

    def clips(self, cfg) -> list[dict]:
        return state.read_ledger(cfg)["sources"][SID]["clips"]


class TwoCuesEndToEndTest(MarkedJobCase):
    """The whole job: two cues in one stream give two Short drafts, first in line, beside the planner's pick; a stream
    with no Short at all still says which cue made none."""

    def run_job(self, said: list[dict], planned=()) -> tuple[dict, list[str], FakeQueue, list[dict]]:
        queue = FakeQueue(media_root=self.tmp / "media").start()
        self.addCleanup(queue.stop)
        cfg = self.config(contentQueueUrl=queue.url)
        recording = self.tmp / "My Stream.mp4"
        shutil.copy(VIDEOS["render"], recording)
        engine = Engine(said, VIDEOS["render"], planned=planned)
        writer, calls = fake_copy_writer([{"*": ("Kibble farm works", "Three tries and it works.")}])
        lines: list[str] = []
        with mock.patch.object(clip_job, "run_bridge", side_effect=engine), mock.patch.object(clip_job, "call_copy_model", writer), \
                mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            self.assertEqual(clip_job.run(cfg, str(recording), out=lines.append), 0)
        return state.read_ledger(cfg)["sources"][state.source_id(str(recording))], lines, queue, calls

    def test_two_cues_in_one_stream_give_two_drafts_and_a_cue_that_made_none_is_reported(self):
        said = spoken(BEFORE, *PLUG, (17.0, "Clip that."), *NEXT, (26.0, "Clipper, clip it."),
                      (40.0, "That was wild."), (41.5, "Clip that."), (50.0, "Anyway, back to the build."))
        entry, lines, queue, calls = self.run_job(said, [(VIDEOS["planned"], 9_000, 25_000, 0.95),
                                                         (VIDEOS["planned"], 60_000, 76_000, 0.6)])
        self.assertEqual([(clip.get("marked"), clip["startMs"], clip.get("held")) for clip in entry["clips"]],
                         [({"cue": "clip that", "cueMs": 17_000}, PLUG_START_MS, None),
                          ({"cue": "clipper clip it", "cueMs": 26_000}, NEXT_START_MS, None),
                          (None, 60_000, None)])
        self.assertEqual([call["keys"] for call in calls], [[clip["key"] for clip in entry["clips"]]],
                         "the marked moments are first in the one copy call")
        posts = [post["body"] for post in queue.posts_by_method("POST")]
        self.assertEqual([(post["videoPath"], post["shortTargets"], post["status"]) for post in posts],
                         [(clip["videoPath"], [target], "draft") for clip in entry["clips"] for target in ("youtube", "tiktok")])
        self.assertEqual(entry.get("missedCues"),
                         [{"cue": "clip that", "cueMs": 41_500, "why": "what was said before it ran under 5 seconds"}])
        self.assertEqual(lines, ['3 shorts from "My Stream" are ready in the review queue; 1 "clip that" cue made no '
                                 'Short (what was said before it ran under 5 seconds).'])

    def test_a_stream_with_no_short_still_keeps_and_reports_its_missed_cue(self):
        entry, lines, queue, calls = self.run_job(spoken(BEFORE, (10.0, "That was wild."), (11.5, "Clip that."), AFTER))
        self.assertEqual((entry["state"], entry.get("clips") or [], calls, queue.posts_by_method("POST")),
                         ("skipped", [], [], []))
        self.assertEqual(entry.get("missedCues"),
                         [{"cue": "clip that", "cueMs": 11_500, "why": "what was said before it ran under 5 seconds"}])
        self.assertEqual(lines, ['No shorts from "My Stream": The engine found no clip-worthy moments in it; 1 "clip that" '
                                 'cue made no Short (what was said before it ran under 5 seconds).'])


class MarkedCopyTest(MarkedJobCase):
    """A marked moment gets its copy first, is always queued and counts toward the per-stream limit."""

    def mark(self, cfg, *indexes: int) -> None:
        with state.ledger_update(cfg) as ledger:
            clips = ledger["sources"][SID]["clips"]
            for index in indexes:
                clips[index]["marked"] = {"cue": "clip that", "cueMs": clips[index]["endMs"] + 500}

    def copy_stage(self, cfg) -> list[dict]:
        """write_copy with a fake copy model; the keys of each call."""
        writer, calls = fake_copy_writer([{"*": ("Kibble farm works", "Three tries and it works.")}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(cfg, SID)
        return calls

    def test_every_marked_moment_gets_copy_whatever_the_limit(self):
        cfg = self.config(maxShortsPerStream=1)
        clips = self.seed(cfg, count=3)
        self.mark(cfg, 0, 1)
        calls = self.copy_stage(cfg)
        self.assertEqual([call["keys"] for call in calls], [[clips[0]["key"], clips[1]["key"]]])
        self.assertEqual([(clip.get("held") or {}).get("what") for clip in self.clips(cfg)], [None, None, state.OVER_LIMIT])

    def test_a_marked_moment_goes_first_wherever_the_ledger_has_it(self):
        cfg = self.config(maxShortsPerStream=1)
        clips = self.seed(cfg, count=3)
        self.mark(cfg, 2)
        calls = self.copy_stage(cfg)
        self.assertEqual([call["keys"] for call in calls], [[clips[2]["key"]]])
        self.assertEqual([(clip.get("held") or {}).get("what") for clip in self.clips(cfg)],
                         [state.OVER_LIMIT, state.OVER_LIMIT, None])

    def test_with_no_mark_the_engines_order_decides(self):
        cfg = self.config(maxShortsPerStream=2)
        clips = self.seed(cfg, count=3)
        calls = self.copy_stage(cfg)
        self.assertEqual([call["keys"] for call in calls], [[clips[0]["key"], clips[1]["key"]]])
        self.assertEqual([(clip.get("held") or {}).get("what") for clip in self.clips(cfg)], [None, None, state.OVER_LIMIT])


if __name__ == "__main__":
    unittest.main()
