"""A re-cut's end ceiling.

A streamer marks a moment on stream by saying "clip that" right after it. A caller cuts the moment through the
re-cut path and gives `RecutSpec.end_ceiling_ms`: the latest source time the Short may reach, so the cue is never in
it. Every step that could push the end later holds it: `plan_recut` (cut_out's closing beat), `refine_plan` (the
audio's speech edge), the render's audio padding, pacing's keeps and the captions fed by `remap_segments`.

The caption cases reproduce a real failure: with the window reaching into "Clip", a
two-word caption style burns "TOGETHER CLIP" over the moment's last word when that word ends in a closing quote, an ellipsis or
no mark at all. With the ceiling the window stops before "Clip" and no caption shows it.

Without a ceiling the engine behaves exactly as before: `record_without_ceiling` is the same re-cut cases recorded on
the fork's main before this change (fixtures/recut_without_end_ceiling.json) and replayed here. Its three renders end
exactly where "Clip" starts, so since no caption shows a word that starts at or after the clip's own end they are
recorded without it: the old recording with only that word taken out.
"""

import asyncio
import json
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from clip_engine.config import get_caption_preset
from clip_engine.services import jump_cuts as jc
from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest, JobStatus, RecutSpec
from clip_engine.services.rendering_service import RenderingService, RenderRequest
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord as Word
from tests.test_jump_cuts import needs_ffmpeg, tone_clip
from tests.test_shorts_jump_cuts import build_pipeline, preset_segment

GOLDEN = Path(__file__).with_name("fixtures") / "recut_without_end_ceiling.json"

# The scene: "Let's succeed together." then the cue "Clip that." 150 ms after the moment's last word (a gap measured on a test stream)
LAST_WORD = (1700, 2000)
CLIP_AT = 2150
CEILING = LAST_WORD[1]  # the caller's floor: the cue is closer than its 210 ms guard, so the end of the last word
REACHED_CUE = CLIP_AT  # where the refinement put the piece's end: the cue's first word


def scene(last: str, cue_last: str = "that.") -> list[TranscriptSegment]:
    """One Whisper segment: "Let's succeed <last> Clip <cue_last>" (the cue in the same segment)."""
    words = [Word("Let's", 1000, 1300), Word("succeed", 1350, 1650), Word(last, *LAST_WORD),
             Word("Clip", CLIP_AT, CLIP_AT + 300), Word(cue_last, CLIP_AT + 340, CLIP_AT + 650)]
    return [TranscriptSegment(words[0].start_time_ms, words[-1].end_time_ms, " ".join(w.word for w in words), words=words)]


def scene_source(path: Path) -> str:
    """4 s of 1920x1080 colour with a tone throughout (the speech level does not matter to the window's edges)."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x305070:s=1920x1080:r=30:d=4",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=4", "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(path)], check=True)
    return str(path)


def render(monkeypatch, source: str, out: Path, segments, end_ceiling_ms=None, end_time_ms=REACHED_CUE):
    """The re-cut's render as the pipeline asks for it: padded, tight pacing, the example theme's captions."""
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    request = RenderRequest(
        video_path=source, output_path=str(out / "short.mp4"), start_time_ms=1000, end_time_ms=end_time_ms,
        source_width=1920, source_height=1080, transcript_segments=segments, include_captions=True,
        caption_style=get_caption_preset("night-plate"), aspect_ratio="9:16", layout_style="fit", pacing="tight",
        **({} if end_ceiling_ms is None else {"end_ceiling_ms": end_ceiling_ms}),
    )
    result = asyncio.run(RenderingService().render_clip(request))
    ass = (out / f"clip-{request.start_time_ms}-{request.end_time_ms}.ass").read_text(encoding="utf-8")
    return result, ass


def caption_text(ass: str) -> str:
    """Every word the ASS file draws (Dialogue text without override tags), upper case."""
    lines = [line.split(",", 9)[9] for line in ass.splitlines() if line.startswith("Dialogue:")]
    return " ".join(re.sub(r"\{[^}]*\}|\\[hNn]", " ", line) for line in lines).upper()


def audio_seconds(path: str) -> float:
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=duration",
                           "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return float(done.stdout.strip())


# --------------------------------------------------------------------------------------------------------------------
# Without a ceiling: as before (golden recorded on the fork's main, d9728ed)
# --------------------------------------------------------------------------------------------------------------------

def record_without_ceiling(tmp_path: Path, monkeypatch) -> dict:
    """The re-cut cases the ceiling touches, run without a ceiling. Only APIs that predate the ceiling are used, so the
    same function records the golden on the tree before the ceiling."""
    record: dict = {}
    # 1. the pipeline: test_shorts_jump_cuts' two-piece re-cut (planning, the render request, the picker record). Its
    # harness switches the engine to local mode (an encoder the test machine's ffmpeg lacks): its own monkeypatch.
    with pytest.MonkeyPatch.context() as pipeline_patch:
        pipeline, seen, _, _ = build_pipeline(pipeline_patch, tmp_path / "pipeline", preset_segment)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="recut", content_preset="build-in-public", shot_styles=True,
            recut=RecutSpec(pieces_ms=[(1_000, 8_900), (30_000, 39_900)], summary="Joined",
                            focus=[{"start_time": 1.0, "end_time": 40.0, "on": "face"}]))))
    assert done.status == JobStatus.COMPLETED
    request = asdict(seen["render"][0])
    for volatile in ("video_path", "output_path"):
        request.pop(volatile)
    record["renderRequest"] = json.loads(json.dumps(request, default=str))
    record["picker"] = done.output.metrics["clip_layouts"][0]["picker"]
    # 2. the cut points on real audio: the moment's speech runs on 250 ms past Whisper's end of its last word
    wav = tmp_path / "trailing.mp4"
    tone_clip(wav, [(0.5, 0.0), (1.75, 0.5), (0.75, 0.0), (0.6, 0.5), (0.4, 0.0)])  # speech 0.5-2.25 s, cue 3.0-3.6 s
    words = [Word("together.", 1700, 2000), Word("Clip", 3000, 3300), Word("that.", 3340, 3600)]
    plan = jc.plan_recut([(500, 2000)], words)
    refined = jc.refine_plan(str(wav), plan, outer=True, words=words)
    record["cutPoints"] = {"planned": [plan.start_ms, plan.end_ms], "refined": [refined.start_ms, refined.end_ms]}
    # 3. a real render of the scene: padded, tight pacing, the example theme's captions
    source = scene_source(tmp_path / "scene.mp4")
    renders = {}
    for name, last in (("quoted", '"together."'), ("ellipsis", "together…"), ("unpunctuated", "together")):
        out = tmp_path / f"render-{name}"
        result, ass = render(monkeypatch, source, out, scene(last, "that" if name == "unpunctuated" else "that."))
        renders[name] = {"windowStartMs": result.window_start_ms, "keepsMs": [list(k) for k in result.keep_intervals_ms],
                         "durationMs": result.duration_ms, "removedMs": result.removed_ms,
                         "dialogue": [line for line in ass.splitlines() if line.startswith("Dialogue:")]}
    record["renders"] = renders
    return record


def test_without_a_ceiling_a_re_cut_is_planned_and_rendered_exactly_as_before(tmp_path, monkeypatch):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    now = record_without_ceiling(tmp_path, monkeypatch)
    assert now["renderRequest"].pop("end_ceiling_ms") is None, "the new field is off when the re-cut has no ceiling"
    assert now == golden


# --------------------------------------------------------------------------------------------------------------------
# The plan: cut_out and the audio refinement
# --------------------------------------------------------------------------------------------------------------------

class TestPlanHoldsTheCeiling:
    def test_the_closing_beat_after_the_last_word_stops_at_the_ceiling(self):
        words = [Word("together.", *LAST_WORD), Word("Clip", CLIP_AT, CLIP_AT + 300)]
        assert jc.plan_recut([(500, 2000)], words).end_ms == CLIP_AT - jc.WORD_GUARD_MS, "without it: 40 ms before Clip"
        plan = jc.plan_recut([(500, 2000)], words, end_ceiling_ms=CEILING)
        assert (plan.end_ms, plan.end_ceiling_ms) == (CEILING, CEILING)

    def test_a_last_piece_that_ends_past_the_ceiling_is_refused(self):
        with pytest.raises(jc.RecutError, match="past the end ceiling"):
            jc.plan_recut([(500, 2000)], [], end_ceiling_ms=1999)
        with pytest.raises(jc.RecutError, match="past the end ceiling"):
            jc.plan_recut([(0, 5000), (10_000, 14_000)], [], end_ceiling_ms=13_000)

    @needs_ffmpeg
    def test_the_audio_refinement_never_moves_the_end_past_the_ceiling(self, tmp_path):
        # Whisper ends "together." at 2.0 s but its sound runs on to 2.25 s: refinement follows the sound to 2.37 s
        wav = tmp_path / "trailing.mp4"
        tone_clip(wav, [(0.5, 0.0), (1.75, 0.5), (0.75, 0.0), (0.6, 0.5), (0.4, 0.0)])
        words = [Word("together.", 1700, 2000), Word("Clip", 3000, 3300), Word("that.", 3340, 3600)]
        free = jc.refine_plan(str(wav), jc.plan_recut([(500, 2000)], words), outer=True, words=words)
        assert free.end_ms > 2200, "without a ceiling the speech edge moves the end later"
        for plan in (jc.plan_recut([(500, 2000)], words, end_ceiling_ms=2100),  # a person's times (anchors)
                     jc.RecutPlan(500, 2150, [], end_ceiling_ms=2100)):  # no anchors: the word-based refinement
            refined = jc.refine_plan(str(wav), plan, outer=True, words=words)
            assert refined.end_ms <= 2100 and refined.end_ceiling_ms == 2100

    def test_an_unreadable_source_keeps_the_ceiling_bound_word_based_plan(self, tmp_path):
        plan = jc.plan_recut([(500, 2000)], [Word("together.", *LAST_WORD)], end_ceiling_ms=2050)
        assert plan.end_ms == 2050
        assert jc.refine_plan(str(tmp_path / "missing.mp4"), plan) == plan


class TestSaidBefore:
    def test_nothing_said_from_the_ceiling_on_is_left(self):
        segments = scene('"together."') + [TranscriptSegment(1800, 2600, "no word timings here")]
        kept = jc.said_before(segments, CLIP_AT)
        assert [w.word for s in kept for w in s.words] == ["Let's", "succeed", '"together."']
        assert kept[0].text == "Let's succeed \"together.\"" and kept[0].end_time_ms == LAST_WORD[1]
        assert len(kept) == 1, "a segment without word timings that runs past the ceiling is dropped"
        # A word starting just before the ceiling but mostly after it goes too
        assert [w.word for w in jc.said_before(segments, CLIP_AT + 1)[0].words][-1] == '"together."'
        untouched = scene("together.")
        assert jc.said_before(untouched, 5000)[0] is untouched[0]

    def test_a_word_is_kept_only_when_its_midpoint_is_before_the_ceiling(self):
        # "Clip" starts 20 ms before a 2000 ms ceiling but is 93% after it; "together" is the moment's
        # own last word, which the re-cut's Whisper ended 100 ms past the ceiling
        words = [Word("succeed", 1350, 1650), Word("together", 1700, 2100), Word("Clip", 1980, 2280)]
        kept = jc.said_before([TranscriptSegment(1350, 2280, "succeed together Clip", words=words)], 2000)
        assert [(w.word, w.start_time_ms, w.end_time_ms) for w in kept[0].words] == [
            ("succeed", 1350, 1650), ("together", 1700, 2000)], "Clip goes, together stays and ends at the ceiling"
        assert (kept[0].text, kept[0].end_time_ms) == ("succeed together", 2000)
        # the stray "flip" ending before the cue at 17 000, starting 20 ms before its 16 790 ceiling
        flip = [Word("together.", 16_050, 16_170), Word("flip", 16_770, 16_980)]
        kept = jc.said_before([TranscriptSegment(16_050, 16_980, "together. flip", words=flip)], 16_790)
        assert [w.word for w in kept[0].words] == ["together."] and kept[0].end_time_ms == 16_170

    def test_a_kept_word_and_its_segment_end_by_the_ceiling(self):
        words = [Word("succeed", 1350, 1650), Word("together", 1700, 2100)]
        segment = TranscriptSegment(1350, 2100, "succeed together", words=words)
        kept = jc.said_before([segment], 2000)
        assert [(w.word, w.end_time_ms) for w in kept[0].words] == [("succeed", 1650), ("together", 2000)]
        assert (kept[0].text, kept[0].start_time_ms, kept[0].end_time_ms) == ("succeed together", 1350, 2000)
        assert segment.words[-1].end_time_ms == 2100, "the caller's transcript is not changed"
        # every word inside the ceiling, the segment's own end past it (Whisper's segment runs on): it ends there too
        late = TranscriptSegment(1350, 2300, "succeed", words=[Word("succeed", 1350, 1650)])
        assert jc.said_before([late], 2000)[0].end_time_ms == 2000

    def test_the_next_word_before_the_ceiling_is_where_the_render_must_stop(self):
        words = [Word("together", 1500, 1900), Word("Clip", 1980, 2280), Word("that", 2300, 2550)]
        segments = [TranscriptSegment(1500, 2550, "together Clip that", words=words)]
        assert jc.next_word_start(segments, 1940, 2000) == 1980
        assert jc.next_word_start(segments, 1940, 1980) is None, "a word starting at the ceiling: the ceiling holds"
        assert jc.next_word_start(segments, 1990, 2000) is None, "only words from the clip's end on count"
        assert jc.next_word_start([], 1940, 2000) is None


# --------------------------------------------------------------------------------------------------------------------
# The render: padding, pacing, captions
# --------------------------------------------------------------------------------------------------------------------

@needs_ffmpeg
class TestRenderHoldsTheCeiling:
    @pytest.mark.parametrize("last, cue_last", [('"together."', "that."), ("together…", "that."), ("together", "that")],
                             ids=["quoted", "ellipsis", "unpunctuated"])
    def test_the_captions_never_show_a_word_said_after_the_ceiling(self, tmp_path, monkeypatch, last, cue_last):
        # The clip ends 1 ms into "Clip", so the word starts inside it and only the ceiling keeps it out
        source, end = scene_source(tmp_path / "scene.mp4"), REACHED_CUE + 1
        _, before = render(monkeypatch, source, tmp_path / "no-ceiling", scene(last, cue_last), end_time_ms=end)
        assert "CLIP" in caption_text(before), "the reproduction: the padded window burns the cue word in"
        result, ass = render(monkeypatch, source, tmp_path / "ceiling", scene(last, cue_last), end_ceiling_ms=CEILING,
                             end_time_ms=end)
        words = caption_text(ass)
        assert "TOGETHER" in words, "the moment's last word is still captioned"
        assert "CLIP" not in words and "THAT" not in words, words

    def test_a_segment_without_word_timings_that_runs_past_the_ceiling_is_never_captioned(self, tmp_path, monkeypatch):
        # A transcript with segment times only (no words): which of its words come after the ceiling is unknown
        source = scene_source(tmp_path / "scene.mp4")
        segments = [TranscriptSegment(1000, 1650, "Let's succeed"), TranscriptSegment(1700, 2800, "together clip that")]
        _, before = render(monkeypatch, source, tmp_path / "no-ceiling", segments)
        assert "CLIP" in caption_text(before), "without the ceiling the whole segment is captioned"
        _, ass = render(monkeypatch, source, tmp_path / "ceiling", segments, end_ceiling_ms=CEILING)
        words = caption_text(ass)
        assert "SUCCEED" in words and "CLIP" not in words, words

    def test_the_padded_window_paced_keeps_and_sound_end_by_the_ceiling(self, tmp_path, monkeypatch):
        source = scene_source(tmp_path / "scene.mp4")
        free, _ = render(monkeypatch, source, tmp_path / "no-ceiling", scene("together."))
        assert free.window_start_ms + free.keep_intervals_ms[-1][1] > CLIP_AT, "without it the padding plays into Clip"
        result, _ = render(monkeypatch, source, tmp_path / "ceiling", scene("together."), end_ceiling_ms=CEILING)
        played_end = result.window_start_ms + result.keep_intervals_ms[-1][1]
        assert LAST_WORD[1] - 50 <= played_end <= CEILING, "the timeline ends by the ceiling, not inside the last word"
        assert result.window_start_ms == 1000 - 150, "the padding before the first word is untouched"
        assert all(shot["end_ms"] <= result.duration_ms for shot in result.footage_shots)
        audio = audio_seconds(result.output_path)
        assert audio <= (CEILING - result.window_start_ms) / 1000 + 0.025, f"the file's sound runs {audio:.3f} s"

    def test_a_clip_that_would_start_after_its_ceiling_is_refused(self, tmp_path, monkeypatch):
        from clip_engine.services.rendering_service import RenderingError
        source = scene_source(tmp_path / "scene.mp4")
        with pytest.raises(Exception) as caught:  # any failure: the assertion below names the one wanted
            render(monkeypatch, source, tmp_path / "out", scene("together."), end_ceiling_ms=800)
        assert isinstance(caught.value, RenderingError) and "end ceiling" in str(caught.value), repr(caught.value)

    # The plan stops before a word said just before the ceiling; the render's 150 ms
    # padding must not play into it, and the captions must not show it
    @pytest.mark.parametrize("words, piece, ceiling, stray", [
        # "together" then the cue's "Clip" straddling a 2000 ms ceiling (the reproduction)
        ([Word("Let's", 1000, 1300), Word("succeed", 1350, 1450), Word("together", 1500, 1900),
          Word("Clip", 1980, 2280), Word("that", 2300, 2550)], (500, 1950), 2000, "CLIP"),
        # a stray "flip" ending before the cue at 2000 ms, its ceiling 210 ms before the cue (the caller's guard)
        ([Word("Let's", 1000, 1300), Word("succeed", 1350, 1450), Word("together", 1500, 1700),
          Word("flip", 1770, 1980), Word("Clip", 2000, 2300), Word("that", 2340, 2600)], (500, 1700), 1790, "FLIP"),
    ], ids=["clip-straddles-the-ceiling", "stray-word-before-the-cue"])
    def test_the_padding_never_plays_into_a_word_the_plan_stopped_before(self, tmp_path, monkeypatch, words, piece,
                                                                          ceiling, stray):
        segments = [TranscriptSegment(words[0].start_time_ms, words[-1].end_time_ms, " ".join(w.word for w in words),
                                      words=words)]
        following = next(w for w in words if w.start_time_ms >= piece[1])
        plan = jc.plan_recut([piece], words, end_ceiling_ms=ceiling)
        assert plan.end_ms < following.start_time_ms < ceiling, "the plan stops before the word, inside the ceiling"
        source = scene_source(tmp_path / "scene.mp4")
        free, before = render(monkeypatch, source, tmp_path / "no-ceiling", segments, end_time_ms=plan.end_ms)
        assert free.window_start_ms + free.keep_intervals_ms[-1][1] > following.start_time_ms, \
            "the reproduction: without the ceiling the padding plays into the word"
        assert stray not in caption_text(before), "the word starts after the clip's own end: never captioned"
        result, ass = render(monkeypatch, source, tmp_path / "ceiling", segments, end_ceiling_ms=ceiling,
                             end_time_ms=plan.end_ms)
        captions = caption_text(ass)
        assert "TOGETHER" in captions and stray not in captions, captions
        played_end = result.window_start_ms + result.keep_intervals_ms[-1][1]
        assert plan.end_ms <= played_end <= following.start_time_ms, f"plays to {played_end}"
        audio = audio_seconds(result.output_path)
        assert audio <= (following.start_time_ms - result.window_start_ms) / 1000 + 0.025, f"sound runs {audio:.3f} s"


# --------------------------------------------------------------------------------------------------------------------
# The pipeline: the spec reaches the plan and the render
# --------------------------------------------------------------------------------------------------------------------

class TestPipelinePassesTheCeiling:
    def run(self, monkeypatch, tmp_path, spec):
        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, preset_segment)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="ceiling", content_preset="build-in-public", recut=spec)))
        return done, seen

    def test_the_plan_and_the_render_both_get_it(self, monkeypatch, tmp_path):
        # the last word of the piece ends at 39.9 s: without a ceiling the cut closes 150 ms after it (40.05 s)
        done, seen = self.run(monkeypatch, tmp_path, RecutSpec(pieces_ms=[(30_000, 39_900)]))
        assert seen["render"][0].end_time_ms == 40_050 and seen["render"][0].end_ceiling_ms is None
        done, seen = self.run(monkeypatch, tmp_path / "ceiling", RecutSpec(pieces_ms=[(30_000, 39_900)], end_ceiling_ms=39_950))
        assert done.status == JobStatus.COMPLETED
        rendered = seen["render"][0]
        assert (rendered.end_time_ms, rendered.end_ceiling_ms) == (39_950, 39_950)
        assert rendered.payoff_ms <= 39_950

    def test_a_piece_past_its_ceiling_fails_in_plain_words(self, monkeypatch, tmp_path):
        done, seen = self.run(monkeypatch, tmp_path, RecutSpec(pieces_ms=[(30_000, 39_900)], end_ceiling_ms=39_000))
        assert done.status == JobStatus.FAILED and done.failure_code == "recut.invalid"
        assert seen["render"] == []
