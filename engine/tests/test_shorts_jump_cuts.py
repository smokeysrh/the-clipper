"""
Jump cuts in a Short and re-cutting a queued Short from pieces a person chose.

Covers: the planner asking for and cleaning `skip` ranges (build-in-public preset only), the runtime-based length
rules, the pipeline plumbing for planned skips and for a re-cut (no planner call, the transcript window, the plan),
the bridge job's `recut` field, and a real FFmpeg render that joins two stretches of a source. No network and no
model call.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys

import pytest

from clip_engine.services import jump_cuts as jc
from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest, JobStatus, RecutSpec
from clip_engine.services.intelligence_planner import (
    BIP_RUBRIC_DIMENSIONS,
    ClipPlanSegment,
    IntelligencePlannerService,
    clip_plan_schema,
)
from clip_engine.services.rendering_service import RenderingService, RenderRequest
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptionResult, TranscriptWord
from tests import test_picker
from tests.test_picker import bip_clip, make_planner, run_plan, system_text

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bridge"))
import bridge_runner  # noqa: E402, words_transcript

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="ffmpeg required")


def skip(start, end):
    return {"start_time": start, "end_time": end}


# --------------------------------------------------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------------------------------------------------

class TestPlannerAsksForJumpCuts:
    def test_the_prompt_teaches_skips_and_keeps_two_moments_apart(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0, skip=[])])
        prompt = system_text(messages)
        for needed in ('JUMP CUTS: "skip"', "inside ONE moment", "never joins two moments", "RUNTIME is (end_time - start_time) minus all its skips",
                       '"skip": []', f"at least {jc.MIN_SKIP_MS // 1000} seconds", f"At most {jc.MAX_SKIPS} skips",
                       "never two stitched into one", "MUST be 15 to 90 seconds"):
            assert needed in prompt, needed

    def test_the_schema_requires_the_skip_list_only_with_the_preset(self):
        item = clip_plan_schema(False, preset="build-in-public")["properties"]["clips"]["items"]
        assert "skip" in item["required"] and item["properties"]["skip"]["type"] == "array"
        assert item["properties"]["skip"]["items"]["required"] == ["start_time", "end_time"]
        plain = clip_plan_schema(False)["properties"]["clips"]["items"]
        assert "skip" not in plain["properties"] and "skip" not in plain["required"]

    def test_no_preset_ignores_skips_a_model_returns_anyway(self):
        result, _, _ = run_plan(make_planner(), [{**bip_clip(20, 60, 58.0), "scores": {k: 8 for k in (
            "hook", "standalone", "arc", "quotability", "ending")}, "skip": [skip(30, 45)]}], preset=None)
        assert all(segment.skip_ranges_ms == [] for segment in result.segments)


class TestPlannerCleansJumpCuts:
    def plan(self, clips, **kwargs):
        result, _, _ = run_plan(make_planner(), clips, **kwargs)
        return result.segments

    def test_a_skip_joins_the_important_parts_and_the_window_may_be_longer_than_a_short(self):
        # 130 s on the video, 90 s of it skipped: the Short runs 40 s
        (segment,) = self.plan([bip_clip(20, 150, 148.0, skip=[skip(40, 130)])])
        assert len(segment.skip_ranges_ms) == 1
        start, end = segment.skip_ranges_ms[0]
        assert 39_800 <= start <= 40_200 and 129_800 <= end <= 130_200  # moved onto whole words
        runtime = segment.end_time_ms - segment.start_time_ms - (end - start)
        assert 15_000 <= runtime <= 90_000

    def test_the_same_window_without_a_skip_is_cut_back_to_a_short(self):
        (segment,) = self.plan([bip_clip(20, 150, 148.0)])
        assert segment.skip_ranges_ms == []
        assert segment.end_time_ms - segment.start_time_ms <= 90_000

    def test_a_skip_over_the_payoff_is_dropped_never_the_payoff(self):
        (segment,) = self.plan([bip_clip(20, 60, 50.0, skip=[skip(45, 56)])])
        assert segment.skip_ranges_ms == []
        assert segment.payoff_ms is not None and 49_000 <= segment.payoff_ms <= 51_000

    def test_a_skip_too_short_to_be_a_jump_is_pacings_job(self):
        (segment,) = self.plan([bip_clip(20, 60, 58.0, skip=[skip(30, 32)])])
        assert segment.skip_ranges_ms == []

    def test_a_skip_that_leaves_a_sliver_is_dropped(self):
        (segment,) = self.plan([bip_clip(20, 60, 58.0, skip=[skip(21, 40)])])
        assert segment.skip_ranges_ms == []

    def test_a_malformed_skip_list_never_rejects_the_clip(self):
        (segment,) = self.plan([bip_clip(20, 60, 58.0, skip="soon")])
        assert segment.skip_ranges_ms == []
        (segment,) = self.plan([bip_clip(20, 60, 58.0, skip=[None, {"start_time": "x"}, skip(40, 30)])])
        assert segment.skip_ranges_ms == []

    def test_at_most_the_limit_of_skips_survive(self):
        skips = [skip(30 + i * 22, 50 + i * 22) for i in range(5)]  # five 20 s skips across a 130 s window
        (segment,) = self.plan([bip_clip(20, 150, 148.0, skip=skips)])
        assert 1 <= len(segment.skip_ranges_ms) <= jc.MAX_SKIPS

    def test_a_clip_inside_another_clips_skip_is_not_an_overlap(self):
        # B lies wholly inside A's skipped stretch: A does not play it, so both are kept
        clips = [bip_clip(20, 150, 148.0, skip=[skip(40, 130)], scores={k: 9 for k in BIP_RUBRIC_DIMENSIONS}),
                 bip_clip(60, 90, 88.0)]
        assert len(self.plan(clips)) == 2

    def test_overlapping_clips_without_a_skip_still_collapse(self):
        clips = [bip_clip(20, 60, 58.0, scores={k: 9 for k in BIP_RUBRIC_DIMENSIONS}), bip_clip(30, 70, 68.0)]
        assert len(self.plan(clips)) == 1

    def test_shared_footage_leaves_out_each_clips_skips(self):
        first = ClipPlanSegment(0, 100_000, 0.9, skip_ranges_ms=[(20_000, 60_000)])
        second = ClipPlanSegment(30_000, 70_000, 0.8)
        assert IntelligencePlannerService._shared_footage_ms(first, second) == 10_000  # 60-70 s only
        assert IntelligencePlannerService._shared_footage_ms(second, first) == 10_000


# --------------------------------------------------------------------------------------------------------------------
# The pipeline
# --------------------------------------------------------------------------------------------------------------------

def spoken(first_ms, count, step=500):
    return [TranscriptWord(f"w{first_ms // 1000}_{i}", first_ms + i * step, first_ms + i * step + 400) for i in range(count)]


def recut_transcript():
    """Words 1.0-9.0 s, then 30.0-40.0 s, then 60.0-62.0 s."""
    words = spoken(1_000, 16) + spoken(30_000, 20) + spoken(60_000, 4)
    return [TranscriptSegment(w[0].start_time_ms, w[-1].end_time_ms, " ".join(x.word for x in w), words=w)
            for w in (words[i:i + 8] for i in range(0, len(words), 8))]


def build_pipeline(monkeypatch, tmp_path, planner_segment):
    """The picker plumbing tests' harness (fake download, planner and render), with this file's transcript."""
    pipeline, seen, peaks, sheet = test_picker.TestPipelinePlumbing().build(monkeypatch, tmp_path, planner_segment)
    seen["transcribe"] = []

    async def transcribe(video_path, work_dir, keyterms=None, **window):
        seen["transcribe"].append(window)
        segments = recut_transcript()
        return TranscriptionResult(segments=segments, full_text=" ".join(s.text for s in segments))

    monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
    return pipeline, seen, peaks, sheet


def preset_segment():
    segment = ClipPlanSegment(5_000, 30_000, 0.9)
    segment.payoff_ms = 28_400
    return segment


class TestPipelineJumpCuts:
    def test_planned_skips_reach_the_render_and_the_picker_record(self, monkeypatch, tmp_path):
        def planned():
            segment = ClipPlanSegment(1_000, 62_000, 0.9, skip_ranges_ms=[(9_400, 29_900)])
            segment.payoff_ms = 61_000
            return segment

        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, planned)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="skips",
                                                                     content_preset="build-in-public")))
        assert done.status == JobStatus.COMPLETED
        assert seen["render"][0].skip_ranges_ms == [(9_400, 29_900)]  # the source file does not exist: the cut points stay
        picker = done.output.metrics["clip_layouts"][0]["picker"]
        assert picker["skip_source_ms"] == [[9_400, 29_900]]

    def test_a_re_cut_never_asks_the_planner(self, monkeypatch, tmp_path):
        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, preset_segment)
        request = ClippingJobRequest(
            video_url="local.mp4", job_id="recut", content_preset="build-in-public", shot_styles=True,
            recut=RecutSpec(pieces_ms=[(1_000, 8_900), (30_000, 39_900)], summary="Joined",
                            focus=[{"start_time": 1.0, "end_time": 40.0, "on": "face"}]))
        done = asyncio.run(pipeline.process_video(request))
        assert done.status == JobStatus.COMPLETED
        assert seen["plan"] == [] and seen["frames"] == [], "no planner call and no contact sheets"
        assert seen["peaks"], "the audio peaks still protect laughter from pacing"
        window = seen["transcribe"][0]
        assert window["start_seconds"] == 0.0 and window["end_seconds"] == pytest.approx(42.9)
        rendered = seen["render"][0]
        assert 900 <= rendered.start_time_ms <= 1_000 and 39_900 <= rendered.end_time_ms <= 40_100
        assert len(rendered.skip_ranges_ms) == 1
        skip_start, skip_end = rendered.skip_ranges_ms[0]
        assert 8_900 <= skip_start <= 9_100 and 29_900 <= skip_end <= 30_000
        assert rendered.focus_beats_ms and rendered.focus_beats_ms[0][2] == "face"
        assert 39_000 <= rendered.payoff_ms <= 40_000, "the end of the last word of the last piece"
        assert done.output.metrics["clip_layouts"][0]["picker"]["skip_source_ms"] == [[skip_start, skip_end]]

    def test_a_re_cut_says_where_its_payoff_lands_when_told(self, monkeypatch, tmp_path):
        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, preset_segment)
        asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="payoff", content_preset="build-in-public",
            recut=RecutSpec(pieces_ms=[(1_000, 8_900), (30_000, 39_900)], payoff_ms=35_000))))
        assert seen["render"][0].payoff_ms == 35_000

    def test_a_re_cut_transcribes_only_its_pieces_and_a_little_around_them(self, monkeypatch, tmp_path):
        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, preset_segment)
        asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="window", content_preset="build-in-public",
            recut=RecutSpec(pieces_ms=[(30_000, 39_900), (60_000, 62_000)]))))
        assert seen["transcribe"][0] == {"start_seconds": 27.0, "end_seconds": 65.0}

    def test_pieces_that_cannot_make_a_short_fail_in_plain_words(self, monkeypatch, tmp_path):
        pipeline, seen, _, _ = build_pipeline(monkeypatch, tmp_path, preset_segment)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="bad", content_preset="build-in-public",
            recut=RecutSpec(pieces_ms=[(30_000, 39_900), (1_000, 8_900)]))))  # out of order
        assert done.status == JobStatus.FAILED
        assert done.error == "The chosen pieces can't make a Short" and done.failure_code == "recut.invalid"
        assert seen["render"] == [] and seen["plan"] == []


# --------------------------------------------------------------------------------------------------------------------
# The bridge job
# --------------------------------------------------------------------------------------------------------------------

def job(tmp_path, **extra):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    return {"contract_version": 2, "job_id": "recut-1", "video_url": str(source), "layout_vision_enabled": True, **extra}


class TestBridgeRecutField:
    def test_a_valid_re_cut_passes(self, tmp_path):
        config = job(tmp_path, recut={"pieces_ms": [[1000, 8900], [30000, 39900]], "payoff_ms": 39900, "summary": "Joined",
                                      "focus": [{"start_time": 1.0, "end_time": 40.0, "on": "face"}]})
        assert bridge_runner.validate_config(config) is config

    @pytest.mark.parametrize("recut", [
        [], {"pieces_ms": []}, {"pieces_ms": [[5, 5]]}, {"pieces_ms": [[-1, 5]]}, {"pieces_ms": [[1.5, 5000]]},
        {"pieces_ms": [[0, 5000]] * 7}, {"pieces_ms": [[0, 5000]], "extra": 1}, {"pieces_ms": [[0, 5000]], "payoff_ms": -1},
        {"pieces_ms": [[0, 5000]], "summary": "x" * 201}, {"pieces_ms": [[0, 5000]], "focus": [{"start_time": 1, "evil": 2}]},
        {"pieces_ms": [[0, 5000]], "focus": "face"}, {"pieces_ms": [True, False]},
    ])
    def test_a_malformed_re_cut_is_refused_before_the_engine_loads(self, tmp_path, recut):
        with pytest.raises(ValueError):
            bridge_runner.validate_config(job(tmp_path, recut=recut))

    def test_a_re_cut_needs_a_local_file_and_a_vertical_short(self, tmp_path):
        config = job(tmp_path, recut={"pieces_ms": [[0, 5000]]})
        config["video_url"] = "https://example.com/video"
        with pytest.raises(ValueError, match="local source"):
            bridge_runner.validate_config(config)
        with pytest.raises(ValueError, match="9:16"):
            bridge_runner.validate_config(job(tmp_path, aspect_ratio="16:9", recut={"pieces_ms": [[0, 5000]]}))

    def test_the_failure_has_a_plain_message(self):
        failure = bridge_runner.describe_failure("The chosen pieces can't make a Short")
        assert failure["message"] == "The chosen pieces can't make a Short."


# --------------------------------------------------------------------------------------------------------------------
# A real render
# --------------------------------------------------------------------------------------------------------------------

def centre_colour(path, seconds):
    """RGB of the middle pixel of the frame at `seconds`."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(seconds), "-i", path, "-frames:v", "1", "-vf", "crop=2:2:540:960",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return tuple(raw[:3])


@needs_ffmpeg
def test_a_short_joins_two_stretches_of_the_stream_end_to_end(tmp_path, monkeypatch):
    """Red 0-10 s, green 10-25 s, blue 25-40 s with a tone throughout; skip the green. The Short plays red then blue,
    the words said while the skip runs have no captions, and the file is 25 s long."""
    source = str(tmp_path / "source.mp4")
    subprocess.run([
        "ffmpeg", "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=1920x1080:r=30:d=10",
        "-f", "lavfi", "-i", "color=c=green:s=1920x1080:r=30:d=15",
        "-f", "lavfi", "-i", "color=c=blue:s=1920x1080:r=30:d=15",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=40",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]", "-map", "3:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", source,
    ], check=True)
    words = spoken(500, 18) + spoken(25_000, 20)  # 0.5-9.5 s and 25.0-35.0 s; the green stretch (10-25 s) is silent
    transcript = [TranscriptSegment(w[0].start_time_ms, w[-1].end_time_ms, " ".join(x.word for x in w), words=w)
                  for w in (words[i:i + 6] for i in range(0, len(words), 6))]
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    service = RenderingService()
    request = RenderRequest(
        video_path=source, output_path=str(tmp_path / "out" / "short.mp4"), start_time_ms=0, end_time_ms=40_000,
        source_width=1920, source_height=1080, transcript_segments=transcript, include_captions=True, apply_padding=False,
        aspect_ratio="9:16", layout_style="fit", pacing="natural", skip_ranges_ms=[(10_000, 25_000)],
    )
    result = asyncio.run(service.render_clip(request))
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height",
                                       "-show_entries", "format=duration", "-of", "json", result.output_path],
                                      capture_output=True, check=True).stdout)
    video = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert float(probe["format"]["duration"]) == pytest.approx(25.0, abs=0.5)
    assert result.duration_ms == pytest.approx(25_000, abs=500)
    assert result.keep_intervals_ms == [(0, 10_000), (25_000, 40_000)]
    red, blue = centre_colour(result.output_path, 5), centre_colour(result.output_path, 15)
    assert red[0] > 180 and red[1] < 80 and red[2] < 80, f"before the join: {red}"
    assert blue[2] > 180 and blue[0] < 80 and blue[1] < 80, f"after the join: {blue}"
    green = [centre_colour(result.output_path, t) for t in (9.0, 10.5, 11.0)]
    assert all(not (pixel[1] > 150 and pixel[0] < 80 and pixel[2] < 80) for pixel in green), "the skipped stretch is gone"
