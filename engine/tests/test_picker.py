"""Offline tests for the build-in-public clip picker.

Covers: audio energy peaks (pure and through real FFmpeg), the planner frames (selection and contact sheets), the
preset prompt path (and that no preset leaves the upstream prompt untouched), the payoff boundary rules, dead-air
pacing, and the plumbing from the bridge job to the planner, the render and the result.
No network and no model call.
"""

import asyncio
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from clip_engine.config import Settings
from clip_engine.services import audio_peaks as peaks_module
from clip_engine.services import planner_frames
from clip_engine.services.audio_peaks import AudioPeak, detect_audio_peaks, find_peaks, hop_levels_db, peak_budget
from clip_engine.services.clip_editor import (
    KEEP_PAUSE_MS,
    WindowWord,
    compute_keep_intervals,
    range_intervals,
)
from clip_engine.services.intelligence_planner import (
    BIP_MOMENT_KINDS,
    BIP_RUBRIC_DIMENSIONS,
    PAYOFF_MAX_TAIL_MS,
    PAYOFF_TAIL_MS,
    ClipPlanResponse,
    ClipPlanSegment,
    IntelligencePlannerService,
    IntelligencePlanningError,
    VisionFrame,
    audio_peak_line,
    PAYOFF_LATER_TALK_MIN_WORDS,
    clip_plan_schema,
    fit_payoff_window,
    locate_payoff_text,
)
from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord, TranscriptionResult

ENGINE_FFMPEG = os.path.join(os.path.dirname(__file__), "..", "..", "engine-bin", "ffmpeg")
FFMPEG = next((c for c in (ENGINE_FFMPEG, os.environ.get("TEST_FFMPEG"), shutil.which("ffmpeg")) if c and os.path.exists(c)), None)
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="FFmpeg required")


def words_transcript(count=600, word_ms=400, step_ms=500, per_segment=10, punctuate=False):
    """Evenly spaced words (word i is [i*step, i*step + word_ms]) in segments of `per_segment` words.

    `punctuate` ends each segment's last word with a full stop, so the planner's sentence snapping has sentences.
    """
    words = [TranscriptWord(f"w{i}" + ("." if punctuate and i % per_segment == per_segment - 1 else ""),
                            i * step_ms, i * step_ms + word_ms) for i in range(count)]
    return [
        TranscriptSegment(chunk[0].start_time_ms, chunk[-1].end_time_ms, " ".join(w.word for w in chunk), "S1", chunk)
        for chunk in (words[i:i + per_segment] for i in range(0, count, per_segment))
    ]


def gapped_transcript():
    """Two sentences with a long pause after the first: `stop.` ends at 13.4 s, `Would` starts at 15.0 s."""
    first = [TranscriptWord(w, 10_000 + i * 500, 10_000 + i * 500 + 400)
             for i, w in enumerate("so I kept telling her to stop.".split())]
    second = [TranscriptWord(w, 15_000 + i * 500, 15_000 + i * 500 + 400)
              for i, w in enumerate("Would you like me to search that?".split())]
    return [TranscriptSegment(s[0].start_time_ms, s[-1].end_time_ms, " ".join(w.word for w in s), "S1", s)
            for s in (first, second)]


# --------------------------------------------------------------------------------------------------------------------
# Audio energy peaks
# --------------------------------------------------------------------------------------------------------------------

def levels(seconds=60, quiet=-35.0):
    return np.full(seconds * 10, quiet)


class TestFindPeaks:
    def test_a_sustained_loud_stretch_is_one_peak_with_its_time_and_strength(self):
        series = levels()
        series[200:212] = -22.0  # 12 hops = 1.2 s, 13 dB over the room
        found = find_peaks(series)
        assert len(found) == 1
        assert 19_800 <= found[0].start_ms <= 20_200 and 21_000 <= found[0].end_ms <= 21_500
        assert 11.0 <= found[0].db_over <= 14.0
        assert found[0].strength == "strong"

    def test_offset_moves_the_peak_into_source_time(self):
        series = levels()
        series[200:212] = -22.0
        assert find_peaks(series, offset_ms=60_000)[0].start_ms == find_peaks(series)[0].start_ms + 60_000

    def test_a_short_blip_is_not_a_reaction(self):
        series = levels()
        series[200:203] = -15.0  # 0.3 s: a bump or a click
        assert find_peaks(series) == []

    def test_quiet_room_noise_never_counts_even_when_it_jumps(self):
        series = levels(quiet=-70.0)
        series[200:230] = -55.0  # +15 dB, but under the silence floor
        assert find_peaks(series) == []

    def test_steady_loudness_has_no_peaks(self):
        assert find_peaks(levels(quiet=-20.0)) == []

    def test_a_dip_inside_one_laugh_does_not_split_it(self):
        series = levels()
        series[200:210] = -22.0
        series[210:212] = -35.0  # 0.2 s breath
        series[212:220] = -22.0
        assert len(find_peaks(series)) == 1

    def test_the_budget_keeps_the_strongest_in_time_order(self):
        series = levels(seconds=120)
        for index, (hop, level) in enumerate([(100, -28.0), (300, -20.0), (500, -25.0), (700, -22.0)]):
            series[hop:hop + 10] = level
        kept = find_peaks(series, budget=2)
        assert [p.start_ms // 1000 for p in kept] == [30, 70]
        assert kept == sorted(kept, key=lambda p: p.start_ms)

    def test_budget_scales_with_length_and_has_a_floor(self):
        assert peak_budget(60) == 12 and peak_budget(1294) == math.ceil(1294 / 60 * 1.5)

    def test_empty_input(self):
        assert find_peaks(np.empty(0)) == []

    def test_hop_levels_measure_dbfs(self):
        loud = (np.sin(np.arange(1600 * 4) * 0.1) * 16384).astype("<i2")  # half scale sine: about -9 dBFS
        measured = hop_levels_db(loud)
        assert len(measured) == 4 and all(-10.5 < m < -8.5 for m in measured)
        assert len(hop_levels_db(loud[:1599])) == 0

    def test_peak_line_reads_like_a_transcript_line(self):
        assert audio_peak_line(AudioPeak(41_200, 43_000, 12.4)) == (
            "[41.2 - 43.0] (loud moment, strong, +12 dB over the room: likely laughter, cheering or shouting)")


def make_media(path, tmp_path, *, burst=(8, 10), seconds=20, audio=True, burst_hz=800):
    """A black video whose audio is a quiet voice-band tone with a loud burst (at `burst_hz`)."""
    command = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s=64x64:r=10:d={seconds}"]
    if audio:
        expression = f"0.02*sin(2*PI*300*t)+0.3*sin(2*PI*{burst_hz}*t)*between(t\\,{burst[0]}\\,{burst[1]})"
        command += ["-f", "lavfi", "-i", f"aevalsrc={expression}:s=16000:d={seconds}"]
    command += ["-c:v", "ffv1"] + (["-c:a", "pcm_s16le"] if audio else []) + [str(path)]
    done = subprocess.run(command, capture_output=True, timeout=120, cwd=tmp_path)
    assert done.returncode == 0, done.stderr.decode(errors="replace")[-2000:]
    return str(path)


@needs_ffmpeg
class TestDetectOnRealAudio:
    @pytest.fixture(autouse=True)
    def ffmpeg_on_path(self, monkeypatch):
        monkeypatch.setenv("PATH", os.path.dirname(os.path.abspath(FFMPEG)) + os.pathsep + os.environ.get("PATH", ""))

    def test_a_loud_burst_in_a_quiet_recording_is_found_where_it_is(self, tmp_path):
        found = detect_audio_peaks(make_media(tmp_path / "s.mkv", tmp_path), 20.0)
        assert len(found) == 1
        assert abs(found[0].start_ms - 8_000) <= 400 and abs(found[0].end_ms - 10_000) <= 400
        assert found[0].db_over > 12

    def test_a_loud_rumble_outside_the_voice_band_is_not_a_peak(self, tmp_path):
        # An explosion's low rumble (60 Hz) is as loud as a shout but is not someone reacting.
        assert detect_audio_peaks(make_media(tmp_path / "r.mkv", tmp_path, burst_hz=60), 20.0) == []

    def test_the_same_file_gives_the_same_answer(self, tmp_path):
        path = make_media(tmp_path / "s.mkv", tmp_path)
        assert detect_audio_peaks(path, 20.0) == detect_audio_peaks(path, 20.0)

    def test_a_range_reports_times_in_source_time(self, tmp_path):
        path = make_media(tmp_path / "s.mkv", tmp_path)
        found = detect_audio_peaks(path, 20.0, start_seconds=5.0, end_seconds=15.0)
        assert len(found) == 1 and abs(found[0].start_ms - 8_000) <= 400

    def test_a_recording_with_no_audio_gives_no_peaks_and_no_error(self, tmp_path):
        assert detect_audio_peaks(make_media(tmp_path / "v.mkv", tmp_path, audio=False), 20.0) == []

    def test_an_unreadable_file_gives_no_peaks_and_no_error(self, tmp_path):
        broken = tmp_path / "broken.mkv"
        broken.write_bytes(b"not media")
        assert detect_audio_peaks(str(broken), 20.0) == []

    def test_the_audio_is_streamed_in_chunks_with_a_flat_answer(self, tmp_path, monkeypatch):
        path = make_media(tmp_path / "s.mkv", tmp_path)
        whole = detect_audio_peaks(path, 20.0)
        monkeypatch.setattr(peaks_module, "READ_CHUNK_BYTES", 4099)  # odd size: carries a partial hop across reads
        assert detect_audio_peaks(path, 20.0) == whole


# --------------------------------------------------------------------------------------------------------------------
# Frames for the planner
# --------------------------------------------------------------------------------------------------------------------

class TestChooseFrameTimes:
    def test_without_peaks_it_is_a_thin_even_grid(self):
        times = planner_frames.choose_frame_times(0, 1294, [])
        assert len(times) == planner_frames.GRID_MAX_FRAMES
        assert times == sorted(times) and times[0] > 0 and times[-1] < 1294

    def test_each_strong_peak_gets_a_frame_before_it_and_one_in_it(self):
        times = planner_frames.choose_frame_times(0, 600, [AudioPeak(100_000, 104_000, 15.0)])
        assert any(abs(t - 98.5) < 0.01 for t in times) and any(abs(t - 102.0) < 0.01 for t in times)

    def test_frames_are_denser_near_peaks_than_in_the_grid_alone(self):
        peaks = [AudioPeak(100_000, 103_000, 14.0)]
        near = lambda times: sum(1 for t in times if 95 <= t <= 108)
        assert near(planner_frames.choose_frame_times(0, 600, peaks)) > near(planner_frames.choose_frame_times(0, 600, []))

    def test_the_total_is_capped_and_peak_frames_win_over_the_grid(self):
        peaks = [AudioPeak(s * 1000, s * 1000 + 2000, 10.0 + s / 100) for s in range(20, 1000, 40)]
        times = planner_frames.choose_frame_times(0, 1200, peaks)
        assert len(times) <= planner_frames.MAX_PLANNER_FRAMES
        strongest = sorted(peaks, key=lambda p: -p.db_over)[0]
        assert any(abs(t - strongest.mid_ms / 1000) < 0.01 for t in times)

    def test_frames_are_never_closer_than_the_minimum_gap(self):
        times = planner_frames.choose_frame_times(0, 600, [AudioPeak(100_000, 101_000, 12.0), AudioPeak(101_500, 102_500, 11.0)])
        assert all(b - a >= planner_frames.MIN_FRAME_GAP_SECONDS for a, b in zip(times, times[1:]))

    def test_a_peak_outside_the_range_is_ignored(self):
        times = planner_frames.choose_frame_times(0, 100, [AudioPeak(500_000, 502_000, 15.0)])
        assert all(t < 100 for t in times)

    def test_a_bad_range_has_no_frames(self):
        assert planner_frames.choose_frame_times(10, 10, []) == []
        assert planner_frames.choose_frame_times(float("nan"), 10, []) == []


class TestContactSheets:
    def frames(self, tmp_path, count):
        made = []
        for index in range(count):
            path = tmp_path / f"f{index}.jpg"
            Image.new("RGB", (512, 288), (index * 20 % 255, 80, 120)).save(path)
            made.append(VisionFrame(timestamp_ms=index * 10_000, file_path=str(path), width=512, height=288))
        return made

    def test_nine_frames_per_sheet_each_sheet_one_vision_frame_with_its_times(self, tmp_path):
        sheets = planner_frames.build_contact_sheets(self.frames(tmp_path, 20), tmp_path)
        assert len(sheets) == 3
        assert all(s.width <= 1568 for s in sheets)
        assert "0s, 10s, 20s" in sheets[0].label and "90s" in sheets[1].label
        with Image.open(sheets[2].file_path) as last:
            assert last.size == (3 * planner_frames.TILE_WIDTH, planner_frames.TILE_HEIGHT)  # 2 frames: one row

    def test_the_time_stamp_is_drawn_on_each_tile(self, tmp_path):
        sheet = planner_frames.build_contact_sheets(self.frames(tmp_path, 1), tmp_path)[0]
        with Image.open(sheet.file_path) as image:
            corner = np.asarray(image.crop((0, 0, 120, 50)).convert("RGB"))
        assert (corner.sum(axis=2) < 30).any(), "the black label plate is there"
        assert ((corner[..., 0] > 200) & (corner[..., 2] < 80)).any(), "and the Spark-coloured digits"


@needs_ffmpeg
class TestSamplePlannerFrames:
    @pytest.fixture(autouse=True)
    def ffmpeg_on_path(self, monkeypatch):
        monkeypatch.setenv("PATH", os.path.dirname(os.path.abspath(FFMPEG)) + os.pathsep + os.environ.get("PATH", ""))

    def test_a_real_video_gives_contact_sheets(self, tmp_path):
        video = make_media(tmp_path / "s.mkv", tmp_path, seconds=60)
        sheets = asyncio.run(planner_frames.sample_planner_frames(
            video, 60.0, str(tmp_path / "work"), [AudioPeak(8_000, 10_000, 20.0)]))
        assert sheets and all(os.path.getsize(s.file_path) > 1000 for s in sheets)

    def test_an_unreadable_video_gives_no_frames_and_no_error(self, tmp_path):
        broken = tmp_path / "broken.mkv"
        broken.write_bytes(b"not media")
        assert asyncio.run(planner_frames.sample_planner_frames(str(broken), 60.0, str(tmp_path / "work"), [])) == []

    def test_unreadable_frame_files_give_no_frames_and_no_error(self, tmp_path, monkeypatch):
        def write_garbage(video_path, output_path, timestamp, width):
            output_path.write_bytes(b"x" * 4096)  # a "frame" that is not an image
            return True

        monkeypatch.setattr(planner_frames, "_sample_one", write_garbage)
        assert asyncio.run(planner_frames.sample_planner_frames("any.mkv", 60.0, str(tmp_path / "work"), [])) == []


# --------------------------------------------------------------------------------------------------------------------
# The prompt path
# --------------------------------------------------------------------------------------------------------------------

def make_planner(**overrides):
    planner = IntelligencePlannerService()
    planner.settings = Settings(_env_file=None, openrouter_api_key="test", **overrides)
    return planner


def bip_clip(start, end, payoff, resolves=None, **extra):
    return {
        "start_time": start, "end_time": end, "summary": "Pitbulls on kittens", "kind": "laughter",
        "opening": "He wrecks the first one", "payoff": "like pitbulls on kittens", "payoff_time": payoff,
        "resolves_at": resolves, "tags": [], "emphasis": ["pitbulls"],
        "scores": {k: 8 for k in BIP_RUBRIC_DIMENSIONS}, **extra,
    }


def run_plan(planner, clips, *, preset="build-in-public", peaks=None, frames=None, transcript=None,
             min_duration_seconds=15, max_duration_seconds=90, **kwargs):
    """Plan with a canned model answer; returns (response, the messages the model was sent, the payload).

    `planner.calls_made` counts the model calls.
    """
    sent = {}
    planner.calls_made = 0

    async def fake_call(model, messages, fallback_models=None):
        planner.calls_made += 1
        sent["messages"] = messages
        sent["payload"] = planner._build_request_payload(model, fallback_models or [], messages)
        content = json.dumps({"insights": "stream", "clips": clips})
        return ({"model": model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}]},
                {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "cost": 0.0})

    planner._call_openrouter = fake_call
    result = asyncio.run(planner.plan_clips(
        transcript_result=TranscriptionResult(segments=transcript or words_transcript(), full_text=""),
        video_metadata=SimpleNamespace(duration_seconds=300), max_clips=3, auto_clip_count=False,
        min_duration_seconds=min_duration_seconds, max_duration_seconds=max_duration_seconds,
        content_preset=preset, audio_peaks=peaks, frames=frames, **kwargs))
    return result, sent.get("messages"), sent.get("payload")


def system_text(messages):
    return messages[0]["content"]


def user_text(messages):
    return "\n".join(part["text"] for part in messages[1]["content"] if part["type"] == "text")


class TestPresetPromptPath:
    def test_the_preset_replaces_the_podcast_framing_and_the_guru_examples(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        prompt = system_text(messages)
        assert "build-in-public live stream" in prompt
        for gone in ("$50K", "97% of people", "quotable", "Podcast/Interview", "viral", "Nobody talks about this",
                     "Have you ever wondered", "AI-Clipping-Agent"):
            assert gone not in prompt, gone
        assert "No guru framing, no money claims" in prompt
        assert "Gameplay action" in prompt and "never a reason by itself" in prompt

    def test_the_prompt_carries_the_build_in_public_rubric(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        prompt = system_text(messages)
        for needed in ("LAUGHTER", "EXCITEMENT AND HYPE", "BREAKTHROUGH", "HONEST FAIL, THEN THE FIX",
                       "EARNED MOTIVATION", "only when it is funny or shocking", "HOOKS ARE EARNED",
                       "must deliver exactly what the opening promises", "within about one second",
                       "stranger gets the context", "still resolving"):
            assert needed in prompt, needed

    def test_the_prompt_ends_a_clip_on_the_first_line_that_lands_and_asks_for_the_exact_words(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        prompt = system_text(messages)
        for needed in ("End on the FIRST line that lands", "a second joke, a callback or riff on the same joke",
                       "shorter and tighter wins", "never two stitched into one", "quote them, never paraphrase",
                       "never off the end of the clip", "cut it back to the first line that landed"):
            assert needed in prompt, needed

    def test_the_length_rule_keeps_the_platform_range_and_allows_for_pacing(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        prompt = system_text(messages)
        assert "MUST be 15 to 90 seconds" in prompt and "at least 17 seconds" in prompt
        assert "Most funny clips run 10 to 30 seconds" in prompt

    def test_no_preset_leaves_the_upstream_prompt_untouched(self):
        _, messages, payload = run_plan(make_planner(), [{**bip_clip(20, 40, 38.0), "scores": {
            k: 8 for k in ("hook", "standalone", "arc", "quotability", "ending")}}], preset=None,
            peaks=[AudioPeak(30_000, 32_000, 15.0)])
        assert system_text(messages) == make_planner()._build_system_prompt(3, 15, 90, None)
        assert "loud moment" not in user_text(messages)
        assert payload["response_format"]["json_schema"]["schema"] == clip_plan_schema(False)
        assert "payoff_time" not in json.dumps(payload["response_format"])

    def test_the_schema_asks_for_the_payoff_fields_and_the_energy_score(self):
        _, _, payload = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        item = payload["response_format"]["json_schema"]["schema"]["properties"]["clips"]["items"]
        for field in ("kind", "opening", "payoff", "payoff_time", "resolves_at"):
            assert field in item["required"]
        assert list(item["properties"]["scores"]["properties"]) == list(BIP_RUBRIC_DIMENSIONS)
        assert item["properties"]["kind"]["enum"] == list(BIP_MOMENT_KINDS)
        assert item["properties"]["resolves_at"]["type"] == ["number", "null"]

    def test_peaks_appear_as_events_in_time_order_inside_the_transcript(self):
        peaks = [AudioPeak(30_050, 32_000, 14.0), AudioPeak(100_000, 101_500, 8.0)]
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)], peaks=peaks)
        text = user_text(messages)
        lines = text.splitlines()
        first = next(i for i, line in enumerate(lines) if "loud moment, strong, +14 dB" in line)
        second = next(i for i, line in enumerate(lines) if "loud moment, moderate, +8 dB" in line)
        before = next(i for i, line in enumerate(lines) if line.startswith("[30.0 - "))
        after = next(i for i, line in enumerate(lines) if line.startswith("[30.5 - ") or line.startswith("[35.0 - "))
        assert before < first < after < second
        assert "Audio events" in system_text(messages)

    def test_without_peaks_or_frames_the_prompt_does_not_claim_them(self):
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)])
        prompt = system_text(messages)
        assert "Audio events" not in prompt and "Contact sheets" not in prompt

    def test_frames_ride_in_the_same_call_with_their_own_labels(self, tmp_path):
        path = tmp_path / "sheet.jpg"
        Image.new("RGB", (64, 36), (1, 2, 3)).save(path)
        sheet = VisionFrame(timestamp_ms=0, file_path=str(path), width=64, height=36, label="Contact sheet 1: 9 frames")
        _, messages, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0)], frames=[sheet])
        parts = messages[1]["content"]
        assert any(p["type"] == "image_url" for p in parts)
        assert "Contact sheet 1: 9 frames" in user_text(messages)
        assert "Contact sheets of frames" in system_text(messages)

    def test_a_single_planner_call_serves_the_whole_plan(self):
        planner = make_planner()
        result, _, _ = run_plan(planner, [bip_clip(20, 40, 38.0), bip_clip(100, 120, 118.0)],
                                peaks=[AudioPeak(30_000, 32_000, 14.0)])
        assert planner.calls_made == 1 and result.api_costs.attempts == 1 and len(result.segments) == 2

    def test_an_unknown_preset_is_refused_before_any_call(self):
        with pytest.raises(IntelligencePlanningError) as refused:
            run_plan(make_planner(), [], preset="podcast-ish")
        assert not refused.value.retryable

    def test_a_longform_edit_ignores_the_preset(self):
        _, messages, _ = run_plan(make_planner(), [], preset="build-in-public", aspect_ratio="16:9", min_duration_seconds=300,
                                  max_duration_seconds=900, transcript=words_transcript(count=4000))
        assert "senior YouTube editor" in system_text(messages)
        assert "build-in-public live stream" not in system_text(messages)

    def test_scores_use_the_preset_dimensions(self):
        result, _, _ = run_plan(make_planner(), [bip_clip(20, 40, 38.0, scores={
            "hook": 10, "standalone": 10, "arc": 10, "energy": 0, "ending": 10})])
        assert result.segments[0].virality_score == 0.8


# --------------------------------------------------------------------------------------------------------------------
# Payoff boundaries
# --------------------------------------------------------------------------------------------------------------------

class TestFitPayoffWindow:
    def fit(self, start, end, payoff, resolves=None, transcript=None, **kwargs):
        return fit_payoff_window(round(start * 1000), round(end * 1000), payoff, resolves,
                                 transcript if transcript is not None else words_transcript(),
                                 kwargs.pop("min_ms", 15_000), kwargs.pop("max_ms", 90_000), **kwargs)

    def test_a_clip_that_rolls_on_is_cut_within_a_second_of_the_punchline(self):
        # words are 0.1 s apart; the punchline is the word ending at 30.4 s
        window = self.fit(10.0, 70.0, 30.4)
        assert window.payoff_ms == 30_400
        assert 30_400 <= window.end_ms <= 30_400 + PAYOFF_MAX_TAIL_MS
        assert window.start_ms == 10_000

    def test_it_stops_before_speech_that_follows_the_payoff(self):
        transcript = gapped_transcript()  # `stop.` ends 13.4 s, `Would` starts 15.0 s
        window = self.fit(0, 40, 13.4, transcript=transcript, min_ms=10_000)
        assert window.end_ms == 13_400 + PAYOFF_TAIL_MS
        # speech right after: stops before it, with room for the renderer's own audio padding
        window = fit_payoff_window(0, 40_000, 12.9, None, [
            TranscriptSegment(0, 13_500, "x", words=[TranscriptWord("a", 12_500, 12_900), TranscriptWord("b", 13_100, 13_500)]),
        ], 10_000, 90_000)
        assert window.end_ms <= 13_100 - 150 - 1 and window.end_ms >= 12_900

    def test_a_clip_that_ends_before_the_payoff_lands_is_extended_to_it(self):
        window = self.fit(10.0, 21.0, 22.0, transcript=gapped_transcript(), min_ms=5_000)
        # payoff 22.0 sits in a gap: the clip now ends right after it
        assert window.end_ms == 22_000 + PAYOFF_TAIL_MS

    def test_a_beat_still_resolving_is_let_finish_then_cut(self):
        window = self.fit(10.0, 60.0, 30.4, resolves=36.4)
        assert window.resolves_ms == 36_400
        assert 36_400 <= window.end_ms <= 36_400 + PAYOFF_MAX_TAIL_MS

    def test_a_resolving_time_that_is_far_away_is_ignored(self):
        window = self.fit(10.0, 60.0, 30.4, resolves=200.0)
        assert window.resolves_ms is None and window.end_ms <= 30_400 + PAYOFF_MAX_TAIL_MS

    def test_a_resolving_time_before_the_payoff_is_ignored(self):
        assert self.fit(10.0, 60.0, 30.4, resolves=20.0).resolves_ms is None

    def test_a_payoff_inside_a_word_lets_the_word_finish(self):
        window = self.fit(10.0, 60.0, 30.2)  # word [30.0, 30.4]
        assert window.payoff_ms == 30_400

    def test_a_time_right_at_a_words_start_means_the_word_before(self):
        window = self.fit(10.0, 60.0, 30.55)  # word 61 starts 30.5: 50 ms in, inside the rounding tolerance
        assert window.payoff_ms == 30_550

    def test_a_short_clip_moves_its_in_point_earlier_and_never_rolls_the_end_on(self):
        window = self.fit(25.0, 31.0, 30.4)  # 6 s clip, minimum 15 s
        assert window.end_ms <= 30_400 + PAYOFF_MAX_TAIL_MS
        assert window.end_ms - window.start_ms >= 15_000
        assert window.start_ms <= 31_000 - 15_000

    def test_the_new_in_point_is_the_start_of_a_transcript_line(self):
        window = self.fit(25.0, 31.0, 30.4)
        assert window.start_ms in {seg.start_time_ms for seg in words_transcript()}

    def test_it_gives_up_when_the_minimum_cannot_be_reached_without_leaving_the_range(self):
        assert self.fit(25.0, 31.0, 30.4, range_start_ms=24_000) is None

    def test_a_clip_over_the_maximum_loses_its_start_not_its_payoff(self):
        window = self.fit(0.0, 120.0, 100.0, max_ms=90_000)
        assert window.end_ms - window.start_ms <= 90_000 and window.start_ms > 0

    @pytest.mark.parametrize("payoff", [None, "12", float("nan"), float("inf"), True, 1.0, 500.0])
    def test_no_usable_payoff_time_means_no_change(self, payoff):
        assert self.fit(10.0, 40.0, payoff) is None

    def test_the_end_stays_inside_the_selected_range(self):
        window = self.fit(10.0, 60.0, 30.4, range_end_ms=30_600)
        assert window.end_ms <= 30_600


def spoken_segments(*lines, word_ms=300, step_ms=400):
    """Transcript segments from (start seconds, text) lines: words `step_ms` apart, each `word_ms` long."""
    segments = []
    for start, text in lines:
        words = [TranscriptWord(word, round(start * 1000) + i * step_ms, round(start * 1000) + i * step_ms + word_ms)
                 for i, word in enumerate(text.split())]
        segments.append(TranscriptSegment(words[0].start_time_ms, words[-1].end_time_ms, text, "S1", words))
    return segments


def accents_transcript():
    """A joke, then talk that follows it: the line ends at 26.8 s and `man.` ends at 30.4 s."""
    return spoken_segments((14.3, "I got to work on my accents."), (17.2, "Viewers love people with accents."),
                           (24.9, "But you don't have one."), (27.3, "Yeah, that's a relatively good point, man."))


class TestPayoffTextIsEvidenceForThePayoffTime:
    LINE_END_MS = 24_900 + 4 * 400 + 300  # `one.` is the fifth word of "But you don't have one."

    def words(self):
        return [w for seg in accents_transcript() for w in seg.words]

    def test_the_quoted_line_is_found_ignoring_case_punctuation_and_apostrophes(self):
        assert locate_payoff_text("but YOU dont have one", self.words(), 14_000, 28_000) == self.LINE_END_MS
        assert locate_payoff_text("But you don't have one.", self.words(), 14_000, 28_000) == self.LINE_END_MS

    def test_a_few_words_of_the_line_are_enough_when_most_of_it_is_found(self):
        # the planner dropped a word of the quote: 4 of 5 words back to back is a match, 2 of 5 is not
        assert locate_payoff_text("you don't have one", self.words(), 14_000, 28_000) == self.LINE_END_MS
        assert locate_payoff_text("you totally don't have it", self.words(), 14_000, 28_000) is None

    def test_a_quote_that_is_not_there_or_is_one_word_finds_nothing(self):
        assert locate_payoff_text("and then the build went green", self.words(), 14_000, 28_000) is None
        assert locate_payoff_text("one", self.words(), 14_000, 28_000) is None
        for bad in (None, 5, "", "   ", ["but you"]):
            assert locate_payoff_text(bad, self.words(), 14_000, 28_000) is None

    def test_a_line_said_before_the_clip_starts_is_not_this_clips_payoff(self):
        # from 26.0 s only "have one" is inside the clip: 2 of 5 words is not a match
        assert locate_payoff_text("But you don't have one", self.words(), 26_000, 28_000) is None

    def test_the_occurrence_nearest_the_claimed_time_wins_when_it_is_said_twice(self):
        words = [w for seg in spoken_segments((10.0, "no way"), (20.0, "no way")) for w in seg.words]
        assert locate_payoff_text("no way", words, 5_000, 21_000) == 20_000 + 400 + 300
        assert locate_payoff_text("no way", words, 5_000, 11_000) == 10_000 + 400 + 300

    def fit(self, claimed_s, text, resolves=None):
        return fit_payoff_window(8_000, 31_000, claimed_s, resolves, accents_transcript(), 15_000, 90_000, payoff_text=text)

    def test_a_time_read_off_the_end_of_the_clip_moves_back_to_the_line_it_quotes(self):
        window = self.fit(30.4, "But you don't have one")
        assert window.payoff_ms == self.LINE_END_MS and window.claimed_payoff_ms == 30_400
        assert self.LINE_END_MS <= window.end_ms <= self.LINE_END_MS + PAYOFF_MAX_TAIL_MS
        assert window.end_ms < 27_300, "the clip stops before the talk that follows the line"

    def test_a_laugh_right_after_the_line_keeps_the_planners_time(self):
        # fewer than PAYOFF_LATER_TALK_MIN_WORDS words between the line and the time: the laugh is landing
        words = spoken_segments((20.0, "But you don't have one."), (21.9, "ha ha"))
        later = round(21.9 * 1000) + 300
        window = fit_payoff_window(8_000, 30_000, later / 1000, None, words, 15_000, 90_000, payoff_text="you don't have one")
        assert PAYOFF_LATER_TALK_MIN_WORDS > 2
        assert window.payoff_ms == later and window.claimed_payoff_ms is None

    def test_a_time_that_is_already_at_the_line_or_before_it_is_left_alone(self):
        assert self.fit(self.LINE_END_MS / 1000, "But you don't have one").claimed_payoff_ms is None
        assert self.fit(23.0, "But you don't have one").claimed_payoff_ms is None

    def test_without_a_quote_or_with_a_paraphrase_the_planners_time_stands(self):
        for text in (None, "he has no accent at all"):
            window = self.fit(30.4, text)
            assert window.payoff_ms == 30_400 and window.claimed_payoff_ms is None

    def test_a_resolving_time_still_has_to_follow_the_corrected_payoff(self):
        window = self.fit(30.4, "But you don't have one", resolves=30.4)
        assert window.claimed_payoff_ms == 30_400 and window.resolves_ms == 30_400  # a real later beat is kept
        assert self.fit(30.4, "But you don't have one", resolves=60.0).resolves_ms is None


class TestPayoffThroughThePlanner:
    def test_a_rolling_clip_is_trimmed_and_the_payoff_is_reported(self):
        result, _, _ = run_plan(make_planner(), [bip_clip(10.0, 60.0, 30.4)])
        segment = result.segments[0]
        assert segment.payoff_ms == 30_400
        assert 30_400 <= segment.end_time_ms <= 30_400 + PAYOFF_MAX_TAIL_MS
        assert segment.payoff_text == "like pitbulls on kittens" and segment.moment_kind == "laughter"
        assert segment.opening == "He wrecks the first one"

    def test_the_sentence_snap_does_not_roll_the_end_on_to_the_next_sentence(self):
        # Every segment is a 5 s sentence ending in a full stop. The payoff is its first word: the old snap would run
        # the end forward to the sentence end (34.9 s); with the payoff known the clip ends a moment after the word.
        result, _, _ = run_plan(make_planner(), [bip_clip(10.0, 45.0, 30.4)], transcript=words_transcript(punctuate=True))
        assert result.segments[0].end_time_ms < 32_000

    def test_the_same_clip_without_a_payoff_time_is_snapped_on_to_the_sentence_end(self):
        result, _, _ = run_plan(make_planner(), [{**bip_clip(10.0, 31.0, None), "payoff_time": None}],
                                transcript=words_transcript(punctuate=True))
        assert result.segments[0].end_time_ms == 34_900

    def test_the_plan_ends_on_the_quoted_line_when_the_time_was_read_off_the_end(self):
        clip = {**bip_clip(8.0, 31.0, 30.4), "payoff": "But you don't have one"}
        result, _, _ = run_plan(make_planner(), [clip], transcript=accents_transcript())
        segment = result.segments[0]
        assert segment.payoff_ms == 24_900 + 4 * 400 + 300
        assert segment.end_time_ms < 27_300 and segment.payoff_text == "But you don't have one"

    def test_a_short_funny_clip_gets_more_setup_before_it_and_still_ends_on_the_payoff(self):
        result, _, _ = run_plan(make_planner(), [bip_clip(100.0, 110.0, 108.4)])
        segment = result.segments[0]
        assert segment.end_time_ms - segment.start_time_ms >= 15_000
        assert segment.end_time_ms <= 108_400 + PAYOFF_MAX_TAIL_MS

    def test_a_clip_with_no_usable_payoff_keeps_the_upstream_edges_and_snapping(self):
        result, _, _ = run_plan(make_planner(), [{**bip_clip(10.0, 45.0, None), "payoff_time": None}])
        segment = result.segments[0]
        assert segment.payoff_ms is None and segment.end_time_ms >= 45_000

    def test_the_preset_off_never_trims_a_clip(self):
        result, _, _ = run_plan(make_planner(), [{**bip_clip(10.0, 45.0, 30.4), "scores": {
            k: 8 for k in ("hook", "standalone", "arc", "quotability", "ending")}}], preset=None)
        assert result.segments[0].end_time_ms >= 45_000 and result.segments[0].payoff_ms is None


# --------------------------------------------------------------------------------------------------------------------
# Dead air
# --------------------------------------------------------------------------------------------------------------------

def screen_cam_plan(window_ms=30_000):
    return ClipLayoutPlan(shots=[ShotLayout(0, window_ms, LayoutType.SCREEN_CAM)], source_width=1920, source_height=1080)


def talking(*times):
    return [WindowWord(start, end, f"w{index}") for index, (start, end) in enumerate(times)]


def longest_kept_pause(keeps, words):
    """Longest silence between words that survives in the output."""
    out_gap = 0
    for prev, nxt in zip(words, words[1:]):
        removed = sum(
            max(0, min(nxt.start_ms, b) - max(prev.end_ms, a))
            for a, b in zip([0] + [k[1] for k in keeps], [k[0] for k in keeps] + [10 ** 9])
            if a < b)
        out_gap = max(out_gap, (nxt.start_ms - prev.end_ms) - removed)
    return out_gap


class TestDeadAirPacing:
    WORDS = talking((1000, 1400), (2900, 3300), (3400, 3800))  # a 1.5 s pause between the first two words

    def test_tight_pacing_alone_keeps_a_one_and_a_half_second_pause_on_screen_plus_webcam(self):
        # The finding behind max_pause_ms: the screen + webcam limit is 2 s, so this pause is not trimmed.
        keeps = compute_keep_intervals(self.WORDS, 6000, screen_cam_plan(6000))
        assert not any(a < 2000 < b and b < 2800 for a, b in keeps) and longest_kept_pause(keeps, self.WORDS) >= 1500

    def test_the_cap_cuts_that_pause_down_to_the_short_breath(self):
        keeps = compute_keep_intervals(self.WORDS, 6000, screen_cam_plan(6000), pause_cap_ms=1000)
        assert longest_kept_pause(keeps, self.WORDS) <= KEEP_PAUSE_MS + 40

    def test_a_pause_under_the_cap_is_left_alone(self):
        words = talking((1000, 1400), (2200, 2600))  # 0.8 s
        assert compute_keep_intervals(words, 4000, screen_cam_plan(4000), pause_cap_ms=1000)[:1] == [(0, 4000)] or \
            longest_kept_pause(compute_keep_intervals(words, 4000, screen_cam_plan(4000), pause_cap_ms=1000), words) == 800

    def test_a_cap_never_makes_the_limit_looser_than_the_layout(self):
        words = talking((1000, 1400), (2300, 2700))  # 0.9 s on a talking head (limit 700)
        plan = ClipLayoutPlan(shots=[ShotLayout(0, 4000, LayoutType.TALKING_HEAD)], source_width=1920, source_height=1080)
        assert compute_keep_intervals(words, 4000, plan, pause_cap_ms=5000) == compute_keep_intervals(words, 4000, plan)

    def test_a_screen_only_shot_is_never_cut_without_the_cap(self):
        plan = ClipLayoutPlan(shots=[ShotLayout(0, 6000, LayoutType.SCREEN)], source_width=1920, source_height=1080)
        assert compute_keep_intervals(self.WORDS, 6000, plan) == [(0, 6000)]

    def test_the_cap_cuts_a_pause_between_words_on_a_screen_only_shot_but_never_its_lead_in_or_tail(self):
        # Someone is talking, so the silence between two of their words is dead air over a screen recording too.
        # The silence before the first word and after the last one may be the screen doing something: it stays.
        plan = ClipLayoutPlan(shots=[ShotLayout(0, 6000, LayoutType.SCREEN)], source_width=1920, source_height=1080)
        keeps = compute_keep_intervals(self.WORDS, 6000, plan, pause_cap_ms=1000)
        assert longest_kept_pause(keeps, self.WORDS) <= KEEP_PAUSE_MS + 40
        assert keeps[0][0] == 0 and keeps[-1][1] == 6000, "the lead-in (1 s) and the tail (2.2 s) are not cut"

    def test_without_the_option_nothing_changes(self):
        for plan in (None, screen_cam_plan(6000)):
            assert compute_keep_intervals(self.WORDS, 6000, plan) == compute_keep_intervals(self.WORDS, 6000, plan, pause_cap_ms=None)

    def test_laughter_in_a_pause_is_protected_from_the_cut(self):
        protected = range_intervals([(1800_000 + 1600, 1800_000 + 2800)], 1_800_000, 6000)
        keeps = compute_keep_intervals(self.WORDS, 6000, screen_cam_plan(6000), protected=protected, pause_cap_ms=1000)
        assert any(a <= 1600 and b >= 2800 for a, b in keeps), "the whole loud stretch survives"

    def test_range_intervals_clip_to_the_window_and_skip_outside_ones(self):
        assert range_intervals([(0, 500), (9_000, 11_000), (30_000, 31_000)], 10_000, 5_000) == [(0, 1_000)]


# --------------------------------------------------------------------------------------------------------------------
# Pipeline plumbing
# --------------------------------------------------------------------------------------------------------------------

class TestPipelinePlumbing:
    def build(self, monkeypatch, tmp_path, planner_segment, render_payoff=7_300):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        from clip_engine.services.ai_clipping_pipeline import AIClippingPipeline
        from clip_engine.services.rendering_service import RenderResult, RenderingService

        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        settings = pipeline_module.get_settings()
        monkeypatch.setattr(settings, "local_mode", True)
        monkeypatch.setattr(settings, "local_output_dir", str(tmp_path / "out"))
        pipeline = AIClippingPipeline()
        pipeline.local_mode = True
        seen = {"plan": [], "render": [], "frames": [], "peaks": []}
        peaks = [AudioPeak(40_000, 42_000, 14.0)]
        sheet = VisionFrame(timestamp_ms=0, file_path=str(tmp_path / "sheet.jpg"), width=1, height=1, label="sheet")

        async def download(url, output_dir):
            meta = SimpleNamespace(title="T", duration_seconds=300.0, width=1920, height=1080)
            return SimpleNamespace(video_path=str(tmp_path / "src.mp4"), metadata=meta, file_size_bytes=1)

        async def transcribe(video_path, work_dir, keyterms=None, **_range):
            words = [TranscriptWord("hi", 0, 500)]
            return TranscriptionResult(segments=[TranscriptSegment(0, 500, "hi", words=words)], full_text="hi")

        async def plan(**kwargs):
            seen["plan"].append(kwargs)
            return ClipPlanResponse(segments=[planner_segment()], total_clips=1)

        async def render(request):
            seen["render"].append(request)
            open(request.output_path, "wb").write(b"mp4")
            return RenderResult(output_path=request.output_path, file_size_bytes=3, duration_ms=28_000, layout_type="screen",
                                payoff_output_ms=render_payoff if request.payoff_ms is not None else None)

        def detect(video_path, duration, start, end):
            seen["peaks"].append((duration, start, end))
            return peaks

        async def sample(video_path, duration, work_dir, found, start, end):
            seen["frames"].append(found)
            return [sheet]

        monkeypatch.setattr(pipeline.video_downloader, "download_video", download)
        monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
        monkeypatch.setattr(pipeline.intelligence_planner, "plan_clips", plan)
        monkeypatch.setattr(pipeline.rendering_service, "render_clip", render)
        monkeypatch.setattr(pipeline_module, "detect_audio_peaks", detect)
        monkeypatch.setattr(pipeline_module, "sample_planner_frames", sample)
        monkeypatch.setattr(settings.__class__, "temp_directory", property(lambda self: str(tmp_path / "work")))
        monkeypatch.setattr(pipeline, "_update_progress", lambda *args, **kwargs: None)
        return pipeline, seen, peaks, sheet

    def segment(self):
        segment = ClipPlanSegment(5_000, 30_000, 0.9)
        segment.summary = "Pitbulls"
        segment.payoff_ms, segment.payoff_text, segment.moment_kind, segment.opening = 28_400, "pitbulls on kittens", "laughter", "wrecks him"
        return segment

    def test_the_preset_measures_samples_plans_once_and_reports_the_payoff(self, monkeypatch, tmp_path):
        from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest, JobStatus
        pipeline, seen, peaks, sheet = self.build(monkeypatch, tmp_path, self.segment)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="on", content_preset="build-in-public", max_pause_ms=1000)))
        assert done.status == JobStatus.COMPLETED
        assert len(seen["plan"]) == 1, "one planner call"
        assert seen["plan"][0]["content_preset"] == "build-in-public" and seen["plan"][0]["audio_peaks"] == peaks
        assert seen["plan"][0]["frames"] == [sheet] and seen["frames"] == [peaks]
        request = seen["render"][0]
        assert request.payoff_ms == 28_400 and request.protected_ranges_ms == [(40_000, 42_000)] and request.max_pause_ms == 1000
        picker = done.output.metrics["clip_layouts"][0]["picker"]
        assert picker == {"kind": "laughter", "opening": "wrecks him", "payoff_text": "pitbulls on kittens",
                          "payoff_ms": 7_300, "payoff_source_ms": 28_400, "resolves_source_ms": None,
                          "laugh_end_source_ms": None, "window_start_source_ms": 0, "keeps_ms": [], "speed": 1.0,
                          "skip_source_ms": []}
        plan = json.load(open(done.output.plan_url.replace("file://", "")))
        assert plan["planning_signals"]["content_preset"] == "build-in-public"
        assert plan["planning_signals"]["audio_peaks"] == [{"start_ms": 40_000, "end_ms": 42_000, "db_over": 14.0}]
        assert plan["planning_signals"]["planner_sheets"] == 1
        assert plan["planning_signals"]["notes"] == [], "a clean run has nothing to say about missing signals"

    def test_without_the_preset_nothing_is_measured_or_sampled_and_no_picker_record_exists(self, monkeypatch, tmp_path):
        from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest
        pipeline, seen, _, _ = self.build(monkeypatch, tmp_path, lambda: ClipPlanSegment(5_000, 30_000, 0.9))
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="off")))
        assert seen["peaks"] == [] and seen["frames"] == []
        assert seen["plan"][0]["content_preset"] is None and seen["plan"][0]["audio_peaks"] == []
        assert seen["render"][0].protected_ranges_ms == [] and seen["render"][0].max_pause_ms is None
        assert done.output.metrics["clip_layouts"][0]["picker"] is None

    def test_failed_measuring_or_sampling_still_plans_from_the_words(self, monkeypatch, tmp_path):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest, JobStatus
        pipeline, seen, _, _ = self.build(monkeypatch, tmp_path, self.segment)
        monkeypatch.setattr(pipeline_module, "detect_audio_peaks", lambda *a: [])

        async def no_frames(*args):
            return []

        monkeypatch.setattr(pipeline_module, "sample_planner_frames", no_frames)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="bare", content_preset="build-in-public")))
        assert done.status == JobStatus.COMPLETED
        assert seen["plan"][0]["audio_peaks"] == [] and seen["plan"][0]["frames"] == []


class TestRenderPayoffTime:
    """The payoff time on the rendered file's own timeline, through the real render path's pacing cuts."""

    def render(self, monkeypatch, tmp_path, words=None, **request_fields):
        from clip_engine.services.rendering_service import RenderRequest, RenderingService

        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        service = RenderingService()

        async def dims(_path):
            return 1920, 1080

        async def plan_layout(request, src_w, src_h, window_start_ms, window_ms):
            return ClipLayoutPlan([ShotLayout(0, window_ms, LayoutType.SCREEN_CAM)], 1920, 1080)

        async def render_edit(request, *args):
            open(request.output_path, "wb").write(b"\0" * 64)

        monkeypatch.setattr(service, "_get_video_dimensions", dims)
        monkeypatch.setattr(service, "_plan_layout", plan_layout)
        monkeypatch.setattr(service, "_render_edit", render_edit)
        words = words or [TranscriptWord("a", 20_000, 20_400), TranscriptWord("b", 24_000, 24_400),
                          TranscriptWord("c", 29_600, 30_000)]  # a 3.6 s pause, then a 5.2 s pause
        request = RenderRequest(
            video_path="src.mp4", output_path=str(tmp_path / "clip.mp4"), start_time_ms=20_000, end_time_ms=34_000,
            source_width=1920, source_height=1080,
            transcript_segments=[TranscriptSegment(words[0].start_time_ms, words[-1].end_time_ms, "x", words=words)],
            **{"pacing": "tight", **request_fields})
        return asyncio.run(service.render_clip(request))

    def test_the_payoff_moves_earlier_by_the_dead_air_cut_before_it(self, monkeypatch, tmp_path):
        # window starts 150 ms before the clip; the payoff at 30.0 s is 10.15 s in. Two pauses are cut before it
        # (3.6 s -> ~0.26 s, 5.2 s -> ~0.26 s), so it lands near 10.15 - 3.34 - 4.94 = 1.9 s.
        result = self.render(monkeypatch, tmp_path, payoff_ms=30_000)
        assert 1_700 <= result.payoff_output_ms <= 2_100

    def test_with_natural_pacing_it_is_just_the_padded_offset(self, monkeypatch, tmp_path):
        result = self.render(monkeypatch, tmp_path, payoff_ms=30_000, pacing="natural")
        assert result.payoff_output_ms == 30_000 - 19_850

    def test_the_cap_cuts_a_pause_the_default_keeps(self, monkeypatch, tmp_path):
        # A one-and-a-half-second pause in speech on screen + webcam: tight pacing alone keeps it (limit 2 s);
        # with max_pause_ms=1000 it is cut down to a breath, so the clip comes out about 1.2 s shorter.
        words = [TranscriptWord("a", 20_000, 20_400), TranscriptWord("b", 21_900, 22_300),
                 TranscriptWord("c", 22_400, 33_700)]
        default = self.render(monkeypatch, tmp_path, words=words)
        capped = self.render(monkeypatch, tmp_path, words=words, max_pause_ms=1000)
        assert 1_000 <= default.duration_ms - capped.duration_ms <= 1_500

    def test_a_loud_stretch_inside_a_pause_keeps_that_stretch(self, monkeypatch, tmp_path):
        # A 2.6 s pause is cut by default; laughter measured inside it (21.0 to 22.5 s) is not dead air.
        words = [TranscriptWord("a", 20_000, 20_400), TranscriptWord("b", 23_000, 23_400),
                 TranscriptWord("c", 23_500, 33_700)]
        plain = self.render(monkeypatch, tmp_path, words=words)
        protected = self.render(monkeypatch, tmp_path, words=words, protected_ranges_ms=[(21_000, 22_500)])
        assert 1_200 <= protected.duration_ms - plain.duration_ms <= 1_800

    def test_without_a_payoff_the_result_has_none(self, monkeypatch, tmp_path):
        assert self.render(monkeypatch, tmp_path).payoff_output_ms is None

    def test_a_faster_clip_maps_it_through_the_speed(self, monkeypatch, tmp_path):
        result = self.render(monkeypatch, tmp_path, payoff_ms=30_000, pacing="natural", video_speed=2.0)
        assert result.payoff_output_ms == round((30_000 - 19_850) / 2)

    def test_the_result_carries_what_a_caller_needs_to_put_source_words_on_the_files_timeline(self, monkeypatch, tmp_path):
        from clip_engine.services.clip_editor import TimeMap
        result = self.render(monkeypatch, tmp_path, payoff_ms=30_000)
        assert result.window_start_ms == 19_850 and result.video_speed == 1.0
        assert len(result.keep_intervals_ms) >= 3, "two long pauses were cut"
        # a source instant mapped through the reported keeps lands where the render reports the payoff
        window_map = TimeMap(result.keep_intervals_ms)
        assert window_map.to_output_clamped(30_000 - result.window_start_ms) == result.payoff_output_ms
        assert window_map.output_ms == result.duration_ms

    def test_natural_pacing_reports_one_keep_covering_the_window(self, monkeypatch, tmp_path):
        result = self.render(monkeypatch, tmp_path, pacing="natural")
        assert len(result.keep_intervals_ms) == 1 and result.keep_intervals_ms[0] == (0, result.duration_ms)


class TestBridgeContract:
    def test_the_job_fields_are_validated_and_delivered(self):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "bridge"))
        import bridge_runner

        base = {"contract_version": 2, "job_id": "j1", "video_url": "https://example.com/v", "layout_vision_enabled": True}
        assert bridge_runner.validate_config({**base, "content_preset": "build-in-public", "max_pause_ms": 1000})
        for bad in ({"content_preset": "podcast"}, {"content_preset": 5}, {"max_pause_ms": 100}, {"max_pause_ms": 6000},
                    {"max_pause_ms": 1000.5}, {"max_pause_ms": True}, {"max_pause_ms": "1000"}):
            with pytest.raises(ValueError):
                bridge_runner.validate_config({**base, **bad})


# --------------------------------------------------------------------------------------------------------------------
# Optional signals never fail the job
# --------------------------------------------------------------------------------------------------------------------

class TestOptionalSignalsNeverFailTheJob:
    """Peaks and planner frames are optional evidence: any failure inside them plans from the words, with a note."""

    def build(self, monkeypatch, tmp_path):
        helper = TestPipelinePlumbing()
        pipeline, seen, _, _ = helper.build(monkeypatch, tmp_path, helper.segment)
        steps = []
        monkeypatch.setattr(pipeline, "_update_progress", lambda job_id, status, pct, step, *a, **k: steps.append(step))
        return pipeline, seen, steps

    def run_job(self, pipeline, job_id):
        from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest
        return asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="fixture.mp4", job_id=job_id, content_preset="build-in-public")))

    def notes_of(self, done):
        return json.load(open(done.output.plan_url.replace("file://", "")))["planning_signals"]["notes"]

    def use_real_helpers(self, monkeypatch):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        monkeypatch.setattr(pipeline_module, "detect_audio_peaks", peaks_module.detect_audio_peaks)
        monkeypatch.setattr(pipeline_module, "sample_planner_frames", planner_frames.sample_planner_frames)

    def completed_words_only(self, done, seen):
        from clip_engine.services.ai_clipping_pipeline import JobStatus
        assert done.status == JobStatus.COMPLETED
        assert len(seen["plan"]) == 1 and len(seen["render"]) == 1
        assert seen["plan"][0]["frames"] == []

    def test_a_planner_frames_folder_that_cannot_be_made_still_plans_from_the_words(self, monkeypatch, tmp_path):
        pipeline, seen, steps = self.build(monkeypatch, tmp_path)
        self.use_real_helpers(monkeypatch)
        monkeypatch.setattr(peaks_module, "measure_levels", lambda *args: np.full(600, -35.0))  # quiet: no peaks
        original = pipeline.transcription_service.transcribe

        async def transcribe(video_path, work_dir, **kwargs):
            # a real filesystem failure: a plain file where the sampler wants its folder
            (Path(work_dir) / "planner_frames").write_text("occupied")
            return await original(video_path, work_dir, **kwargs)

        monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
        done = self.run_job(pipeline, "frames-dir")
        self.completed_words_only(done, seen)
        assert any("planner frames unavailable" in note for note in self.notes_of(done))
        assert any("planner frames unavailable" in step for step in steps), "the note is shown in the job progress"

    @pytest.mark.parametrize("error", [ValueError("reduction"), RuntimeError("odd audio"), MemoryError(), KeyError("x")])
    def test_an_analysis_error_in_the_peak_numpy_work_still_plans_from_the_words(self, monkeypatch, tmp_path, error):
        pipeline, seen, steps = self.build(monkeypatch, tmp_path)
        self.use_real_helpers(monkeypatch)
        monkeypatch.setattr(peaks_module, "measure_levels", lambda *args: np.full(600, -35.0))

        def failed(*args, **kwargs):
            raise error

        monkeypatch.setattr(peaks_module.np, "median", failed)

        async def no_frames(*args):
            return []

        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        monkeypatch.setattr(pipeline_module, "sample_planner_frames", no_frames)
        done = self.run_job(pipeline, "numpy-error")
        self.completed_words_only(done, seen)
        assert seen["plan"][0]["audio_peaks"] == []
        assert any("audio peaks unavailable" in note and type(error).__name__ in note for note in self.notes_of(done))
        assert any("audio peaks unavailable" in step for step in steps)

    def test_an_ffmpeg_failure_in_the_audio_measurement_still_plans_from_the_words(self, monkeypatch, tmp_path):
        from clip_engine.services.media_process import MediaProcessError
        pipeline, seen, _ = self.build(monkeypatch, tmp_path)
        self.use_real_helpers(monkeypatch)

        def broken(*args):
            raise MediaProcessError("ffmpeg died")

        monkeypatch.setattr(peaks_module, "measure_levels", broken)
        done = self.run_job(pipeline, "ffmpeg-error")
        assert done.status.value == "completed" and len(seen["plan"]) == 1
        assert any("audio peaks unavailable" in note for note in self.notes_of(done))

    def test_a_contact_sheet_failure_other_than_an_image_error_still_plans_from_the_words(self, monkeypatch, tmp_path):
        pipeline, seen, _ = self.build(monkeypatch, tmp_path)
        self.use_real_helpers(monkeypatch)
        monkeypatch.setattr(peaks_module, "measure_levels", lambda *args: np.full(600, -35.0))
        monkeypatch.setattr(planner_frames, "_sample_one", lambda video, output, time_s, width: (output.write_bytes(b"x"), True)[1])

        def exploding(*args, **kwargs):
            raise RuntimeError("sheet builder blew up")

        monkeypatch.setattr(planner_frames, "build_contact_sheets", exploding)
        done = self.run_job(pipeline, "sheet-error")
        self.completed_words_only(done, seen)
        assert any("planner frames unavailable (RuntimeError)" in note for note in self.notes_of(done))

    def test_a_signal_stage_that_raises_past_its_own_guard_is_still_only_a_note(self, monkeypatch, tmp_path):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        pipeline, seen, _ = self.build(monkeypatch, tmp_path)

        def explode(*args):
            raise OSError("disk went away")

        async def explode_async(*args):
            raise RuntimeError("sampler bug")

        monkeypatch.setattr(pipeline_module, "detect_audio_peaks", explode)
        monkeypatch.setattr(pipeline_module, "sample_planner_frames", explode_async)
        done = self.run_job(pipeline, "stage-error")
        self.completed_words_only(done, seen)
        notes = self.notes_of(done)
        assert any("audio peaks unavailable (OSError)" in n for n in notes)
        assert any("planner frames unavailable (RuntimeError)" in n for n in notes)

    def test_a_cancelled_job_is_not_swallowed_by_the_signal_guard(self, monkeypatch, tmp_path):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        pipeline, seen, _ = self.build(monkeypatch, tmp_path)

        async def cancelled(*args):
            raise asyncio.CancelledError()

        monkeypatch.setattr(pipeline_module, "sample_planner_frames", cancelled)
        with pytest.raises(asyncio.CancelledError):
            self.run_job(pipeline, "cancel")
        assert seen["plan"] == [] and seen["render"] == []

    def test_the_real_helpers_report_the_reason_on_their_empty_result(self, monkeypatch, tmp_path):
        monkeypatch.setattr(peaks_module, "measure_levels", lambda *args: np.full(600, -35.0))

        def failed_median(*args, **kwargs):
            raise ValueError("x")

        monkeypatch.setattr(peaks_module.np, "median", failed_median)
        found = detect_audio_peaks("any.mkv", 60.0)
        assert found == [] and "audio peaks unavailable (ValueError)" in found.note
        (tmp_path / "work").mkdir()
        (tmp_path / "work" / "planner_frames").write_text("occupied")
        sheets = asyncio.run(planner_frames.sample_planner_frames("any.mkv", 60.0, str(tmp_path / "work"), []))
        assert sheets == [] and "planner frames unavailable (" in sheets.note

    def test_a_clean_measurement_carries_no_note(self, monkeypatch):
        monkeypatch.setattr(peaks_module, "measure_levels", lambda *args: levels(60))
        found = detect_audio_peaks("any.mkv", 60.0)
        assert found == [] and getattr(found, "note", None) is None

    @pytest.mark.parametrize("error", [RuntimeError("odd"), MemoryError(), KeyError("k"), OverflowError("big")])
    def test_the_peak_helper_itself_never_raises_whatever_goes_wrong(self, monkeypatch, error):
        def broken(*args):
            raise error

        monkeypatch.setattr(peaks_module, "measure_levels", broken)
        found = detect_audio_peaks("any.mkv", 60.0)
        assert found == [] and type(error).__name__ in found.note

    @pytest.mark.parametrize("error", [RuntimeError("odd"), MemoryError(), KeyError("k"), TypeError("t")])
    def test_the_frame_helper_itself_never_raises_whatever_goes_wrong(self, monkeypatch, tmp_path, error):
        monkeypatch.setattr(planner_frames, "_sample_one", lambda video, output, time_s, width: (output.write_bytes(b"x"), True)[1])

        def broken(*args, **kwargs):
            raise error

        monkeypatch.setattr(planner_frames, "build_contact_sheets", broken)
        sheets = asyncio.run(planner_frames.sample_planner_frames("any.mkv", 60.0, str(tmp_path / "work"), []))
        assert sheets == [] and type(error).__name__ in sheets.note

    def test_a_peak_helper_that_is_cancelled_is_not_swallowed(self, monkeypatch):
        def cancelled(*args):
            raise asyncio.CancelledError()

        monkeypatch.setattr(peaks_module, "measure_levels", cancelled)
        with pytest.raises(asyncio.CancelledError):
            detect_audio_peaks("any.mkv", 60.0)


# --------------------------------------------------------------------------------------------------------------------
# The pause cap never deletes speech
# --------------------------------------------------------------------------------------------------------------------

def kept_ms(keeps, start, end):
    """Milliseconds of [start, end) that survive in `keeps`."""
    return sum(max(0, min(b, end) - max(a, start)) for a, b in keeps)


class TestPauseCapNeverDeletesSpeech:
    CONTINUOUS = [WindowWord(t, t + 400, "speaking") for t in range(4000, 20000, 500)]

    def test_words_inside_a_sustained_word_are_one_span_of_speech(self):
        # A reviewer's repro: a sustained utterance [0, 4000] with overlapping words [500, 1000] and [2500, 3000].
        words = [WindowWord(0, 4000, "nooooo"), WindowWord(500, 1000, "wait"), WindowWord(2500, 3000, "what"), *self.CONTINUOUS]
        plan = screen_cam_plan(20_000)
        assert compute_keep_intervals(words, 20_000, plan) == [(0, 20_000)]
        keeps = compute_keep_intervals(words, 20_000, plan, pause_cap_ms=1000)
        assert kept_ms(keeps, 0, 4000) == 4000, "not one millisecond of the sustained word is cut"
        assert keeps == [(0, 20_000)]

    def test_overlapping_words_chain_into_one_span(self):
        words = [WindowWord(0, 1500, "a"), WindowWord(1000, 2600, "b"), WindowWord(2300, 4000, "c"), *self.CONTINUOUS]
        keeps = compute_keep_intervals(words, 20_000, screen_cam_plan(20_000), pause_cap_ms=1000)
        assert kept_ms(keeps, 0, 4000) == 4000

    def test_a_short_word_nested_in_a_long_one_does_not_hide_the_long_ones_end(self):
        # The last word to START is nested in an earlier long one: the tail silence is measured from the long word's end.
        words = [WindowWord(1000, 9000, "long"), WindowWord(2000, 2500, "nested")]
        keeps = compute_keep_intervals(words, 20_000, screen_cam_plan(20_000), pause_cap_ms=1000)
        assert kept_ms(keeps, 1000, 9000) == 8000
        assert kept_ms(keeps, 9000, 20_000) < 11_000, "the real tail silence is still trimmed"

    def test_a_real_pause_between_spans_is_still_capped(self):
        words = [WindowWord(0, 2000, "one"), WindowWord(500, 800, "inner"), WindowWord(4000, 4400, "two"), WindowWord(4400, 5000, "three")]
        keeps = compute_keep_intervals(words, 6000, screen_cam_plan(6000), pause_cap_ms=1000)
        assert kept_ms(keeps, 0, 2000) == 2000 and kept_ms(keeps, 4000, 5000) == 1000
        assert kept_ms(keeps, 2000, 4000) <= KEEP_PAUSE_MS + 40, "the 2 s pause after the span is cut to a short breath"

    def test_input_order_does_not_change_the_answer(self):
        words = [WindowWord(0, 4000, "nooooo"), WindowWord(500, 1000, "wait"), WindowWord(2500, 3000, "what"), *self.CONTINUOUS]
        plan = screen_cam_plan(20_000)
        assert compute_keep_intervals(list(reversed(words)), 20_000, plan, pause_cap_ms=1000) == \
            compute_keep_intervals(words, 20_000, plan, pause_cap_ms=1000)

    def test_a_filler_inside_a_real_gap_is_still_removed(self):
        words = [WindowWord(0, 800, "so"), WindowWord(900, 1300, "um"), WindowWord(2600, 3000, "yes")]
        keeps = compute_keep_intervals(words, 4000, screen_cam_plan(4000), pause_cap_ms=1000)
        assert kept_ms(keeps, 900, 1300) == 0

    def test_the_overlapping_clip_keeps_all_its_content_through_the_real_render_graph(self, tmp_path):
        from tests import test_av_sync as av
        from clip_engine.services.rendering_service import RenderRequest, RenderingService

        if not (av.FFMPEG and av.FFPROBE):
            pytest.skip("FFmpeg and FFprobe required")
        words = [WindowWord(0, 4000, "nooooo"), WindowWord(500, 1000, "wait"), WindowWord(2500, 3000, "what"), *self.CONTINUOUS]
        plan = screen_cam_plan(20_000)
        parser = av.TranscriptionService.__new__(av.TranscriptionService)
        parsed = parser._parse_openrouter_response({"text": "speech", "words": [
            {"word": w.text, "start": w.start_ms / 1000, "end": w.end_ms / 1000} for w in words]}, 20)
        request = RenderRequest(video_path="fixture.mkv", output_path=str(tmp_path / "unused.mp4"),
                                source_width=64, source_height=64, start_time_ms=0, end_time_ms=20_000,
                                pacing="tight", max_pause_ms=1000, transcript_segments=parsed.segments)
        keeps = RenderingService._keep_intervals(request, plan, 0, 20_000)
        assert keeps == [(0, 20_000)]
        source = av.source(tmp_path, duration=20)
        output = av.render(source, tmp_path, duration=20, keeps=keeps)
        flashes, beeps = av.events(output)
        assert len(flashes) == len(beeps) == 20, "all 20 content markers survive (a reviewer's repro lost one)"
        assert float(np.max(np.abs(flashes - beeps))) < 1 / 30 + 0.006


# --------------------------------------------------------------------------------------------------------------------
# First joke that lands, unless a bigger laugh follows within 5 s
# --------------------------------------------------------------------------------------------------------------------

def joke_transcript():
    """Words every 0.5 s up to the punchline word ending at 19.9 s, silence, then the next sentence at 40 s."""
    first = [TranscriptWord(f"w{i}", i * 500, i * 500 + 400) for i in range(40)]
    later = [TranscriptWord(f"n{i}", 40_000 + i * 500, 40_400 + i * 500) for i in range(4)]
    return [TranscriptSegment(s[0].start_time_ms, s[-1].end_time_ms, " ".join(w.word for w in s), "S1", s)
            for s in (first, later)]


JOKE_PAYOFF_MS = 19_900
FIRST_LAUGH = AudioPeak(20_300, 22_000, 10.0)
BIGGER_LAUGH = AudioPeak(23_500, 26_000, 15.0)


class TestBiggerLaughAfterThePayoff:
    """`bigger_laugh_after_payoff`: pure, deterministic, from the payoff time and the measured peaks."""

    def pick(self, *peaks, payoff=JOKE_PAYOFF_MS):
        from clip_engine.services.intelligence_planner import bigger_laugh_after_payoff
        return bigger_laugh_after_payoff(payoff, list(peaks))

    def test_no_peaks_means_the_clip_ends_at_the_joke(self):
        assert self.pick() is None

    def test_a_bigger_laugh_within_five_seconds_is_the_one_to_run_to(self):
        assert self.pick(FIRST_LAUGH, BIGGER_LAUGH) == BIGGER_LAUGH

    def test_a_bigger_laugh_that_starts_after_five_seconds_is_ignored(self):
        late = AudioPeak(JOKE_PAYOFF_MS + 5_001, JOKE_PAYOFF_MS + 8_000, 20.0)
        assert self.pick(FIRST_LAUGH, late) is None

    def test_a_laugh_starting_exactly_five_seconds_after_still_counts(self):
        edge = AudioPeak(JOKE_PAYOFF_MS + 5_000, JOKE_PAYOFF_MS + 7_000, 20.0)
        assert self.pick(FIRST_LAUGH, edge) == edge

    def test_a_smaller_or_equal_later_laugh_is_not_bigger(self):
        assert self.pick(FIRST_LAUGH, AudioPeak(23_500, 26_000, 9.0)) is None
        assert self.pick(FIRST_LAUGH, AudioPeak(23_500, 26_000, 10.0)) is None

    def test_without_a_laugh_at_the_joke_any_laugh_inside_the_window_is_bigger(self):
        delayed = AudioPeak(23_000, 24_000, 8.0)
        assert self.pick(delayed) == delayed

    def test_the_strongest_of_several_bigger_laughs_wins_and_the_earliest_on_a_tie(self):
        a, b, c = AudioPeak(23_000, 24_000, 14.0), AudioPeak(23_500, 24_500, 18.0), AudioPeak(24_000, 25_000, 18.0)
        assert self.pick(FIRST_LAUGH, a, b, c) == b

    def test_a_laugh_that_ended_before_the_joke_is_not_its_reaction(self):
        before = AudioPeak(15_000, 17_000, 25.0)
        assert self.pick(before, FIRST_LAUGH) is None, "an earlier laugh is neither the reaction nor a bigger one after it"
        # A quiet earlier laugh must not stand in for the joke's own reaction: the real one (10 dB) outweighs a later 8 dB.
        assert self.pick(AudioPeak(15_000, 17_000, 5.0), FIRST_LAUGH, AudioPeak(23_500, 26_000, 8.0)) is None

    def test_a_laugh_already_going_at_the_payoff_is_the_reaction(self):
        going = AudioPeak(19_000, 21_000, 10.0)
        assert self.pick(going, BIGGER_LAUGH) == BIGGER_LAUGH
        assert self.pick(going, AudioPeak(20_500, 21_500, 9.0)) is None

    def test_a_reaction_that_starts_late_does_not_count_as_the_jokes_laugh(self):
        # starts 2.5 s after the payoff: not the joke's own reaction, so on its own it is "a laugh within 5 s"
        late_reaction = AudioPeak(JOKE_PAYOFF_MS + 2_500, JOKE_PAYOFF_MS + 4_000, 10.0)
        assert self.pick(late_reaction) == late_reaction

    def test_the_answer_does_not_depend_on_the_order_of_the_peaks(self):
        assert self.pick(BIGGER_LAUGH, FIRST_LAUGH) == self.pick(FIRST_LAUGH, BIGGER_LAUGH) == BIGGER_LAUGH


class TestJokeEndingRuleInTheWindow:
    def fit(self, peaks, kind="laughter", start=5.0, end=20.5, payoff=19.9, transcript=None, resolves=None, **kwargs):
        return fit_payoff_window(round(start * 1000), round(end * 1000), payoff, resolves,
                                 transcript if transcript is not None else joke_transcript(), 15_000, 90_000,
                                 peaks=peaks, kind=kind, **kwargs)

    def test_no_bigger_laugh_ends_at_the_first_joke(self):
        window = self.fit([FIRST_LAUGH])
        assert window.payoff_ms == JOKE_PAYOFF_MS and window.laugh_end_ms is None
        assert JOKE_PAYOFF_MS <= window.end_ms <= JOKE_PAYOFF_MS + PAYOFF_TAIL_MS

    def test_a_bigger_laugh_within_five_seconds_ends_the_clip_after_that_laugh(self):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH])
        assert window.payoff_ms == JOKE_PAYOFF_MS, "the punchline time stays the first joke's"
        assert window.laugh_end_ms == 26_000
        assert window.end_ms == 26_000 + PAYOFF_TAIL_MS

    def test_a_bigger_laugh_after_five_seconds_leaves_the_end_at_the_first_joke(self):
        late = AudioPeak(JOKE_PAYOFF_MS + 5_500, JOKE_PAYOFF_MS + 8_000, 20.0)
        window = self.fit([FIRST_LAUGH, late])
        assert JOKE_PAYOFF_MS <= window.end_ms <= JOKE_PAYOFF_MS + PAYOFF_TAIL_MS and window.laugh_end_ms is None

    def test_the_planners_own_longer_end_is_cut_back_to_the_laugh_plus_a_second(self):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], end=39.0)
        assert window.end_ms == 26_000 + PAYOFF_TAIL_MS

    def test_a_planner_end_before_the_laugh_ends_is_extended_to_it(self):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], end=20.2)
        assert window.end_ms >= 26_000

    def test_speech_that_starts_during_the_tail_still_stops_the_clip_before_it(self):
        words = joke_transcript()
        words[1].words[0] = TranscriptWord("n0", 26_500, 26_900)
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], transcript=words)
        assert 26_000 <= window.end_ms <= 26_500 - 150 - 1

    def test_a_range_that_ends_inside_the_laugh_ends_the_clip_at_the_first_joke_instead_of_dropping_it(self):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], range_end_ms=25_000)
        assert window is not None and window.laugh_end_ms is None
        assert JOKE_PAYOFF_MS <= window.end_ms <= JOKE_PAYOFF_MS + PAYOFF_TAIL_MS

    def test_a_range_that_holds_the_whole_laugh_does_not_stop_the_rule(self):
        assert self.fit([FIRST_LAUGH, BIGGER_LAUGH], range_end_ms=30_000).laugh_end_ms == 26_000

    @pytest.mark.parametrize("kind", ["excitement", "breakthrough", "fail-then-fix", "motivation", None, "unknown"])
    def test_only_joke_kinds_run_on_to_a_bigger_laugh(self, kind):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], kind=kind)
        assert window.laugh_end_ms is None and JOKE_PAYOFF_MS <= window.end_ms <= JOKE_PAYOFF_MS + PAYOFF_TAIL_MS

    @pytest.mark.parametrize("kind", ["laughter", "banter"])
    def test_laughter_and_banter_clips_follow_the_rule(self, kind):
        assert self.fit([FIRST_LAUGH, BIGGER_LAUGH], kind=kind).laugh_end_ms == 26_000

    @pytest.mark.parametrize("kind", ["laughter", "banter"])
    def test_a_resolving_beat_never_extends_a_joke_clip_without_a_bigger_laugh(self, kind):
        window = self.fit([FIRST_LAUGH], kind=kind, end=39.0, resolves=30.0)
        assert window.resolves_ms is None and window.laugh_end_ms is None
        assert JOKE_PAYOFF_MS <= window.end_ms <= JOKE_PAYOFF_MS + PAYOFF_MAX_TAIL_MS

    @pytest.mark.parametrize("kind", ["laughter", "banter"])
    def test_a_resolving_beat_never_extends_a_joke_clip_past_its_bigger_laugh(self, kind):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], kind=kind, end=39.0, resolves=30.0)
        assert window.resolves_ms is None and window.laugh_end_ms == 26_000
        assert 26_000 <= window.end_ms <= 26_000 + PAYOFF_MAX_TAIL_MS

    def test_a_resolving_beat_still_extends_a_clip_of_another_kind(self):
        window = self.fit([FIRST_LAUGH, BIGGER_LAUGH], kind="excitement", end=39.0, resolves=30.0)
        assert window.resolves_ms == 30_000 and window.laugh_end_ms is None
        assert 30_000 <= window.end_ms <= 30_000 + PAYOFF_MAX_TAIL_MS

    def test_without_peaks_the_window_is_what_it_was_before_the_rule(self):
        assert self.fit(None) == self.fit([]) == self.fit(None, kind="excitement")

    def test_a_clip_that_runs_on_to_a_laugh_and_goes_over_the_maximum_loses_its_start(self):
        window = fit_payoff_window(0, 20_500, 19.9, None, joke_transcript(), 15_000, 22_000,
                                   peaks=[FIRST_LAUGH, BIGGER_LAUGH], kind="laughter")
        # The start is the first word at or after 26.7 - 22 = 4.7 s (w9 runs 4.5-4.9 s, w10 starts at 5.0 s).
        assert window.end_ms == 26_700 and window.start_ms == 5_000


class TestJokeEndingRuleThroughThePlanner:
    CLIP = {**bip_clip(5.0, 20.5, 19.9), "payoff": "w36 w37 w38 w39"}

    def plan(self, peaks, **clip_fields):
        result, _, _ = run_plan(make_planner(), [{**self.CLIP, **clip_fields}], peaks=peaks, transcript=joke_transcript())
        return result.segments[0]

    def test_a_bigger_laugh_after_the_joke_moves_the_clip_end_after_that_laugh(self):
        segment = self.plan([FIRST_LAUGH, BIGGER_LAUGH])
        assert segment.payoff_ms == JOKE_PAYOFF_MS and segment.laugh_end_ms == 26_000
        assert 26_000 <= segment.end_time_ms <= 26_000 + PAYOFF_MAX_TAIL_MS

    def test_without_a_bigger_laugh_the_clip_ends_at_the_joke(self):
        segment = self.plan([FIRST_LAUGH])
        assert segment.laugh_end_ms is None and segment.end_time_ms <= JOKE_PAYOFF_MS + PAYOFF_MAX_TAIL_MS

    def test_an_excitement_clip_ignores_the_rule(self):
        segment = self.plan([FIRST_LAUGH, BIGGER_LAUGH], kind="excitement")
        assert segment.laugh_end_ms is None and segment.end_time_ms <= JOKE_PAYOFF_MS + PAYOFF_MAX_TAIL_MS

    @pytest.mark.parametrize("kind", ["laughter", "banter"])
    @pytest.mark.parametrize("peaks, cutoff", [([FIRST_LAUGH], JOKE_PAYOFF_MS), ([FIRST_LAUGH, BIGGER_LAUGH], 26_000)])
    def test_the_planners_resolving_beat_does_not_move_a_joke_clip_end(self, kind, peaks, cutoff):
        segment = self.plan(peaks, kind=kind, end_time=39.0, resolves_at=30.0)
        assert segment.payoff_ms == JOKE_PAYOFF_MS and segment.resolves_ms is None
        assert cutoff <= segment.end_time_ms <= cutoff + PAYOFF_MAX_TAIL_MS

    def test_the_planners_resolving_beat_still_moves_an_excitement_clip_end(self):
        segment = self.plan([FIRST_LAUGH, BIGGER_LAUGH], kind="excitement", end_time=39.0, resolves_at=30.0)
        assert segment.resolves_ms == 30_000 and segment.laugh_end_ms is None
        assert 30_000 <= segment.end_time_ms <= 30_000 + PAYOFF_MAX_TAIL_MS

    def test_the_prompt_tells_the_planner_about_the_exception(self):
        _, messages, _ = run_plan(make_planner(), [self.CLIP], peaks=[FIRST_LAUGH], transcript=joke_transcript())
        assert "bigger measured laugh" in system_text(messages) and "within 5 seconds" in system_text(messages)

    def test_the_planner_gets_no_such_text_without_the_preset(self):
        _, messages, _ = run_plan(make_planner(), [self.CLIP], preset=None, transcript=joke_transcript())
        assert "bigger measured laugh" not in system_text(messages)

    def test_the_laugh_end_reaches_the_picker_record(self, monkeypatch, tmp_path):
        from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest

        def seg():
            segment = TestPipelinePlumbing().segment()
            segment.laugh_end_ms = 26_000
            return segment

        pipeline, _, _, _ = TestPipelinePlumbing().build(monkeypatch, tmp_path, seg)
        done = asyncio.run(pipeline.process_video(ClippingJobRequest(
            video_url="local.mp4", job_id="laugh", content_preset="build-in-public")))
        assert done.output.metrics["clip_layouts"][0]["picker"]["laugh_end_source_ms"] == 26_000
