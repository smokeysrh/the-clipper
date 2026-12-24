"""
Jump cuts inside one Short: cut points that never split a word, the shape rules for skips and re-cut
pieces, and the audio refinement that moves a cut into the pause beside its word.
"""

import math
import os
import shutil
import subprocess

import numpy as np
import pytest

from clip_engine.services import jump_cuts as jc
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord


def word(text, start, end):
    return TranscriptWord(text, start, end)


def sentence_words():
    """Three sentences with pauses between them (ms):
    A: 1000-4000, B: 12000-15000, C: 30000-34000."""
    return (
        [word(f"a{i}", 1000 + i * 600, 1000 + i * 600 + 500) for i in range(5)]
        + [word(f"b{i}", 12000 + i * 600, 12000 + i * 600 + 500) for i in range(5)]
        + [word(f"c{i}", 30000 + i * 800, 30000 + i * 800 + 700) for i in range(5)]
    )


class TestParseRanges:
    def test_planner_seconds_become_ordered_merged_ms(self):
        raw = [{"start_time": 20, "end_time": 30}, {"start_time": 5.5, "end_time": 12}, {"start_time": 28, "end_time": 31}]
        assert jc.parse_ranges(raw) == [(5500, 12000), (20000, 31000)]

    @pytest.mark.parametrize("raw", [None, "x", 5, {"start_time": 1, "end_time": 2}])
    def test_not_a_list_is_nothing(self, raw):
        assert jc.parse_ranges(raw) == []

    def test_a_bad_entry_never_rejects_the_rest(self):
        raw = [None, {"start_time": "1", "end_time": 5}, {"start_time": True, "end_time": 9}, {"start_time": 9, "end_time": 5},
               {"start_time": float("nan"), "end_time": 3}, {"start_time": 1e12, "end_time": 2e12}, {"start_time": 10, "end_time": 20}]
        assert jc.parse_ranges(raw) == [(10000, 20000)]


class TestCutPoints:
    def test_a_piece_that_ends_inside_a_word_keeps_the_word(self):
        words = [word("one", 0, 400), word("two", 500, 900), word("three", 1000, 1500)]
        end = jc.cut_out(1200, words)
        assert end >= 1500  # "three" starts before 1200: it stays whole
        assert end <= 1500 + jc.CUT_TAIL_MS

    def test_a_piece_that_ends_before_a_word_leaves_it_out(self):
        words = [word("one", 0, 400), word("two", 500, 900), word("three", 1000, 1500)]
        end = jc.cut_out(1000, words)
        assert end <= 1000 - jc.WORD_GUARD_MS  # never into "three"
        assert end >= 900

    def test_a_word_that_starts_a_few_ms_early_is_the_next_one(self):
        words = [word("one", 0, 400), word("two", 970, 1500)]
        # the planner said 1.0 s, "two" starts at 0.97 s: it belongs to the skipped part
        assert jc.cut_out(1000, words) < 970

    def test_the_tail_never_reaches_the_next_word(self):
        words = [word("one", 0, 400), word("two", 450, 900)]
        assert jc.cut_out(420, words) <= 450 - jc.WORD_GUARD_MS

    def test_a_cut_out_with_no_word_before_it_keeps_its_time(self):
        assert jc.cut_out(10, [word("one", 500, 900)]) == 10

    def test_a_piece_that_starts_inside_a_word_keeps_the_word(self):
        words = [word("one", 0, 400), word("two", 500, 900), word("three", 1000, 1500)]
        start = jc.cut_in(700, words)
        assert start <= 500  # "two" ends after 700: it stays whole
        assert start >= 500 - jc.CUT_LEAD_MS

    def test_a_piece_that_starts_in_a_pause_opens_just_before_the_next_word(self):
        words = [word("one", 0, 400), word("two", 3000, 3400)]
        assert jc.cut_in(1500, words) == 3000 - jc.CUT_LEAD_MS

    def test_the_lead_never_reaches_the_previous_word(self):
        words = [word("one", 0, 400), word("two", 450, 900)]
        assert jc.cut_in(430, words) >= 400 + 0  # not before the end of "one"
        assert jc.cut_in(430, words) <= 450

    def test_a_cut_in_with_no_word_after_it_keeps_its_time(self):
        assert jc.cut_in(5000, [word("one", 0, 400)]) == 5000

    def test_a_stretched_word_does_not_move_a_cut_far(self):
        words = [word("one", 0, 400), word("stretched", 500, 9000), word("two", 9100, 9500)]
        assert jc.cut_out(600, words) <= 600 + jc.MAX_MOVE_MS


class TestCleanSkips:
    def test_a_skip_is_moved_onto_whole_words(self):
        words = sentence_words()
        # the planner skips 4.2 s to 12.3 s: after sentence A, into the first word of B
        (skip,) = jc.clean_skips([(4200, 12300)], 1000, 34700, words)
        assert 3900 <= skip[0] <= 3900 + jc.CUT_TAIL_MS  # right after the last word of A (it ends at 3900)
        assert 12000 - jc.CUT_LEAD_MS <= skip[1] <= 12000  # b0 starts at 12000 and is inside 12.3 s: it stays whole

    def test_a_skip_under_the_minimum_is_pacings_job(self):
        dense = [word(f"w{i}", i * 500, i * 500 + 450) for i in range(60)]
        assert jc.clean_skips([(10_000, 12_000)], 0, 29_000, dense) == []
        assert len(jc.clean_skips([(10_000, 16_000)], 0, 29_000, dense)) == 1

    def test_a_skip_that_leaves_a_sliver_is_dropped(self):
        words = sentence_words()
        # 1.0 s -> 1.5 s would leave a 0.5 s piece before it
        assert jc.clean_skips([(1500, 11900)], 1000, 34700, words) == []

    def test_overlapping_skips_merge(self):
        words = sentence_words()
        assert len(jc.clean_skips([(4200, 8000), (7500, 11900)], 1000, 34700, words)) == 1

    def test_at_most_max_skips_the_longest_win(self):
        ranges = [(10_000 + i * 20_000, 14_000 + i * 20_000 + i * 1000) for i in range(5)]
        kept = jc.clean_skips(ranges, 0, 130_000, [])
        assert len(kept) == jc.MAX_SKIPS
        assert sorted(end - start for start, end in kept) == sorted(sorted(end - start for start, end in ranges)[-3:])

    def test_skips_outside_the_window_are_clipped_to_it(self):
        assert jc.clean_skips([(-5000, 8000)], 0, 30_000, []) == []  # the leading 0-8 s skip leaves no first piece

    def test_no_transcript_keeps_the_ranges_as_given(self):
        assert jc.clean_skips([(10_000, 20_000)], 0, 40_000, []) == [(10_000, 20_000)]

    def test_pieces_and_runtime(self):
        skips = [(10_000, 20_000), (30_000, 33_000)]
        assert jc.pieces_from_skips(0, 40_000, skips) == [(0, 10_000), (20_000, 30_000), (33_000, 40_000)]
        assert jc.runtime_ms(0, 40_000, skips) == 27_000


class TestPlanRecut:
    def test_two_pieces_become_a_window_and_one_skip(self):
        words = sentence_words()
        plan = jc.plan_recut([(1000, 3800), (30000, 34000)], words)
        assert plan.start_ms <= 1000 and plan.start_ms >= 1000 - jc.CUT_LEAD_MS
        assert len(plan.skips) == 1
        pieces = plan.pieces
        assert len(pieces) == 2 and pieces[0][0] == plan.start_ms and pieces[1][1] == plan.end_ms

    def test_a_join_narrower_than_a_jump_is_one_piece(self):
        plan = jc.plan_recut([(0, 5000), (6000, 12_000)], [])
        assert plan.skips == [] and (plan.start_ms, plan.end_ms) == (0, 12_000)

    def test_no_pieces(self):
        with pytest.raises(jc.RecutError, match="no pieces"):
            jc.plan_recut([], [])

    def test_too_short_a_piece(self):
        with pytest.raises(jc.RecutError, match="at least"):
            jc.plan_recut([(0, 500)], [])

    def test_out_of_order_or_overlapping_pieces(self):
        with pytest.raises(jc.RecutError, match="order"):
            jc.plan_recut([(20_000, 30_000), (0, 10_000)], [])
        with pytest.raises(jc.RecutError, match="order"):
            jc.plan_recut([(0, 10_000), (9_000, 20_000)], [])

    def test_too_many_pieces(self):
        with pytest.raises(jc.RecutError, match="too many"):
            jc.plan_recut([(i * 10_000, i * 10_000 + 2000) for i in range(jc.MAX_RECUT_PIECES + 1)], [])

    def test_reaching_across_too_much_of_the_stream(self):
        with pytest.raises(jc.RecutError, match="minutes"):
            jc.plan_recut([(0, 5000), (jc.MAX_WINDOW_MS + 10_000, jc.MAX_WINDOW_MS + 20_000)], [])


def curve(spec, hop=jc.HOP_MS):
    """Level curve from [(duration_ms, dB), ...]."""
    values = []
    for duration, db in spec:
        values += [db] * (duration // hop)
    return np.array(values, dtype=float)


class TestRefine:
    def test_a_start_moves_to_just_before_the_speech_onset(self):
        levels = curve([(1000, -60), (500, -35), (500, -60)])  # speech 1000-1500 ms
        assert jc.refine_start(levels, 0, 900) == 1000 - jc.AUDIO_LEAD_MS

    def test_a_start_with_no_onset_in_reach_stays(self):
        levels = curve([(2000, -60)])
        assert jc.refine_start(levels, 0, 1000) == 1000
        speech = curve([(2000, -35)])
        assert jc.refine_start(speech, 0, 1000) == 1000  # mid-speech: not a place to cut

    def test_an_end_moves_to_just_after_the_speech_offset(self):
        levels = curve([(500, -60), (500, -35), (1000, -60)])  # speech 500-1000 ms
        assert jc.refine_end(levels, 0, 1100) == 1000 + jc.AUDIO_TAIL_MS

    def test_the_tail_stops_short_of_the_next_sound(self):
        levels = curve([(500, -60), (500, -35), (110, -60), (500, -35), (500, -60)])  # 110 ms pause at 1000-1110
        end = jc.refine_end(levels, 0, 1050)
        assert 1000 <= end <= 1110 - jc.AUDIO_GUARD_MS

    def test_the_onset_nearest_the_target_wins(self):
        levels = curve([(500, -60), (300, -35), (600, -60), (300, -35), (500, -60)])  # onsets at 500 and 1400
        assert jc.refine_start(levels, 0, 1300) == 1400 - jc.AUDIO_LEAD_MS

    def test_a_curve_too_short_to_judge_keeps_the_target(self):
        assert jc.refine_start(np.array([-40.0, -40.0]), 0, 10) == 10
        assert jc.refine_end(np.empty(0), 0, 10) == 10

    def test_the_window_is_read_from_the_right_base(self):
        levels = curve([(1000, -60), (500, -35), (500, -60)])
        assert jc.refine_start(levels, 10_000, 10_900) == 10_000 + 1000 - jc.AUDIO_LEAD_MS


def tone_clip(path, sections):
    """A mono 16 kHz clip (an mp4, because the engine's media whitelist reads containers, not bare WAV):
    [(duration_s, amplitude 0..1), ...] of a 300 Hz tone (0 is silence)."""
    import wave
    frames = bytearray()
    for duration, amplitude in sections:
        for i in range(int(16000 * duration)):
            sample = int(32767 * amplitude * math.sin(2 * math.pi * 300 * i / 16000))
            frames += int(sample).to_bytes(2, "little", signed=True)
    wav = str(path) + ".wav"
    with wave.open(wav, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(bytes(frames))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", wav, "-c:a", "aac", "-b:a", "128k", str(path)], check=True)
    os.remove(wav)


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")


@needs_ffmpeg
class TestMeasureLevels:
    def test_the_level_curve_of_a_real_file_finds_the_cut(self, tmp_path):
        wav = tmp_path / "speech.mp4"
        tone_clip(wav, [(1.0, 0.0), (0.6, 0.5), (1.4, 0.0)])  # tone 1.0-1.6 s
        levels = jc.measure_levels(str(wav), 0, 3000)
        assert abs(len(levels) - 300) <= 2
        assert abs(jc.refine_start(levels, 0, 900) - (1000 - jc.AUDIO_LEAD_MS)) <= 20
        assert abs(jc.refine_end(levels, 0, 1700) - (1600 + jc.AUDIO_TAIL_MS)) <= 20

    def test_refine_plan_moves_a_skip_into_the_pauses(self, tmp_path):
        wav = tmp_path / "two-beats.mp4"
        # speech 0.5-3.0 s, pause 3.0-9.0, speech 9.0-12.0
        tone_clip(wav, [(0.5, 0.0), (2.5, 0.5), (6.0, 0.0), (3.0, 0.5), (1.0, 0.0)])
        plan = jc.RecutPlan(start_ms=300, end_ms=12_500, skips=[(3200, 8850)])
        refined = jc.refine_plan(str(wav), plan, outer=False)
        assert (refined.start_ms, refined.end_ms) == (300, 12_500)
        (skip,) = refined.skips
        assert abs(skip[0] - (3000 + jc.AUDIO_TAIL_MS)) <= 30
        assert abs(skip[1] - (9000 - jc.AUDIO_LEAD_MS)) <= 30

    def test_an_unreadable_source_keeps_the_word_based_plan(self, tmp_path):
        plan = jc.RecutPlan(start_ms=0, end_ms=20_000, skips=[(5000, 10_000)])
        assert jc.refine_plan(str(tmp_path / "missing.mp4"), plan) == plan

    def test_a_persons_times_beat_a_word_timing_stretched_over_a_pause(self, tmp_path):
        from clip_engine.services.transcription_service import TranscriptWord as Word
        wav = tmp_path / "stretched.mp4"
        # speech 0.5-3.0 s, pause 3.0-9.0, speech 9.0-12.0; Whisper says the second beat's first word starts at 4.0 s
        tone_clip(wav, [(0.5, 0.0), (2.5, 0.5), (6.0, 0.0), (3.0, 0.5), (1.0, 0.0)])
        words = [Word("one", 500, 3000), Word("bro", 4000, 9100), Word("is", 9100, 12_000)]
        plan = jc.plan_recut([(300, 3050), (8950, 12_100)], words)
        assert plan.skips[0][1] < 8000, "the word timing alone puts the cut a second or more into the silence"
        refined = jc.refine_plan(str(wav), plan, outer=True)
        (skip,) = refined.skips
        assert abs(skip[0] - (3000 + jc.AUDIO_TAIL_MS)) <= 30
        assert abs(skip[1] - (9000 - jc.AUDIO_LEAD_MS)) <= 30

    def test_without_an_onset_near_the_persons_time_the_word_point_is_used(self, tmp_path):
        from clip_engine.services.transcription_service import TranscriptWord as Word
        wav = tmp_path / "steady.mp4"
        tone_clip(wav, [(12.0, 0.5)])  # no pause anywhere: nothing to move a cut into
        words = [Word("a", 0, 3000), Word("b", 8000, 9000), Word("c", 9000, 12_000)]
        plan = jc.plan_recut([(0, 3000), (8000, 12_000)], words)
        refined = jc.refine_plan(str(wav), plan, outer=True)
        assert refined.skips == plan.skips

    def test_a_piece_never_ends_inside_the_word_that_follows_it(self, tmp_path):
        from clip_engine.services.transcription_service import TranscriptWord as Word
        wav = tmp_path / "trailing.mp4"
        # speech 0.5-3.2 s then quiet: the audio says "a" runs on 0.2 s past the 3.0 s Whisper gives its word, and the
        # next word ("well") starts at 3.0 s; a cut that follows the audio would put "well" in the captions
        tone_clip(wav, [(0.5, 0.0), (2.7, 0.5), (3.0, 0.0)])
        words = [Word("a", 500, 3000), Word("well", 3000, 4000)]
        plan = jc.plan_recut([(300, 3000)], words)
        assert jc.refine_plan(str(wav), plan, outer=True).end_ms > 3000, "without the words the audio edge wins"
        assert jc.refine_plan(str(wav), plan, outer=True, words=words).end_ms == 3000
