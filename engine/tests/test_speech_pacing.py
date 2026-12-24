"""
Shorts cut thinking pauses between words that Whisper's word timings hide, measured from the audio.

Whisper stretches a word's timing over the pause next to it (a test stream: "my last [1.3 s] six" came back as six[9.66-11.14]),
so tight pacing never saw those pauses. With a pause cap, the renderer now measures the clip's window
(`whisper_worker.py --speech-only`: Silero VAD's speech and the voice band's sound) and pacing cuts the measured
silences between words instead of the gaps between word timings. Sound that touches speech is speech (Silero is late for
soft starts); sound inside the timing of a word Silero did not hear is that word; a word timing with no sound at all is a
pause Whisper stretched the word over.
"""

import asyncio
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
import types
import wave

import numpy as np
import pytest

from clip_engine import whisper_worker
from clip_engine.services import speech_activity
from clip_engine.services.clip_editor import (
    KEEP_PAUSE_MS,
    MIN_VOICED_MS,
    STRETCHED_WORD_MS,
    TimeMap,
    WindowWord,
    compute_keep_intervals,
    measured_silences,
    range_intervals,
    remap_segments,
)
from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout
from clip_engine.services.speech_activity import MeasuredSpeech
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord

FFMPEG = os.environ.get("TEST_FFMPEG") or shutil.which("ffmpeg")
WHISPER_PYTHON = os.path.expanduser("~/.local/share/the-clipper/whisper-venv/bin/python")
CAP_MS = 400  # the Shorts cap
RATE = whisper_worker.WAV_SAMPLE_RATE


def words(*items):
    """WindowWords from (start_ms, end_ms, text) tuples."""
    return [WindowWord(start, end, text) for start, end, text in items]


def plan(layout=LayoutType.SCREEN_CAM, window_ms=10_000):
    return ClipLayoutPlan(shots=[ShotLayout(0, window_ms, layout)], source_width=1920, source_height=1080)


def kept_ms(keeps, start, end):
    """Milliseconds of [start, end) that survive in `keeps`."""
    return sum(max(0, min(b, end) - max(a, start)) for a, b in keeps)


def add_tone(audio, start_s, end_s, hz, amplitude):
    """A sine on audio[start_s:end_s] (seconds, on 20 ms frame edges so no frame holds part of it)."""
    a, b = round(start_s * RATE), round(end_s * RATE)
    audio[a:b] += (amplitude * np.sin(2 * np.pi * hz * np.arange(a, b) / RATE)).astype(audio.dtype)


# A test-stream clip in miniature: "working on [1.8 s pause] Acme Studio". Whisper stretched "Acme" back over the pause,
# so the word timings show no gap at all; the measured speech shows the pause.
STRETCHED = words((0, 600, "working"), (600, 1000, "on"), (1000, 3000, "Acme"), (3000, 3500, "Studio"))
STRETCHED_SPEECH = [(0, 1000), (2800, 3500)]  # "Acme" is really 2800-3000


class TestMeasuredSilences:
    def test_a_pause_hidden_inside_a_stretched_word_is_cut_down_to_a_breath(self):
        assert compute_keep_intervals(STRETCHED, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS) == [(0, 3600)], \
            "the word timings alone show no pause"
        keeps = compute_keep_intervals(STRETCHED, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS, speech_ms=STRETCHED_SPEECH)
        assert kept_ms(keeps, 1000, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40)

    def test_measured_speech_is_never_cut(self):
        keeps = compute_keep_intervals(STRETCHED, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS, speech_ms=STRETCHED_SPEECH)
        for start, end in STRETCHED_SPEECH:
            assert kept_ms(keeps, start, end) == end - start

    def test_sound_inside_a_word_silero_did_not_hear_is_that_word(self):
        # A test-stream clip: a quiet "Let's" alone in a pause (Silero 0.19 at most); the voice band shows it.
        quiet = words((0, 1000, "right"), (1700, 1900, "but"), (2800, 3500, "you"))
        keeps = compute_keep_intervals(quiet, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000), (2800, 3500)], sound_ms=[(1650, 1900)])
        assert kept_ms(keeps, 1700, 1900) == 200
        assert kept_ms(keeps, 1000, 1700) == pytest.approx(KEEP_PAUSE_MS, abs=40), "the silence before it is still cut"
        assert kept_ms(keeps, 1900, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40), "and the silence after it"

    def test_sound_joined_to_speech_keeps_a_start_silero_was_late_for(self):
        # A test-stream clip: "Cool beans". Silero reached 0.5 about 0.2 s after the voice band shows "Cool" starting.
        late = words((0, 1000, "not."), (1300, 2400, "Cool"), (2400, 3000, "beans"))
        keeps = compute_keep_intervals(late, 3100, plan(window_ms=3100), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000), (2100, 3000)], sound_ms=[(0, 1000), (1880, 3000)])
        assert kept_ms(keeps, 1880, 2100) == 220, "the start of the word stays"
        assert kept_ms(keeps, 1000, 1880) == pytest.approx(KEEP_PAUSE_MS, abs=40), "the pause before it is still cut"

    def test_sound_apart_from_speech_never_holds_a_pause_open(self):
        # A breath or a click in the pause is sound too; it counts only inside the timing of a word Silero missed.
        quiet = words((0, 1000, "right"), (1700, 1900, "but"), (2800, 3500, "you"))
        keeps = compute_keep_intervals(quiet, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000), (2800, 3500)], sound_ms=[(1100, 2700)])
        assert kept_ms(keeps, 1700, 1900) == 200
        assert kept_ms(keeps, 1000, 1700) == pytest.approx(KEEP_PAUSE_MS, abs=40)
        assert kept_ms(keeps, 1900, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40)

    def test_a_word_timing_with_no_sound_at_all_is_a_pause_whisper_stretched_it_over(self):
        # A test-stream clip: "However, [1.1 s] I would". Whisper put "I" at 67.40-68.14 s; the voice band is at the floor
        # there until 68.04, where the real "I" starts.
        stretched = words((0, 1000, "However,"), (1300, 2040, "I"), (2040, 2500, "would"))
        keeps = compute_keep_intervals(stretched, 2600, plan(window_ms=2600), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000), (2030, 2500)], sound_ms=[(0, 1000), (1960, 2500)])
        assert kept_ms(keeps, 1000, 1960) == pytest.approx(KEEP_PAUSE_MS, abs=40)
        assert kept_ms(keeps, 1960, 2500) == 540, "the start of the real 'I' and everything after it stay"

    def test_a_word_with_only_a_sliver_of_measured_speech_counts_as_not_heard(self):
        sliver = 40  # the padding of the speech before it can reach into a word
        assert sliver < MIN_VOICED_MS
        quiet = words((0, 1000, "right"), (1000, 1900, "and"), (2800, 3500, "you"))
        keeps = compute_keep_intervals(quiet, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000 + sliver), (2800, 3500)], sound_ms=[(1200, 1600)])
        assert kept_ms(keeps, 1200, 1600) == 400, "the quiet 'and' stays"

    def test_a_word_gap_the_measurement_hears_as_sound_is_not_cut(self):
        # Whisper ended "mistakes" early; the audio still has it (and a laugh after it). Word timings alone cut there.
        gap = words((0, 800, "mistakes"), (1800, 2400, "right"))
        assert kept_ms(compute_keep_intervals(gap, 2500, plan(window_ms=2500), pause_cap_ms=CAP_MS), 800, 1800) < 1000
        keeps = compute_keep_intervals(gap, 2500, plan(window_ms=2500), pause_cap_ms=CAP_MS, speech_ms=[(0, 2400)])
        assert kept_ms(keeps, 0, 2400) == 2400

    def test_fillers_are_still_removed_in_full(self):
        filler = words((0, 800, "so"), (900, 1300, "um"), (2600, 3000, "yes"))
        keeps = compute_keep_intervals(filler, 3100, plan(window_ms=3100), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 800), (900, 1300), (2600, 3000)])
        assert kept_ms(keeps, 900, 1300) == 0

    def test_lead_in_and_tail_still_go_by_the_words(self):
        # Sound before the first word and after the last (the screen, a chair) never moves where the clip starts or ends.
        talk = words((2000, 2500, "hello"), (2500, 3000, "there"))
        plain = compute_keep_intervals(talk, 6000, plan(window_ms=6000), pause_cap_ms=CAP_MS)
        measured = compute_keep_intervals(talk, 6000, plan(window_ms=6000), pause_cap_ms=CAP_MS,
                                          speech_ms=[(300, 700), (2000, 3000), (5000, 5600)])
        assert measured == plain

    def test_silence_outside_the_spoken_part_is_no_pause_on_a_screen_only_shot(self):
        # On a screen-only shot the lead-in and tail are never cut; screen audio before the first word must not turn
        # the silence after it into a "pause between words".
        talk = words((2000, 2500, "hello"), (2500, 3000, "there"))
        keeps = compute_keep_intervals(talk, 6000, plan(LayoutType.SCREEN, 6000), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 500), (2000, 3000), (5500, 6000)])
        assert keeps == [(0, 6000)]

    def test_measured_laughter_is_still_protected(self):
        laugh = range_intervals([(1200, 2600)], 0, 3600)
        keeps = compute_keep_intervals(STRETCHED, 3600, plan(window_ms=3600), protected=laugh, pause_cap_ms=CAP_MS,
                                       speech_ms=STRETCHED_SPEECH)
        assert kept_ms(keeps, 1200, 2600) == 1400

    def test_a_pause_under_the_cap_stays(self):
        short = words((0, 1000, "a"), (1000, 1700, "b"))
        keeps = compute_keep_intervals(short, 1800, plan(window_ms=1800), pause_cap_ms=CAP_MS, speech_ms=[(0, 1000), (1350, 1700)])
        assert keeps == [(0, 1800)]

    def test_a_screen_only_shot_is_cut_between_measured_words_but_not_before_or_after_them(self):
        keeps = compute_keep_intervals(STRETCHED, 4600, plan(LayoutType.SCREEN, 4600), pause_cap_ms=CAP_MS,
                                       speech_ms=STRETCHED_SPEECH)
        assert kept_ms(keeps, 1000, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40)
        assert keeps[-1][1] == 4600, "the tail after the last word stays"

    def test_without_measured_speech_nothing_changes(self):
        for layout in LayoutType.ALL:
            for cap in (None, CAP_MS, 1000):
                assert compute_keep_intervals(STRETCHED, 3600, plan(layout, 3600), pause_cap_ms=cap, speech_ms=None) == \
                    compute_keep_intervals(STRETCHED, 3600, plan(layout, 3600), pause_cap_ms=cap)

    def test_the_order_of_the_measured_stretches_does_not_matter(self):
        assert measured_silences(STRETCHED, list(reversed(STRETCHED_SPEECH))) == measured_silences(STRETCHED, STRETCHED_SPEECH)

    def test_silences_lie_between_the_first_word_and_the_last(self):
        assert measured_silences(STRETCHED, [(-500, -100), *STRETCHED_SPEECH, (4000, 4500)]) == [(1000, 2800)]
        assert measured_silences([], STRETCHED_SPEECH) == []

    def test_sound_that_just_touches_speech_is_speech_too(self):
        late = words((0, 1000, "not."), (1300, 2400, "Cool"), (2400, 3000, "beans"))
        keeps = compute_keep_intervals(late, 3100, plan(window_ms=3100), pause_cap_ms=CAP_MS,
                                       speech_ms=[(0, 1000), (2100, 3000)], sound_ms=[(1880, 2100)])
        assert kept_ms(keeps, 1880, 2100) == 220


class TestAMissingMeasurementNeverDeletesAWord:
    """A quiet word neither Silero nor the voice band picked up (over game audio, say) is still a word."""

    QUIET = words((0, 1000, "right"), (1700, 1950, "six"), (2800, 3500, "you"))
    HEARD = [(0, 1000), (2800, 3500)]

    @pytest.mark.parametrize("sound", [[(0, 1000), (2800, 3500)], []])
    def test_a_normal_length_word_with_nothing_measured_in_it_stays_whole(self, sound):
        assert 1950 - 1700 <= STRETCHED_WORD_MS
        keeps = compute_keep_intervals(self.QUIET, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=self.HEARD, sound_ms=sound)
        assert kept_ms(keeps, 1700, 1950) == 250
        assert kept_ms(keeps, 1950, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40), "the pause after it is still cut"

    def test_a_long_word_timing_with_nothing_in_it_is_still_a_pause_whisper_stretched_a_word_over(self):
        stretched = words((0, 1000, "right"), (1100, 2700, "so"), (2800, 3500, "you"))
        keeps = compute_keep_intervals(stretched, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=self.HEARD, sound_ms=self.HEARD)
        assert kept_ms(keeps, 1000, 2800) == pytest.approx(KEEP_PAUSE_MS, abs=40)

    def test_with_no_sound_measured_at_all_even_a_long_unheard_word_stays(self):
        stretched = words((0, 1000, "right"), (1100, 2700, "so"), (2800, 3500, "you"))
        keeps = compute_keep_intervals(stretched, 3600, plan(window_ms=3600), pause_cap_ms=CAP_MS,
                                       speech_ms=self.HEARD, sound_ms=[])
        assert kept_ms(keeps, 1100, 2700) == 1600


class TestFillersBesideAMeasuredPause:
    """Silero hears "um" as speech; the filler still goes in full, and the pause beside it is still cut."""

    @pytest.mark.parametrize("said, speech, pause", [
        # "so" um [thinking] "yes": Whisper stretched "yes" back over the pause
        (((0, 800, "so"), (900, 1300, "um"), (1500, 3000, "yes")), [(0, 800), (900, 1300), (2500, 3000)], (1300, 2500)),
        (((0, 800, "so"), (1000, 1200, "um"), (1200, 3000, "yes")), [(0, 800), (1000, 1200), (2600, 3000)], (1200, 2600)),
        # "so" [thinking] um "yes": Whisper stretched "so" forward over the pause
        (((0, 2100, "so"), (2200, 2400, "um"), (2450, 3000, "yes")), [(0, 800), (2200, 2400), (2450, 3000)], (800, 2200)),
    ])
    def test_the_filler_goes_and_the_pause_beside_it_is_cut(self, said, speech, pause):
        filler = next(w for w in words(*said) if w.text == "um")
        keeps = compute_keep_intervals(words(*said), 3100, plan(window_ms=3100), pause_cap_ms=CAP_MS,
                                       speech_ms=speech, sound_ms=speech)
        assert kept_ms(keeps, filler.start_ms, filler.end_ms) == 0, keeps
        assert kept_ms(keeps, *pause) <= KEEP_PAUSE_MS, keeps
        for start, end in speech:
            if (start, end) != (filler.start_ms, filler.end_ms):
                assert kept_ms(keeps, start, end) == end - start

    # Real Silero endpoints sit on its 32 ms window grid, padded by 30 ms (a start at k*32 - 30, an end
    # at k*32 + 30), so its "um" runs 30-62 ms past the filler's edges, past the filler cut's one frame.
    @pytest.mark.parametrize("said, speech, real, pause", [
        # "so" um [thinking] "yes", Whisper stretched "yes" back: "um" heard to 1246, 13 ms past the filler cut
        (((0, 800, "so"), (1000, 1200, "um"), (1200, 3000, "yes")), [(0, 830), (962, 1246), (2594, 3000)],
         [(0, 800), (2600, 3000)], (1200, 2600)),
        # the same with "um" heard to 1310, 40 ms past the filler cut
        (((0, 800, "so"), (900, 1200, "um"), (1400, 3000, "yes")), [(0, 830), (866, 1310), (2594, 3000)],
         [(0, 800), (2600, 3000)], (1310, 2600)),
        # "so" [thinking] um "yes", Whisper stretched "so" forward: "um" and "yes" are one Silero stretch from 2146,
        # 21 ms before the filler cut
        (((0, 2100, "so"), (2200, 2400, "um"), (2450, 3000, "yes")), [(0, 830), (2146, 3000)],
         [(0, 800), (2450, 3000)], (830, 2146)),
        # "so um" with under 100 ms between them is one Silero stretch, heard to 1278, 45 ms past the filler cut
        (((0, 800, "so"), (880, 1200, "um"), (1200, 3000, "yes")), [(0, 1278), (2594, 3000)],
         [(0, 800), (2600, 3000)], (1278, 2594)),
    ])
    def test_silero_padding_past_the_filler_cut_does_not_bring_it_back(self, said, speech, real, pause):
        filler = next(w for w in words(*said) if w.text == "um")
        keeps = compute_keep_intervals(words(*said), 3100, plan(window_ms=3100), pause_cap_ms=CAP_MS,
                                       speech_ms=speech, sound_ms=speech)
        assert kept_ms(keeps, filler.start_ms, filler.end_ms) == 0, keeps
        assert kept_ms(keeps, *pause) <= KEEP_PAUSE_MS, keeps
        for start, end in real:
            assert kept_ms(keeps, start, end) == end - start, keeps

    def test_a_short_sound_the_filler_cut_does_not_touch_still_holds_its_word(self):
        # Only a stub the filler cut trimmed goes; an interval no cut touches stays whatever its length. "so" um "yes"
        # ... "ok" "go": Whisper stretched "ok" over a pause and only 2500-2540 of it is heard, as sound.
        said = words((0, 800, "so"), (900, 1200, "um"), (1300, 2000, "yes"), (2000, 3000, "ok"), (3000, 3400, "go"))
        speech = [(0, 830), (866, 1270), (1274, 2030), (3010, 3400)]
        keeps = compute_keep_intervals(said, 3500, plan(window_ms=3500), pause_cap_ms=CAP_MS,
                                       speech_ms=speech, sound_ms=speech + [(2500, 2540)])
        assert kept_ms(keeps, 900, 1200) == 0, keeps
        assert kept_ms(keeps, 2500, 2540) == 40, keeps


class TestLongformAndAScreenOnlyShot:
    def test_longform_never_cuts_a_screen_only_shot_even_with_a_cap(self):
        # Longform keeps its own limits; a cap on a screen-only shot is a Shorts rule.
        gap = words((0, 800, "look"), (2800, 3400, "there"))
        assert compute_keep_intervals(gap, 3500, plan(LayoutType.SCREEN, 3500), longform=True,
                                      pause_cap_ms=CAP_MS) == [(0, 3500)]


class TestCaptionsOnAStretchedWord:
    """A measured-silence cut can take either end of a word timing Whisper stretched over a pause."""

    def remap(self, said, keeps):
        segment = TranscriptSegment(said[0][1], said[-1][2], " ".join(w for w, _s, _e in said),
                                    words=[TranscriptWord(*w) for w in said])
        return remap_segments([segment], 0, TimeMap(keeps, 3000))[0].words

    def test_a_word_whose_stretched_end_is_cut_keeps_its_caption_for_what_is_left(self):
        # "However." timed 0-1600, said 0-1000; the pause 1000-2000 is cut down to a breath
        out = self.remap([("However.", 0, 1600), ("I", 2000, 2400)], [(0, 1133), (1867, 3000)])
        assert (out[0].start_time_ms, out[0].end_time_ms) == (0, 1133)

    def test_a_word_with_both_stretched_ends_cut_keeps_its_caption(self):
        out = self.remap([("a", 0, 900), ("word", 1000, 2500), ("b", 2600, 3000)], [(0, 900), (1300, 2000), (2600, 3000)])
        assert [w.word for w in out] == ["a", "word", "b"]
        assert (out[1].start_time_ms, out[1].end_time_ms) == (900, 1600)

    def test_a_filler_that_was_cut_in_full_still_drops_out(self):
        out = self.remap([("so", 0, 800), ("um", 900, 1300), ("yes", 2000, 3000)], [(0, 867), (1333, 3000)])
        assert [w.word for w in out] == ["so", "yes"]


# --------------------------------------------------------------------------------------------------------------------
# The measurement: speech_activity.measure_speech and whisper_worker --speech-only
# --------------------------------------------------------------------------------------------------------------------

def fake_python(tmp_path, body):
    """An executable standing in for the whisper venv's python: it gets `<worker> --speech-only --audio A --output O`."""
    script = tmp_path / "python"
    script.write_text("#!/bin/sh\nwhile [ $# -gt 0 ]; do case \"$1\" in --audio) shift; audio=\"$1\";; "
                      "--output) shift; out=\"$1\";; esac; shift; done\n" + body)
    script.chmod(0o755)
    return str(script)


def tone_video(tmp_path, seconds=4):
    path = tmp_path / "source.mkv"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}",
                    "-f", "lavfi", "-i", f"color=size=64x64:rate=10:duration={seconds}", "-c:a", "pcm_s16le",
                    "-c:v", "ffv1", str(path)], check=True, capture_output=True)
    return str(path)


def beep_video(tmp_path, *, audio_delay=0.0, audio_gap=False, seconds=8):
    """test_av_sync's source: a 1 kHz beep at .5-.7 s of every second on the video's clock. `audio_delay` starts the
    audio late; `audio_gap` drops the audio packets of 2.8-3.3 s (between two beeps). Both keep the beeps' timestamps."""
    path = tmp_path / "beeps.mkv"
    audio = f"atrim=start={audio_delay}" + (",aselect='not(between(t,2.8,3.3))'" if audio_gap else "")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=black:s=64x64:r=30:d={seconds}",
                    "-f", "lavfi", "-i", f"aevalsrc=0.6*sin(2*PI*1000*t)*between(mod(t\\,1)\\,0.5\\,0.7):s=48000:d={seconds}",
                    "-filter_complex", f"[1:a]{audio}[a]", "-map", "0:v", "-map", "[a]", "-c:v", "ffv1",
                    "-c:a", "pcm_s16le", str(path)], check=True, capture_output=True)
    return str(path)


def beeps_in(wav_path):
    """(onsets of the beeps in seconds, length in seconds) of a 16 kHz mono WAV, from 5 ms RMS windows."""
    with wave.open(str(wav_path)) as handle:
        samples = np.frombuffer(handle.readframes(handle.getnframes()), np.int16) / 32768
    hop = RATE // 200
    rms = np.sqrt(np.mean(samples[: len(samples) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    active = rms > 0.1
    return np.flatnonzero(active & ~np.r_[False, active[:-1]]) / 200, len(samples) / RATE


# A worker that keeps the audio it was given (beside itself, as played.wav) and answers the given JSON.
def keeping_worker(tmp_path, answer='{"speech": [], "sound": []}'):
    return fake_python(tmp_path, f"cp \"$audio\" \"$(dirname \"$0\")/played.wav\"\nprintf '%s' '{answer}' > \"$out\"\n")


def measure(*args, **kwargs):
    return asyncio.run(speech_activity.measure_speech(*args, **kwargs))


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class TestMeasureSpeech:
    def test_the_worker_answer_becomes_window_milliseconds_in_order(self):
        raw = json.dumps({"speech": [[2.0, 2.5], [0.5, 1.25], [3.9, 9.0], [-1.0, 0.1]], "sound": [[0.4, 2.6]]})
        assert speech_activity.parse_speech(raw, 4000) == MeasuredSpeech(
            [(0, 100), (500, 1250), (2000, 2500), (3900, 4000)], [(400, 2600)])

    @pytest.mark.parametrize("raw", ['{"speech": "x", "sound": []}', '[]', '{"speech": [[1, 2, 3]], "sound": []}',
                                     '{"speech": [[true, 2]], "sound": []}', '{"speech": [["1", 2]], "sound": []}',
                                     '{"speech": [[NaN, 2]], "sound": []}', 'not json', '{"speech": []}',
                                     '{"speech": [], "sound": [[1]]}'])
    def test_a_malformed_answer_is_refused(self, raw):
        with pytest.raises(ValueError):
            speech_activity.parse_speech(raw, 4000)

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    def test_the_window_audio_reaches_the_worker_and_its_answer_comes_back(self, tmp_path):
        python = fake_python(tmp_path, "[ -s \"$audio\" ] || exit 3\nhead -c 4 \"$audio\" | grep -q RIFF || exit 4\n"
                                       "printf '{\"speech\": [[0.5, 1.25], [2.0, 2.5]], \"sound\": [[0.4, 2.6]]}' > \"$out\"\n")
        found = measure(tone_video(tmp_path), 1000, 3000, python, str(tmp_path))
        assert found == MeasuredSpeech([(500, 1250), (2000, 2500)], [(400, 2600)])
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith("clip-speech-")] == [], "its work folder is gone"

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    @pytest.mark.parametrize("source, window_start_ms, window_ms, beeps", [
        ({}, 1000, 5000, [0.5, 1.5, 2.5, 3.5, 4.5]),  # a window that starts 1 s into the source
        ({"audio_delay": 0.3}, 0, 5000, [0.5, 1.5, 2.5, 3.5, 4.5]),  # audio that starts late
        ({"audio_delay": 1.2}, 500, 5000, [1.0, 2.0, 3.0, 4.0]),  # ...and a window that starts before it does
        ({"audio_gap": True}, 1000, 6000, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]),  # half a second of audio packets missing
    ])
    def test_the_worker_hears_the_window_on_the_render_clock(self, tmp_path, source, window_start_ms, window_ms, beeps):
        # The render materializes late audio and packet gaps as silence (aresample async, first_pts=0), so
        # the measurement must too; otherwise every stretch after them lands early and cuts slice into words.
        assert measure(beep_video(tmp_path, **source), window_start_ms, window_ms, keeping_worker(tmp_path)) == \
            MeasuredSpeech([], [])
        onsets, seconds = beeps_in(tmp_path / "played.wav")
        assert seconds == pytest.approx(window_ms / 1000, abs=0.001)
        assert len(onsets) == len(beeps) and np.max(np.abs(onsets - beeps)) <= 0.012, onsets

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    def test_only_the_pieces_that_play_are_measured_and_the_answer_comes_back_in_window_time(self, tmp_path):
        # A jump cut's skip is neither decoded nor part of the room's floor. Window 0-8 s, skip 2.2-5.0 s:
        # the worker hears 5.2 s, the beeps of 0.5 and 1.5 s and then those of 5.5, 6.5 and 7.5 s at 2.7, 3.7, 4.7 s.
        answer = '{"speech": [[2.1, 2.3], [2.4, 2.8]], "sound": [[0.4, 0.8]]}'
        found = measure(beep_video(tmp_path), 0, 8000, keeping_worker(tmp_path, answer), skips=[(2200, 5000)])
        onsets, seconds = beeps_in(tmp_path / "played.wav")
        assert seconds == pytest.approx(5.2, abs=0.001)
        assert np.max(np.abs(onsets - [0.5, 1.5, 2.7, 3.7, 4.7])) <= 0.012, onsets
        assert found == MeasuredSpeech([(2100, 2200), (5000, 5100), (5200, 5600)], [(400, 800)]), \
            "a stretch across the join is split at it"

    def test_no_local_whisper_means_no_measurement(self, tmp_path):
        assert measure("source.mkv", 0, 3000, str(tmp_path / "missing" / "python")) is None

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    @pytest.mark.parametrize("body", ["exit 1\n", "printf 'nonsense' > \"$out\"\n", "printf '{\"speech\": 5}' > \"$out\"\n",
                                      "exit 0\n"])
    def test_a_failing_worker_or_a_bad_answer_means_no_measurement(self, tmp_path, body):
        assert measure(tone_video(tmp_path), 0, 3000, fake_python(tmp_path, body)) is None

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    def test_a_failing_worker_is_logged_with_its_exit_code_and_the_end_of_its_stderr(self, tmp_path, caplog):
        # A fallback in production must say why. The stderr kept is bounded.
        python = fake_python(tmp_path, "head -c 200000 /dev/zero | tr '\\0' x >&2\necho 'the real reason' >&2\nexit 7\n")
        with caplog.at_level(logging.WARNING, logger=speech_activity.__name__):
            assert measure(tone_video(tmp_path), 0, 3000, python) is None
        message = caplog.records[-1].getMessage()
        assert "SpeechMeasureError" in message and "exited 7" in message and "the real reason" in message, message
        assert len(message) < speech_activity.STDERR_LOG_CHARS + 200

    def test_a_source_ffmpeg_cannot_read_means_no_measurement(self, tmp_path):
        (tmp_path / "broken.mkv").write_bytes(b"not a video")
        python = fake_python(tmp_path, "printf '{\"speech\": [], \"sound\": []}' > \"$out\"\n")
        assert measure(str(tmp_path / "broken.mkv"), 0, 3000, python) is None

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    def test_a_hung_worker_is_stopped_at_the_timeout(self, tmp_path, monkeypatch, caplog):
        monkeypatch.setattr(speech_activity, "SPEECH_TIMEOUT_SECONDS", 2)
        pid_file = tmp_path / "worker.pid"
        video, python = tone_video(tmp_path), fake_python(tmp_path, f"echo $$ > '{pid_file}'\nexec sleep 30\n")
        started = time.monotonic()
        with caplog.at_level(logging.WARNING, logger=speech_activity.__name__):
            assert measure(video, 0, 3000, python) is None
        assert time.monotonic() - started < 15, "stopped at the timeout, not when the worker gave up"
        assert "(TimeoutError: over 2 s)" in caplog.records[-1].getMessage()
        assert not alive(int(pid_file.read_text())), "the worker was stopped, not left running"

    def test_the_whole_measurement_is_bounded_by_a_minute(self):
        assert speech_activity.SPEECH_TIMEOUT_SECONDS == 60

    @pytest.mark.skipif(not FFMPEG, reason="ffmpeg not installed")
    def test_a_cancelled_measurement_stops_the_worker_and_still_cancels(self, tmp_path):
        # A cancelled render must not leave the worker running, and the cancel must reach the job.
        pid_file = tmp_path / "worker.pid"
        video, python = tone_video(tmp_path), fake_python(tmp_path, f"echo $$ > '{pid_file}'\nexec sleep 30\n")

        async def cancel_while_it_runs():
            task = asyncio.create_task(speech_activity.measure_speech(video, 0, 3000, python))
            for _ in range(200):
                if pid_file.exists() and pid_file.read_text().strip():
                    break
                await asyncio.sleep(0.05)
            task.cancel()
            await task

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(cancel_while_it_runs())
        assert not alive(int(pid_file.read_text())), "the worker was stopped, not left running"


def band_dbfs(dbfs):
    """Amplitude of a sine whose voice-band level is `dbfs`."""
    return math.sqrt(2 * 10 ** (dbfs / 10))


def room(seconds, dbfs, seed=0):
    """White noise whose voice band (a share of a 16 kHz noise's power) sits at `dbfs`."""
    low, high = whisper_worker.SOUND_BAND_HZ
    sigma = math.sqrt(10 ** (dbfs / 10) / ((high - low) / (RATE / 2)))
    return np.random.default_rng(seed).normal(0, sigma, round(RATE * seconds)).astype(np.float32)


class TestSoundStretches:
    def test_the_level_is_true_dbfs(self):
        audio = np.zeros(RATE, dtype=np.float32)
        add_tone(audio, 0.0, 1.0, 1000, 0.5)
        assert 10 * np.log10(whisper_worker.band_power(audio)) == pytest.approx(np.full(50, -9.03), abs=0.1)

    def test_sound_is_the_voice_band_well_over_the_floor_joined_over_short_dips(self):
        audio = room(3, -54)
        for start, end in ((1.00, 1.20), (1.28, 1.40), (2.00, 2.20)):  # a word, 80 ms of dip, a syllable; a word
            add_tone(audio, start, end, 1000, band_dbfs(-30))
        add_tone(audio, 0.20, 0.60, 100, band_dbfs(-30))  # rumble under the voice band
        add_tone(audio, 2.50, 2.80, 1000, band_dbfs(-52))  # in the band, but only a few dB over the room
        assert whisper_worker.sound_stretches(audio) == [[0.98, 1.42], [1.98, 2.22]]

    def test_dense_talk_with_one_short_pause_still_shows_the_pause_and_a_quiet_word(self):
        # 15 s with 5% silence; the quietest tenth of it is talk, the quietest 200 ms is the room.
        audio = room(15, -50)
        for start, end, level in ((0.0, 7.0, -20), (7.4, 7.7, -38), (8.06, 15.0, -20)):  # talk, a quiet word, talk
            add_tone(audio, start, end, 1000, band_dbfs(level))
        assert whisper_worker.sound_stretches(audio) == [[0.0, 7.02], [7.38, 7.72], [8.04, 15.0]]

    def test_a_noise_gate_never_lets_the_room_hold_a_pause_open(self):
        # 20% digital silence (a noise gate), then words around a 2 s pause with -66 dBFS hum in it.
        audio = np.zeros(RATE * 10, dtype=np.float32)
        for start, end, hz, level in ((2.0, 4.0, 1000, -25), (4.0, 6.0, 300, -66), (6.0, 10.0, 1000, -25)):
            add_tone(audio, start, end, hz, band_dbfs(level))
        assert whisper_worker.sound_stretches(audio) == [[1.98, 4.02], [5.98, 10.0]]

    def test_talk_over_steady_background_audio_and_a_quiet_word_still_show(self):
        # Game audio at -40 dBFS across the voice band, talk 15 dB over it and a quiet word 12 dB over it.
        audio = room(10, -40)
        for start, end, level in ((1.0, 3.0, -25), (4.0, 4.3, -28), (6.0, 9.0, -25)):
            add_tone(audio, start, end, 1000, band_dbfs(level))
        assert whisper_worker.sound_stretches(audio) == [[0.98, 3.02], [3.98, 4.32], [5.98, 9.02]]

    def test_no_audio_is_no_sound(self):
        assert whisper_worker.sound_stretches(np.zeros(10, dtype=np.float32)) == []


class TestWorkerSpeechOnly:
    def fake_faster_whisper(self, monkeypatch, found, audio):
        seen = {}
        package, audio_module, vad = (types.ModuleType(name) for name in
                                      ("faster_whisper", "faster_whisper.audio", "faster_whisper.vad"))

        def decode_audio(path, sampling_rate):
            seen["decoded"] = (path, sampling_rate)
            return audio

        class VadOptions:
            def __init__(self, **options):
                seen["options"] = options

        def get_speech_timestamps(samples, options, sampling_rate):
            seen["rate"] = sampling_rate
            return found

        audio_module.decode_audio, vad.VadOptions, vad.get_speech_timestamps = decode_audio, VadOptions, get_speech_timestamps
        for module in (package, audio_module, vad):
            monkeypatch.setitem(sys.modules, module.__name__, module)
        return seen

    def test_it_writes_speech_and_sound_in_seconds_and_loads_no_whisper_model(self, monkeypatch, tmp_path):
        audio = np.zeros(RATE * 4, dtype=np.float32)
        add_tone(audio, 1.0, 1.5, 1000, 0.3)
        seen = self.fake_faster_whisper(monkeypatch, [{"start": 8000, "end": 24000}, {"start": 40000, "end": 41600}], audio)
        monkeypatch.setattr(whisper_worker, "Recognizer", lambda *a: pytest.fail("no Whisper model for --speech-only"))
        output = tmp_path / "speech.json"
        monkeypatch.setattr(sys, "argv", ["whisper_worker.py", "--speech-only", "--audio", "a.wav", "--output", str(output)])
        assert whisper_worker.main() == 0
        assert json.loads(output.read_text()) == {"speech": [[0.5, 1.5], [2.5, 2.6]], "sound": [[0.98, 1.52]]}
        assert seen["decoded"] == ("a.wav", 16000) and seen["rate"] == 16000

    def test_a_pause_of_a_tenth_of_a_second_already_splits_speech(self, monkeypatch, tmp_path):
        seen = self.fake_faster_whisper(monkeypatch, [], np.zeros(RATE, dtype=np.float32))
        monkeypatch.setattr(sys, "argv", ["whisper_worker.py", "--speech-only", "--audio", "a.wav",
                                          "--output", str(tmp_path / "speech.json")])
        whisper_worker.main()
        assert seen["options"] == {"threshold": 0.5, "min_silence_duration_ms": 100, "speech_pad_ms": 30}

    @pytest.mark.skipif(not os.path.isfile(WHISPER_PYTHON), reason="no local Whisper environment")
    def test_the_real_worker_hears_a_tone_as_sound_and_silence_as_nothing(self, tmp_path):
        samples = np.zeros(RATE * 2, dtype=np.float32)
        add_tone(samples, 0.5, 1.0, 1000, 0.3)
        wav = tmp_path / "tone.wav"
        with wave.open(str(wav), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes((samples * 32767).astype(np.int16).tobytes())
        output = tmp_path / "speech.json"
        done = subprocess.run([WHISPER_PYTHON, whisper_worker.__file__, "--speech-only", "--audio", str(wav), "--output",
                               str(output)], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr[-500:]
        found = json.loads(output.read_text())
        assert found["sound"] == [[0.48, 1.02]] and isinstance(found["speech"], list)


# --------------------------------------------------------------------------------------------------------------------
# The renderer measures speech only for a pause cap, and pacing uses it
# --------------------------------------------------------------------------------------------------------------------

class TestRendererMeasuresSpeechForTheCap:
    def render(self, monkeypatch, tmp_path, measured, no_words=False, **request_fields):
        from clip_engine.services import rendering_service
        from clip_engine.services.rendering_service import RenderRequest, RenderingService

        calls = []

        async def measure(video_path, window_start_ms, window_ms, python, work_dir=None, skips=()):
            calls.append((video_path, window_start_ms, window_ms, work_dir, list(skips)))
            return measured

        monkeypatch.setattr(rendering_service, "measure_speech", measure)
        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        service = RenderingService()

        async def dims(_path):
            return 1920, 1080

        async def plan_layout(request, src_w, src_h, window_start_ms, window_ms):
            return ClipLayoutPlan([ShotLayout(0, window_ms, LayoutType.SCREEN_CAM)], 1920, 1080)

        async def render_edit(request, *args):
            open(request.output_path, "wb").write(b"\0" * 64)

        async def no_audio(_path):
            return False

        monkeypatch.setattr(service, "_get_video_dimensions", dims)
        monkeypatch.setattr(service, "_plan_layout", plan_layout)
        monkeypatch.setattr(service, "_render_edit", render_edit)
        monkeypatch.setattr(service, "_has_audio", no_audio)
        # "working on [1.8 s] Acme Studio" at 20 s in the source, "Acme" stretched over the pause
        said = [TranscriptWord("working", 20_000, 20_600), TranscriptWord("on", 20_600, 21_000),
                TranscriptWord("Acme", 21_000, 23_000), TranscriptWord("Studio", 23_000, 23_500)]
        request = RenderRequest(
            video_path="src.mp4", output_path=str(tmp_path / "clip.mp4"), start_time_ms=20_000, end_time_ms=23_500,
            source_width=1920, source_height=1080,
            transcript_segments=[TranscriptSegment(20_000, 23_500, "working on Acme Studio",
                                                   words=[] if no_words else said)],
            **{"pacing": "tight", **request_fields})
        return asyncio.run(service.render_clip(request)), calls

    # window starts 150 ms before the clip (audio padding): speech and sound in window ms
    SPEECH = MeasuredSpeech([(150, 1150), (2950, 3650)], [(150, 1150), (2950, 3650)])

    def test_with_the_cap_the_window_is_measured_and_the_hidden_pause_is_cut(self, monkeypatch, tmp_path):
        result, calls = self.render(monkeypatch, tmp_path, self.SPEECH, max_pause_ms=CAP_MS)
        assert calls == [("src.mp4", 19_850, 3800, str(tmp_path), [])]
        assert kept_ms(result.keep_intervals_ms, 1150, 2950) == pytest.approx(KEEP_PAUSE_MS, abs=40)

    def test_the_skips_reach_the_measurement_in_window_time(self, monkeypatch, tmp_path):
        _result, calls = self.render(monkeypatch, tmp_path, self.SPEECH, max_pause_ms=CAP_MS,
                                     skip_ranges_ms=[(21_200, 22_000)])
        assert calls[0][4] == [(1350, 2150)]

    @pytest.mark.parametrize("fields", [{"longform": True}, {"include_audio": False}, {"no_words": True}])
    def test_nothing_to_measure_for_longform_without_audio_or_without_word_timings(self, monkeypatch, tmp_path, fields):
        _result, calls = self.render(monkeypatch, tmp_path, self.SPEECH, max_pause_ms=CAP_MS, **fields)
        assert calls == []

    def test_the_measured_sound_reaches_pacing_too(self, monkeypatch, tmp_path):
        # "Acme" (window 1150-3150) not heard by Silero; the voice band shows the real word from 2700.
        measured = MeasuredSpeech([(150, 1150), (3150, 3650)], [(2700, 3150)])
        result, _calls = self.render(monkeypatch, tmp_path, measured, max_pause_ms=CAP_MS)
        assert kept_ms(result.keep_intervals_ms, 2700, 3150) == 450
        assert kept_ms(result.keep_intervals_ms, 1150, 2700) == pytest.approx(KEEP_PAUSE_MS, abs=40)

    def test_without_the_cap_nothing_is_measured(self, monkeypatch, tmp_path):
        result, calls = self.render(monkeypatch, tmp_path, self.SPEECH)
        assert calls == [] and kept_ms(result.keep_intervals_ms, 1150, 2950) == 1800

    def test_natural_pacing_measures_nothing(self, monkeypatch, tmp_path):
        _result, calls = self.render(monkeypatch, tmp_path, self.SPEECH, max_pause_ms=CAP_MS, pacing="natural")
        assert calls == []

    def test_no_measurement_falls_back_to_the_word_timings(self, monkeypatch, tmp_path):
        result, calls = self.render(monkeypatch, tmp_path, None, max_pause_ms=CAP_MS)
        assert len(calls) == 1 and kept_ms(result.keep_intervals_ms, 1150, 2950) == 1800
