"""Negative controls for measured-speech pacing, fork side.

For each guard, copy `engine/` and `bridge/` to a throwaway folder, remove the guard from the copy (an exact source edit
that must match once), and run the tests that cover it there. A control passes only when at least one of its tests FAILS
for the expected reason without the guard (an assertion by default; a named exception or pytest failure otherwise). The
same tests must pass on the unchanged copy first.

Run it like the tests, from `engine/`, with the engine venv's python and the pytest target on PYTHONPATH:

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        PYTHONPATH=<pytest target> TMPDIR=<scratch> \\
        <main checkout>/engine-venv/bin/python -B tests/speech_pacing_controls.py

Exit 0 when every control fails as it should; 1 otherwise.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import picker_controls as harness  # noqa: E402  (same staging, test run and verdict rules)

T = "tests/test_speech_pacing.py::"
SILENCE, MEASURE, SOUND, WORKER, RENDER, NO_LOSS, FILLER, LONGFORM, CAPTION = (f"{T}{name}::" for name in (
    "TestMeasuredSilences", "TestMeasureSpeech", "TestSoundStretches", "TestWorkerSpeechOnly",
    "TestRendererMeasuresSpeechForTheCap", "TestAMissingMeasurementNeverDeletesAWord", "TestFillersBesideAMeasuredPause",
    "TestLongformAndAScreenOnlyShot", "TestCaptionsOnAStretchedWord"))
DA = "tests/test_picker.py::TestDeadAirPacing::"
EDITOR = "engine/clip_engine/services/clip_editor.py"
SPEECH = "engine/clip_engine/services/speech_activity.py"
WORKER_FILE = "engine/clip_engine/whisper_worker.py"
RENDERER = "engine/clip_engine/services/rendering_service.py"
CLOCK = MEASURE + "test_the_worker_hears_the_window_on_the_render_clock"
PIECES = MEASURE + "test_only_the_pieces_that_play_are_measured_and_the_answer_comes_back_in_window_time"
CANCEL = MEASURE + "test_a_cancelled_measurement_stops_the_worker_and_still_cancels"
HUNG = MEASURE + "test_a_hung_worker_is_stopped_at_the_timeout"
DENSE = SOUND + "test_dense_talk_with_one_short_pause_still_shows_the_pause_and_a_quiet_word"
GATE = SOUND + "test_a_noise_gate_never_lets_the_room_hold_a_pause_open"
BACKGROUND = SOUND + "test_talk_over_steady_background_audio_and_a_quiet_word_still_show"

# (guard, file in the fork, exact original text, replacement, covering tests, expected failure text)
CONTROLS = [
    ("measured silences are cut", EDITOR,
     "            propose(gap_start, gap_end, keep_pause_ms, pause_limit(gap_start, between_words=True))\n",
     "            pass\n", [SILENCE + "test_a_pause_hidden_inside_a_stretched_word_is_cut_down_to_a_breath",
                          RENDER + "test_with_the_cap_the_window_is_measured_and_the_hidden_pause_is_cut"], "AssertionError"),
    ("with measured speech a word gap is no pause by itself", EDITOR,
     "        if speech_ms is not None and not fillers:\n            continue\n", "",
     [SILENCE + "test_a_word_gap_the_measurement_hears_as_sound_is_not_cut"], "AssertionError"),
    ("sound inside a word Silero did not hear is that word", EDITOR, "        if voiced < MIN_VOICED_MS:\n",
     "        if False:\n", [SILENCE + "test_sound_inside_a_word_silero_did_not_hear_is_that_word",
                            RENDER + "test_the_measured_sound_reaches_pacing_too"], "AssertionError"),
    ("sound joined to speech is speech", EDITOR,
     "    evidence += [(start, end) for start, end in sound if any(min(end, b) >= max(start, a) for a, b in heard)]\n", "",
     [SILENCE + "test_sound_joined_to_speech_keeps_a_start_silero_was_late_for"], "AssertionError"),
    ("sound that just touches speech is speech", EDITOR,
     "if any(min(end, b) >= max(start, a) for a, b in heard)]\n", "if any(min(end, b) > max(start, a) for a, b in heard)]\n",
     [SILENCE + "test_sound_that_just_touches_speech_is_speech_too"], "AssertionError"),
    ("sound counts only inside the unheard word's timing", EDITOR,
     "                (max(start, word.start_ms), min(end, word.end_ms)) for start, end in sound\n",
     "                (start, end) for start, end in sound\n",
     [SILENCE + "test_sound_apart_from_speech_never_holds_a_pause_open"], "AssertionError"),
    ("a word timing with no sound is no speech", EDITOR,
     "            evidence += inside\n", "            evidence += [(word.start_ms, word.end_ms)]\n",
     [SILENCE + "test_a_word_timing_with_no_sound_at_all_is_a_pause_whisper_stretched_it_over",
      NO_LOSS + "test_a_long_word_timing_with_nothing_in_it_is_still_a_pause_whisper_stretched_a_word_over"],
     "AssertionError"),
    ("a sliver of measured speech does not make a word heard", EDITOR, "MIN_VOICED_MS = 50\n", "MIN_VOICED_MS = 1\n",
     [SILENCE + "test_a_word_with_only_a_sliver_of_measured_speech_counts_as_not_heard"], "AssertionError"),
    ("silences lie between the first word and the last", EDITOR,
     "        start, end = max(start, first), min(end, last)\n", "",
     [SILENCE + "test_silence_outside_the_spoken_part_is_no_pause_on_a_screen_only_shot",
      SILENCE + "test_silences_lie_between_the_first_word_and_the_last"], "AssertionError"),
    ("fillers still go by the words with measured speech", EDITOR,
     "        if speech_ms is not None and not fillers:\n", "        if speech_ms is not None:\n",
     [SILENCE + "test_fillers_are_still_removed_in_full"], "AssertionError"),
    ("the cap cuts between words on a screen-only shot", EDITOR,
     "        if pause_cap_ms is not None and threshold is None and between_words:\n            return pause_cap_ms\n", "",
     [DA + "test_the_cap_cuts_a_pause_between_words_on_a_screen_only_shot_but_never_its_lead_in_or_tail",
      SILENCE + "test_a_screen_only_shot_is_cut_between_measured_words_but_not_before_or_after_them"], "AssertionError"),
    ("only between words: a screen-only lead-in and tail are never cut", EDITOR,
     "        if pause_cap_ms is not None and threshold is None and between_words:\n",
     "        if pause_cap_ms is not None and threshold is None:\n",
     [DA + "test_the_cap_cuts_a_pause_between_words_on_a_screen_only_shot_but_never_its_lead_in_or_tail"], "AssertionError"),
    # A missing measurement never deletes a word.
    ("a normal-length word nothing was measured in stays whole", EDITOR,
     "            if not inside and (word.end_ms - word.start_ms <= STRETCHED_WORD_MS or not sound):\n",
     "            if False:\n", [NO_LOSS + "test_a_normal_length_word_with_nothing_measured_in_it_stays_whole",
                                NO_LOSS + "test_with_no_sound_measured_at_all_even_a_long_unheard_word_stays"],
     "AssertionError"),
    ("no sound measured at all keeps every unheard word", EDITOR,
     "STRETCHED_WORD_MS or not sound):\n", "STRETCHED_WORD_MS):\n",
     [NO_LOSS + "test_with_no_sound_measured_at_all_even_a_long_unheard_word_stays"], "AssertionError"),
    # A filler beside a measured pause.
    ("a cut filler is no speech for the measured silences", EDITOR,
     "        heard = _without(speech_ms, filler_cuts, min_remnant=MIN_VOICED_MS)\n"
     "        sound = _without(sound_ms or [], filler_cuts, min_remnant=MIN_VOICED_MS)\n",
     "        heard, sound = speech_ms, sound_ms or []\n",
     [FILLER + "test_the_filler_goes_and_the_pause_beside_it_is_cut"], "AssertionError"),
    ("Silero's padding past a cut filler is no speech", EDITOR,
     "        heard = _without(speech_ms, filler_cuts, min_remnant=MIN_VOICED_MS)\n"
     "        sound = _without(sound_ms or [], filler_cuts, min_remnant=MIN_VOICED_MS)\n",
     "        heard = _without(speech_ms, filler_cuts)\n        sound = _without(sound_ms or [], filler_cuts)\n",
     [FILLER + "test_silero_padding_past_the_filler_cut_does_not_bring_it_back"], "AssertionError"),
    ("only a stub the filler cut trimmed goes; untouched sound stays", EDITOR,
     "            if end <= c_start or start >= c_end:\n                kept.append((start, end))\n",
     "            if end <= c_start or start >= c_end:\n                if end - start >= min_remnant:\n"
     "                    kept.append((start, end))\n",
     [FILLER + "test_a_short_sound_the_filler_cut_does_not_touch_still_holds_its_word"], "AssertionError"),
    ("overlapping cuts are one cut before snapping", EDITOR,
     "        if joined and start <= joined[-1][1]:\n", "        if False:\n",
     [FILLER + "test_the_filler_goes_and_the_pause_beside_it_is_cut"], "AssertionError"),
    # Captions on a stretched word.
    ("a caption ends where what is left of its word ends", EDITOR,
     "            end = time_map.to_output_clamped(pieces[-1][1])\n",
     "            end = time_map.to_output(relative_end) or start + 1\n",
     [CAPTION + "test_a_word_whose_stretched_end_is_cut_keeps_its_caption_for_what_is_left"], "AssertionError"),
    ("a word with both stretched ends cut keeps its caption", EDITOR,
     "            start = time_map.to_output_clamped(pieces[0][0])\n",
     "            if time_map.to_output(relative_start) is None and time_map.to_output(relative_end) is None:\n"
     "                continue\n            start = time_map.to_output_clamped(pieces[0][0])\n",
     [CAPTION + "test_a_word_with_both_stretched_ends_cut_keeps_its_caption"], "AssertionError"),
    # Longform.
    ("longform never cuts a screen-only shot", EDITOR,
     "            return None if threshold is None else max(threshold, LONGFORM_MIN_PAUSE_MS)\n",
     "            if threshold is not None:\n                return max(threshold, LONGFORM_MIN_PAUSE_MS)\n",
     [LONGFORM + "test_longform_never_cuts_a_screen_only_shot_even_with_a_cap"], "AssertionError"),
    ("the renderer measures only for a pause cap", RENDERER,
     "        if (request.max_pause_ms is None or request.longform or not request.include_audio\n",
     "        if (request.longform or not request.include_audio\n",
     [RENDER + "test_without_the_cap_nothing_is_measured"], "AssertionError"),
    ("nothing to measure for longform, without audio or without word timings", RENDERER,
     "        if (request.max_pause_ms is None or request.longform or not request.include_audio\n"
     "                or not self._paces(request) or not any(s.words for s in request.transcript_segments)):\n",
     "        if (request.max_pause_ms is None\n                or not self._paces(request)):\n",
     [RENDER + "test_nothing_to_measure_for_longform_without_audio_or_without_word_timings"], "AssertionError"),
    ("the measured sound reaches pacing", RENDERER,
     "            speech_ms=measured.speech if measured else None, sound_ms=measured.sound if measured else None,\n",
     "            speech_ms=measured.speech if measured else None,\n",
     [RENDER + "test_the_measured_sound_reaches_pacing_too"], "AssertionError"),
    ("the measurement reaches pacing at all", RENDERER,
     "        keeps = self._keep_intervals(request, pacing_plan, window_start_ms, window_ms, measured)\n",
     "        keeps = self._keep_intervals(request, pacing_plan, window_start_ms, window_ms)\n",
     [RENDER + "test_with_the_cap_the_window_is_measured_and_the_hidden_pause_is_cut"], "AssertionError"),
    ("the skips reach the measurement", RENDERER,
     "        measured = await self._measured_speech(request, window_start_ms, window_ms, skips)\n",
     "        measured = await self._measured_speech(request, window_start_ms, window_ms, [])\n",
     [RENDER + "test_the_skips_reach_the_measurement_in_window_time"], "AssertionError"),
    # The render's audio clock.
    ("the window is extracted from its own start", SPEECH,
     '"-accurate_seek", "-ss", f"{(window_start_ms + start) / 1000:.3f}", ', '"-accurate_seek", ', [CLOCK],
     "AssertionError"),
    ("late audio and dropped packets become silence", SPEECH,
     '            "-af", f"aresample={SPEECH_SAMPLE_RATE}:async=1:first_pts=0:min_hard_comp=0.001",\n', "",
     [CLOCK], "AssertionError"),
    # Only the pieces that play.
    ("only the pieces that play are measured", SPEECH,
     "    pieces = pieces_from_skips(0, window_ms, skips)\n", "    pieces = [(0, window_ms)]\n", [PIECES],
     "AssertionError"),
    ("the answer comes back in window time", SPEECH,
     "                found.append((piece_start + start - offset, piece_start + end - offset))\n",
     "                found.append((start, end))\n", [PIECES], "AssertionError"),
    ("each piece is exactly its own length on the played clock", SPEECH,
     "    return frames + b\"\\0\\0\" * (samples - len(frames) // 2)\n", "    return frames[:-640]\n", [PIECES, CLOCK],
     "AssertionError"),
    # Bounded, stoppable, diagnosable.
    ("a failed measurement is no measurement, never a failed render", SPEECH,
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure falls back to the word timings\n",
     "    except OSError as error:\n", [MEASURE + "test_a_failing_worker_or_a_bad_answer_means_no_measurement"],
     "SpeechMeasureError"),
    ("a hung worker is stopped at the timeout", SPEECH, "                                              timeout=SPEECH_TIMEOUT_SECONDS)\n",
     "                                              timeout=None)\n", [HUNG], "AssertionError"),
    ("a timeout warning says how long it waited", SPEECH, "str(error) or f\"over {", "error or f\"over {",
     [HUNG], "AssertionError"),
    ("a stopped measurement stops its child", SPEECH,
     "    except BaseException:\n        await terminate_process(process)\n        raise\n",
     "    except BaseException:\n        raise\n", [CANCEL, HUNG], "AssertionError"),
    ("a cancelled measurement still cancels", SPEECH,
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure falls back to the word timings\n",
     "    except BaseException as error:  # noqa: BLE001\n", [CANCEL], "Failed: DID NOT RAISE"),
    ("a failing tool is logged with its exit code and stderr tail", SPEECH,
     "        raise SpeechMeasureError(f\"{what} exited {process.returncode}: {stderr or '(no stderr)'}\")\n",
     "        raise SpeechMeasureError(f\"{what} failed\")\n",
     [MEASURE + "test_a_failing_worker_is_logged_with_its_exit_code_and_the_end_of_its_stderr"], "AssertionError"),
    ("the measurement is bounded by a minute", SPEECH, "SPEECH_TIMEOUT_SECONDS = 60\n",
     "SPEECH_TIMEOUT_SECONDS = 300\n", [MEASURE + "test_the_whole_measurement_is_bounded_by_a_minute"], "AssertionError"),
    ("the worker answer is validated", SPEECH,
     "        raise ValueError(\"a speech stretch is not two numbers\")\n", "        continue\n",
     [MEASURE + "test_a_malformed_answer_is_refused"], "Failed: DID NOT RAISE"),
    ("the worker answer must carry both lists", SPEECH,
     "    if not isinstance(value, list):\n        raise ValueError(\"no speech list\")\n",
     "    if not isinstance(value, list):\n        return []\n",
     [MEASURE + "test_a_malformed_answer_is_refused"], "Failed: DID NOT RAISE"),
    ("the worker splits speech at a pause of a tenth of a second", WORKER_FILE, '"min_silence_duration_ms": 100',
     '"min_silence_duration_ms": 2000', [WORKER + "test_a_pause_of_a_tenth_of_a_second_already_splits_speech"],
     "AssertionError"),
    ("the worker writes the sound", WORKER_FILE, '            "sound": sound_stretches(audio)}', '            "sound": []}',
     [WORKER + "test_it_writes_speech_and_sound_in_seconds_and_loads_no_whisper_model"], "AssertionError"),
    # The sound measure.
    ("the level is true dBFS", WORKER_FILE,
     "    return 2 * power.sum(axis=1) / (hop * np.sum(window ** 2))\n", "    return power.mean(axis=1)\n",
     [SOUND + "test_the_level_is_true_dbfs", GATE], "AssertionError"),
    ("the floor is the quietest 200 ms, not the quietest tenth", WORKER_FILE,
     "    quietest = np.convolve(power, np.ones(span) / span, mode=\"valid\").min()\n",
     "    quietest = np.percentile(power, 10)\n", [DENSE], "AssertionError"),
    ("the floor never drops below digital silence", WORKER_FILE,
     "    floor = max(10 * np.log10(quietest + 1e-12), SOUND_SILENCE_DBFS)\n",
     "    floor = 10 * np.log10(quietest + 1e-12)\n", [GATE], "AssertionError"),
    ("sound is 10 dB over the floor, not 18", WORKER_FILE, "SOUND_OVER_FLOOR_DB = 10\n",
     "SOUND_OVER_FLOOR_DB = 18\n", [DENSE, BACKGROUND], "AssertionError"),
    ("sound is well over the floor", WORKER_FILE, "SOUND_OVER_FLOOR_DB = 10\n", "SOUND_OVER_FLOOR_DB = 1\n",
     [SOUND + "test_sound_is_the_voice_band_well_over_the_floor_joined_over_short_dips"], "AssertionError"),
    ("sound is the voice band", WORKER_FILE, "SOUND_BAND_HZ = (250, 3800)\n", "SOUND_BAND_HZ = (0, 8000)\n",
     [SOUND + "test_sound_is_the_voice_band_well_over_the_floor_joined_over_short_dips"], "AssertionError"),
    ("sound is joined over short dips", WORKER_FILE, "SOUND_JOIN_SECONDS = 0.1\n", "SOUND_JOIN_SECONDS = 0.0\n",
     [SOUND + "test_sound_is_the_voice_band_well_over_the_floor_joined_over_short_dips"], "AssertionError"),
    ("--speech-only loads no Whisper model", WORKER_FILE, "    if args.speech_only:\n", "    if False:\n",
     [WORKER + "test_it_writes_speech_and_sound_in_seconds_and_loads_no_whisper_model"], "Failed: no Whisper model"),
]


if __name__ == "__main__":
    harness.CONTROLS[:] = CONTROLS
    sys.exit(harness.main())
