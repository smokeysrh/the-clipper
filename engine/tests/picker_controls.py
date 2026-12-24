"""Negative controls for the build-in-public picker, fork side.

For each guard, copy `engine/` and `bridge/` to a throwaway folder, remove the guard from the copy (an exact source edit
that must match once), and run the tests that cover it there. A control passes only when at least one of its tests FAILS
for the expected reason without the guard (an assertion by default; a named exception where the guard is "never raises").
The same tests must pass on the unchanged copy first.

Run it like the tests, from `engine/`, with the engine venv's python and the pytest target on PYTHONPATH:

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
        PYTHONPATH=<scratch>/pytest-target TMPDIR=<scratch> \
        <main checkout>/engine-venv/bin/python -B tests/picker_controls.py

Exit 0 when every control fails as it should; 1 otherwise.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

FORK = Path(__file__).resolve().parents[2]
T = "tests/test_picker.py::"
PLANNER = "engine/clip_engine/services/intelligence_planner.py"
PEAKS = "engine/clip_engine/services/audio_peaks.py"
FRAMES = "engine/clip_engine/services/planner_frames.py"
EDITOR = "engine/clip_engine/services/clip_editor.py"
RENDER = "engine/clip_engine/services/rendering_service.py"
PIPELINE = "engine/clip_engine/services/ai_clipping_pipeline.py"
BRIDGE = "bridge/bridge_runner.py"
FIT, PLAN, PROMPT, PK, FR, DA, PL, RP, BC, EV = (f"{T}{name}::" for name in (
    "TestFitPayoffWindow", "TestPayoffThroughThePlanner", "TestPresetPromptPath", "TestFindPeaks",
    "TestChooseFrameTimes", "TestDeadAirPacing", "TestPipelinePlumbing", "TestRenderPayoffTime", "TestBridgeContract",
    "TestPayoffTextIsEvidenceForThePayoffTime"))
DET = f"{T}TestDetectOnRealAudio::"
OS, CAP, BL, WIN, TP = (f"{T}{name}::" for name in (
    "TestOptionalSignalsNeverFailTheJob", "TestPauseCapNeverDeletesSpeech", "TestBiggerLaughAfterThePayoff",
    "TestJokeEndingRuleInTheWindow", "TestJokeEndingRuleThroughThePlanner"))

# (guard, file in the fork, exact original text, replacement, covering tests, expected failure text)
CONTROLS = [
    ("a clip that rolls past its payoff is cut back to within about a second", PLANNER,
     "    if end_ms > desired_end_ms or end_ms < min(desired_end_ms, cutoff_ms + PAYOFF_MIN_TAIL_MS):\n        end_ms = desired_end_ms\n",
     "    if end_ms < min(desired_end_ms, cutoff_ms + PAYOFF_MIN_TAIL_MS):\n        end_ms = desired_end_ms\n",
     [FIT + "test_a_clip_that_rolls_on_is_cut_within_a_second_of_the_punchline", PLAN + "test_a_rolling_clip_is_trimmed_and_the_payoff_is_reported"],
     "AssertionError"),
    ("a clip that ends before its payoff lands is extended to it", PLANNER,
     "    if end_ms > desired_end_ms or end_ms < min(desired_end_ms, cutoff_ms + PAYOFF_MIN_TAIL_MS):\n        end_ms = desired_end_ms\n",
     "    if end_ms > desired_end_ms:\n        end_ms = desired_end_ms\n",
     [FIT + "test_a_clip_that_ends_before_the_payoff_lands_is_extended_to_it"], "AttributeError"),
    ("a beat still resolving is let finish before the cut", PLANNER,
     "    cutoff_ms = max(payoff_ms, resolves_ms or 0, laugh_end_ms or 0)\n", "    cutoff_ms = max(payoff_ms, laugh_end_ms or 0)\n",
     [FIT + "test_a_beat_still_resolving_is_let_finish_then_cut"], "AssertionError"),
    ("a resolving time far from the payoff is ignored", PLANNER,
     "    if resolves_ms is not None and not (payoff_ms <= resolves_ms <= payoff_ms + MAX_RESOLVE_AFTER_PAYOFF_MS):\n        resolves_ms = None\n",
     "", [FIT + "test_a_resolving_time_that_is_far_away_is_ignored", FIT + "test_a_resolving_time_before_the_payoff_is_ignored"],
     "AssertionError"),
    ("the cut stops before the next sentence, clear of the render padding", PLANNER,
     "        desired_end_ms = min(desired_end_ms, max(cutoff_ms, following.start_time_ms - NEXT_WORD_GUARD_MS))\n", "        pass\n",
     [FIT + "test_it_stops_before_speech_that_follows_the_payoff"], "AssertionError"),
    ("a payoff inside a word lets the word finish", PLANNER,
     "            if word.start_time_ms + PAYOFF_WORD_SNAP_TOLERANCE_MS < time_ms < word.end_time_ms:\n                return word.end_time_ms\n",
     "            pass\n", [FIT + "test_a_payoff_inside_a_word_lets_the_word_finish"], "AssertionError"),
    ("a short clip moves its in-point earlier instead of rolling the end on", PLANNER,
     "        wanted_start = end_ms - min_duration_ms\n", "        wanted_start = end_ms\n",
     [FIT + "test_a_short_clip_moves_its_in_point_earlier_and_never_rolls_the_end_on", PLAN + "test_a_short_funny_clip_gets_more_setup_before_it_and_still_ends_on_the_payoff"],
     "AssertionError"),
    ("the new in-point is a transcript line start", PLANNER,
     "        start_ms = line_start if end_ms - line_start <= max_duration_ms else wanted_start\n", "        start_ms = wanted_start\n",
     [FIT + "test_the_new_in_point_is_the_start_of_a_transcript_line"], "AssertionError"),
    ("a clip that cannot reach the minimum inside its range gives up the payoff fit", PLANNER,
     "        if wanted_start < floor_ms:\n            return None\n", "", [FIT + "test_it_gives_up_when_the_minimum_cannot_be_reached_without_leaving_the_range"],
     "AssertionError"),
    ("a clip over the maximum loses its start, not its payoff", PLANNER,
     "    elif end_ms - start_ms > max_duration_ms:\n", "    elif False:\n",
     [FIT + "test_a_clip_over_the_maximum_loses_its_start_not_its_payoff"], "AssertionError"),
    ("an unusable payoff time leaves the planner's edges alone", PLANNER,
     "    if payoff_ms is None or not (start_ms <= payoff_ms <= end_ms + PAYOFF_MAX_OVERRUN_MS):\n        return None\n", "",
     [FIT + "test_no_usable_payoff_time_means_no_change"], "AssertionError"),
    ("the sentence snap does not roll a payoff-bound end on to the next sentence", PLANNER,
     "adjusted_end_ms = original_end_ms if payoff_fit is not None else find_sentence_end_boundary(", "adjusted_end_ms = find_sentence_end_boundary(",
     [PLAN + "test_the_sentence_snap_does_not_roll_the_end_on_to_the_next_sentence"], "AssertionError"),
    ("the payoff rules run only for the preset", PLANNER,
     "                if getattr(self, '_current_preset', None) and transcript:\n                    payoff_fit = fit_payoff_window(",
     "                if transcript:\n                    payoff_fit = fit_payoff_window(",
     [PLAN + "test_the_preset_off_never_trims_a_clip"], "AssertionError"),
    ("no preset keeps the upstream prompt", PLANNER,
     "        if self._current_preset == PRESET_BUILD_IN_PUBLIC and transcript:\n", "        if transcript:\n",
     [PROMPT + "test_no_preset_leaves_the_upstream_prompt_untouched"], "AssertionError"),
    ("an unknown preset is refused before any call", PLANNER,
     "        if content_preset is not None and content_preset not in CONTENT_PRESETS:\n            raise IntelligencePlanningError(f\"Unknown content preset {content_preset!r}\", retryable=False)\n",
     "", [PROMPT + "test_an_unknown_preset_is_refused_before_any_call"], "Failed"),
    ("the planner reads audio peaks as events in the transcript", PLANNER,
     "        transcript_text = self._build_transcript_text(transcript, self._current_peaks)\n",
     "        transcript_text = self._build_transcript_text(transcript)\n",
     [PROMPT + "test_peaks_appear_as_events_in_time_order_inside_the_transcript"], "StopIteration"),
    ("the prompt claims audio events and frames only when it has them", PLANNER,
     "        if has_peaks:\n            evidence.append(", "        if True:\n            evidence.append(",
     [PROMPT + "test_without_peaks_or_frames_the_prompt_does_not_claim_them"], "AssertionError"),
    ("the preset scores use the energy dimension", PLANNER,
     "virality_score=self._score_clip(clip, rubric_dimensions(getattr(self, \"_current_preset\", None))),", "virality_score=self._score_clip(clip),",
     [PROMPT + "test_scores_use_the_preset_dimensions"], "AssertionError"),
    ("frames are labelled as contact sheets", PLANNER,
     "                \"text\": frame.get(\"label\") or f\"Frame at {frame['timestamp_ms'] / 1000:.1f} seconds:\",\n",
     "                \"text\": f\"Frame at {frame['timestamp_ms'] / 1000:.1f} seconds:\",\n",
     [PROMPT + "test_frames_ride_in_the_same_call_with_their_own_labels"], "AssertionError"),
    ("a longform edit ignores the preset", PLANNER,
     "        self._current_preset = content_preset if (not longform and transcript) else None\n",
     "        self._current_preset = content_preset\n", [PROMPT + "test_a_longform_edit_ignores_the_preset"], "AssertionError"),
    # -- the quoted payoff line is evidence for the payoff time
    ("a payoff time read off the end of the clip moves back to the line the planner quoted", PLANNER,
     "            claimed_ms, payoff_ms = payoff_ms, line_end_ms\n", "            pass\n",
     [EV + "test_a_time_read_off_the_end_of_the_clip_moves_back_to_the_line_it_quotes",
      PLAN + "test_the_plan_ends_on_the_quoted_line_when_the_time_was_read_off_the_end"], "AssertionError"),
    ("a laugh right after the line keeps the planner's time", PLANNER,
     "        if later_words >= PAYOFF_LATER_TALK_MIN_WORDS:\n", "        if True:\n",
     [EV + "test_a_laugh_right_after_the_line_keeps_the_planners_time"], "AssertionError"),
    ("a quote needs most of its words found back to back", PLANNER,
     "    needed = max(PAYOFF_TEXT_MIN_WORDS, math.ceil(PAYOFF_TEXT_MATCH_SHARE * len(wanted)))  # a one-word quote never reaches it\n", "    needed = 1\n",
     [EV + "test_a_few_words_of_the_line_are_enough_when_most_of_it_is_found",
      EV + "test_a_line_said_before_the_clip_starts_is_not_this_clips_payoff",
      EV + "test_a_quote_that_is_not_there_or_is_one_word_finds_nothing"], "AssertionError"),
    ("the quote is searched only inside the clip", PLANNER,
     "    window = [w for w in words if start_ms <= w.start_time_ms <= claimed_ms + PAYOFF_MAX_OVERRUN_MS]\n",
     "    window = [w for w in words if w.start_time_ms <= claimed_ms + PAYOFF_MAX_OVERRUN_MS]\n",
     [EV + "test_a_line_said_before_the_clip_starts_is_not_this_clips_payoff"], "AssertionError"),
    ("the occurrence nearest the claimed time wins", PLANNER,
     "                    if best is None or candidate[:2] > best[:2]:\n", "                    if best is None or candidate[0] > best[0]:\n",
     [EV + "test_the_occurrence_nearest_the_claimed_time_wins_when_it_is_said_twice"], "AssertionError"),
    ("the planner is told to end on the first line that lands and to quote it", PLANNER,
     "End on the FIRST line that lands the laugh or the result.", "End on the line that lands the laugh or the result.",
     [PROMPT + "test_the_prompt_ends_a_clip_on_the_first_line_that_lands_and_asks_for_the_exact_words"], "AssertionError"),
    # -- audio peaks
    ("a quiet room never counts as a reaction", PEAKS, "    loud = (over >= PEAK_MIN_DB_OVER) & (smooth >= SILENCE_FLOOR_DB)\n",
     "    loud = over >= PEAK_MIN_DB_OVER\n", [PK + "test_quiet_room_noise_never_counts_even_when_it_jumps"], "AssertionError"),
    ("a short blip is not a reaction", PEAKS, "        if end_ms - start_ms < MIN_PEAK_MS:\n            continue\n", "",
     [PK + "test_a_short_blip_is_not_a_reaction"], "AssertionError"),
    ("a breath inside one laugh does not split it", PEAKS, "        if runs and index - runs[-1][1] <= MERGE_GAP_HOPS:\n",
     "        if runs and index - runs[-1][1] <= 1:\n", [PK + "test_a_dip_inside_one_laugh_does_not_split_it"], "AssertionError"),
    ("the peak budget keeps only the strongest", PEAKS,
     "        peaks = sorted(sorted(peaks, key=lambda p: (-p.db_over, p.start_ms))[:budget], key=lambda p: p.start_ms)\n",
     "        peaks = peaks[:budget]\n", [PK + "test_the_budget_keeps_the_strongest_in_time_order"], "AssertionError"),
    ("peaks are measured against the surrounding minute, not an absolute level", PEAKS,
     "    over = smooth - _rolling_baseline(smooth)\n", "    over = smooth + 35.0\n",
     [PK + "test_steady_loudness_has_no_peaks", PK + "test_a_sustained_loud_stretch_is_one_peak_with_its_time_and_strength"], "AssertionError"),
    ("the audio is measured only through the voice band", PEAKS, '    command += ["-map", "0:a:0", "-vn", "-af", VOICE_BAND_FILTER, ',
     '    command += ["-map", "0:a:0", "-vn", ', [DET + "test_a_loud_rumble_outside_the_voice_band_is_not_a_peak"], "AssertionError"),
    ("an unmeasurable source gives no peaks and no error", PEAKS, "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n",
     "    except OSError as error:\n", [DET + "test_a_recording_with_no_audio_gives_no_peaks_and_no_error", DET + "test_an_unreadable_file_gives_no_peaks_and_no_error"],
     "MediaProcessError"),
    ("the audio is streamed with a carry across chunk reads", PEAKS, "            carry = data[usable:]\n", "            carry = b''\n",
     [DET + "test_the_audio_is_streamed_in_chunks_with_a_flat_answer"], "AssertionError"),
    # -- frames
    ("the frame total is capped", FRAMES, "        if len(chosen) < MAX_PLANNER_FRAMES and all(", "        if all(",
     [FR + "test_the_total_is_capped_and_peak_frames_win_over_the_grid"], "AssertionError"),
    ("frames keep a minimum gap", FRAMES, "all(abs(time_s - other) >= MIN_FRAME_GAP_SECONDS for other in chosen)", "True",
     [FR + "test_frames_are_never_closer_than_the_minimum_gap"], "AssertionError"),
    ("each strong peak gets a frame before it and one in it", FRAMES, "        add(peak.start_ms / 1000 - BEFORE_PEAK_SECONDS)\n        add(peak.mid_ms / 1000)\n", "        pass\n",
     [FR + "test_each_strong_peak_gets_a_frame_before_it_and_one_in_it", FR + "test_frames_are_denser_near_peaks_than_in_the_grid_alone"], "AssertionError"),
    ("frames are sent as nine-frame contact sheets", FRAMES, "FRAMES_PER_SHEET = SHEET_COLUMNS * SHEET_ROWS\n", "FRAMES_PER_SHEET = 1\n",
     [f"{T}TestContactSheets::test_nine_frames_per_sheet_each_sheet_one_vision_frame_with_its_times"], "AssertionError"),
    ("contact sheets that cannot be built give no frames and no error", FRAMES, "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n",
     "    except OSError as error:\n", [f"{T}TestSamplePlannerFrames::test_unreadable_frame_files_give_no_frames_and_no_error",
                                      f"{T}TestOptionalSignalsNeverFailTheJob::test_the_frame_helper_itself_never_raises_whatever_goes_wrong"], "RuntimeError"),
    # -- dead air
    ("max_pause_ms lowers the pause limit", EDITOR,
     "        if threshold is not None and pause_cap_ms is not None:\n            return min(threshold, pause_cap_ms)\n", "",
     [DA + "test_the_cap_cuts_that_pause_down_to_the_short_breath", RP + "test_the_cap_cuts_a_pause_the_default_keeps"], "AssertionError"),
    ("max_pause_ms never makes a limit looser", EDITOR, "            return min(threshold, pause_cap_ms)\n", "            return pause_cap_ms\n",
     [DA + "test_a_cap_never_makes_the_limit_looser_than_the_layout"], "AssertionError"),
    ("a screen-only shot's lead-in and tail are never cut, cap or not", EDITOR, "        if threshold is not None and pause_cap_ms is not None:\n",
     "        if pause_cap_ms is not None:\n", [DA + "test_the_cap_cuts_a_pause_between_words_on_a_screen_only_shot_but_never_its_lead_in_or_tail"],
     "TypeError"),
    ("measured laughter is protected from the cut (render)", RENDER, "        protected += range_intervals(request.protected_ranges_ms, window_start_ms, window_ms)\n", "",
     [RP + "test_a_loud_stretch_inside_a_pause_keeps_that_stretch"], "AssertionError"),
    ("protected ranges are clipped to the window", EDITOR,
     "        start, end = start - window_start_ms, end - window_start_ms\n        if end > 0 and start < window_ms:\n            protected.append((max(0, start), min(window_ms, end)))\n",
     "        start, end = start - window_start_ms, end - window_start_ms\n        protected.append((start, end))\n",
     [DA + "test_range_intervals_clip_to_the_window_and_skip_outside_ones"], "AssertionError"),
    # -- payoff time on the output timeline, and the plumbing
    ("the payoff is mapped through the pacing cuts", RENDER,
     "scaled_duration_ms(time_map.to_output_clamped(request.payoff_ms - window_start_ms), request.video_speed)",
     "scaled_duration_ms(request.payoff_ms - window_start_ms, request.video_speed)",
     [RP + "test_the_payoff_moves_earlier_by_the_dead_air_cut_before_it"], "AssertionError"),
    ("the payoff is mapped through the speed", RENDER, "time_map.to_output_clamped(request.payoff_ms - window_start_ms), request.video_speed)",
     "time_map.to_output_clamped(request.payoff_ms - window_start_ms), 1.0)", [RP + "test_a_faster_clip_maps_it_through_the_speed"], "AssertionError"),
    ("the preset reaches the planner with the peaks", PIPELINE, "                    content_preset=request.content_preset,\n                    audio_peaks=audio_peaks,\n", "",
     [PL + "test_the_preset_measures_samples_plans_once_and_reports_the_payoff"], "KeyError"),
    ("every render gets the payoff, the protected ranges and the pause cap", PIPELINE,
     "                        protected_ranges_ms=[(p.start_ms, p.end_ms) for p in audio_peaks],\n                        max_pause_ms=request.max_pause_ms,\n                        payoff_ms=segment.payoff_ms,\n", "",
     [PL + "test_the_preset_measures_samples_plans_once_and_reports_the_payoff"], "AssertionError"),
    ("nothing is measured or sampled without the preset", PIPELINE, '            if request.content_preset and transcription_status == "available":\n',
     '            if transcription_status == "available":\n', [PL + "test_without_the_preset_nothing_is_measured_or_sampled_and_no_picker_record_exists"], "AssertionError"),
    ("the picker record carries the payoff time in the output timeline", PIPELINE, '                            "payoff_ms": render_result.payoff_output_ms,\n',
     '                            "payoff_ms": segment.payoff_ms,\n', [PL + "test_the_preset_measures_samples_plans_once_and_reports_the_payoff"], "AssertionError"),
    ("the bridge refuses an unknown preset", BRIDGE, '    if preset is not None and preset not in CONTENT_PRESET_IDS:\n        raise ValueError("Invalid content preset")\n', "",
     [BC + "test_the_job_fields_are_validated_and_delivered"], "Failed"),
    ("the bridge bounds max_pause_ms", BRIDGE,
     '    if max_pause is not None and (type(max_pause) is not int or not MIN_MAX_PAUSE_MS <= max_pause <= MAX_MAX_PAUSE_MS):\n        raise ValueError("Invalid max pause")\n', "",
     [BC + "test_the_job_fields_are_validated_and_delivered"], "Failed"),
    # -- optional signals never fail the job
    ("the peak helper catches every failure, analysis included", PEAKS,
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n",
     "    except (OSError, ValueError) as error:\n", [OS + "test_the_peak_helper_itself_never_raises_whatever_goes_wrong"], "RuntimeError"),
    ("the peak analysis runs inside the guard, not after it", PEAKS,
     "        span = (end_seconds if end_seconds is not None else duration_seconds) - (start_seconds or 0.0)\n        peaks = find_peaks(levels, offset_ms=round((start_seconds or 0.0) * 1000), budget=peak_budget(span))\n    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n        logger.warning(\"Audio peak detection skipped (%s)\", type(error).__name__)\n        return SignalList(note=f\"audio peaks unavailable ({type(error).__name__}); planned from the words alone\")\n",
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n        logger.warning(\"Audio peak detection skipped (%s)\", type(error).__name__)\n        return SignalList(note=f\"audio peaks unavailable ({type(error).__name__}); planned from the words alone\")\n    span = (end_seconds if end_seconds is not None else duration_seconds) - (start_seconds or 0.0)\n    peaks = find_peaks(levels, offset_ms=round((start_seconds or 0.0) * 1000), budget=peak_budget(span))\n",
     [OS + "test_the_real_helpers_report_the_reason_on_their_empty_result"], "ValueError"),
    ("the frame helper catches every failure, folder setup included", FRAMES,
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n",
     "    except ZeroDivisionError as error:\n", [OS + "test_the_real_helpers_report_the_reason_on_their_empty_result"], "FileExistsError"),
    ("a stage that raises past its helper's guard is a note, not a failed job", PIPELINE,
     "        except Exception as error:  # noqa: BLE001 - optional signal: never fails the job\n",
     "        except ZeroDivisionError as error:\n", [OS + "test_a_signal_stage_that_raises_past_its_own_guard_is_still_only_a_note"], "AssertionError"),
    ("a cancelled job still stops at the signal guard", PIPELINE,
     "        except Exception as error:  # noqa: BLE001 - optional signal: never fails the job\n",
     "        except BaseException as error:  # noqa: BLE001\n", [OS + "test_a_cancelled_job_is_not_swallowed_by_the_signal_guard"], "Failed"),
    ("a cancelled peak measurement still stops", PEAKS,
     "    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning\n",
     "    except BaseException as error:  # noqa: BLE001\n", [OS + "test_a_peak_helper_that_is_cancelled_is_not_swallowed"], "Failed"),
    ("a helper's own note reaches the job", PIPELINE, '        note = getattr(result, "note", None)\n', "        note = None\n",
     [OS + "test_a_planner_frames_folder_that_cannot_be_made_still_plans_from_the_words"], "AssertionError"),
    ("the notes are written into the plan data", PIPELINE, '                    "notes": signal_notes,\n', "",
     [OS + "test_an_ffmpeg_failure_in_the_audio_measurement_still_plans_from_the_words"], "KeyError"),
    ("the notes are shown in the job progress", PIPELINE,
     '                if signal_notes:\n                    self._update_progress(job_id, JobStatus.PLANNING, 28, "; ".join(signal_notes))\n', "",
     [OS + "test_an_analysis_error_in_the_peak_numpy_work_still_plans_from_the_words"], "AssertionError"),
    # -- the pause cap works on the union of speech
    ("overlapping or nested words are one span of speech", EDITOR,
     "        if spans and word.start_ms < spans[-1][1]:\n            spans[-1][1] = max(spans[-1][1], word.end_ms)\n        else:\n            spans.append([word.start_ms, word.end_ms])\n",
     "        spans.append([word.start_ms, word.end_ms])\n", [CAP + "test_words_inside_a_sustained_word_are_one_span_of_speech"], "AssertionError"),
    ("a nested word never shortens its span", EDITOR, "            spans[-1][1] = max(spans[-1][1], word.end_ms)\n", "            spans[-1][1] = word.end_ms\n",
     [CAP + "test_a_short_word_nested_in_a_long_one_does_not_hide_the_long_ones_end"], "AssertionError"),
    ("speech is ordered by start before its spans are built", EDITOR,
     "    spoken = sorted((w for w in words if not is_filler(w.text)), key=lambda w: (w.start_ms, w.end_ms))\n",
     "    spoken = [w for w in words if not is_filler(w.text)]\n", [CAP + "test_input_order_does_not_change_the_answer"], "AssertionError"),
    ("a pause between spans is still capped", EDITOR, "        propose(prev_end, next_start, keep_pause_ms, threshold)\n", "        pass\n",
     [CAP + "test_a_real_pause_between_spans_is_still_capped"], "AssertionError"),
    # -- joke ending rule
    ("a joke clip runs on to a bigger laugh that follows the first joke", PLANNER,
     "    laugh = bigger_laugh_after_payoff(payoff_ms, peaks) if kind in JOKE_KINDS else None\n", "    laugh = None\n",
     [WIN + "test_a_bigger_laugh_within_five_seconds_ends_the_clip_after_that_laugh", TP + "test_a_bigger_laugh_after_the_joke_moves_the_clip_end_after_that_laugh"],
     "AssertionError"),
    ("only joke clips follow the bigger-laugh rule", PLANNER,
     "bigger_laugh_after_payoff(payoff_ms, peaks) if kind in JOKE_KINDS else None", "bigger_laugh_after_payoff(payoff_ms, peaks)",
     [WIN + "test_only_joke_kinds_run_on_to_a_bigger_laugh", TP + "test_an_excitement_clip_ignores_the_rule"], "AssertionError"),
    ("the run-on is bounded to five seconds after the joke", PLANNER, "              and p.start_ms <= payoff_ms + BIGGER_LAUGH_WITHIN_MS and p.db_over > floor_db]\n",
     "              and p.db_over > floor_db]\n", [BL + "test_a_bigger_laugh_that_starts_after_five_seconds_is_ignored", WIN + "test_a_bigger_laugh_after_five_seconds_leaves_the_end_at_the_first_joke"],
     "AssertionError"),
    ("a laugh at the limit still counts", PLANNER, "p.start_ms <= payoff_ms + BIGGER_LAUGH_WITHIN_MS", "p.start_ms < payoff_ms + BIGGER_LAUGH_WITHIN_MS",
     [BL + "test_a_laugh_starting_exactly_five_seconds_after_still_counts"], "AssertionError"),
    ("the later laugh must be strictly bigger than the first joke's own", PLANNER, "p.db_over > floor_db]", "p.db_over >= floor_db]",
     [BL + "test_a_smaller_or_equal_later_laugh_is_not_bigger"], "AssertionError"),
    ("the strongest bigger laugh wins, the earliest on a tie", PLANNER, "min(bigger, key=lambda p: (-p.db_over, p.start_ms))", "bigger[0]",
     [BL + "test_the_strongest_of_several_bigger_laughs_wins_and_the_earliest_on_a_tie"], "AssertionError"),
    ("a bigger laugh must come after the payoff and after the joke's own reaction began", PLANNER, "p.start_ms > max(payoff_ms, after)", "p.start_ms >= 0",
     [BL + "test_a_laugh_that_ended_before_the_joke_is_not_its_reaction", BL + "test_a_laugh_already_going_at_the_payoff_is_the_reaction"], "AssertionError"),
    ("the joke's own reaction is the laugh still going at the payoff", PLANNER, "p.end_ms > payoff_ms and p.start_ms <= payoff_ms + LAUGH_LANDS_WITHIN_MS",
     "p.start_ms <= payoff_ms + LAUGH_LANDS_WITHIN_MS", [BL + "test_a_laugh_that_ended_before_the_joke_is_not_its_reaction"], "AssertionError"),
    ("a laugh that starts late is not the joke's own reaction", PLANNER, "p.end_ms > payoff_ms and p.start_ms <= payoff_ms + LAUGH_LANDS_WITHIN_MS",
     "p.end_ms > payoff_ms", [BL + "test_a_reaction_that_starts_late_does_not_count_as_the_jokes_laugh"], "AssertionError"),
    ("a joke clip ignores the planner's resolving beat", PLANNER,
     "    if kind in JOKE_KINDS:\n        resolves_ms = None  # joke ending rule: a joke clip ends at its first joke or its bigger laugh, never a later beat\n", "",
     [WIN + "test_a_resolving_beat_never_extends_a_joke_clip_without_a_bigger_laugh",
      WIN + "test_a_resolving_beat_never_extends_a_joke_clip_past_its_bigger_laugh",
      TP + "test_the_planners_resolving_beat_does_not_move_a_joke_clip_end"], "AssertionError"),
    ("only joke clips ignore the resolving beat", PLANNER,
     "    if kind in JOKE_KINDS:\n        resolves_ms = None  # joke ending rule: a joke clip ends at its first joke or its bigger laugh, never a later beat\n",
     "    resolves_ms = None\n",
     [WIN + "test_a_resolving_beat_still_extends_a_clip_of_another_kind",
      TP + "test_the_planners_resolving_beat_still_moves_an_excitement_clip_end",
      FIT + "test_a_beat_still_resolving_is_let_finish_then_cut"], "AssertionError"),
    ("the clip is cut after the laugh, not at it", PLANNER, "    cutoff_ms = max(payoff_ms, resolves_ms or 0, laugh_end_ms or 0)\n", "    cutoff_ms = max(payoff_ms, resolves_ms or 0)\n",
     [WIN + "test_a_bigger_laugh_within_five_seconds_ends_the_clip_after_that_laugh"], "AssertionError"),
    ("a range that ends inside the laugh ends at the first joke", PLANNER,
     "    if laugh is not None and range_end_ms is not None and laugh.end_ms > range_end_ms:\n        laugh = None  # the chosen range ends inside that laugh: end at the first joke instead of dropping the clip\n", "",
     [WIN + "test_a_range_that_ends_inside_the_laugh_ends_the_clip_at_the_first_joke_instead_of_dropping_it"], "AssertionError"),
    ("the planner hands the measured peaks and the kind to the rule", PLANNER, '                        peaks=self._current_peaks, kind=clip.get("kind"),\n', "",
     [TP + "test_a_bigger_laugh_after_the_joke_moves_the_clip_end_after_that_laugh"], "AssertionError"),
    ("the planner prompt names the bigger-laugh exception", PLANNER, "when a bigger measured laugh (a louder audio event) starts within 5 seconds",
     "when a laugh starts soon", [TP + "test_the_prompt_tells_the_planner_about_the_exception"], "AssertionError"),
    ("the laugh end reaches the picker record", PIPELINE, '                            "laugh_end_source_ms": segment.laugh_end_ms,\n', "",
     [TP + "test_the_laugh_end_reaches_the_picker_record"], "KeyError"),
    # -- the render reports how its timeline comes from the source's
    ("the render reports the kept intervals", RENDER, "            keep_intervals_ms=[(start, end) for start, end in time_map.keeps],\n", "",
     [RP + "test_the_result_carries_what_a_caller_needs_to_put_source_words_on_the_files_timeline"], "AssertionError"),
    ("the render reports the window's start in the source", RENDER, "            window_start_ms=window_start_ms,\n", "",
     [RP + "test_the_result_carries_what_a_caller_needs_to_put_source_words_on_the_files_timeline"], "AssertionError"),
    ("the picker record carries the keeps, window start and speed", PIPELINE,
     '                            "keeps_ms": [list(piece) for piece in render_result.keep_intervals_ms],\n', "",
     [PL + "test_the_preset_measures_samples_plans_once_and_reports_the_payoff"], "AssertionError"),
]


def run_tests(root: Path, nodes: list[str]) -> tuple[list[str], str]:
    """(FAILED summary lines, whole output) of the given pytest node ids run inside `root/engine`."""
    env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG", "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONPATH", "TMPDIR")
           if key in os.environ}
    done = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", "--tb=short", *nodes],
                          cwd=root / "engine", env=env, capture_output=True, text=True, timeout=900)
    failed = [line for line in done.stdout.splitlines() if line.startswith("FAILED ")]
    return failed, done.stdout + done.stderr


def failed_as_expected(expected: str, output: str) -> bool:
    """Did a failing test fail for the reason the control names? "AssertionError" means a plain assert (pytest prints
    those as `E   assert ...`); "Failed" is any failure (the test uses pytest.fail / raises); else the named exception."""
    if expected == "Failed":
        return True
    if expected == "AssertionError":
        return re.search(r"^E\s+(assert\b|AssertionError)", output, re.M) is not None
    return re.search(rf"^E\s+(\w+\.)*{re.escape(expected)}", output, re.M) is not None


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="picker-controls-", dir=os.environ.get("TMPDIR") or None))
    problems = 0
    try:
        def stage(name: str) -> Path:
            copy = root / name
            copy.mkdir()
            for part in ("engine", "bridge"):
                shutil.copytree(FORK / part, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
            (copy / "engine-bin").symlink_to((FORK / "engine-bin").resolve())  # tests find FFmpeg beside the engine
            return copy

        baseline = stage("baseline")
        every = sorted({node for *_head, nodes, _why in CONTROLS for node in nodes})
        failed, output = run_tests(baseline, every)
        print(f"Baseline: {len(every)} covering tests on the unchanged code: {'all pass' if not failed else 'FAILURES'}")
        if failed:
            print("\n".join(failed))
            print(output[-2000:])
            return 1
        for number, (guard, name, original, replacement, nodes, expected) in enumerate(CONTROLS, 1):
            copy = stage(f"control-{number:02d}")
            source = (copy / name).read_text(encoding="utf-8")
            if source.count(original) != 1:
                print(f"{number:02d}. {guard}: the guard text is not in {name} exactly once; control NOT applied")
                problems += 1
                shutil.rmtree(copy)
                continue
            (copy / name).write_text(source.replace(original, replacement), encoding="utf-8")
            failed, output = run_tests(copy, nodes)
            caught = failed if failed and failed_as_expected(expected, output) else []
            verdict = "CAUGHT" if caught else "NOT CAUGHT"
            problems += 0 if caught else 1
            print(f"{number:02d}. {guard}: {verdict} ({len(failed)} failing test case(s) of {len(nodes)} covering test(s))")
            if not caught:
                print("    " + "\n    ".join(failed or [output[-600:]]))
            shutil.rmtree(copy)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{len(CONTROLS)} controls; {'all guards caught' if not problems else f'{problems} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
