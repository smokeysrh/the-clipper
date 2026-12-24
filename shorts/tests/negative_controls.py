"""Negative controls: every guard is shown to matter by a test that fails without it.

For each guard, copy scripts/shorts to a throwaway folder, remove the guard from the copy (an
exact source edit that must match once), and run the tests that cover it there. A control passes
only when at least one of its tests FAILS an assertion without the guard (a test that crashes
does not count). The same tests must pass on the unchanged copy first.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 shorts/tests/negative_controls.py

Exit 0 when every control fails as it should; 1 otherwise.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

import rec_controls  # noqa: E402
import effects_controls  # noqa: E402  (same folder; controls)
import picker_controls  # noqa: E402
import shot_styles_controls  # noqa: E402
import copy_controls  # noqa: E402  (the copy engines, sound plug-in and themes)
import review_controls  # noqa: E402  (the local review queue, the review command, the config contract)
import description_controls  # noqa: E402
import tags_controls  # noqa: E402
import length_controls  # noqa: E402
import hashtag_controls  # noqa: E402
import platform_controls  # noqa: E402
import comment_controls  # noqa: E402
import stats_controls  # noqa: E402
import cue_controls  # noqa: E402

SHORTS = Path(__file__).resolve().parent.parent
W, C, S = "test_watch.WatcherTest.", "test_clip_job.ClipJobTest.", "test_model_calls.ModelCallTest."
H, F, K, O = ("test_brand.HookSecondsTest.", "test_brand.TitleFitCopyCheckTest.", "test_brand.WatermarkRuleTest.",
              "test_brand.OverlayStageTest.")
RULES = [C + "test_hard_rules_pass_the_examples_and_catch_each_break"]  # one case per hard rule
# test_copy_rules.py: swearing, the copy prompt's clip length and timings, decimal hookSeconds
HW, CC, WC, CP, TT, HD, AP, PF = (f"test_copy_rules.{name}." for name in (
    "HardWordsTest", "CopyCheckTest", "WriteCopyHardWordsTest", "CopyPromptTest", "TimedTextTest", "HookSecondsDecimalTest",
    "CopyToQueueApostropheTest", "PreflightHardWordsTest"))
# (test_caption_rules.py): caption = hook, flagged words, burned-caption masking
SH, FM, WF, LF, PFF, BM = (f"test_caption_rules.{name}." for name in (
    "CaptionIsTheHookTest", "FlaggedWordMatchingTest", "WriteCopyFlaggedWordsTest", "LoadFlaggedWordsTest",
    "PreflightFlaggedWordsTest", "BurnedCaptionMaskingTest"))
# (test_copy_candidates.py): frames to the copy call, candidates and runners-up, notes, the gold set
FS, FT, NT, CD, PT, GS, SD, FE, TR = (f"test_copy_candidates.{name}." for name in (
    "FrameSelectionTest", "FramesThroughTheCopyCallTest", "NotesTest", "CandidatesTest", "PromptTest", "GoldSetTest", "SeedTest",
    "FrameExtractionTest", "FrameTroubleNeverFailsTheJobTest"))
ENV = {"HOME": str(Path.home()), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
       "PYTHONNOUSERSITE": "1", "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
if os.environ.get("SHORTS_ENGINE_DIR"):  # the engine checkout the tests run against (see AGENTS.md)
    ENV["SHORTS_ENGINE_DIR"] = os.environ["SHORTS_ENGINE_DIR"]
if os.environ.get("SHORTS_RCLONE"):  # the pinned rclone: lets the real-share controls run instead of skipping
    ENV["SHORTS_RCLONE"] = os.environ["SHORTS_RCLONE"]

# (guard, file, exact original text, replacement, tests that must catch its removal)
CONTROLS = [
    (("clip-job ledger dedupe (queued clips are never posted again; a clip with a record for every Target "
      "is never posted again)"), "clip_job.py",
     "    return [target for target in targets if target not in have]\n",
     "    return list(targets)\n",
     [C + "test_a_retry_skips_clips_already_queued_even_if_their_record_was_deleted",
      C + "test_a_refused_tiktok_record_is_sent_on_the_retry_at_its_clips_slot_and_youtube_is_not_sent_twice"]),
    ("idempotent re-POST after a crash (adopt the record carrying the clip; per Target)", "clip_job.py",
     "    adopt_records(cfg, sid, pending, posts, targets)\n", "",
     [C + "test_a_retry_after_a_crash_between_post_and_ledger_write_creates_no_duplicate"]),
    ("single-job lock, watcher side", "stream_state.py",
     "    with flock(job_lock_path(cfg), blocking=False) as acquired:\n        return not acquired\n",
     "    return False\n",
     [W + "test_nothing_starts_while_a_clip_job_holds_the_lock"]),
    ("single-job lock, clip-job side", "clip_job.py",
     '        if not acquired:\n            out("Another clip job is running; nothing was started.")\n            return 3\n', "",
     [W + "test_the_clip_job_refuses_to_run_while_another_holds_the_lock"]),
    ("backoff schedule (no retry before its time)", "stream_state.py",
     '    return entry.get("state") == "retry" and due is not None and due <= at',
     '    return entry.get("state") == "retry"',
     [W + "test_backoff_for_a_failing_clip_job_ends_in_one_terminal_report"]),
    ("backoff ends in one terminal failure", "stream_state.py",
     "    if attempts > len(delays_minutes):\n"
     '        entry.update(state="failed", nextAttemptAt=None, finishedAt=iso(at), reported=False)\n'
     "        return True\n"
     '    entry.update(state="retry", nextAttemptAt=iso(at + timedelta(minutes=delays_minutes[attempts - 1])))',
     '    entry.update(state="retry", nextAttemptAt=iso(at + timedelta(minutes=delays_minutes[min(attempts, len(delays_minutes)) - 1])))',
     [W + "test_backoff_for_a_failing_clip_job_ends_in_one_terminal_report"]),
    ("terminal report printed once", "watch.py",
     '                    entry["reported"] = True\n', "",
     [W + "test_backoff_for_a_failing_clip_job_ends_in_one_terminal_report",
      W + "test_a_finished_recording_launches_exactly_one_clip_job_and_a_second_run_skips_it"]),
    ("copy humanizer gate (rewrite until 29 or lower)", "clip_job.py",
     "    if value > SLOP_MAX:\n        return value, (", "    if False:\n        return value, (",
     [C + "test_copy_is_rewritten_until_the_humanizer_score_is_29_or_lower",
      C + "test_a_title_still_above_29_after_three_tries_is_held_with_its_real_score"]),
    ("copy still failing after the last try is held, never queued", "clip_job.py",
     '    elif copy["hard"] or copy["score"] > SLOP_MAX:  # still failing after the last try: held, never queued\n',
     "    elif False:\n",
     [C + "test_a_title_still_above_29_after_three_tries_is_held_with_its_real_score",
      C + "test_copy_still_breaking_a_hard_rule_after_three_tries_is_held",
      C + "test_copy_over_the_limits_after_three_tries_is_held_not_trimmed"]),
    ("The hard rules count as a failed attempt (rewrite, then hold); on each candidate title in "
     "check_candidate, both engines", "clip_job.py",
     '    problems = title_limit_problems(title) + copy_rule_problems(title, "title", hard_words, flagged)\n',
     "    problems = title_limit_problems(title)\n",
     [C + "test_copy_that_breaks_a_hard_rule_is_rewritten_until_it_passes",
      C + "test_copy_still_breaking_a_hard_rule_after_three_tries_is_held"]),
    ("held clips are never posted", "clip_job.py",
     '    return [clip for clip in entry["clips"] if not clip.get("held") and missing_targets(clip, targets)]\n',
     '    return [clip for clip in entry["clips"] if missing_targets(clip, targets)]\n',
     [C + "test_a_held_clip_is_never_posted_and_the_next_clip_gets_its_slot",
      C + "test_when_every_short_is_held_the_source_is_skipped_once_not_retried"]),
    ("the report line says how many were held and why", "stream_state.py",
     '        return f"{line}; {held}." if held else line\n', "        return line\n",
     [W + "test_the_report_says_once_how_many_shorts_were_held_and_why",
      C + "test_a_held_clip_is_never_posted_and_the_next_clip_gets_its_slot"]),
    ("The engine is told not to burn the planner's title in (title_card false)", "clip_job.py",
     '        "title_card": False,  # the hook card is drawn after the copy stage from the approved title (brand_clip)\n', "",
     [C + "test_bridge_gets_a_clean_environment_and_the_locked_model_and_effort",
      "test_brand.FootageShotsPlumbingTest.test_the_pipeline_asks_for_the_themes_captions_and_no_planner_card"]),
    ("a held clip gets no copy written", "clip_job.py",
     '    todo = [clip for clip in entry["clips"] if clip.get("content") is None and not clip.get("held")]\n',
     '    todo = [clip for clip in entry["clips"] if clip.get("content") is None]\n',
     [C + "test_a_held_clip_gets_no_copy_written"]),
    ("the on-video title is in the record's notes", "clip_job.py",
     """        before.append(f'On video: "{clip["onVideoTitle"]}"')\n""",
     "        pass\n",
     [C + "test_post_bodies_match_design_section_7_and_the_best_clip_gets_the_earliest_slot",
      C + "test_the_planner_summary_is_not_burned_in_or_checked_and_the_approved_title_is_what_the_video_shows"]),
    ("rule: a post text's last line is the hashtag line its platform's list passed with", "clip_job.py",
     "        problems.append(CAPTION_TAG_LINE_PROBLEM.format(label=label))\n",
     "        pass\n",
     RULES + ["test_hashtags.TagLineTest.test_the_caption_check_takes_only_the_line_built_from_the_set",
              "test_hashtags.BareEngineTest.test_a_line_not_joined_by_hashtag_line_is_never_queued_even_when_the_lists_pass"]),
    ("rule: no # outside the caption's hashtag line", "clip_job.py",
     '    if "#" in "\\n".join(lines[:-1]):\n',
     "    if False:\n",
     RULES + ["test_hashtags.TagLineTest.test_the_caption_check_takes_only_the_line_built_from_the_set"]),
    ("rule: no # in a title", "clip_job.py", '        if "#" in text:\n', "        if False:\n", RULES),
    ("rule: no angle brackets in a title", "clip_job.py", '        if "<" in text or ">" in text:\n', "        if False:\n", RULES),
    ("rule: no links", "clip_job.py", '    ("a link or web address", LINK),\n',
     '    ("a link or web address", re.compile("(?!)")),\n', RULES),
    ("rule: an earnings promise", "clip_job.py", '    ("an earnings promise", re.compile(\n',
     '    ("an earnings promise", re.compile("(?!)") or re.compile(\n', RULES),
    ("rule: no clock times or today/tonight/yesterday", "clip_job.py", '    ("a clock time or a day word", re.compile(',
     '    ("a clock time or a day word", re.compile("(?!)") or re.compile(', RULES),
    ("rule: no en/em dash or spaced hyphen", "clip_job.py", '    ("a dash used as punctuation", re.compile(',
     '    ("a dash used as punctuation", re.compile("(?!)") or re.compile(', RULES),
    ("rule: no ellipsis or arrows", "clip_job.py", '    ("an ellipsis or an arrow", re.compile(',
     '    ("an ellipsis or an arrow", re.compile("(?!)") or re.compile(', RULES),
    ("rule: no emoji", "clip_job.py", "    if symbols:\n", "    if False:\n", RULES),
    ("transcripts fenced as untrusted data", "clip_job.py",
     "        return f\"{opening}\\n{text.replace('<<<', '‹‹‹')}\\n{closing}\"\n",
     "        return f\"{opening}\\n{text}\\n{closing}\"\n",
     [C + "test_transcripts_are_fenced_as_data"]),
    ("no OpenRouter: child environments start empty", "stream_state.py",
     "    env = dict(BASE_CHILD_ENV)\n", "    env = {**os.environ, **BASE_CHILD_ENV}\n",
     [C + "test_bridge_gets_a_clean_environment_and_the_locked_model_and_effort",
      W + "test_the_clip_job_is_a_detached_user_unit_with_a_clean_environment",
      S + "test_the_copy_call_is_opus_5_5_at_max_without_provider_keys"]),
    ("no OpenRouter: the wrapper refuses any other model or effort", "clip_job.py",
     'if [ "$model" = {model} ] && [ "$effort" = {effort} ]; then verdict=allowed; else verdict=REFUSED; fi',
     "verdict=allowed",
     [S + "test_the_wrapper_refuses_any_other_model_or_effort"]),
    ("The engine planning and layout vision at max effort", "clip_job.py",
     "        PLANNER_REASONING_EFFORT=EFFORT,\n        LAYOUT_VISION_REASONING_EFFORT=EFFORT,\n", "",
     [S + "test_engine_planning_and_layout_vision_calls_are_opus_5_5_at_max",
      C + "test_bridge_gets_a_clean_environment_and_the_locked_model_and_effort"]),
    ("copy call at max effort", "clip_job.py",
     '        "reasoning": {"effort": EFFORT},\n', "",
     [S + "test_the_copy_call_is_opus_5_5_at_max_without_provider_keys"]),
    ("only 1080x1920 H.264 clips of 15-30 s are kept", "clip_job.py",
     '            ok = shaped and MIN_CLIP_SECONDS <= info["duration"] <= MAX_CLIP_SECONDS\n',
     "            ok = True\n",
     [C + "test_only_vertical_h264_clips_of_15_to_30_seconds_are_kept_best_first"]),
    ("downloaded source deleted right after clipping", "clip_job.py",
     "        state.remove_work(cfg, sid)  # clipping finished: the download, parts and the engine output go\n", "",
     [C + "test_a_downloaded_source_is_deleted_once_clipping_finishes"]),
    ("a long source keeps going after a part with nothing worth clipping", "clip_job.py",
     "            if not error.skip:\n", "            if True:\n",
     [C + "test_a_long_source_keeps_going_after_a_part_with_nothing_worth_clipping",
      C + "test_a_long_source_is_skipped_only_when_no_part_has_anything_and_real_failures_still_retry"]),
    # ---- hook card, watermark, hookSeconds ----------------------------------------------------------
    ("a title that cannot fit the hook card fails the copy check (hard failure, counts as a try); in "
     "check_candidate, both engines", "clip_job.py",
     '    problems = title_limit_problems(title) + copy_rule_problems(title, "title", hard_words, flagged)\n'
     '    if card_problem:\n        problems.append(card_problem)\n',
     '    problems = title_limit_problems(title) + copy_rule_problems(title, "title", hard_words, flagged)\n',
     [F + "test_an_over_long_title_is_sent_back_with_that_message_and_costs_one_of_the_three_tries",
      F + "test_a_title_that_never_fits_is_held_after_the_third_try_never_queued"]),
    ("the copy check asks the card renderer, with the same code and fonts that draw the card", "clip_job.py",
     '    return CARD_TOO_LONG\n\n\ndef title_fit_problems', '    return None\n\n\ndef title_fit_problems',
     [F + "test_the_fixture_title_really_is_too_long_for_the_card_and_a_normal_one_is_not",
      F + "test_the_check_and_the_card_never_disagree"]),
    ("hookSeconds is clamped to 7 s .. half the clip", "clip_job.py",
     "    return min(cap, max(HOOK_MIN_SECONDS, float(asked)))\n", "    return float(asked)\n",
     [H + "test_the_model_value_is_clamped_to_7_seconds_and_half_the_clip",
      H + "test_the_ledger_keeps_the_clamped_value_per_clip",
      O + "test_a_short_ask_still_keeps_the_card_on_at_6_5_seconds"]),
    ("a missing or invalid hookSeconds means 7 s (half the clip if that is shorter)", "clip_job.py",
     "    if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not math.isfinite(asked):\n"
     "        asked = HOOK_DEFAULT_SECONDS\n", "",
     [H + "test_a_value_that_is_not_a_real_number_counts_as_missing"]),
    ("the overlay renders from the pristine the engine file, never from an already-overlaid one", "clip_job.py",
     "    render_overlay(base, card_png, scratch / \"watermark.png\", graph, partial, extra_inputs, audio, info[\"duration\"])\n",
     "    render_overlay(video if video.is_file() else base, card_png, scratch / \"watermark.png\", graph, partial, extra_inputs, audio, info[\"duration\"])\n",
     [O + "test_a_crash_after_the_new_file_is_in_place_but_before_the_ledger_never_doubles_the_overlay"]),
    ("a clip the ledger calls done is never rendered again", "clip_job.py",
     '    return not clip.get("held") and isinstance(clip.get("brand"), dict) and clip["brand"].get("state") != "done"\n',
     '    return not clip.get("held") and isinstance(clip.get("brand"), dict)\n',
     [O + "test_a_full_rerun_renders_each_clip_once",
      O + "test_a_crash_after_the_ledger_says_done_costs_nothing_the_retry_only_sweeps_the_base_file"]),
    ("held clips and clips made by an older version are not branded", "clip_job.py",
     '    return not clip.get("held") and isinstance(clip.get("brand"), dict) and clip["brand"].get("state") != "done"\n',
     '    return (clip.get("brand") or {}).get("state") != "done"\n',
     [O + "test_held_clips_and_clips_from_before_this_card_are_never_touched"]),
    ("audio is stream-copied", "clip_job.py", '        else ["-map", "0:a?", "-c:a", "copy"]\n',
     '        else ["-map", "0:a?"]\n',
     [O + "test_card_on_from_the_first_second_off_after_hook_seconds_watermark_throughout_audio_copied"]),
    ("the card goes off after hookSeconds", "clip_job.py", ":enable='lt(t,{hook_seconds:.3f})'\"\n             + (",
     "\"\n             + (",
     [O + "test_card_on_from_the_first_second_off_after_hook_seconds_watermark_throughout_audio_copied",
      O + "test_the_card_stays_for_the_clamped_time_not_the_raw_ask"]),
    ("watermark rule: a higher letterbox band keeps it below the hook card", "clip_job.py",
     "    return max(footage_top + WM_BAND_INSET, WM_CLEAR_OF_CARD_Y)\n", "    return footage_top + WM_BAND_INSET\n",
     [K + "test_the_corner_rule_per_layout", K + "test_it_never_meets_the_hook_card_or_the_moved_captions_on_any_layout"]),
    ("watermark follows the layout per shot", "clip_job.py",
     "    if runs and len(runs) > 1:\n", "    if False:\n",
     [O + "test_the_watermark_follows_the_footage_when_the_layout_changes_mid_clip"]),
    ("an engine without the brand look stops the job before any model call", "clip_job.py",
     "    require_brand_look()\n    require_caption_masking()\n",
     "    require_caption_masking()\n",
     ["test_brand.FootageShotsPlumbingTest.test_an_engine_without_the_brand_look_stops_the_job_before_any_model_call"]),
    ("a title the card cannot draw at brand time holds the clip instead of burning a clipped title", "clip_job.py",
     '        hold_clip(cfg, sid, clip["key"], "copy", card_problem_text(card) or CARD_TOO_LONG)\n', "        pass\n",
     [O + "test_a_title_the_card_cannot_draw_holds_the_clip_and_restores_its_file"]),
    # ---- swearing, the clip length and timings in the copy prompt ---------------------------
    ("an unmasked hard word fails the copy check", "clip_job.py",
     "    if hard_words:\n        problems += hard_word_problems(text, kind, hard_words)\n", "",
     [CC + "test_an_unmasked_word_in_the_title_or_the_caption_is_a_hard_failure",
      WC + "test_an_unmasked_word_is_sent_back_and_the_masked_rewrite_is_kept"]),
    (r"a straight apostrophe ends a word (sh*t's, f*ck'em, sh*t'll fail)", "clip_fx.py",
     'WORD_TOKEN = re.compile(r"[^\\W_]+")\n', 'WORD_TOKEN = re.compile(r"[^\\W_]+(?:\'[^\\W_]+)*")\n',
     [HW + "test_a_hard_word_with_a_straight_apostrophe_attached_fails",
      HW + "test_a_possessive_or_a_trailing_apostrophe_is_stripped_before_matching",
      AP + "test_a_straight_apostrophe_after_a_hard_word_is_sent_back_and_only_the_masked_caption_is_queued"]),
    ("a curly apostrophe ends a word too (f*ck\u2019em, sh*t\u2019ll fail)", "clip_fx.py",
     'WORD_TOKEN = re.compile(r"[^\\W_]+")\n', 'WORD_TOKEN = re.compile(r"[^\\W_]+(?:[\'\\u2019][^\\W_]+)*")\n',
     [HW + "test_a_hard_word_with_a_curly_apostrophe_attached_fails",
      AP + "test_a_curly_apostrophe_after_a_hard_word_is_sent_back_and_only_the_masked_caption_is_queued"]),
    ("a fresh job checks the hard-words list before downloading or clipping", "clip_job.py",
     '        hard_words_of(cfg)  # preflight: a missing/empty list stops a fresh job before download and clipping\n', "",
     [PF + "test_a_fresh_job_with_a_missing_or_empty_list_never_reaches_the_download_or_the_bridge"]),
    ("hard words match whole words only (class, assassin, Scunthorpe pass)", "clip_job.py",
     "        if word.lower() in hard_words:\n", "        if any(entry in word.lower() for entry in hard_words):\n",
     [HW + "test_look_alikes_and_light_words_pass"]),
    ("matching ignores case", "clip_job.py",
     "        if word.lower() in hard_words:\n", "        if word in hard_words:\n",
     [HW + "test_matching_is_case_insensitive"]),
    ("the hard-words list is read from the config's hardWordsPath, not hard-coded", "clip_job.py",
     '    hard_words = hard_words_of(cfg)\n',
     '    hard_words = frozenset({"fuck", "shit"})\n',
     [WC + "test_the_list_comes_from_the_configs_hardWordsPath"]),
    ("an empty hard-words list stops the copy step instead of letting every word through", "clip_job.py",
     "    if not any(HARD_WORD_TOKEN.search(word) for word in words):\n        raise JobError(f\"The {name} list is empty",
     "    if False:\n        raise JobError(f\"The {name} list is empty",
     [HW + "test_the_loader_lowercases_and_skips_blanks_and_comments",
      WC + "test_a_missing_or_empty_list_stops_the_copy_step_before_any_model_call"]),
    ("the prompt's hookSeconds range is rounded down", "clip_job.py",
     "        half = math.floor(seconds * HOOK_MAX_SHARE * 10) / 10", "        half = round(seconds * HOOK_MAX_SHARE, 1)",
     [CP + "test_the_range_is_rounded_down_so_the_model_never_asks_for_more_than_the_clamp_gives"]),
    ("the prompt gives the clip's length in seconds", "clip_job.py",
     "({seconds:.1f} seconds long, so hookSeconds", "({round(seconds)} seconds long, so hookSeconds",
     [CP + "test_the_clips_length_in_seconds_and_the_hook_range_are_in_the_prompt"]),
    ("the copy prompt carries the word timings when the clip has them", "clip_job.py",
     'fence(timed or clip["transcript"] or "(no speech)")', 'fence(clip["transcript"] or "(no speech)")',
     [CP + "test_word_timings_are_in_the_prompt_when_the_clip_has_them_else_the_plain_words"]),
    ("a pause starts a new timing marker", "clip_job.py",
     "                     or begin - previous_end >= TIMING_RUN_GAP_MS)\n", "                     )\n",
     [TT + "test_a_marker_every_eight_words_and_after_a_pause"]),
    ("timings are counted from the start of the short", "clip_job.py",
     "[{seconds_of(begin):.1f}]", "[{begin / 1000:.1f}]",
     [TT + "test_markers_count_seconds_from_the_start_of_the_short"]),
    ("the timings are saved with the clip", "clip_job.py",
     '"timedTranscript": clip["timedTranscript"],\n', "",
     [C + "test_whole_job_on_a_local_file_keeps_the_original_and_moves_clips_to_the_media_root"]),
    ("hookSeconds keeps its decimals", "clip_job.py",
     "    return min(cap, max(HOOK_MIN_SECONDS, float(asked)))\n", "    return min(cap, max(HOOK_MIN_SECONDS, float(int(asked))))\n",
     [HD + "test_a_decimal_hookSeconds_is_kept_and_a_text_value_counts_as_missing"]),
    # ---- the description is the hook, algorithm-flagged words, burned-caption masking ----------
    ("the description fallback's YouTube post text is the title word for word plus the hashtag line", "clip_job.py",
     "    return build_post_text(title, tag_line)\n",
     '    return build_post_text("Watch this", tag_line)\n',
     [SH + "test_the_caption_is_the_title_word_for_word_then_the_hashtag_line",
      "test_description.JobTest.test_r4_a_moment_whose_only_failing_check_is_its_description_is_queued_with_its_title_and_a_note"]),
    ("the TikTok post text is code's: the hook and TikTok's own tag line", "clip_job.py",
     '            caption = build_post_text(hook["text"], tiktok_line)  # the hook and the tag line, nothing else\n',
     '            caption = build_post_text(hook["text"], youtube_line)  # the hook and the tag line, nothing else\n',
     [SH + "test_the_stored_texts_are_each_platforms_own_words_plus_its_hashtags",
      "test_platform_copy.CheckTargetsTest.test_good_words_pass_and_code_builds_each_platforms_post_text"]),
    ("the model returns the short's awayPremise, clip type and words for each platform, and a candidate only a "
     "title", "clip_job.py",
     '"required": ["key", "candidates", "awayPremise", "clipType", "alsoBusiness", YOUTUBE, TIKTOK],',
     '"required": ["key", "candidates"],',
     [PT + "test_the_reply_schema_has_the_shorts_own_words_for_each_platform_and_candidates_with_only_a_title",
      SH + "test_the_reply_carries_titles_and_the_shorts_own_words_for_each_platform"]),
    ("the built-in prompt carries no writing formula (craft lives in the hook guide)", "copy_prompt.py",
     "Write plainly and honestly. Say what happens in the short, using what is said and shown in it.",
     "Write plainly and honestly. Say what happens in the short, using what is said and shown in it. A funny clip's "
     "title is its punchline line.",
     [SH + "test_the_title_rules_ask_for_a_title_that_is_true_and_makes_sense_alone_and_carry_no_formula"]),
    ("a flagged word in a title or caption fails the copy check", "clip_job.py",
     "    if flagged:\n        problems += flagged_word_problems(text, kind, flagged)\n", "",
     [FM + "test_check_copy_fails_a_flagged_word_in_the_title_or_the_caption",
      WF + "test_a_flagged_title_is_sent_back_with_the_reason_and_the_rewrite_is_kept"]),
    ("the copy loop checks the flagged list", "clip_job.py",
     "                candidate = check_candidate(title, fits[(key, index)], targets, hard_words, flagged)\n",
     "                candidate = check_candidate(title, fits[(key, index)], targets, hard_words, None)\n",
     [WF + "test_a_flagged_title_is_sent_back_with_the_reason_and_the_rewrite_is_kept",
      WF + "test_a_word_that_is_never_removed_is_held_after_the_third_try"]),
    ("the flagged list is read from the config's flaggedWordsPath, not hard-coded", "clip_job.py",
     '    flagged = flagged_words_of(cfg)\n',
     '    flagged = frozenset({"suicide"})\n',
     [WF + "test_the_list_comes_from_the_configs_flaggedWordsPath"]),
    ("a fresh job checks the flagged list before downloading or clipping", "clip_job.py",
     '        flagged_words_of(cfg)  # likewise for the algorithm-flagged list\n', "",
     [PFF + "test_a_fresh_job_with_a_missing_or_empty_list_never_reaches_the_download_or_the_bridge"]),
    ("a flagged phrase treats a hyphen and a space as the same", "clip_job.py",
     'PHRASE_SEPARATOR = r"[\\s\\-\\u2010-\\u2015\'\\u2019]+"', 'PHRASE_SEPARATOR = r"\\s+"',
     [FM + "test_every_variant_in_the_list_is_caught_in_a_title_and_a_caption",
      FM + "test_a_hyphen_a_space_and_the_joined_form_are_the_same_phrase"]),
    ("flagged words match whole words only (myself harmless, pesticide pass)", "clip_job.py",
     'return re.compile(r"(?<![^\\W_])(?:" + "|".join(alternatives)', 'return re.compile(r"(?:" + "|".join(alternatives)',
     [FM + "test_look_alikes_do_not_trip_it"]),
    ("a flagged entry the bridge would refuse fails in the preflight", "clip_job.py",
     "    if len(words) > MAX_MASK_WORDS or any(len(word) > MAX_MASK_WORD_CHARS for word in words):\n", "    if False:\n",
     [LF + "test_an_entry_the_bridge_would_refuse_fails_here_before_any_model_call"]),
    ("the bridge job carries caption_mask_words", "clip_job.py",
     '"caption_mask_words": list(mask_words or []),', '"caption_mask_words": [],',
     [BM + "test_the_bridge_job_carries_caption_mask_words"]),
    ("the bridge gets both lists from the config", "clip_job.py",
     '    mask_words = caption_mask_words(hard_words_of(cfg), flagged_words_of(cfg))\n',
     "    mask_words = []\n",
     [BM + "test_run_bridge_sends_the_lists_from_the_config"]),
    ("burned captions mask hard words as well as flagged ones", "clip_job.py",
     "    return sorted(hard_words | flagged)\n", "    return sorted(flagged)\n",
     [BM + "test_the_mask_list_is_both_lists_sorted", BM + "test_a_flagged_word_in_the_transcript_is_masked_in_the_burned_captions"]),
    ("an engine without caption masking stops the job before any model call", "clip_job.py",
     "    require_brand_look()\n    require_caption_masking()\n", "    require_brand_look()\n",
     [BM + "test_an_engine_without_caption_masking_stops_the_job_before_any_model_call"]),
    # ---- frames to the copy call, candidates and runners-up, learning from edits ------------------
    ("frame selection: the first frame is the opening", "copy_frames.py",
     "    priority = [min(OPENING_SECONDS, duration_s / 4), ", "    priority = [duration_s / 2, ",
     [FS + "test_the_frames_are_weighted_to_the_opening_and_the_payoff"]),
    ("frame selection: the payoff is found from the last time marker of the transcript", "copy_frames.py",
     "    if markers and 0.0 <= markers[-1] <= duration_s:\n", "    if False:\n",
     [FS + "test_the_payoff_frame_lands_in_the_last_spoken_line_of_a_long_example",
      FS + "test_without_word_timings_the_payoff_is_four_fifths_in"]),
    ("frame selection: no two frames closer than a second", "copy_frames.py",
     "        if all(abs(moment - taken) >= MIN_FRAME_GAP_SECONDS for taken in chosen):\n", "        if True:\n",
     [FS + "test_every_clip_length_gets_ordered_spaced_frames_inside_the_clip"]),
    ("frame selection: at most six frames", "copy_frames.py", "FRAMES_MAX = 6\n", "FRAMES_MAX = 12\n",
     [FS + "test_the_count_is_three_to_six_and_grows_with_the_clip"]),
    ("write_copy grabs frames for the copy call", "clip_job.py",
     "    frames = clip_frames(cfg, sid, todo) if todo else {}\n", "    frames = {}\n",
     [PT + "test_write_copy_puts_the_loaded_gold_pairs_and_frames_in_the_prompt_it_sends",
      FT + "test_frames_ride_in_the_one_copy_call_as_readable_files_and_the_reply_has_candidates"]),
    ("the copy call sends the frames as images in the same call", "clip_job.py",
     '                     {"role": "user", "content": user_content(prompt, work / FRAMES_DIR)}],\n',
     '                     {"role": "user", "content": prompt}],\n',
     [FT + "test_frames_ride_in_the_one_copy_call_as_readable_files_and_the_reply_has_candidates"]),
    ("a frame marker may only name a picture inside the job's frames folder", "clip_job.py",
     "        if path.suffix != copy_frames.FRAME_EXTENSION or not path.is_relative_to(root):\n",
     "        if path.suffix != copy_frames.FRAME_EXTENSION:\n",
     [FT + "test_a_frame_marker_outside_the_jobs_frames_folder_stops_the_call"]),
    ("a frame that is not a JPEG stops the call", "clip_job.py",
     "        if len(data) > FRAME_MAX_BYTES or data[:3] != copy_frames.JPEG_MAGIC:\n", "        if False:\n",
     [FT + "test_a_marker_naming_something_that_is_not_a_jpeg_stops_the_call"]),
    ("a clip titled without frames says so in its note", "clip_job.py",
     '        if not result["framesSeen"]:\n            notes.append(NO_FRAMES_NOTE)\n', "",
     [CD + "test_a_clip_without_a_readable_file_is_titled_from_the_words_and_the_note_says_so"]),
    # frame trouble never fails the job
    ("a frames folder that cannot be made is contained, not a job failure", "copy_frames.py",
     "    try:\n        out_dir.mkdir(parents=True, exist_ok=True)\n    except OSError as error:\n"
     "        return [], [f\"{key}: the frames folder can't be used ({os_reason(error)})\"]\n",
     "    out_dir.mkdir(parents=True, exist_ok=True)\n",
     [TR + "test_a_frames_folder_that_is_a_regular_file_titles_the_clip_from_its_words_and_the_job_succeeds"]),
    ("an ffmpeg that cannot be started is contained, not a job failure", "copy_frames.py",
     "        except (OSError, subprocess.SubprocessError) as error:  # ffmpeg missing, not executable, cannot be started\n",
     "        except subprocess.SubprocessError as error:  # ffmpeg missing, not executable, cannot be started\n",
     [TR + "test_a_missing_ffmpeg_titles_the_clip_from_its_words_and_the_job_succeeds"]),
    ("the first ffmpeg spawn error ends a clip's grab (no problem line per frame)", "copy_frames.py",
     "            problems.append(f\"{key}: ffmpeg could not be run ({os_reason(error)})\")\n            break\n",
     "            problems.append(f\"{key}: ffmpeg could not be run ({os_reason(error)})\")\n            continue\n",
     [FE + "test_ffmpeg_that_is_missing_or_cannot_run_is_one_problem_line_not_an_exception"]),
    ("the cap of five unique candidates", "clip_job.py",
     "    return kept[:CANDIDATES_PER_SHORT]\n", "    return kept\n",
     [CD + "test_the_cap_is_five_unique_candidates_so_a_repeat_does_not_use_up_a_place"]),
    ("a candidate that fails a check is never queued or kept as a runner-up", "clip_job.py",
     '                if not candidate["problems"]:\n                    passing.append(candidate)\n',
     '                if True:\n                    passing.append(candidate)\n',
     [CD + "test_the_queued_candidate_still_has_to_pass_every_check_however_the_model_ranked_it",
      CD + "test_the_first_passing_candidate_is_queued_and_the_next_two_passing_ones_are_the_runners_up"]),
    ("the best passing candidate in the model's order is the one queued", "clip_job.py",
     "                best[key], runners[key] = passing[0], passing[1:1 + RUNNERS_UP]\n                checked.append(",
     "                best[key], runners[key] = passing[-1], passing[:RUNNERS_UP]\n                checked.append(",
     [CD + "test_the_first_passing_candidate_is_queued_and_the_next_two_passing_ones_are_the_runners_up"]),
    ("a title the model already gave is not a runner-up", "clip_job.py",
     "        if marker in seen:\n            continue\n", "",
     [CD + "test_the_first_passing_candidate_is_queued_and_the_next_two_passing_ones_are_the_runners_up"]),
    ("at most five candidates are looked at", "clip_job.py",
     "    return kept[:CANDIDATES_PER_SHORT]\n", "    return kept\n",
     [CD + "test_only_the_first_five_candidates_are_looked_at"]),
    ("checking stops once the queued title and its runners-up are found", "clip_job.py",
     "                    if len(passing) > RUNNERS_UP:  # the queued one", "                    if False:  # the queued one",
     [CD + "test_the_copy_log_names_each_candidate_and_what_was_queued"]),
    ("a retry shows the model every candidate that failed", "clip_job.py",
     "            last[key] = evaluated\n            if passing:\n                best[key], runners[key] = passing[0], passing[1:1 + RUNNERS_UP]\n                checked",
     "            last[key] = []\n            if passing:\n                best[key], runners[key] = passing[0], passing[1:1 + RUNNERS_UP]\n                checked",
     [CD + "test_when_no_candidate_passes_the_model_is_shown_every_failure_and_asked_again"]),
    ("runners-up go into the record's notes", "clip_job.py",
     '    return " · ".join([*before, *swap_ins(count), *stream, *after])[:NOTES_MAX_CHARS]\n',
     '    return " · ".join([*before, *stream, *after])[:NOTES_MAX_CHARS]\n',
     [NT + "test_runners_up_sit_after_the_moment_and_before_the_stream_title",
      NT + "test_the_posted_record_carries_the_notes"]),
    ("notes: the stream title is cut first", "clip_job.py",
     "    stream = [state.display_title(entry)[:room]] if room > 0 else []\n",
     "    stream = [state.display_title(entry)]\n",
     [NT + "test_the_stream_title_is_cut_first_and_the_whole_note_stays_within_the_limit"]),
    ("notes: a runner-up that does not fit goes whole, never cut", "clip_job.py",
     "    while count and len(\" · \".join([*before, *swap_ins(count), *after])) > NOTES_MAX_CHARS:\n", "    while False:\n",
     [NT + "test_when_even_the_fixed_parts_are_too_long_runners_up_go_from_the_last_one_and_are_never_cut"]),
    ("the copy call loads the creator's newest edits", "clip_job.py",
     "    gold = load_gold(cfg, sid)\n    frames = clip_frames(cfg, sid, todo) if todo", "    gold = []\n    frames = clip_frames(cfg, sid, todo) if todo",
     [PT + "test_write_copy_puts_the_loaded_gold_pairs_and_frames_in_the_prompt_it_sends"]),
    ("the prompt carries the gold pairs with their moments", "clip_job.py",
     "*gold_lines(gold or [], fence)]", "*gold_lines([], fence)]",
     [PT + "test_the_newest_gold_pairs_are_loaded_as_examples_with_their_moments"]),
    ("gold text is fenced as data", "clip_job.py",
     "lines += [f\"Example {number}:\", fence(f\"What was said:", "lines += [f\"Example {number}:\", (f\"What was said:",
     [PT + "test_gold_text_is_fenced_data_and_cannot_forge_a_frame_or_close_its_fence"]),
    ("only the newest gold pairs are loaded (capped)", "gold_set.py",
     "    return [pair for _index, pair in ordered[:max(limit, 0)]]\n", "    return [pair for _index, pair in ordered]\n",
     [PT + "test_the_gold_cap_applies_when_the_file_is_loaded"]),
    ("a gold moment keeps its end, where the payoff is", "gold_set.py",
     "    cut = text[-EXCERPT_MAX_CHARS:]\n", "    cut = text[:EXCERPT_MAX_CHARS]\n",
     [PT + "test_a_long_moment_is_cut_from_the_front_so_the_payoff_stays"]),
    ("the gold set is seeded with the creator's own seed pairs", "gold_set.py",
     "    add_pairs(cfg, [dict(pair) for pair in SEED_PAIRS])\n", "    return\n",
     [SD + "test_a_creator_may_hand_write_seed_pairs_and_they_are_loaded_once",
      SD + "test_a_seed_removed_from_an_existing_file_comes_back"]),
    ("a gold pair is never saved twice", "gold_set.py",
     '        fresh = [pair for pair in new if pair["id"] not in known]\n', "        fresh = list(new)\n",
     [GS + "test_a_pair_is_never_saved_twice", SD + "test_seeding_twice_adds_nothing_and_keeps_every_other_pair"]),
    ("only an approved record is learned from", "gold_set.py",
     "        if chosen is None or not is_approved(chosen[1]):\n",
     "        if chosen is None:\n",
     [GS + "test_a_draft_edit_is_not_captured_until_it_is_approved",
      GS + "test_an_approval_without_an_approver_is_not_an_approval"]),
    ("an unedited approval saves no pair", "gold_set.py",
     "        if edited:\n            found.append(", "        if True:\n            found.append(",
     [GS + "test_an_unedited_approval_saves_no_pair_and_a_later_edit_is_not_what_he_approved"]),
    ("a clip is looked at once (the ledger remembers)", "gold_set.py",
     '                    clip["gold"] = {"checkedAt": state.iso(at), "edited": edited}\n', "                    pass\n",
     [GS + "test_nothing_pending_means_no_request_to_the_queue",
      GS + "test_a_title_edited_between_queue_and_approval_round_trips_into_the_gold_set"]),
    ("the watcher pass never raises", "gold_set.py",
     "    except Exception as error:  # noqa: BLE001", "    except ZeroDivisionError as error:  # noqa: BLE001",
     [GS + "test_the_watcher_pass_never_raises_and_says_what_went_wrong"]),
    ("the watcher runs the capture step", "watch.py",
     "        gold_problem = gold_set.run_step(cfg, at)\n", "        gold_problem = None\n",
     [GS + "test_the_watcher_run_captures_the_edit"]),
]


CONTROLS += rec_controls.CONTROLS  # (recordings from the recording PC)
CONTROLS += effects_controls.CONTROLS
CONTROLS += picker_controls.CONTROLS
CONTROLS += shot_styles_controls.CONTROLS
CONTROLS += description_controls.CONTROLS  # (every Short gets a description of its own)
CONTROLS += tags_controls.CONTROLS  # (YouTube tags and the Stream Clips playlist)
CONTROLS += length_controls.CONTROLS  # (a Short runs 30 s or less)
CONTROLS += hashtag_controls.CONTROLS  # (a Short's hashtags come from the library, per clip)
CONTROLS += platform_controls.CONTROLS  # (each platform's own words, one queue record per Target)
CONTROLS += stats_controls.CONTROLS  # (first-week numbers, one snapshot per Short and platform)
CONTROLS += comment_controls.CONTROLS  # (the TikTok question as a pinned first comment)
CONTROLS += copy_controls.CONTROLS
CONTROLS += review_controls.CONTROLS  # (the local review queue, the review command, the config contract)
CONTROLS += cue_controls.CONTROLS  # (a spoken "clip that" cue always makes a Short)


def run_tests(folder: Path, tests: list[str]) -> list[tuple[str, str, str]]:
    """(test, outcome, detail); outcome is "pass", "fail" (an assertion failed) or "error" (it crashed)."""
    results = []
    for test in tests:
        done = subprocess.run([sys.executable, "-m", "unittest", test], cwd=folder / "tests", env=ENV,
                              capture_output=True, text=True, timeout=600)
        output = done.stderr.strip().splitlines() or ["(no output)"]
        lines = [line for line in output if line.startswith(("AssertionError", "FAIL:", "ERROR:")) or "Error:" in line]
        outcome = "pass" if done.returncode == 0 else "fail" if "failures=" in output[-1] else "error"
        results.append((test, outcome, (lines[-1] if lines else output[-1])[:160]))
    return results


def main() -> int:
    global CONTROLS
    if "--only" in sys.argv:  # run only the controls whose covering tests start with this module name, e.g. --only test_review
        prefix = sys.argv[sys.argv.index("--only") + 1]
        CONTROLS = [control for control in CONTROLS if any(test.startswith(prefix) for test in control[4])]
    root = Path(tempfile.mkdtemp(prefix="shorts-negative-controls-"))
    failures = 0
    try:
        baseline = root / "baseline"
        shutil.copytree(SHORTS, baseline)
        every_test = sorted({test for *_rest, tests in CONTROLS for test in tests})
        print(f"Baseline: {len(every_test)} covering tests on the unchanged code")
        for test, outcome, detail in run_tests(baseline, every_test):
            print(f"  {outcome}  {test}" + ("" if outcome == "pass" else f"  {detail}"))
            failures += 0 if outcome == "pass" else 1
        for number, (guard, name, original, replacement, tests) in enumerate(CONTROLS, 1):
            copy = root / f"control-{number:02d}"
            shutil.copytree(SHORTS, copy)
            source = (copy / name).read_text(encoding="utf-8")
            if source.count(original) != 1:
                print(f"\n{number:02d}. {guard}: the guard text is not in {name} exactly once; control NOT applied")
                failures += 1
                continue
            (copy / name).write_text(source.replace(original, replacement), encoding="utf-8")
            results = run_tests(copy, tests)
            caught = [r for r in results if r[1] == "fail"]  # a crash proves nothing about the guard
            verdict = "CAUGHT" if caught else "NOT CAUGHT"
            failures += 0 if caught else 1
            print(f"\n{number:02d}. {guard} (guard removed from {name}): {verdict}")
            for test, outcome, detail in results:
                label = {"pass": "still passes", "fail": "fails", "error": "ERRORS (does not count)"}[outcome]
                print(f"    {label}  {test}" + ("" if outcome == "pass" else f"\n        {detail}"))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{len(CONTROLS)} controls; {'all guards caught' if not failures else f'{failures} problem(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
