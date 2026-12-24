"""Negative controls for a spoken "clip that" cue always making a Short, merged into
negative_controls.CONTROLS. Same contract: (guard, file, exact text that must appear once, replacement, covering
tests). A control counts only when a covering test FAILS an assertion.
"""

T = "test_clip_cue."
F, C, S, M = (T + name + "." for name in ("FindCuesTest", "CutMarkedTest", "ClipSourceCueTest", "MarkedCopyTest"))
E = T + "TwoCuesEndToEndTest."
VARIANTS = F + "test_each_spoken_variant_marks_the_moment_before_it_and_leaves_the_cue_out"
OWN_SENTENCE = F + "test_a_cue_is_its_own_sentence_so_a_sentence_that_ends_with_the_words_is_none"
PAUSE = F + "test_a_pause_ends_the_cue_sentence_only_when_it_is_long"
TWICE = F + "test_a_cue_said_twice_with_a_comma_is_one_cue_and_none_of_its_words_reach_the_moment"
CALLING = F + "test_calling_the_clipper_on_its_own_before_the_cue_goes_with_the_cue"
NO_COMMA = F + "test_the_clipper_before_the_cue_without_a_comma_is_part_of_it"
RUNS_INTO = F + "test_a_sentence_that_runs_into_clipper_clip_that_is_no_cue_with_or_without_a_comma"
MARKS = F + "test_a_sentence_end_is_seen_past_closing_quotes_brackets_and_an_ellipsis"
REACH = F + "test_the_moment_reaches_back_at_most_28_8_seconds_and_starts_a_sentence"
CUT_ONCE = C + "test_the_moment_is_cut_once_by_the_recut_path_with_no_planner_call"
TIGHT_CUE = C + "test_the_re_cut_must_end_210_ms_before_the_cue_but_never_inside_the_moments_last_word"
NO_GAP = C + "test_a_cue_with_no_gap_after_the_moments_last_word_makes_no_short"
PLAYS_INTO = C + "test_a_render_that_plays_into_the_cue_is_no_short"
ENDS_ON_CUE = C + "test_a_cut_that_ends_on_the_cue_is_no_short"
PAST_CEILING = C + "test_a_render_that_played_past_its_end_ceiling_is_no_short_even_before_the_cue"
NO_TIMELINE = C + "test_a_render_whose_padded_tail_reaches_the_cue_without_a_timeline_is_no_short"
HEARD = C + "test_a_cue_the_render_heard_by_its_own_timing_or_another_word_is_no_short"
OWN_LAST_WORD = C + "test_a_moments_own_last_word_heard_a_little_later_is_not_the_cue"
LAST_WORD = C + "test_a_render_is_never_cut_into_the_moments_last_word"
UNDER_FIVE = C + "test_a_render_its_end_ceiling_left_under_five_seconds_is_no_short"
INSIDE = C + "test_the_cue_words_inside_the_moment_are_not_the_cue"
WORDS_END = C + "test_a_marked_clips_words_end_with_the_moment_even_where_the_render_heard_more"
PART_START = C + "test_a_cue_at_the_very_start_of_a_part_is_reported"
TOO_SHORT = C + "test_a_cue_too_short_to_cut_is_reported_and_a_repeated_cue_only_logged"
TWO_DRAFTS = E + "test_two_cues_in_one_stream_give_two_drafts_and_a_cue_that_made_none_is_reported"
NO_SHORT = E + "test_a_stream_with_no_short_still_keeps_and_reports_its_missed_cue"
NOTHING_PLANNED = S + "test_the_planner_found_nothing_but_the_marked_moment_is_still_cut"
FIRST_AND_DROPPED = S + "test_marked_moments_come_first_and_a_planned_clip_over_one_is_dropped"

CONTROLS = [
    # -- finding the cue and its moment in the transcript (no model call) ---------------------------------------
    ("a cue ends its sentence (\"clip that out\" is no cue)", "clip_job.py",
     "        if not cue_edge(words, last + 1):\n", "        if False:\n",
     [F + "test_natural_speech_with_the_cue_words_in_it_is_not_a_cue", PAUSE]),
    ("\"Clipper,\" before the cue is part of the cue", "clip_job.py",
     "                first -= 2 if first - 2 >= free and tokens[first - 2] == CUE_GREETING else 1\n",
     "                break\n", [VARIANTS, CALLING]),
    ("\"Clipper\" after the cue is part of the cue", "clip_job.py",
     '            last += 1  # "clip that, Clipper"', '            pass  # "clip that, Clipper"', [VARIANTS]),
    ("the moment reaches back at most CUE_MOMENT_MAX_MS", "clip_job.py",
     '            if words[end]["end"] - words[position]["start"] > CUE_MOMENT_MAX_MS:\n', "            if False:\n",
     [REACH]),
    ("the moment starts at a sentence start", "clip_job.py",
     "            if starts_sentence(words, position):\n                start = position\n",
     "            if False:\n                start = position\n", [REACH]),
    ("a long silence ends the thought", "clip_job.py",
     '            if position > free and words[position]["start"] - words[position - 1]["end"] >= CUE_THOUGHT_BREAK_MS:\n',
     "            if False:\n", [VARIANTS]),
    ("a moment never reaches into an earlier cue", "clip_job.py",
     "        for position in range(end, free - 1, -1):\n", "        for position in range(end, -1, -1):\n",
     [F + "test_two_cues_mark_two_moments_and_a_moment_never_reaches_into_an_earlier_cue",
      F + "test_a_repeated_cue_marks_nothing_more"]),
    ("a moment under 5 s is not cut", "clip_job.py",
     '        if words[end]["end"] - words[start]["start"] < RECUT_MIN_SECONDS * 1000:\n', "        if False:\n",
     [F + "test_a_moment_under_five_seconds_is_skipped_with_the_reason", TOO_SHORT]),
    ("the piece ends with the moment's last word, before the cue", "clip_job.py",
     '"endMs": words[end]["end"]})', '"endMs": cue["cueEndMs"]})',
     [VARIANTS, C + "test_the_moment_is_cut_once_by_the_recut_path_with_no_planner_call"]),
    # the cue is its own sentence
    ("the word before a cue ends a sentence (\"Don't clip that.\" is no cue)", "clip_job.py",
     "        if not cue_edge(words, first):\n            continue  # part of a longer sentence",
     "        if False:\n            continue  # part of a longer sentence", [OWN_SENTENCE, RUNS_INTO]),
    ("only a pause of CUE_SENTENCE_PAUSE_MS ends a cue sentence, not 0.7 s", "clip_job.py",
     'words[index]["start"] - words[index - 1]["end"] >= CUE_SENTENCE_PAUSE_MS',
     'words[index]["start"] - words[index - 1]["end"] >= SENTENCE_PAUSE_MS', [PAUSE]),
    ("a cue said twice with a comma is one cue", "clip_job.py",
     "            elif first - 2 >= free and tokens[first - 2] == CUE_VERB and tokens[first - 1] in CUE_OBJECTS and comma(first - 1):\n",
     "            elif False:\n", [TWICE]),
    # the moment's edges
    ("\"Clipper.\" said on its own before the cue goes with it", "clip_job.py",
     '                first -= 1  # "Clipper. Clip that."', '                pass  # "Clipper. Clip that."', [CALLING]),
    ("\"Hey Clipper!\" said on its own before the cue goes with it", "clip_job.py",
     '                first -= 2  # "Hey Clipper! Clip that."', '                pass  # "Hey Clipper! Clip that."', [CALLING]),
    ("\"Hey\" before \"Clipper,\" goes with the cue", "clip_job.py",
     "first -= 2 if first - 2 >= free and tokens[first - 2] == CUE_GREETING else 1", "first -= 1", [CALLING]),
    ("a sentence end is seen past closing quotes and brackets", "clip_job.py",
     "    bare = word.rstrip(CLOSING_MARKS)\n", "    bare = word\n", [MARKS]),
    ("an ellipsis ends a sentence", "clip_job.py",
     'SENTENCE_END = ".!?…"', 'SENTENCE_END = ".!?"', [MARKS]),
    ("a moment is at most 28.8 s of speech", "clip_job.py",
     "CUE_MOMENT_MAX_MS = 28_800", "CUE_MOMENT_MAX_MS = 29_500", [REACH]),
    ("a cue at the very start of a part is reported", "clip_job.py",
     '        if why and not cue.get("afterCue"):\n', '        if why and cue["text"]:\n', [PART_START]),
    ("a cue right after another one is only logged", "clip_job.py",
     '        if why and not cue.get("afterCue"):\n', "        if why:\n", [TOO_SHORT]),
    # -- cutting it through the re-cut path ------------------------------------------------------------------
    ("a render that played the cue is cut off before it or makes no Short", "clip_job.py",
     "    if played_end > cue_start or heard:\n", "    if False:\n", [PLAYS_INTO, ENDS_ON_CUE, NO_TIMELINE, HEARD]),
    ("the render's sound must stop by the cue's first word", "clip_job.py",
     "    if played_end > cue_start or heard:\n", "    if heard:\n", [PLAYS_INTO, NO_TIMELINE]),
    ("where the render's timeline stops its sound counts", "clip_job.py",
     '    if timeline and timeline.get("keepsMs"):\n', "    if False:\n", [PLAYS_INTO]),
    ("without a timeline the render's padding counts", "clip_job.py",
     '    return clip["endMs"] + ENGINE_AUDIO_PADDING_MS\n', '    return clip["endMs"]\n', [NO_TIMELINE]),
    ("any cue word the render heard after the moment counts", "clip_job.py",
     '(cue_token(word["word"]) in CUE_OPENERS or offset_ms + word["end"] > cue_start)',
     '(offset_ms + word["end"] > cue_start)', [HEARD]),
    ("any word the render heard reaching the cue counts", "clip_job.py",
     '(cue_token(word["word"]) in CUE_OPENERS or offset_ms + word["end"] > cue_start)',
     '(cue_token(word["word"]) in CUE_OPENERS)', [HEARD]),
    ("cue words inside the moment are not the cue", "clip_job.py",
     ' and offset_ms + (word["start"] + word["end"]) / 2 > last_end\n', "\n", [INSIDE]),
    ("the render's sound must cover the moment's last word", "clip_job.py",
     "    if played_end < last_end:\n", "    if False:\n", [LAST_WORD]),
    ("a marked clip's words end with the moment", "clip_job.py",
     '    return before_ms is None or (word.get("start_time_ms", 0) + word.get("end_time_ms", 0)) / 2 < before_ms\n',
     "    return True\n", [WORDS_END]),
    ("an engine that cuts nothing for a cue leaves a missed cue, not a failed job", "clip_job.py",
     "                why = error.reason\n            else:\n", "                raise\n            else:\n",
     [C + "test_an_engine_that_cuts_nothing_is_reported_but_a_real_engine_failure_still_fails_the_job"]),
    ("pieces the engine refuses leave a missed cue, not a failed job", "clip_job.py",
     "                if not error.skip and RECUT_REJECTED not in error.reason.lower():\n", "                if not error.skip:\n",
     [C + "test_pieces_the_engine_refuses_are_reported_and_never_fail_the_job"]),
    ("a marked render must be a Short of 5 to 30 s", "clip_job.py",
     ' or not RECUT_MIN_SECONDS <= info["duration"] <= MAX_CLIP_SECONDS:', ":",
     [C + "test_a_render_that_is_not_a_short_is_reported_and_never_made", UNDER_FIVE]),
    # the engine's end ceiling
    ("the re-cut is given its end ceiling", "clip_job.py",
     'recut={"pieces_ms": [[cue["startMs"], cue["endMs"]]], "end_ceiling_ms": ceiling},',
     'recut={"pieces_ms": [[cue["startMs"], cue["endMs"]]]},', [CUT_ONCE, TIGHT_CUE]),
    ("the end ceiling is NEXT_WORD_GUARD_MS before the cue", "clip_job.py",
     'ceiling = max(cue["cueMs"] - NEXT_WORD_GUARD_MS, cue["lastWordMs"][1])',
     'ceiling = max(cue["cueMs"] - ENGINE_AUDIO_PADDING_MS, cue["lastWordMs"][1])', [CUT_ONCE]),
    ("the end ceiling never falls inside the moment's last word", "clip_job.py",
     'ceiling = max(cue["cueMs"] - NEXT_WORD_GUARD_MS, cue["lastWordMs"][1])',
     'ceiling = cue["cueMs"] - NEXT_WORD_GUARD_MS', [TIGHT_CUE]),
    ("a cue with no gap after the moment makes no Short and no engine run", "clip_job.py",
     '    return ceiling if ceiling < cue["cueMs"] else None\n', "    return ceiling\n", [NO_GAP]),
    ("a render that played past its end ceiling makes no Short", "clip_job.py",
     "    if played_end > offset_ms + ceiling:\n", "    if False:\n", [PAST_CEILING]),
    ("the clipping stage needs the engine's end ceiling", "clip_job.py",
     "    require_end_ceiling()  # ", "    pass  # ",
     [S + "test_an_engine_that_cannot_hold_a_re_cuts_end_stops_the_stage_before_any_run"]),
    ("a bridge without end_ceiling_ms is an engine without it", "clip_job.py",
     '        known = "end_ceiling_ms" in BRIDGE_RUNNER.read_text(encoding="utf-8")\n', "        known = True\n",
     [S + "test_an_engine_that_cannot_hold_a_re_cuts_end_stops_the_stage_before_any_run"]),
    ("a bridge that can't be read is an engine without it", "clip_job.py",
     "    except OSError:\n        known = False\n", "    except OSError:\n        known = True\n",
     [S + "test_an_engine_that_cannot_hold_a_re_cuts_end_stops_the_stage_before_any_run"]),
    # what counts as the cue in a render, and "Clipper" before it
    ("only a cue's opening words, or a word reaching the cue, count as heard", "clip_job.py",
     "CUE_OPENERS = frozenset((CUE_VERB, *CUE_NAMES, CUE_GREETING))",
     "CUE_OPENERS = frozenset((CUE_VERB, *CUE_OBJECTS, *CUE_NAMES, CUE_GREETING))", [OWN_LAST_WORD]),
    ("Clipper before the cue without a comma is part of the cue", "clip_job.py",
     'if first - 1 >= free and tokens[first - 1] in CUE_NAMES and not sentence_end(words[first - 1]["word"]):',
     "if first - 1 >= free and tokens[first - 1] in CUE_NAMES and comma(first - 1):", [NO_COMMA]),
    # a marked clip's words end where its sound stops
    ("a marked clip's words keep the moment's last word heard a little later", "clip_job.py",
     "    clip = collect_clips(output, index, offset, before_ms=played_end - offset_ms)[0]\n",
     '    clip = collect_clips(output, index, offset, before_ms=cue["lastWordMs"][1])[0]\n', [OWN_LAST_WORD]),
    ("a marked clip's words still end where its sound stops", "clip_job.py",
     "    clip = collect_clips(output, index, offset, before_ms=played_end - offset_ms)[0]\n",
     "    clip = collect_clips(output, index, offset)[0]\n", [WORDS_END]),
    # -- the clipping stage ------------------------------------------------------------------------------------
    ("the clipping stage needs the engine's re-cut path", "clip_job.py",
     "    require_jump_cuts()  # every marked moment", "    pass  # every marked moment",
     [S + "test_an_engine_without_the_recut_path_stops_the_stage_before_any_run"]),
    ("each clipping attempt starts without an earlier attempt's engine output", "clip_job.py",
     '    shutil.rmtree(work / "out", ignore_errors=True)\n', "",
     [S + "test_a_retry_after_a_failed_marked_cut_starts_the_clipping_stage_afresh"]),
    ("each part's transcript is searched for cues", "clip_job.py",
     '        cues = find_cues(transcript_segments(work / "out" / part_job_id(sid, index) / "transcript.json"))\n',
     "        cues = []\n", [NOTHING_PLANNED, TWO_DRAFTS]),
    ("a part the planner found nothing in still gives its marked moments", "clip_job.py",
     "    if empty and len(empty) == len(parts) and not marked:\n", "    if empty and len(empty) == len(parts):\n",
     [NOTHING_PLANNED]),
    ("a planned clip over a marked moment or a cue is dropped", "clip_job.py",
     "    planned = [clip for clip in found if not overlaps(clip, spans)]\n", "    planned = list(found)\n",
     [FIRST_AND_DROPPED, TWO_DRAFTS]),
    ("the marked moments come first", "clip_job.py",
     "    chosen = marked + chosen  # ", "    chosen = chosen + marked  # ", [FIRST_AND_DROPPED]),
    ("the cues that made no Short are kept on the source", "clip_job.py",
     '                saved["missedCues"] = missed\n', "                pass\n", [TWO_DRAFTS]),
    ("the report names the cues that made no Short", "stream_state.py",
     '    missed = entry.get("missedCues") or []\n', "    missed = []\n", [TWO_DRAFTS]),
    ("a stream with no Short keeps its missed cues", "clip_job.py",
     '                ledger["sources"][sid]["missedCues"] = missed\n', "                pass\n", [NO_SHORT]),
    ("a stream with no Short reports its missed cues", "clip_job.py",
     "            raise JobError(f\"{error.reason.rstrip('.')}; {state.missed_cues_text(missed)}\", skip=True) from None\n",
     "            raise\n", [NO_SHORT]),
    # -- a marked moment gets its copy first and is always queued ---------------------------------------------
    ("every marked moment gets copy, past the limit if need be", "clip_job.py",
     '    room = max(room, sum(1 for clip in todo if clip.get("marked")))', "    room = room",
     [M + "test_every_marked_moment_gets_copy_whatever_the_limit"]),
    ("the marked moments go first, wherever the ledger has them", "clip_job.py",
     '    todo.sort(key=lambda clip: not clip.get("marked"))\n', "",
     [M + "test_a_marked_moment_goes_first_wherever_the_ledger_has_it"]),
]
