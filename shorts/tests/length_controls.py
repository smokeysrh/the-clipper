"""Negative controls for (a Short runs 30 s or less), merged into negative_controls.CONTROLS.

Same contract as negative_controls.py: (guard, file, exact text that must appear once, replacement, covering tests).
The planner's own guards (the planned maximum, the prompt, the bridge field) have their controls in the engine
fork, engine/tests/clip_length_controls.py.
"""

C = "test_clip_job.ClipJobTest."
LL, CAP, NOTE, RC, BL = (f"test_short_length.{name}." for name in (
    "LengthLimitTest", "ClipLengthCapabilityTest", "TooLongNoteTest", "RecutLengthTest", "BrandedLengthTest"))
DROPPED = C + "test_a_render_over_30_seconds_is_never_queued_and_the_report_says_so"
BRANDED = [BL + "test_a_30_second_render_with_audio_work_is_still_30_seconds_after_the_brand_pass",
           RC + "test_a_30_second_recut_with_audio_work_stays_30_seconds_after_its_title_card"]

CONTROLS = [
    ("a Short runs 30 s or less, not the old 90", "clip_job.py",
     "MAX_CLIP_SECONDS = 30.0\n", "MAX_CLIP_SECONDS = 90.0\n",
     [LL + "test_a_short_runs_15_to_30_seconds", DROPPED, RC + "test_a_recut_that_runs_over_30_seconds_is_refused_and_nothing_stays"]),
    ("the job asks the planner for a finished Short of 30 s or less", "clip_job.py",
     '        "max_finished_seconds": int(MAX_CLIP_SECONDS),  # the planner aims for a Short this long or less\n', "",
     [LL + "test_the_job_asks_the_planner_for_a_finished_short_of_30_seconds_or_less"]),
    ("an engine without the cap stops a planned run before any model call", "clip_job.py",
     "    require_speech_activity()\n    require_clip_length()\n", "    require_speech_activity()\n",
     [CAP + "test_an_engine_without_the_cap_stops_a_planned_run_before_any_model_call"]),
    ("a render over 30 s leaves its moment in the note", "clip_job.py",
     "            elif over and too_long is not None:\n", "            elif False:\n",
     [C + "test_only_vertical_h264_clips_of_15_to_30_seconds_are_kept_best_first", DROPPED]),
    ("the clipping stage hands the note on", "clip_job.py",
     '    chosen = select_clips(found, limit, state.logs_dir(cfg) / f"{sid}.bridge.log", dropped)\n',
     '    chosen = select_clips(found, limit, state.logs_dir(cfg) / f"{sid}.bridge.log")\n',
     [DROPPED, C + "test_when_every_render_runs_over_30_seconds_the_source_is_skipped_and_says_why"]),
    ("the note is saved with the clips", "clip_job.py",
     '                saved["tooLong"] = {"limitSeconds": MAX_CLIP_SECONDS, "moments": too_long}\n', "                pass\n",
     [DROPPED]),
    ("a new clipping run keeps no note from an older one", "clip_job.py",
     '                saved.pop("tooLong", None)\n', "                pass\n",
     [C + "test_a_new_clipping_run_keeps_no_note_from_an_older_one"]),
    ("with nothing left, the skip reason says how many ran longer", "clip_job.py",
     '\n                       + (f" ({len(dropped)} ran longer)" if dropped else ""), skip=True)', ", skip=True)",
     [C + "test_when_every_render_runs_over_30_seconds_the_source_is_skipped_and_says_why"]),
    ("the report line says how many ran over the limit", "stream_state.py",
     "    if too_long.get(\"moments\"):\n", "    if False:\n",
     [NOTE + "test_one_and_several", DROPPED]),
    # The brand pass never makes the queued file longer than the render that was checked.
    ("the overlay pass caps its output at the checked render's length", "clip_job.py",
     '    if duration is not None:\n        cmd += ["-t", f"{duration:.3f}"]\n', "",
     BRANDED),
    ("brand_clip hands the checked render's length to the overlay pass", "clip_job.py",
     '    render_overlay(base, card_png, scratch / "watermark.png", graph, partial, extra_inputs, audio, info["duration"])\n',
     '    render_overlay(base, card_png, scratch / "watermark.png", graph, partial, extra_inputs, audio)\n',
     BRANDED),
]
