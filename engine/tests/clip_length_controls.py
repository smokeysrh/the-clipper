"""Negative controls for the finished-length cap, fork side.

For each guard, copy `engine/` and `bridge/` to a throwaway folder, remove the guard from the copy (an exact source edit
that must match once), and run the tests that cover it there. A control passes only when at least one of its tests FAILS
for the expected reason without the guard (an assertion by default; a named exception otherwise). The same tests must
pass on the unchanged copy first.

Run it like the tests, from `engine/`, with the engine venv's python and the pytest target on PYTHONPATH:

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        PYTHONPATH=<pytest target> TMPDIR=<scratch> \\
        <main checkout>/engine-venv/bin/python -B tests/clip_length_controls.py

Exit 0 when every control fails as it should; 1 otherwise.
"""

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import picker_controls as harness  # noqa: E402  (same staging, test run and verdict rules)

T = "tests/test_clip_length.py::"
PM, CAP, JOB = (f"{T}{name}::" for name in ("TestPlannedMax", "TestTheCapThroughThePlanner", "TestTheJobFieldReachesThePlanner"))
BRIDGE_TEST = ("../bridge/test_bridge_runner.py::BridgeTests::"
               "test_max_finished_seconds_is_an_optional_whole_number_that_reaches_the_job_request")
LAUGH = ("tests/test_picker.py::TestJokeEndingRuleInTheWindow::"
         "test_a_clip_that_runs_on_to_a_laugh_and_goes_over_the_maximum_loses_its_start")
LENGTH = "engine/clip_engine/services/clip_length.py"
PLANNER = "engine/clip_engine/services/intelligence_planner.py"
PIPELINE = "engine/clip_engine/services/ai_clipping_pipeline.py"
BRIDGE = "bridge/bridge_runner.py"
AIMS = CAP + "test_the_prompt_aims_for_the_cap_and_allows_a_little_more_runtime"
OVER = CAP + "test_a_planned_runtime_a_little_over_the_cap_is_kept_as_planned"
TOUCHING = CAP + "test_with_touching_words_the_start_snap_does_not_cost_the_payoff_its_end"
WORDLESS = CAP + "test_a_wordless_stretch_after_the_latest_start_does_not_cost_the_clip"
CAPPED_AIM = CAP + "test_the_capped_aim_starts_the_runtime_allowance_past_the_floor"

# (guard, file in the fork, exact original text, replacement, covering tests, expected failure text)
CONTROLS = [
    ("a paced plan may run the allowance past the cap", LENGTH,
     "    allowed = finished_max + (PACED_RUNTIME_ALLOWANCE_SECONDS if paced else 0)\n", "    allowed = finished_max\n",
     [PM + "test_a_paced_plan_may_run_the_allowance_past_the_cap", AIMS, OVER], "AssertionError"),
    ("the planned maximum never rises past the duration maximum", LENGTH,
     "    return max(min_seconds, min(max_seconds, allowed))\n", "    return max(min_seconds, allowed)\n",
     [PM + "test_never_past_the_maximum_nor_under_the_minimum"], "AssertionError"),
    ("the planned maximum never drops under the minimum", LENGTH,
     "    return max(min_seconds, min(max_seconds, allowed))\n", "    return min(max_seconds, allowed)\n",
     [PM + "test_never_past_the_maximum_nor_under_the_minimum"], "AssertionError"),
    ("the planner applies the cap to its maximum", PLANNER,
     "            max_duration_seconds = clip_length.planned_max_seconds(\n",
     "            _unused_max = clip_length.planned_max_seconds(\n",
     [AIMS, CAP + "test_a_planned_runtime_past_the_allowance_loses_its_start_on_a_word_never_its_payoff"],
     "AssertionError"),
    ("only the preset's planner gets the allowance", PLANNER,
     "                paced=self._current_preset == PRESET_BUILD_IN_PUBLIC)\n", "                paced=True)\n",
     [CAP + "test_the_upstream_prompt_is_held_to_the_cap_itself"], "AssertionError"),
    ("a longform edit ignores the cap", PLANNER,
     "        finished_max = (max_finished_seconds if max_finished_seconds is not None and not longform\n",
     "        finished_max = (max_finished_seconds if max_finished_seconds is not None\n",
     [CAP + "test_a_longform_edit_ignores_the_cap"], "AssertionError"),
    ("a cap at or over the maximum changes nothing", PLANNER,
     "                        and max_finished_seconds < max_duration_seconds else None)\n", "                        else None)\n",
     [CAP + "test_a_cap_at_the_maximum_changes_nothing"], "AssertionError"),
    ("the parser keeps the capped maximum under selected ranges", PLANNER,
     "        self._current_duration_ranges = None if finished_max is not None else duration_ranges\n",
     "        self._current_duration_ranges = duration_ranges\n",
     [CAP + "test_a_cap_under_selected_ranges_holds_through_the_parser"], "AssertionError"),
    ("the prompt says every finished clip runs the cap or less", PLANNER,
     '            longer = (f"Every finished clip runs',
     '            longer = "Only wins, fixes and real stories take longer, as long as their arc needs."\n'
     '            _old_longer = (f"Every finished clip runs',
     [AIMS], "AssertionError"),
    ("the prompt aims for the cap and allows a little more runtime", PLANNER,
     '            aim_rule = (f"aim for at least {aim} seconds and at most',
     '            aim_rule = f"aim for at least {aim} seconds"\n            _old_aim = (f"aim for at least {aim} seconds and at most',
     [AIMS], "AssertionError"),
    ("the prompt asks for a jump cut over a long moment's weakest stretch", PLANNER,
     '            why_skip = ("Skip when what stays is better than what was there, or when the moment would otherwise run past "',
     '            why_skip = "Never skip just to make a clip shorter: skip when what stays is better than what was there."\n'
     '            _old_skip = ("Skip when what stays is better than what was there, or when the moment would otherwise run past "',
     [CAP + "test_the_prompt_asks_for_a_jump_cut_over_a_long_moments_weakest_stretch"], "AssertionError"),
    ("a start cut for the maximum lands on a word, so the payoff keeps its end", PLANNER,
     "        start_ms = next((w.start_time_ms for w in words\n"
     "                         if latest_start <= w.start_time_ms < payoff_ms and end_ms - w.start_time_ms >= min_duration_ms),\n"
     "                        latest_start)\n",
     "        start_ms = latest_start\n",
     [CAP + "test_a_planned_runtime_past_the_allowance_loses_its_start_on_a_word_never_its_payoff", TOUCHING, LAUGH],
     "AssertionError"),
    ("the pipeline gives the cap to the planner", PIPELINE,
     "                    max_finished_seconds=request.max_finished_seconds,\n", "",
     [JOB + "test_the_cap_reaches_the_planner_and_none_without_it"], "KeyError"),
    ("the bridge gives the cap to the job request", BRIDGE,
     '        max_finished_seconds=config.get("max_finished_seconds"),\n', "", [BRIDGE_TEST], "KeyError"),
    ("the bridge refuses a cap that is not a whole number of seconds", BRIDGE,
     'type(finished) is not int or config.get("duration_ranges")', 'config.get("duration_ranges")', [BRIDGE_TEST],
     "AssertionError"),
    ("the bridge refuses a cap with selected duration ranges", BRIDGE,
     'type(finished) is not int or config.get("duration_ranges")', "type(finished) is not int", [BRIDGE_TEST],
     "AssertionError"),
    ("the bridge refuses a cap outside 20 to 90 seconds", BRIDGE,
     "\n                                 or not MIN_MAX_FINISHED_SECONDS <= finished <= MAX_MAX_FINISHED_SECONDS):", "):",
     [BRIDGE_TEST], "AssertionError"),
    # The start snap, the in-point word and the capped aim.
    ("a start snap past the maximum keeps the payoff fit's start, so the payoff keeps its end", PLANNER,
     "                    if payoff_fit is not None and end_time_ms - start_time_ms > clip_max_ms:\n"
     "                        start_time_ms = payoff_fit.start_ms\n", "",
     [TOUCHING], "AssertionError"),
    ("the in-point word is taken only when the clip keeps its minimum", PLANNER,
     " and end_ms - w.start_time_ms >= min_duration_ms),\n", "),\n",
     [WORDLESS], "AssertionError"),
    ("with a cap the aim starts the runtime allowance past the floor", PLANNER,
     "            aim = min(min_duration + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS, finished_max)\n",
     "            aim = min_duration + PACING_ALLOWANCE_SECONDS\n",
     [CAPPED_AIM, AIMS], "AssertionError"),
    ("the capped aim never runs past the cap", PLANNER,
     "            aim = min(min_duration + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS, finished_max)\n",
     "            aim = min_duration + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS\n",
     [CAPPED_AIM], "AssertionError"),
]


if __name__ == "__main__":
    harness.CONTROLS[:] = CONTROLS
    sys.exit(harness.main())
