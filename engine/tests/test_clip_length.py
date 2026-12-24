"""
The cap on a finished clip's length (a Short aims for 30 seconds or less).

Covers: the planned maximum a cap allows (clip_length.py), the build-in-public prompt that aims for the cap (from the
floor plus the runtime allowance) and asks for a jump cut over a long moment's weakest stretch, the planner keeping a
planned runtime a little over the cap and cutting one past the allowance at its start (on gapped and on touching words,
and past a wordless stretch), the upstream prompt held to the cap, a longform edit ignoring it, a cap with selected
duration ranges, and the job field through the pipeline to the planner. No network and no model call.
"""

import asyncio

from clip_engine.services import clip_length
from clip_engine.services.ai_clipping_pipeline import ClippingJobRequest, JobStatus
from clip_engine.services.intelligence_planner import RUBRIC_DIMENSIONS, fit_payoff_window
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord
from tests import test_picker
from tests.test_picker import bip_clip, make_planner, run_plan, system_text, words_transcript

CAP = 30
PLANNED_MAX = CAP + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS  # 35: what the preset's planner may return


def runtime_ms(segment) -> int:
    return segment.end_time_ms - segment.start_time_ms - sum(end - start for start, end in segment.skip_ranges_ms or [])


class TestPlannedMax:
    def test_no_cap_keeps_the_maximum(self):
        assert clip_length.planned_max_seconds(15, 90, None, paced=True) == 90

    def test_a_paced_plan_may_run_the_allowance_past_the_cap(self):
        assert clip_length.planned_max_seconds(15, 90, CAP, paced=True) == 35

    def test_an_unpaced_plan_is_held_to_the_cap(self):
        assert clip_length.planned_max_seconds(15, 90, CAP, paced=False) == 30

    def test_never_past_the_maximum_nor_under_the_minimum(self):
        assert clip_length.planned_max_seconds(15, 90, 88, paced=True) == 90
        assert clip_length.planned_max_seconds(30, 60, 20, paced=False) == 30


class TestTheCapThroughThePlanner:
    """The build-in-public planner with `max_finished_seconds=30`, as a caller asks for it."""

    def plan(self, clips, **kwargs):
        kwargs.setdefault("max_finished_seconds", CAP)
        return run_plan(make_planner(), clips, **kwargs)

    def test_the_prompt_aims_for_the_cap_and_allows_a_little_more_runtime(self):
        prompt = system_text(self.plan([bip_clip(20, 40, 38.0)])[1])
        assert "Every finished clip runs 30 seconds or less, a win, a fix or a story too." in prompt
        assert "MUST be 15 to 35 seconds, or it is rejected" in prompt
        assert "aim for at least 20 seconds and at most 30; go up to 35 only when the clip has pauses to lose." in prompt
        assert "that is what must be 15 to 35 seconds" in prompt and "MUST be between 15 and 35 seconds" in prompt
        assert "Only wins, fixes and real stories take longer" not in prompt

    def test_the_capped_aim_starts_the_runtime_allowance_past_the_floor(self):
        # Pacing cut 23-34 % on a test stream, so a plan aimed at the uncapped 17 s finishes at about
        # 11-13 s and is dropped under the 15 s floor. With a cap the aim starts at 15 + 5 = 20 s.
        prompt = system_text(self.plan([bip_clip(20, 40, 38.0)])[1])
        aim = 15 + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS
        assert aim == 20 and f"aim for at least {aim} seconds and at most 30" in prompt
        assert "at least 17 seconds" not in prompt
        # Never past the cap itself, when the minimum sits near it.
        prompt = system_text(self.plan([bip_clip(20, 50, 48.0)], min_duration_seconds=28)[1])
        assert "aim for at least 30 seconds and at most 30" in prompt

    def test_the_prompt_asks_for_a_jump_cut_over_a_long_moments_weakest_stretch(self):
        prompt = system_text(self.plan([bip_clip(20, 40, 38.0)])[1])
        assert ("keep its setup and its payoff and cut its weakest stretch with a skip (see JUMP CUTS); never give up "
                "the setup or the payoff to make it fit.") in prompt
        assert ("or when the moment would otherwise run past 30 seconds: then skip its weakest stretch, the part a "
                "viewer would miss least.") in prompt
        assert "Never skip just to make a clip shorter" not in prompt

    def test_without_a_cap_the_prompt_keeps_the_old_rules(self):
        prompt = system_text(run_plan(make_planner(), [bip_clip(20, 40, 38.0)])[1])
        assert "Only wins, fixes and real stories take longer, as long as their arc needs." in prompt
        assert "Never skip just to make a clip shorter: skip when what stays is better than what was there." in prompt
        assert "aim for at least 17 seconds. When the payoff" in prompt and "MUST be 15 to 90 seconds" in prompt
        assert "Every finished clip" not in prompt and "weakest stretch" not in prompt

    def test_a_cap_at_the_maximum_changes_nothing(self):
        plain = system_text(run_plan(make_planner(), [bip_clip(20, 40, 38.0)])[1])
        assert system_text(self.plan([bip_clip(20, 40, 38.0)], max_finished_seconds=90)[1]) == plain

    def test_a_planned_runtime_a_little_over_the_cap_is_kept_as_planned(self):
        # 20.0 s to just before the next word after the payoff (52.79 s): 32.8 s of runtime, over 30 but inside the
        # allowance. Pacing cuts the dead air afterwards; the caller measures the rendered file.
        result, _, _ = self.plan([bip_clip(20, 53, 52.6)])
        assert [(s.start_time_ms, s.end_time_ms) for s in result.segments] == [(20_000, 52_790)]

    def test_a_planned_runtime_past_the_allowance_loses_its_start_on_a_word_never_its_payoff(self):
        # The same payoff with the window opening at 10 s: 42.8 s. Its start moves to the first word at or after
        # 52.79 - 35 = 17.79 s (18.0 s), and the end stays where the payoff fit put it.
        result, _, _ = self.plan([bip_clip(10, 53, 52.6)])
        assert [(s.start_time_ms, s.end_time_ms) for s in result.segments] == [(18_000, 52_790)]
        assert all(runtime_ms(s) <= PLANNED_MAX * 1000 for s in result.segments)

    def test_with_touching_words_the_start_snap_does_not_cost_the_payoff_its_end(self):
        # Whisper's words usually touch (a word ends where the next starts). The start snap
        # then also matches the word before 18.0 s and moves the start back to 17.5 s; the clip ran 35.29 s, so its end
        # was cut to 52.5 s, before the payoff time (52.6 s). The parser now keeps the payoff fit's start.
        touching = words_transcript(word_ms=500, step_ms=500)
        result, _, _ = self.plan([bip_clip(10, 53, 52.6)], transcript=touching)
        assert [(s.start_time_ms, s.end_time_ms) for s in result.segments] == [(18_000, 52_790)]
        assert all(runtime_ms(s) <= PLANNED_MAX * 1000 for s in result.segments)

    def test_a_wordless_stretch_after_the_latest_start_does_not_cost_the_clip(self):
        # Talk at 0-10 s, a silent screen demo, talk again from 38 s; payoff at 49.6 s. The
        # first word at or after the latest start (14.79 s) is at 38 s, which would leave 11.8 s, under the 15 s
        # minimum, and the clip was dropped. The start stays at the latest start the maximum allows instead.
        words = [TranscriptWord(f"a{i}", i * 500, i * 500 + 400) for i in range(20)]
        words += [TranscriptWord(f"b{i}", 38_000 + i * 500, 38_000 + i * 500 + 400) for i in range(40)]
        transcript = [TranscriptSegment(w.start_time_ms, w.end_time_ms, w.word, "S1", [w]) for w in words]
        fit = fit_payoff_window(5_000, 50_500, 49.6, None, transcript, 15_000, PLANNED_MAX * 1000, kind="laughter")
        assert (fit.start_ms, fit.end_ms) == (14_790, 49_790)
        result, _, _ = self.plan([bip_clip(5, 50.5, 49.6)], transcript=transcript)
        assert [(s.start_time_ms, s.end_time_ms) for s in result.segments] == [(14_790, 49_790)]

    def test_a_jump_cut_makes_room_for_a_long_moment(self):
        # 10 s to 52.79 s is 42.8 s; skipping its weakest 10 s (about 20.4 to 30.4 s) leaves about 32.8 s, inside the
        # allowance, and the moment keeps its opening.
        clip = bip_clip(10, 53, 52.6, skip=[{"start_time": 20.4, "end_time": 30.4}])
        result, _, _ = self.plan([clip])
        [segment] = result.segments
        assert segment.start_time_ms == 10_000 and segment.skip_ranges_ms
        assert CAP * 1000 < runtime_ms(segment) <= PLANNED_MAX * 1000

    def test_the_upstream_prompt_is_held_to_the_cap_itself(self):
        # No preset: nothing tells the planner that pacing comes after it, so the cap bounds the runtime.
        upstream = {**bip_clip(20, 53, 52.6), "scores": {k: 8 for k in RUBRIC_DIMENSIONS}}
        result, messages, _ = self.plan([upstream], preset=None)
        assert "STRICTLY between 15 and 30 seconds" in system_text(messages)
        assert result.segments and all(runtime_ms(s) <= CAP * 1000 for s in result.segments)

    def test_a_longform_edit_ignores_the_cap(self):
        _, messages, _ = self.plan([], aspect_ratio="16:9", min_duration_seconds=300, max_duration_seconds=900,
                                   transcript=words_transcript(count=4000))
        assert "(300-900 seconds)" in system_text(messages)

    def test_a_cap_under_selected_ranges_holds_through_the_parser(self):
        # "short" is 30-60 s; a 40 s cap plans at most 45 s, and the parser must not take the ranges' 60 s back.
        result, messages, _ = self.plan([bip_clip(5, 53, 52.6)], max_finished_seconds=40, duration_ranges=["short"],
                                        min_duration_seconds=None, max_duration_seconds=None)
        assert "MUST be 30 to 45 seconds" in system_text(messages)
        assert result.segments and all(runtime_ms(s) <= 45_000 for s in result.segments)


class TestTheJobFieldReachesThePlanner:
    def test_the_cap_reaches_the_planner_and_none_without_it(self, monkeypatch, tmp_path):
        helper = test_picker.TestPipelinePlumbing()
        pipeline, seen, _, _ = helper.build(monkeypatch, tmp_path, helper.segment)
        for job_id, cap in (("capped", 30), ("plain", None)):
            done = asyncio.run(pipeline.process_video(ClippingJobRequest(
                video_url="local.mp4", job_id=job_id, content_preset="build-in-public", max_finished_seconds=cap)))
            assert done.status == JobStatus.COMPLETED
        assert [plan["max_finished_seconds"] for plan in seen["plan"]] == [30, None]
