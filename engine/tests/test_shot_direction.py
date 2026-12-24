"""
Shot direction. The picture follows what is said, and the hook card does not hide the footage.

Pure parts first (the clock, reading a director answer, rhythm, the words-only edit, splitting shots by beat, the
card-safe composition and the moves), then real FFmpeg renders that measure the moves and the card-safe band on
pixels, then the director call and the render service end to end with the model call faked.
"""

import asyncio
import base64
import json
import os
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from typing import Optional

import pytest
from PIL import Image

from clip_engine.services import director as director_module
from clip_engine.services import rendering_service as rendering_module
from clip_engine.services.clip_editor import TimeMap
from clip_engine.services.director import (
    DIRECTOR_SCHEMA,
    build_prompt,
    direct_clip,
    frame_times_ms,
    kept_events,
    kept_words,
    timed_words,
)
from clip_engine.services.layout_analyzer import Box, ClipLayoutPlan, Emphasis, LayoutType, ShotLayout, ShotStyle
from clip_engine.services.layout_renderer import (
    CARD_CLEAR_Y,
    FACE_SAFE_BOTTOM_Y,
    FOCUS_MAX_UPSCALE,
    MAX_UPSCALE,
    PanelMove,
    build_layout_graph,
    footage_top,
    shot_chain,
    shot_footage,
    style_footage_span,
    style_layout,
)
from clip_engine.services.rendering_service import RenderingService, RenderRequest
from clip_engine.services.shot_direction import (
    EDITING_BRIEF,
    MAX_HOLD_MS,
    MIN_DIRECTION_MS,
    Direction,
    KeptClock,
    direction_at,
    enforce_rhythm,
    from_beats,
    heuristic_directions,
    is_flat,
    parse_directions,
    to_beats,
    to_window,
)
from clip_engine.services.shot_styles import apply_card_safe, apply_shot_styles
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord

SRC_W, SRC_H = 1920, 1080
OUT_W, OUT_H = 1080, 1920
CAM = Box(1290 / SRC_W, 6 / SRC_H, 620 / SRC_W, 360 / SRC_H)
FACE = Box(1500 / SRC_W, 50 / SRC_H, 180 / SRC_W, 210 / SRC_H)
ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_FFMPEG = os.path.join(ENGINE, "..", "engine-bin", "ffmpeg")


def screen_cam(start=0, end=6000, emphasis=Emphasis.BOTH, style=ShotStyle.STACK, **kwargs) -> ShotLayout:
    return ShotLayout(
        start, end, LayoutType.SCREEN_CAM, screen_box=Box(0, 0, 1, 1), cam_box=CAM, cam_face=FACE,
        emphasis=emphasis, shot_style=style, **kwargs,
    )


def D(start, end, on="screen", look_at=None, box=None, part=0) -> Direction:
    return Direction(start, end, on, look_at, box, part)


# ------------------------------------------------------------------
# 1. The kept clock
# ------------------------------------------------------------------


class TestKeptClock:
    def test_without_skips_it_is_the_window(self):
        clock = KeptClock(20_000, [])
        assert clock.total_ms == 20_000 and clock.joins_kept == []
        assert clock.to_window(7000) == 7000 and clock.to_kept(7000) == 7000

    def test_a_jump_cut_is_taken_out_and_marks_a_join(self):
        clock = KeptClock(30_000, [(5000, 9000)])
        assert clock.total_ms == 26_000 and clock.joins_kept == [5000]
        assert clock.to_window(4000) == 4000
        assert clock.to_window(5000) == 9000          # at the join: the start of the stretch that follows
        assert clock.to_window(6000) == 10_000
        assert clock.to_kept(4999) == 4999
        assert clock.to_kept(7000) == 5000            # inside the jump: the join
        assert clock.to_kept(12_000) == 8000

    def test_overlapping_or_out_of_range_skips_do_not_break_it(self):
        clock = KeptClock(10_000, [(2000, 4000), (3000, 5000), (-500, 100), (9000, 20_000)])
        assert clock.total_ms == 10_000 - (100 + 3000 + 1000)
        assert clock.to_window(clock.total_ms) == 10_000 or clock.to_window(clock.total_ms) == 9000

    def test_to_window_and_to_kept_round_trip_inside_a_stretch(self):
        clock = KeptClock(40_000, [(10_000, 15_000), (20_000, 22_000)])
        for kept in (0, 3000, 9999, 10_500, 14_000, 20_500):
            assert clock.to_kept(clock.to_window(kept)) == kept


# ------------------------------------------------------------------
# 2. Reading a director answer
# ------------------------------------------------------------------


def beat(start, end, on, look_at=None, why=None):
    return {"start": start, "end": end, "on": on, "why": why or "x", "look_at": look_at}


class TestParseDirections:
    def test_a_clean_answer_comes_back_as_it_was_given(self):
        raw = [beat(0, 3, "face"), beat(3, 7, "screen", {"what": "the card", "frame": 2, "box": [200, 100, 500, 400]}),
               beat(7, 12, "face")]
        got = parse_directions(raw, 12_000)
        assert [(d.start_ms, d.end_ms, d.on) for d in got] == [(0, 3000, "face"), (3000, 7000, "screen"), (7000, 12_000, "face")]
        assert got[1].look_at == "the card"
        assert got[1].box.to_list() == [0.1, 0.2, 0.3, 0.3]  # [ymin 200, xmin 100, ymax 500, xmax 400] of 1000

    def test_garbage_is_dropped_and_never_raises(self):
        for raw in (None, "x", 5, {}, [None, 3, "a", {"start": "a"}, {"start": float("nan"), "end": 2, "on": "face"},
                                       {"start": 1e30, "end": 2e30, "on": "face"}, {"start": 5, "end": 2, "on": "face"}]):
            assert parse_directions(raw, 10_000) == []
        assert parse_directions([beat(0, 5, "face")], 0) == []

    def test_gaps_become_both_overlaps_are_cut_and_the_ends_are_filled(self):
        got = parse_directions([beat(2, 5, "face"), beat(4, 8, "screen")], 10_000)
        # The gap before the first beat is a "both" beat of its own (long enough to stand); the overlap goes to the earlier beat.
        assert [(d.on, d.start_ms, d.end_ms) for d in got] == [
            ("both", 0, 2000), ("face", 2000, 5000), ("screen", 5000, 8000), ("both", 8000, 10_000)]
        assert all(a.end_ms == b.start_ms for a, b in zip(got, got[1:]))  # contiguous
        assert all(d.duration_ms >= MIN_DIRECTION_MS for d in got)

    def test_a_beat_under_the_minimum_is_absorbed_by_its_neighbour(self):
        got = parse_directions([beat(0, 4, "face"), beat(4, 4.8, "screen"), beat(4.8, 9, "face")], 9000)
        assert [(d.on, d.start_ms, d.end_ms) for d in got] == [("face", 0, 9000)]

    def test_neighbours_that_are_one_continuing_thing_are_joined_but_new_targets_are_not(self):
        box_a, box_b = [200, 100, 400, 300], [200, 600, 400, 800]
        got = parse_directions([
            beat(0, 3, "screen", {"what": "a", "frame": 1, "box": box_a}),
            beat(3, 6, "screen", {"what": "a", "frame": 1, "box": box_a}),
            beat(6, 9, "screen", {"what": "b", "frame": 2, "box": box_b}),
        ], 9000)
        assert [(d.start_ms, d.end_ms, d.look_at) for d in got] == [(0, 6000, "a"), (6000, 9000, "b")]

    def test_a_box_that_cannot_be_a_thing_on_a_screen_is_dropped_but_the_beat_stays(self):
        whole = {"what": "everything", "frame": 1, "box": [0, 0, 1000, 1000]}
        speck = {"what": "dot", "frame": 1, "box": [500, 500, 505, 505]}
        for look in (whole, speck, {"what": "x", "frame": 1, "box": [1, 2, 3]}, {"what": "x", "frame": 1, "box": "no"}):
            got = parse_directions([beat(0, 5, "screen", look)], 5000)
            assert got[0].on == "screen" and got[0].box is None

    def test_a_face_beat_has_no_screen_target(self):
        got = parse_directions([beat(0, 5, "face", {"what": "x", "frame": 1, "box": [100, 100, 300, 300]})], 5000)
        assert got[0].look_at is None and got[0].box is None

    def test_an_unknown_label_means_both(self):
        assert parse_directions([beat(0, 5, "whatever")], 5000)[0].on == "both"

    def test_the_answer_is_capped(self):
        raw = [beat(i * 2, i * 2 + 2, "face" if i % 2 else "screen") for i in range(200)]
        assert len(parse_directions(raw, 400_000)) <= 61

    def test_the_schema_accepts_what_the_prompt_asks_for(self):
        from clip_engine.services.cli_llm import validate_against_schema
        good = {"beats": [beat(0, 3, "face"), beat(3, 7, "screen", {"what": "the card", "frame": 2, "box": [200, 100, 500, 400]})]}
        assert validate_against_schema(good, DIRECTOR_SCHEMA) == []
        assert validate_against_schema({"beats": [{"start": 0}]}, DIRECTOR_SCHEMA)


class TestFlat:
    def test_mostly_both_is_not_an_edit(self):
        assert is_flat([D(0, 20_000, "both")], 20_000)
        assert is_flat([D(0, 10_000, "both"), D(10_000, 20_000, "both")], 20_000)
        assert is_flat([D(0, 3000, "both"), D(3000, 5000, "face"), D(5000, 20_000, "both")], 20_000)

    def test_one_view_throughout_is_an_edit(self):
        # A monologue to camera is all face (and an answer about one screen all screen); the brief says a
        # stretch where one view is right is one beat, and the rhythm re-frames it. It used to be thrown away.
        assert not is_flat([D(0, 20_000, "face")], 20_000)
        assert not is_flat([D(0, 20_000, "screen")], 20_000)
        directions = parse_directions([{"start": 0, "end": 7, "on": "face"}, {"start": 7, "end": 14, "on": "face"},
                                       {"start": 14, "end": 20, "on": "face"}], 20_000)
        assert [d.on for d in directions] == ["face"] and not is_flat(directions, 20_000)

    def test_a_short_clip_or_a_real_edit_is_not_flat(self):
        assert not is_flat([D(0, 5000, "face")], 5000)
        assert not is_flat([D(0, 5000, "face"), D(5000, 9000, "screen"), D(9000, 14_000, "face")], 14_000)
        assert not is_flat([], 20_000)


# ------------------------------------------------------------------
# 3. Rhythm
# ------------------------------------------------------------------


class TestRhythm:
    def test_no_framing_is_held_longer_than_the_maximum(self):
        got = enforce_rhythm([D(0, 20_000, "face")], [])
        assert all(d.duration_ms <= MAX_HOLD_MS for d in got)
        assert got[0].start_ms == 0 and got[-1].end_ms == 20_000
        assert all(a.end_ms == b.start_ms for a, b in zip(got, got[1:]))
        assert [d.part for d in got] == list(range(len(got)))

    def test_a_short_beat_is_left_alone(self):
        assert enforce_rhythm([D(0, 5000, "face", part=0)], []) == [D(0, 5000, "face", part=0)]

    def test_a_jump_cut_inside_a_beat_becomes_a_change_of_framing(self):
        got = enforce_rhythm([D(0, 8000, "screen")], [4000])
        assert [(d.start_ms, d.end_ms, d.part) for d in got] == [(0, 4000, 0), (4000, 8000, 1)]

    def test_a_jump_cut_too_close_to_a_beat_edge_does_not_make_a_sliver(self):
        got = enforce_rhythm([D(0, 5000, "screen")], [500, 4800])
        assert len(got) == 1

    def test_no_piece_is_shorter_than_the_minimum(self):
        for length in range(1500, 40_000, 733):
            for d in enforce_rhythm([D(0, length, "screen")], [length // 3]):
                assert d.duration_ms >= MIN_DIRECTION_MS or length < 2 * MIN_DIRECTION_MS

    def test_the_target_is_kept_on_every_part(self):
        box = Box(0.1, 0.1, 0.2, 0.2)
        assert all(d.box == box and d.look_at == "x" for d in enforce_rhythm([D(0, 15_000, "screen", "x", box)], []))


# ------------------------------------------------------------------
# 4. The words-only fallback
# ------------------------------------------------------------------


def speak(text: str, start=0, per_word=300, gap=60) -> list[tuple[int, int, str]]:
    words, t = [], start
    for word in text.split():
        words.append((t, t + per_word, word))
        t += per_word + gap
    return words


class TestHeuristic:
    def test_the_picture_changes_and_the_last_phrase_goes_to_the_face(self):
        words = (speak("look at this page right here it says something odd.", 0)
                 + speak("honestly I think that is wild and funny.", 6000)
                 + speak("and then the build finished without any trouble at all.", 12_000))
        got = heuristic_directions(words, 18_000)
        assert len({d.on for d in got}) >= 2 and len(got) >= 3
        assert got[-1].on == Emphasis.FACE
        assert got[0].start_ms == 0 and got[-1].end_ms == 18_000
        assert all(a.end_ms == b.start_ms for a, b in zip(got, got[1:]))

    def test_a_phrase_that_points_at_the_screen_goes_to_the_screen(self):
        words = speak("so here is the thing about the weather today in town.", 0) + speak("look at this page it shows the error.", 5000)
        assert any(d.on == Emphasis.SCREEN for d in heuristic_directions(words, 9000))

    def test_laughter_goes_to_the_face(self):
        words = speak("the build page shows an error and a result here.", 0)
        got = heuristic_directions(words, 4000, laughter=[(500, 3000)])
        assert got[0].on == Emphasis.FACE or any(d.on == Emphasis.FACE for d in got)

    def test_no_words_gives_a_simple_two_beat_edit_when_there_is_room_and_nothing_when_there_is_not(self):
        got = heuristic_directions([], 10_000)
        assert [d.on for d in got] == ["face", "screen"]
        assert heuristic_directions([], 2000) == [] and heuristic_directions([], 0) == []


# ------------------------------------------------------------------
# 5. Directions on the window clock, and splitting shots by beat
# ------------------------------------------------------------------


class TestWindowClock:
    def test_directions_stay_contiguous_across_a_jump_cut(self):
        clock = KeptClock(30_000, [(5000, 9000)])
        got = to_window([D(0, 5000, "face"), D(5000, 12_000, "screen"), D(12_000, 26_000, "face")], clock)
        assert [(d.start_ms, d.end_ms) for d in got] == [(0, 9000), (9000, 16_000), (16_000, 30_000)]

    def test_direction_at_clamps_to_the_ends(self):
        ds = [D(1000, 3000), D(3000, 6000, "face")]
        assert direction_at(ds, 0) is ds[0] and direction_at(ds, 3000) is ds[1] and direction_at(ds, 9999) is ds[1]
        assert direction_at([], 5) is None


class TestSplitByBeat:
    def test_same_label_beats_with_different_targets_become_separate_shots(self):
        box_a, box_b = Box(0.1, 0.2, 0.2, 0.2), Box(0.5, 0.2, 0.2, 0.2)
        directions = [D(0, 4000, "screen", "a", box_a), D(4000, 8000, "screen", "b", box_b)]
        plan = apply_shot_styles(ClipLayoutPlan([screen_cam(0, 8000, None, None)], SRC_W, SRC_H), to_beats(directions), directions)
        assert [(s.start_ms, s.end_ms, s.look_at, s.moving) for s in plan.shots] == [(0, 4000, "a", True), (4000, 8000, "b", True)]
        assert all(s.shot_style == ShotStyle.STACK and s.fill_frame for s in plan.shots)  # face above the screen

    def test_the_part_and_target_reach_the_shot(self):
        directions = [D(0, 3000, "face"), D(3000, 6000, "face", part=1)]
        plan = apply_shot_styles(ClipLayoutPlan([screen_cam(0, 6000, None, None)], SRC_W, SRC_H), to_beats(directions), directions)
        assert [s.part for s in plan.shots] == [0, 1] and all(s.shot_style == ShotStyle.CUT_CAMERA for s in plan.shots)

    def test_without_directions_nothing_moves_and_the_old_behaviour_holds(self):
        plan = apply_shot_styles(ClipLayoutPlan([screen_cam(0, 6000, None, None)], SRC_W, SRC_H), [(0, 3000, "face"), (3000, 6000, "face")])
        assert len(plan.shots) == 1 and not plan.shots[0].moving

    def test_the_planner_beats_become_directions_without_targets(self):
        got = from_beats([(0, 3000, "face"), (3000, 8000, "screen")])
        assert [(d.on, d.box) for d in got] == [("face", None), ("screen", None)]


# ------------------------------------------------------------------
# 6. The hook card does not hide the footage
# ------------------------------------------------------------------


class TestCardSafe:
    def footage_tops(self, shots):
        return [style_footage_span(s, OUT_H)[0] for s in shots]

    def test_every_style_under_the_card_starts_below_the_card(self):
        for style in ShotStyle.ALL:
            for emphasis in (Emphasis.FACE, Emphasis.SCREEN, Emphasis.BOTH):
                plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 6000, emphasis, style)], SRC_W, SRC_H), 10_000)
                shot = plan.shots[0]
                assert shot.card_safe
                layout = style_layout(shot, SRC_W, SRC_H, OUT_W, OUT_H)
                for panel in layout.panels:
                    assert panel.dest[1] >= CARD_CLEAR_Y - 2, (style, emphasis, panel.kind, panel.dest)
                    assert panel.dest[1] + panel.dest[3] <= FACE_SAFE_BOTTOM_Y + 2
                assert style_footage_span(shot, OUT_H)[0] >= CARD_CLEAR_Y

    def test_a_stack_under_the_card_becomes_an_inset_in_the_lower_band(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 6000, Emphasis.BOTH, ShotStyle.STACK)], SRC_W, SRC_H), 10_000)
        shot = plan.shots[0]
        assert shot.shot_style == ShotStyle.INSET
        record = shot_footage(shot, SRC_W, SRC_H, OUT_W, OUT_H)
        assert record["footage_top"] == CARD_CLEAR_Y and record["shot_style"] == "inset" and record["inset"] is not None
        assert record["panels"][0][1] == CARD_CLEAR_Y
        assert footage_top(shot, SRC_W, SRC_H, OUT_W, OUT_H) == CARD_CLEAR_Y

    def test_the_inset_is_smaller_in_the_band_and_stays_inside_it(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 6000, Emphasis.BOTH, ShotStyle.INSET)], SRC_W, SRC_H), 10_000)
        x, y, w, h = shot_footage(plan.shots[0], SRC_W, SRC_H, OUT_W, OUT_H)["inset"]
        assert y >= CARD_CLEAR_Y and y + h <= FACE_SAFE_BOTTOM_Y and h < 420

    def test_a_shot_that_runs_past_the_card_is_split_where_the_card_ends(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 20_000)], SRC_W, SRC_H), 9000)
        assert [(s.start_ms, s.end_ms, s.card_safe, s.shot_style) for s in plan.shots] == [
            (0, 9000, True, ShotStyle.INSET), (9000, 20_000, False, ShotStyle.STACK)]
        assert footage_top(plan.shots[1], SRC_W, SRC_H, OUT_W, OUT_H) == 300

    def test_a_shot_after_the_card_is_untouched(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(9000, 15_000)], SRC_W, SRC_H), 9000)
        assert plan.shots[0].card_safe is False and plan.shots[0].shot_style == ShotStyle.STACK

    def test_a_sliver_of_overlap_does_not_make_a_sliver_shot(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 9500)], SRC_W, SRC_H), 9000)
        assert len(plan.shots) == 1 and plan.shots[0].card_safe

    def test_a_shot_that_starts_just_before_the_card_ends_stays_below_it_whole(self):
        # The card is up until 7.45 s and the next framing starts at 7.2 s; it was left on the footage.
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(7200, 12_700)], SRC_W, SRC_H), 7850)
        assert [(s.start_ms, s.end_ms, s.card_safe) for s in plan.shots] == [(7200, 12_700, True)]

    def test_a_shot_that_starts_inside_the_margin_starts_where_the_card_ends_and_never_meets_the_card(self):
        # The card ends at 7.45 s, the span asked is 7.85 s, the framing starts at 7.4 s. Kept
        # below the card it held the band for 5 s after the card had gone. Composed as a shot after the
        # card from 7.4 s, it met the still-visible card (a face filling the frame from y 0 has its eyes at y 300-630).
        # Its first moments go to the shot before it when that is the same footage, else to a short piece below the card.
        alone = apply_card_safe(ClipLayoutPlan([screen_cam(7400, 12_700)], SRC_W, SRC_H), 7850)
        assert [(s.start_ms, s.end_ms, s.card_safe) for s in alone.shots] == [(7400, 7850, True), (7850, 12_700, False)]
        assert alone.shots[0].shot_style == ShotStyle.INSET and alone.shots[1].shot_style == ShotStyle.STACK
        pair = apply_card_safe(ClipLayoutPlan([screen_cam(0, 7400, Emphasis.SCREEN, ShotStyle.INSET),
                                               screen_cam(7400, 12_700, Emphasis.FACE, ShotStyle.CUT_CAMERA)], SRC_W, SRC_H), 7850)
        assert [(s.start_ms, s.end_ms, s.card_safe, s.shot_style) for s in pair.shots] == [
            (0, 7850, True, ShotStyle.INSET), (7850, 12_700, False, ShotStyle.CUT_CAMERA)]

    def test_no_shot_that_starts_before_the_card_ends_is_composed_as_after_the_card(self):
        # Whatever the start, the time before the boundary is under the card.
        for boundary in (7850, 9500, 10_000):
            for start in range(boundary - 2000, boundary, 50):
                plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, start, Emphasis.SCREEN, ShotStyle.INSET),
                                                       screen_cam(start, start + 6000, Emphasis.FACE, ShotStyle.CUT_CAMERA)],
                                                      SRC_W, SRC_H), boundary)
                shots = plan.shots
                assert all(s.card_safe for s in shots if s.start_ms < boundary), (boundary, start)
                assert all(a.end_ms == b.start_ms for a, b in zip(shots, shots[1:])) and shots[-1].end_ms == start + 6000

    def test_cuts_are_already_below_the_card_and_unstyled_shots_are_left_alone(self):
        cut = apply_card_safe(ClipLayoutPlan([screen_cam(0, 6000, Emphasis.FACE, ShotStyle.CUT_CAMERA)], SRC_W, SRC_H), 9000).shots[0]
        assert cut.shot_style == ShotStyle.CUT_CAMERA and style_footage_span(cut, OUT_H)[0] == 640
        head = ShotLayout(0, 6000, LayoutType.TALKING_HEAD, people=[Box(0.4, 0.2, 0.1, 0.2)])
        assert apply_card_safe(ClipLayoutPlan([head], SRC_W, SRC_H), 9000).shots[0].card_safe is False

    def test_the_card_boundary_follows_pacing(self):
        # Pacing cut 2 s out of the first 5 s, so 10 s of the finished clip is 12 s of the window.
        time_map = TimeMap([(0, 1000), (3000, 20_000)], 20_000)
        assert time_map.to_window(500) == 500 and time_map.to_window(1000) == 3000
        assert time_map.to_window(10_000) == 12_000 and time_map.to_window(99_000) == 20_000
        assert TimeMap([], 5000).to_window(100) == 5000


# ------------------------------------------------------------------
# 7. The moves
# ------------------------------------------------------------------


def moving_shot(style, emphasis, **kwargs) -> ShotLayout:
    return screen_cam(0, 5000, emphasis, style, moving=True, **kwargs)


def panel_of(shot, kind):
    return next(p for p in style_layout(shot, SRC_W, SRC_H, OUT_W, OUT_H).panels if p.kind == kind and not p.inset)


class TestMoves:
    def test_a_shot_that_is_not_directed_never_moves(self):
        for style in ShotStyle.ALL:
            assert all(p.move is None for p in style_layout(screen_cam(0, 5000, Emphasis.SCREEN, style), SRC_W, SRC_H, OUT_W, OUT_H).panels)

    def test_a_directed_cut_pushes_in_gently(self):
        for style, emphasis, kind in ((ShotStyle.CUT_CAMERA, Emphasis.FACE, "cam"), (ShotStyle.CUT_SCREEN, Emphasis.SCREEN, "screen")):
            panel = panel_of(moving_shot(style, emphasis), kind)
            move = panel.move
            assert move is not None and move.start == panel.crop
            assert 0.9 <= move.end[0] / move.start[0] < 1.0          # a gentle push: a few percent tighter
            assert move.mid == move.end and move.ramp_ms == 0         # one leg over the whole shot

    def test_the_second_framing_of_a_hold_is_a_tight_punch_in_and_the_third_a_pull_out(self):
        base = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN), "screen")
        punch = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, part=1), "screen").move
        pull = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, part=2), "screen").move
        assert punch.start[0] < 0.9 * base.crop[0] and punch.end[0] < punch.start[0]
        assert pull.start[0] < base.crop[0] and pull.end == base.crop

    def test_a_move_never_leaves_the_framing_it_started_inside_and_never_exceeds_the_upscale_cap(self):
        for part in range(4):
            for style, emphasis, kind in ((ShotStyle.CUT_CAMERA, Emphasis.FACE, "cam"), (ShotStyle.CUT_SCREEN, Emphasis.SCREEN, "screen")):
                panel = panel_of(moving_shot(style, emphasis, part=part), kind)
                if panel.move is None:
                    continue
                for crop in (panel.move.start, panel.move.mid, panel.move.end):
                    w, h, x, y = crop
                    assert 0 <= x and 0 <= y and x + w <= SRC_W and y + h <= SRC_H
                    assert panel.slot[2] / w <= MAX_UPSCALE * 1.01   # even() rounds a crop down by a pixel

    def test_the_face_keeps_its_place_while_the_camera_tightens(self):
        panel = panel_of(moving_shot(ShotStyle.CUT_CAMERA, Emphasis.FACE, part=1), "cam")
        w, h, x, y = panel.move.end
        fx, fy = FACE.cx * SRC_W, FACE.cy * SRC_H
        assert x < fx < x + w and y < fy < y + h

    def test_a_look_at_box_moves_the_screen_onto_the_thing_and_ramps_in(self):
        box = Box(0.2, 0.5, 0.12, 0.15)  # x .2-.32, y .5-.65 of the frame: mid-left of the screen
        panel = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box, look_at="the card"), "screen")
        move = panel.move
        assert move.start == panel.crop and move.ramp_ms == 900 and move.end[0] <= move.mid[0]
        w, h, x, y = move.mid
        assert x <= box.x * SRC_W and x + w >= (box.x + box.w) * SRC_W and y <= box.y * SRC_H and y + h >= (box.y + box.h) * SRC_H
        assert panel.slot[2] / w <= FOCUS_MAX_UPSCALE + 0.02
        assert w / h == pytest.approx(panel.slot[2] / panel.slot[3], rel=0.03)
        assert (x + w / 2) == pytest.approx(box.cx * SRC_W, abs=w * 0.35 + 4)

    def test_a_later_framing_of_a_focus_beat_starts_on_the_thing(self):
        box = Box(0.2, 0.5, 0.12, 0.15)
        first = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box), "screen").move
        later = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box, part=1), "screen").move
        assert later.start == first.mid

    def test_a_box_on_the_webcam_or_off_the_screen_is_ignored_and_the_shot_pushes_calmly(self):
        on_cam = Box(CAM.x + 0.01, CAM.y + 0.01, CAM.w * 0.6, CAM.h * 0.6)
        for box in (on_cam, Box(0.2, 0.5, 0.1, 0.1)):
            shot = moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box)
            if box is on_cam:
                move = panel_of(shot, "screen").move
                assert move is not None and move.ramp_ms == 0   # the calm push, not a focus move
        off = replace(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=Box(0.2, 0.5, 0.1, 0.1)), screen_box=Box(0.6, 0.0, 0.4, 1.0))
        assert panel_of(off, "screen").move.ramp_ms == 0

    def test_a_focus_crop_stays_off_the_webcam(self):
        box = Box(0.62, 0.20, 0.08, 0.1)   # just left of the webcam's left edge (x .7375)
        panel = panel_of(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box), "screen")
        for crop in (panel.move.mid, panel.move.end):
            w, h, x, y = crop
            overlaps = x < (CAM.x + CAM.w) * SRC_W and x + w > CAM.x * SRC_W and y < (CAM.y + CAM.h) * SRC_H and y + h > CAM.y * SRC_H
            assert not overlaps, crop

    def test_a_stack_moves_both_pictures_and_an_inset_moves_its_screen_while_the_inset_stays_still(self):
        screen, camera = style_layout(moving_shot(ShotStyle.INSET, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H).panels
        assert screen.move is not None and camera.move is None and camera.inset
        screen, camera = style_layout(moving_shot(ShotStyle.STACK, Emphasis.BOTH), SRC_W, SRC_H, OUT_W, OUT_H).panels
        assert screen.move is not None and camera.move is not None

    def test_a_tiny_webcam_shown_letterboxed_does_not_move(self):
        small = replace(moving_shot(ShotStyle.CUT_CAMERA, Emphasis.FACE), cam_box=Box(0.9, 0.0, 0.05, 0.05), cam_face=Box(0.92, 0.01, 0.02, 0.03))
        panel = panel_of(small, "cam")
        assert panel.fit is not None and panel.move is None

    def test_the_summary_names_the_target_and_the_card_band(self):
        shot = replace(moving_shot(ShotStyle.INSET, Emphasis.SCREEN, look_at="the card", look_box=Box(0.2, 0.5, 0.12, 0.15)), card_safe=True)
        summary = shot.summary()
        assert summary["look_at"] == "the card" and summary["look_box"] == [0.2, 0.5, 0.12, 0.15] and summary["card_safe"] is True
        assert "look_at" not in screen_cam().summary() and "card_safe" not in screen_cam().summary()


class TestGraph:
    def test_a_moving_shot_reads_its_own_clock_and_a_still_one_is_unchanged(self):
        still = shot_chain(0, screen_cam(0, 5000, Emphasis.SCREEN, ShotStyle.CUT_SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        moving = shot_chain(0, moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        assert "eval=frame" not in still and "setpts" not in still.split("[v0]")[0].split("split")[0]
        assert moving.startswith("[t0]setpts=PTS-STARTPTS,split=") and "eval=frame" in moving and "exact=1" in moving
        assert moving.endswith("[v0]")

    def test_pieces_of_one_shot_carry_one_continuous_move(self):
        plan = ClipLayoutPlan([moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN)], SRC_W, SRC_H)
        graph = build_layout_graph(plan, OUT_W, OUT_H, keeps=[(0, 1500), (2000, 5000)])
        assert "(t+0.000)" in graph and "(t+1.500)" in graph     # the second piece resumes where the first ended

    def test_the_clock_of_a_shot_is_the_time_it_plays_not_the_window_time(self):
        plan = ClipLayoutPlan([screen_cam(0, 3000, Emphasis.FACE, ShotStyle.CUT_CAMERA), moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN)], SRC_W, SRC_H)
        plan.shots[1].start_ms, plan.shots[1].end_ms = 3000, 8000
        graph = build_layout_graph(plan, OUT_W, OUT_H, keeps=[(0, 8000)])
        assert "(t+0.000)" in graph and "/5.000" in graph        # total played 5 s, from 0

    def test_a_card_safe_shot_without_a_move_builds_the_old_chain_shape(self):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 6000, Emphasis.BOTH, ShotStyle.STACK)], SRC_W, SRC_H), 9000)
        chain = shot_chain(0, plan.shots[0], SRC_W, SRC_H, OUT_W, OUT_H)
        assert "eval=frame" not in chain and "0x1C1C1E" not in chain  # no moves, and an inset has no seam


# ------------------------------------------------------------------
# 8. Real FFmpeg renders (pixels)
# ------------------------------------------------------------------


def ffmpeg_binaries():
    found = []
    for candidate in (ENGINE_FFMPEG, os.environ.get("TEST_FFMPEG"), shutil.which("ffmpeg")):
        if candidate and os.path.isfile(candidate) and candidate not in found:
            found.append(candidate)
    return found


BG, CAM_FILL, FACE_FILL, TARGET = (96, 140, 210), (205, 60, 60), (250, 250, 250), (20, 220, 60)
TARGET_BOX_PX = (800, 470, 200, 120)   # x, y, w, h of the green card on the stand-in screen (inside the base crop)


def stand_in_frame(path):
    """1920x1080: a blue 'screen' with a green card, a red camera panel top-right with a white head."""
    image = Image.new("RGB", (SRC_W, SRC_H), BG)
    image.paste(TARGET, (TARGET_BOX_PX[0], TARGET_BOX_PX[1], TARGET_BOX_PX[0] + TARGET_BOX_PX[2], TARGET_BOX_PX[1] + TARGET_BOX_PX[3]))
    image.paste(CAM_FILL, (1290, 6, 1290 + 620, 6 + 360))
    image.paste(FACE_FILL, (1500, 50, 1680, 260))
    image.save(path)


def render_frames(binary, source_png, plan, tmp_path, times, keeps=None, seconds=6):
    graph = build_layout_graph(plan, OUT_W, OUT_H, keeps)
    images = []
    for t in times:
        out = str(tmp_path / f"f{t}.png")
        result = subprocess.run(
            [binary, "-hide_banner", "-v", "error", "-y", "-framerate", "30", "-loop", "1", "-t", str(seconds), "-i", source_png,
             "-filter_complex", graph, "-map", "[base]", "-ss", str(t), "-frames:v", "1", out],
            capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr[-1500:]
        images.append(Image.open(out).convert("RGB"))
    return images


def bbox_of(image, color, tol=40, region=None):
    """Bounding box (x0, y0, x1, y1) of the pixels close to `color`, or None."""
    x0, y0, x1, y1 = region or (0, 0, image.width, image.height)
    pixels = image.load()
    hits = [(x, y) for y in range(y0, y1, 2) for x in range(x0, x1, 2)
            if all(abs(a - b) <= tol for a, b in zip(pixels[x, y], color))]
    if not hits:
        return None
    xs, ys = [p[0] for p in hits], [p[1] for p in hits]
    return min(xs), min(ys), max(xs), max(ys)


@pytest.mark.skipif(not ffmpeg_binaries(), reason="no FFmpeg available")
@pytest.mark.parametrize("binary", ffmpeg_binaries() or [None])
class TestRealRenders:
    @pytest.fixture
    def source(self, tmp_path):
        path = str(tmp_path / "source.png")
        stand_in_frame(path)
        return path

    def test_a_focus_move_zooms_onto_the_card_and_holds_it_near_the_middle(self, binary, source, tmp_path):
        box = Box(TARGET_BOX_PX[0] / SRC_W, TARGET_BOX_PX[1] / SRC_H, TARGET_BOX_PX[2] / SRC_W, TARGET_BOX_PX[3] / SRC_H)
        shot = replace(moving_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, look_box=box), end_ms=4000)
        first, last = render_frames(binary, source, ClipLayoutPlan([shot], SRC_W, SRC_H), tmp_path, [0.05, 3.8], seconds=4)
        region = (0, 640, OUT_W, 1320)
        a, b = bbox_of(first, TARGET, region=region), bbox_of(last, TARGET, region=region)
        assert a is not None and b is not None
        width_a, width_b = a[2] - a[0], b[2] - b[0]
        assert width_b > 1.2 * width_a, (a, b)                     # the card is much bigger on screen at the end
        centre = (b[0] + b[2]) / 2
        assert abs(centre - OUT_W / 2) < 0.2 * OUT_W, b             # and near the middle of the band

    def test_a_calm_push_makes_the_face_a_little_bigger_over_the_shot(self, binary, source, tmp_path):
        shot = replace(moving_shot(ShotStyle.CUT_CAMERA, Emphasis.FACE), end_ms=4000)
        first, last = render_frames(binary, source, ClipLayoutPlan([shot], SRC_W, SRC_H), tmp_path, [0.05, 3.9], seconds=4)
        region = (0, 640, OUT_W, 1320)
        a, b = bbox_of(first, FACE_FILL, region=region), bbox_of(last, FACE_FILL, region=region)
        assert a is not None and b is not None
        assert 1.03 < (b[2] - b[0]) / (a[2] - a[0]) < 1.14, (a, b)

    def test_the_move_is_smooth_the_size_grows_every_step_and_never_jumps_back(self, binary, source, tmp_path):
        shot = replace(moving_shot(ShotStyle.CUT_CAMERA, Emphasis.FACE, part=1), end_ms=4000)
        times = [0.1 * i for i in range(1, 38, 4)]
        frames = render_frames(binary, source, ClipLayoutPlan([shot], SRC_W, SRC_H), tmp_path, times, seconds=4)
        widths = [(lambda b: b[2] - b[0])(bbox_of(f, FACE_FILL, region=(0, 640, OUT_W, 1320))) for f in frames]
        assert all(b >= a - 2 for a, b in zip(widths, widths[1:])), widths    # a punch-in only grows (pixel noise aside)
        assert widths[-1] > widths[0] * 1.05, widths

    def test_a_card_safe_stack_leaves_the_card_rows_clear_of_footage(self, binary, source, tmp_path):
        plan = apply_card_safe(ClipLayoutPlan([screen_cam(0, 4000, Emphasis.BOTH, ShotStyle.STACK)], SRC_W, SRC_H), 9000)
        image, = render_frames(binary, source, plan, tmp_path, [1.0], seconds=4)
        for y in (310, 420, 520, 620):
            assert bbox_of(image, BG, tol=18, region=(0, y, OUT_W, y + 4)) is None, y      # no screen under the card
        assert bbox_of(image, BG, tol=18, region=(0, 650, OUT_W, 700)) is not None          # the screen starts below it

    def test_awkward_focus_boxes_never_make_a_graph_ffmpeg_refuses(self, binary, source, tmp_path):
        """A thin text line, a box at the screen's edge or a big box gives a crop of another shape
        than the panel; the graph used to scale to less than the canvas and FFmpeg refused it, so the render fell back
        to a letterbox (found on a real re-cut, not by the stand-in boxes above)."""
        boxes = [(0.10, 0.30, 0.35, 0.04), (0.05, 0.50, 0.50, 0.06), (0.20, 0.20, 0.20, 0.10), (0.30, 0.35, 0.12, 0.12),
                 (0.02, 0.80, 0.25, 0.10), (0.10, 0.10, 0.40, 0.40)]
        for (x, y, w, h), style, part in [(b, s, p) for b in boxes for s in (ShotStyle.CUT_SCREEN, ShotStyle.INSET, ShotStyle.STACK) for p in (0, 1)]:
            shot = replace(moving_shot(style, Emphasis.SCREEN, look_box=Box(x, y, w, h), part=part), end_ms=2000)
            frames = render_frames(binary, source, ClipLayoutPlan([shot], SRC_W, SRC_H), tmp_path, [0.05], seconds=1)
            assert frames[0].size == (OUT_W, OUT_H), (x, y, w, h, style, part)

    def test_a_move_continues_across_the_pieces_pacing_cuts_a_shot_into(self, binary, source, tmp_path):
        shot = replace(moving_shot(ShotStyle.CUT_CAMERA, Emphasis.FACE), end_ms=4000)
        plan = ClipLayoutPlan([shot], SRC_W, SRC_H)
        # Frames at output 0.9 s (end of piece one) and 1.1 s (start of piece two) differ by one frame's push only.
        frames = render_frames(binary, source, plan, tmp_path, [0.9, 1.1], keeps=[(0, 1000), (2000, 4000)], seconds=4)
        a, b = (bbox_of(f, FACE_FILL, region=(0, 640, OUT_W, 1320)) for f in frames)
        assert abs((a[2] - a[0]) - (b[2] - b[0])) < 0.03 * (a[2] - a[0]) + 4, (a, b)


# ------------------------------------------------------------------
# 9. The director call and the render service
# ------------------------------------------------------------------


class TestDirectorPrompt:
    def test_the_prompt_carries_the_brief_the_clock_the_joins_and_the_words(self):
        words = speak("look at this page", 0) + speak("and honestly that was funny", 3000)
        text = build_prompt(12_000, words, [(8000, 9500)], [5000], "laughter", [1000, 6000])
        assert EDITING_BRIEF in text and "12.0 seconds" in text and "jumps at 5.0" in text and "8.0-9.5" in text
        assert "laughter" in text and "image 1 at 1.0; image 2 at 6.0" in text and "[3.0]" in text

    def test_the_brief_says_what_the_clipper_must_do(self):
        for phrase in ("face", "screen", "never stays on one view longer than 6 seconds", "look_at", "title card"):
            assert phrase in EDITING_BRIEF

    def test_frames_are_an_even_grid_of_four_to_ten(self):
        assert len(frame_times_ms(5000)) == 4 and len(frame_times_ms(30_000)) == 9 and len(frame_times_ms(90_000)) == 10
        assert frame_times_ms(0) == []
        times = frame_times_ms(20_000)
        assert times == sorted(times) and 0 < times[0] and times[-1] < 20_000

    def test_words_get_a_marker_per_run_and_after_a_pause(self):
        text = timed_words(speak("one two three four five six seven eight nine ten", 0) + speak("after a pause", 9000))
        assert text.splitlines()[0].startswith("[0.0] one") and text.splitlines()[-1].startswith("[9.0] after")
        assert len(text.splitlines()) == 3

    def test_words_in_a_jump_cut_are_gone_and_events_follow_the_clock(self):
        clock = KeptClock(30_000, [(5000, 9000)])
        window = [SimpleNamespace(start_ms=4000, end_ms=4500, text="a"), SimpleNamespace(start_ms=6000, end_ms=6500, text="gone"),
                  SimpleNamespace(start_ms=10_000, end_ms=10_500, text="b")]
        assert kept_words(window, clock, 30_000) == [(4000, 4500, "a"), (6000, 6500, "b")]
        assert kept_events([(10_000, 12_000), (6000, 8000)], clock) == [(6000, 8000)]


def settings(cli=True):
    return SimpleNamespace(uses_cli_backend=cli, layout_vision_model="m", layout_vision_reasoning_effort="max")


def fake_frames(monkeypatch, times_ok=True):
    async def grab(video_path, window_start_ms, clock, kept_times):
        return [(t, b"\xff\xd8" + b"0" * 2000) for t in kept_times] if times_ok else []
    monkeypatch.setattr(director_module, "grab_frames", grab)


def fake_call(monkeypatch, answer, record=None):
    async def call(settings_, payload, vision=False):
        if record is not None:
            record.append((payload, vision))
        if isinstance(answer, BaseException):
            raise answer
        return {"choices": [{"message": {"content": answer if isinstance(answer, str) else json.dumps(answer)}, "finish_reason": "stop"}]}, {}
    monkeypatch.setattr(director_module, "cli_chat_completion", call)


class TestDirectClip:
    def clock(self):
        return KeptClock(20_000, [])

    def run(self, **kwargs):
        return asyncio.run(direct_clip(settings(), "src.mp4", 0, self.clock(), speak("look at this"), [], **kwargs))

    def test_it_asks_once_on_the_vision_route_at_the_layout_effort_with_the_frames_attached(self, monkeypatch):
        fake_frames(monkeypatch)
        record = []
        fake_call(monkeypatch, {"beats": [beat(0, 6, "face"), beat(6, 13, "screen", {"what": "x", "frame": 2, "box": [100, 100, 300, 300]}),
                                          beat(13, 20, "face")]}, record)
        got = self.run(moment_kind="laughter")
        assert [(d.on, d.start_ms, d.end_ms) for d in got] == [("face", 0, 6000), ("screen", 6000, 13_000), ("face", 13_000, 20_000)]
        assert len(record) == 1 and record[0][1] is True
        payload = record[0][0]
        assert payload["reasoning"]["effort"] == "max" and payload["max_tokens"] == director_module.DIRECTOR_MAX_TOKENS
        parts = payload["messages"][1]["content"]
        assert sum(1 for p in parts if p["type"] == "image_url") == len(frame_times_ms(20_000))
        assert "laughter" in parts[0]["text"]
        assert payload["response_format"]["json_schema"]["schema"] == DIRECTOR_SCHEMA

    def test_a_failed_call_a_bad_answer_or_no_frames_gives_none_and_never_raises(self, monkeypatch):
        fake_frames(monkeypatch)
        for answer in (RuntimeError("boom"), "not json", {"beats": []}, {"beats": "x"}, {"nope": 1}, [1, 2]):
            fake_call(monkeypatch, answer)
            assert self.run() is None
        fake_frames(monkeypatch, times_ok=False)
        fake_call(monkeypatch, {"beats": [beat(0, 20, "face")]})
        assert self.run() is None

    def test_it_is_off_without_the_cli_backend_and_when_cancelled_it_stops(self, monkeypatch):
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 20, "face")]})
        assert asyncio.run(direct_clip(settings(cli=False), "src.mp4", 0, self.clock(), [], [])) is None
        fake_call(monkeypatch, asyncio.CancelledError())
        with pytest.raises(asyncio.CancelledError):
            self.run()


def service(monkeypatch, plan, direction=None):
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    svc = RenderingService()

    async def dims(_path):
        return SRC_W, SRC_H

    async def plan_layout(request, src_w, src_h, window_start_ms, window_ms):
        return plan

    rendered = []

    async def render_edit(request, step_plan, *args):
        rendered.append(step_plan)
        with open(request.output_path, "wb") as f:
            f.write(b"\0" * 64)

    async def fake_direct(clip_request, window_start_ms, clock_ms=None):
        return direction

    monkeypatch.setattr(svc, "_get_video_dimensions", dims)
    monkeypatch.setattr(svc, "_plan_layout", plan_layout)
    monkeypatch.setattr(svc, "_render_edit", render_edit)
    return svc, rendered


def request(tmp_path, **kwargs):
    return RenderRequest(
        video_path="src.mp4", output_path=str(tmp_path / "clip.mp4"), start_time_ms=20_000, end_time_ms=40_000,
        source_width=SRC_W, source_height=SRC_H, pacing="natural", apply_padding=False, shot_styles=True, **kwargs)


def segments(text_start=20_000):
    words = [TranscriptWord(w, s + text_start, e + text_start) for s, e, w in speak("look at this page it says something odd and honestly that is funny " * 2, 0, 400, 100)]
    return [TranscriptSegment(words[0].start_time_ms, words[-1].end_time_ms, " ".join(w.word for w in words), words=words)]


class TestRenderingService:
    def test_a_directed_render_uses_the_directors_beats_enforces_the_rhythm_and_reports_them(self, monkeypatch, tmp_path):
        fake_frames(monkeypatch)
        answer = {"beats": [beat(0, 9, "face"), beat(9, 12, "screen", {"what": "the card", "frame": 3, "box": [300, 250, 500, 450]}), beat(12, 20, "face")]}
        fake_call(monkeypatch, answer)
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, transcript_segments=segments())))
        shots = rendered[0].shots
        assert result.direction["source"] == "director"
        assert all(s.end_ms - s.start_ms <= MAX_HOLD_MS + 1 for s in shots)       # the 9 s face beat was re-framed
        assert [s.part for s in shots][:2] == [0, 1] and all(s.moving for s in shots)
        assert any(s.look_at == "the card" and s.look_box is not None for s in shots)
        assert shots[0].shot_style == ShotStyle.CUT_CAMERA
        assert result.direction["beats"][0]["on"] == "face"

    def test_without_an_answer_the_planner_labels_then_the_words_stand_in(self, monkeypatch, tmp_path):
        fake_frames(monkeypatch)
        fake_call(monkeypatch, RuntimeError("down"))
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        beats = [(20_000, 24_000, "face"), (24_000, 29_000, "screen"), (29_000, 33_000, "face"), (33_000, 40_000, "screen")]
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, focus_beats_ms=beats, transcript_segments=segments())))
        assert result.direction["source"] == "planner" and len(rendered[0].shots) >= 4
        # A flat planner answer (everything "both") is no edit either: the words decide.
        plan2 = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc2, rendered2 = service(monkeypatch, plan2)
        svc2.settings = settings()
        result2 = asyncio.run(svc2.render_clip(request(tmp_path, director=True, focus_beats_ms=[(20_000, 40_000, "both")], transcript_segments=segments())))
        assert result2.direction["source"] == "words" and len(rendered2[0].shots) >= 3

    def test_a_move_ffmpeg_refuses_costs_the_move_not_the_edit(self, monkeypatch, tmp_path):
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 6, "face"), beat(6, 13, "screen", {"what": "x", "frame": 2, "box": [200, 100, 500, 400]}),
                                          beat(13, 20, "face")]})
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        attempts = []

        async def refuse_moves(request_, step_plan, *args):
            attempts.append([shot.moving for shot in step_plan.shots])
            if any(shot.moving for shot in step_plan.shots):
                raise rendering_module.RenderingError("FFmpeg failed: Invalid too big or non positive size")
            with open(request_.output_path, "wb") as f:
                f.write(b"\0" * 64)

        monkeypatch.setattr(svc, "_render_edit", refuse_moves)
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, transcript_segments=segments())))
        assert result.render_fallback == rendering_module.NO_MOVES_FALLBACK
        assert len(attempts) == 2 and any(attempts[0]) and not any(attempts[1])
        assert result.direction["source"] == "director", "the edit is kept, only its moves are dropped"
        assert [s["shot_style"] for s in result.footage_shots][:1] == ["cut_camera"]

    def test_if_even_the_still_edit_fails_the_letterbox_still_takes_over(self, monkeypatch, tmp_path):
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 6, "face"), beat(6, 13, "screen"), beat(13, 20, "face")]})
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, _ = service(monkeypatch, plan)
        svc.settings = settings()
        steps = []

        async def fail_until_letterbox(request_, step_plan, *args):
            steps.append(step_plan.is_letterbox_only)
            if not step_plan.is_letterbox_only:
                raise rendering_module.RenderingError("FFmpeg failed: x")
            with open(request_.output_path, "wb") as f:
                f.write(b"\0" * 64)

        monkeypatch.setattr(svc, "_render_edit", fail_until_letterbox)
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, transcript_segments=segments())))
        assert result.render_fallback == "letterbox" and steps == [False, False, True] and result.direction == {}

    def test_the_card_boundary_follows_the_finished_clip_across_a_jump_cut(self, monkeypatch, tmp_path):
        """Directions are on the clock with the jump taken out, the card on the finished clip's; a shot is
        under the card exactly while the finished clip is within card_safe_seconds."""
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 5, "face"), beat(5, 7.2, "screen", {"what": "x", "frame": 2, "box": [200, 100, 500, 400]}),
                                          beat(7.2, 11, "screen", {"what": "y", "frame": 3, "box": [300, 300, 500, 600]}), beat(11, 14, "face")]})
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        # Window 20 s with 6 s to 12 s jumped: kept clock 14 s. The finished clip's 7.85 s is window 13.85 s.
        result = asyncio.run(svc.render_clip(request(
            tmp_path, director=True, card_safe_seconds=7.85, skip_ranges_ms=[(26_000, 32_000)], transcript_segments=segments())))
        shots = rendered[0].shots
        boundary = 13_850
        for shot in shots:
            assert shot.card_safe == (shot.start_ms < boundary), (shot.start_ms, shot.end_ms, shot.card_safe)
        assert any(s.card_safe for s in shots) and any(not s.card_safe for s in shots)
        for s, shot in zip(result.footage_shots, shots):
            if not shot.card_safe:
                continue
            if s["shot_style"] == ShotStyle.CUT_CAMERA:
                # The camera fills the frame and starts low enough that the face (all but its forehead) clears the card;
                # a face no start clears keeps the band below the card. No escape: a face filling the frame
                # from y 0 has the card across its eyes.
                assert s["faces"], s
                for face in s["faces"]:
                    assert face[1] + 0.25 * (face[3] - face[1]) >= 640 - 2, s
                    assert face[3] <= FACE_SAFE_BOTTOM_Y + 2, s
            else:
                assert s["footage_top"] == 640, s

    def test_an_all_face_director_answer_is_the_edit_that_renders(self, monkeypatch, tmp_path):
        # A monologue to camera. Three face beats join into one, and the flat check used to throw
        # that away for the words-only edit, which cut to the desktop on "look", "this" and "says".
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 7, "face"), beat(7, 14, "face"), beat(14, 20, "face")]})
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, transcript_segments=segments())))
        assert result.direction["source"] == "director"
        assert {b["on"] for b in result.direction["beats"]} == {"face"}
        shots = rendered[0].shots
        assert all(s.shot_style == ShotStyle.CUT_CAMERA and s.moving for s in shots)
        assert len({s.part for s in shots}) >= 3          # the rhythm re-frames the 20 s hold: it still moves

    @pytest.mark.parametrize("shot", [
        ShotLayout(0, 20_000, LayoutType.SCREEN, screen_box=Box(0, 0, 1, 1)),
        ShotLayout(0, 20_000, LayoutType.TALKING_HEAD, people=[Box(0.4, 0.2, 0.2, 0.4)]),
        ShotLayout(0, 20_000, LayoutType.TWO_SHOT, people=[Box(0.1, 0.2, 0.2, 0.4), Box(0.6, 0.2, 0.2, 0.4)]),
        ShotLayout(0, 20_000, LayoutType.SCREEN_CAM, screen_box=Box(0, 0, 1, 1), cam_box=None),
    ], ids=["screen", "talking_head", "two_shot", "screen_cam_without_a_webcam_box"])
    def test_a_clip_without_a_webcam_box_makes_no_director_call_and_reports_no_edit(self, monkeypatch, tmp_path, shot):
        # The director only edits screen + webcam shots; it used to spend a 5-15 min max-effort call on
        # such a clip and report beats that never rendered.
        fake_frames(monkeypatch)
        record = []
        fake_call(monkeypatch, {"beats": [beat(0, 10, "face"), beat(10, 20, "screen")]}, record)
        svc, rendered = service(monkeypatch, ClipLayoutPlan([shot], SRC_W, SRC_H))
        svc.settings = settings()
        result = asyncio.run(svc.render_clip(request(tmp_path, director=True, transcript_segments=segments())))
        assert record == [] and result.direction == {}
        assert rendered and not any(s.moving or s.fill_frame or s.card_safe for s in rendered[0].shots)

    def test_the_director_is_off_by_default_and_nothing_moves(self, monkeypatch, tmp_path):
        calls = []

        async def boom(*args, **kwargs):
            calls.append(args)
            raise AssertionError("the director must not run unless asked")

        monkeypatch.setattr(director_module, "cli_chat_completion", boom)
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        result = asyncio.run(svc.render_clip(request(tmp_path, focus_beats_ms=[(20_000, 30_000, "face"), (30_000, 40_000, "screen")])))
        assert calls == [] and result.direction == {} and not any(s.moving for s in rendered[0].shots)

    def test_jump_cuts_become_changes_of_framing(self, monkeypatch, tmp_path):
        fake_frames(monkeypatch)
        fake_call(monkeypatch, {"beats": [beat(0, 16, "screen")]})
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        svc.settings = settings()
        asyncio.run(svc.render_clip(request(tmp_path, director=True, skip_ranges_ms=[(26_000, 30_000)], transcript_segments=segments())))
        shots = rendered[0].shots
        assert any(s.start_ms == 10_000 for s in shots) and any(s.end_ms == 10_000 for s in shots)   # a shot edge at the join
        assert len({s.part for s in shots}) >= 2

    def test_the_card_is_kept_clear_for_the_asked_seconds_of_the_finished_clip(self, monkeypatch, tmp_path):
        plan = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc, rendered = service(monkeypatch, plan)
        result = asyncio.run(svc.render_clip(request(tmp_path, card_safe_seconds=10.0)))
        shots = rendered[0].shots
        assert [(s.start_ms, s.end_ms, s.card_safe) for s in shots] == [(0, 10_000, True), (10_000, 20_000, False)]
        assert [s["footage_top"] for s in result.footage_shots] == [640, 300]
        # Off by default.
        plan2 = ClipLayoutPlan([screen_cam(0, 20_000, None, None)], SRC_W, SRC_H)
        svc2, rendered2 = service(monkeypatch, plan2)
        asyncio.run(svc2.render_clip(request(tmp_path)))
        assert not any(s.card_safe for s in rendered2[0].shots)
