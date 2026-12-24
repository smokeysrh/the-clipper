"""
Shot styles for screen + webcam footage.

CUT (camera or screen), STACK and INSET are chosen per moment from the planner's labels;
the screen zoom floor became a minimum source width; faces stay above y=1330 and captions
at y=1380. Ends with real FFmpeg renders of every style (pixels checked) and the proof
that the chooser adds no model call.
"""

import asyncio
import json
import math
import os
import shutil
import subprocess
from dataclasses import replace
from types import SimpleNamespace
from typing import Optional

import pytest
from PIL import Image

from clip_engine.services import layout_analyzer as layout_analyzer_module
from clip_engine.services import intelligence_planner as planner_module
from clip_engine.services import rendering_service as rendering_module
from clip_engine.services.intelligence_planner import (
    CLIP_PLAN_SCHEMA,
    FOCUS_PROMPT,
    ClipPlanSegment,
    clip_plan_schema,
)
from clip_engine.services.layout_analyzer import (
    Box,
    ClipLayoutPlan,
    Emphasis,
    LayoutType,
    ShotLayout,
    ShotStyle,
)
from clip_engine.services.layout_renderer import (
    FACE_SAFE_BOTTOM_Y,
    INSET_BORDER,
    MAX_UPSCALE,
    MIN_SCREEN_SOURCE_W,
    SCREEN_READABLE_SOURCE_W,
    STACK_SCREEN_H,
    STYLE_CAPTION_Y,
    STYLE_TOP_Y,
    CaptionPlacer,
    FaceZone,
    ShotLook,
    build_layout_graph,
    caption_anchor,
    clamp_crop,
    face_rects,
    footage_top,
    screen_crop,
    shot_chain,
    shot_footage,
    shot_views,
    style_layout,
)
from clip_engine.services.rendering_service import RenderingService, RenderRequest
from clip_engine.services.shot_styles import (
    MAX_FOCUS_SECONDS,
    MIN_STYLE_SHOT_MS,
    apply_shot_styles,
    beats_to_window,
    choose_shot_style,
    emphasis_at,
    parse_emphasis,
    parse_focus_beats,
    style_shot,
)
from tests.test_planner import FakeClient, clip, completion, make_planner, make_transcript

SRC_W, SRC_H = 1920, 1080
OUT_W, OUT_H = 1080, 1920
# The stand-in rig: camera panel top-right of a 1920x1080 scene, head in its upper middle.
CAM = Box(1416 / SRC_W, 24 / SRC_H, 480 / SRC_W, 270 / SRC_H)
FACE = Box(1600 / SRC_W, 72 / SRC_H, 112 / SRC_W, 128 / SRC_H)
SCREEN_TEXT_PX = 17.5  # row titles of a dashboard on the stand-in
ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_FFMPEG = os.path.join(ENGINE, "..", "engine-bin", "ffmpeg")


def screen_cam(start=0, end=6000, emphasis=None, style=None, cam=CAM, face: Optional[Box] = FACE, focus=None) -> ShotLayout:
    return ShotLayout(
        start, end, LayoutType.SCREEN_CAM, screen_box=Box(0, 0, 1, 1), screen_focus=focus,
        cam_box=cam, cam_face=face, emphasis=emphasis, shot_style=style,
    )


def styled(style, emphasis=Emphasis.BOTH, **kwargs) -> ShotLayout:
    return screen_cam(emphasis=emphasis, style=style, **kwargs)


# ------------------------------------------------------------------
# 1. The zoom floor
# ------------------------------------------------------------------


class TestZoomFloor:
    def test_a_small_focus_on_a_wide_panel_zooms_to_the_minimum_source_width(self):
        # The old floor (60% of the screen height) kept a 1080x600 panel at x0.94, 16 px text.
        w, h, x, y = screen_crop(Box(0, 0, 1, 1), Box(0.4, 0.4, 0.05, 0.05), SRC_W, SRC_H, 1080, 600)
        assert w == MIN_SCREEN_SOURCE_W == 620
        assert h == 344 and (x, y) == (506, 286)  # centred on the focus box (816, 459)
        assert 1080 / w == pytest.approx(1.74, abs=0.01)

    def test_17_5_px_text_reaches_28_to_31_px_on_every_styled_panel(self):
        for style, emphasis in (
            (ShotStyle.CUT_SCREEN, Emphasis.SCREEN), (ShotStyle.STACK, Emphasis.SCREEN),
            (ShotStyle.STACK, Emphasis.BOTH), (ShotStyle.STACK, Emphasis.FACE), (ShotStyle.INSET, Emphasis.SCREEN),
        ):
            for focus in (None, Box(0.3, 0.3, 0.05, 0.05), Box(0.1, 0.1, 0.6, 0.7)):  # none, tiny, a whole pane
                shot = styled(style, emphasis, focus=focus)
                screen = next(p for p in style_layout(shot, SRC_W, SRC_H, OUT_W, OUT_H).panels if p.kind == "screen")
                text_px = SCREEN_TEXT_PX * screen.dest[2] / screen.crop[0]
                assert 28 <= text_px <= 31.5, (style, emphasis, focus, text_px)

    def test_the_floor_scales_with_the_source_and_never_shrinks_below_the_upscale_cap(self):
        w, *_ = screen_crop(Box(0, 0, 1, 1), Box(0.4, 0.4, 0.02, 0.02), 3840, 2160, 1080, 600)
        assert w == 1240  # 620 px at 1920 wide, doubled for 4K
        # 1280x720: the floor (413 px) is under the MAX_UPSCALE limit (1080 / 2.6 = 415 px).
        w, *_ = screen_crop(Box(0, 0, 1, 1), Box(0.4, 0.4, 0.02, 0.02), 1280, 720, 1080, 600)
        assert w == even_down(1080 / MAX_UPSCALE)

    def test_a_focus_wider_than_the_floor_is_still_covered_by_the_classic_crop(self):
        w, *_ = screen_crop(Box(0, 0, 1, 1), Box(0.1, 0.1, 0.6, 0.7), SRC_W, SRC_H, 1080, 600)
        assert w >= 0.6 * SRC_W  # not squeezed to 620 px: the classic call keeps its context

    def test_readable_mode_caps_a_wide_focus_and_punches_in_without_one(self):
        wide = Box(0.05, 0.05, 0.8, 0.8)
        w, h, x, y = screen_crop(Box(0, 0, 1, 1), wide, SRC_W, SRC_H, 1080, 1030, readable=True)
        assert w == SCREEN_READABLE_SOURCE_W == 670
        assert x == 96  # the slice starts at the pane's left edge (0.05 * 1920), where text begins
        narrow = Box(0.4, 0.3, 0.1, 0.2)  # narrower than the slice: centred as before
        w, h, x, y = screen_crop(Box(0, 0, 1, 1), narrow, SRC_W, SRC_H, 1080, 1030, readable=True)
        assert abs((x + w / 2) - narrow.cx * SRC_W) <= 2
        w, h, x, y = screen_crop(Box(0, 0, 1, 1), None, SRC_W, SRC_H, 1080, 680, readable=True)
        assert (w, x) == (620, 650)  # the middle of the screen
        # Classic framing without a focus box is unchanged: the whole screen.
        w, h, *_ = screen_crop(Box(0, 0, 1, 1), None, SRC_W, SRC_H, 1080, 680)
        assert h == SRC_H and w >= 1700

    def test_the_tall_classic_panel_zooms_to_the_same_floor(self):
        # Its old floor (60% of the height, x1.88) sat under 620 px; both now agree on x1.74.
        w, *_ = screen_crop(Box(0, 0, 1, 1), Box(0.4, 0.4, 0.05, 0.05), SRC_W, SRC_H, 1080, 1218)
        assert w == 620

def even_down(value: float) -> int:
    return int(value) // 2 * 2


# ------------------------------------------------------------------
# 2. The chooser
# ------------------------------------------------------------------


class TestChooser:
    @pytest.mark.parametrize("emphasis, face, expected", [
        (Emphasis.FACE, FACE, ShotStyle.CUT_CAMERA),
        (Emphasis.FACE, None, ShotStyle.CUT_CAMERA),
        (Emphasis.SCREEN, FACE, ShotStyle.INSET),         # a small face still helps
        (Emphasis.SCREEN, None, ShotStyle.CUT_SCREEN),    # nobody to show
        (Emphasis.BOTH, FACE, ShotStyle.STACK),
        (Emphasis.BOTH, None, ShotStyle.STACK),
    ])
    def test_emphasis_maps_to_a_style(self, emphasis, face, expected):
        assert choose_shot_style(screen_cam(emphasis=emphasis, face=face)) == expected

    @pytest.mark.parametrize("unclear", [None, "", "unclear", "FACE?", "faces", 7, ["face"], {"on": "face"}, "  "])
    def test_unclear_means_stack(self, unclear):
        assert parse_emphasis(unclear) == Emphasis.BOTH
        assert choose_shot_style(screen_cam(emphasis=unclear)) == ShotStyle.STACK

    def test_labels_are_trimmed_and_case_insensitive(self):
        assert parse_emphasis(" Face ") == Emphasis.FACE and parse_emphasis("SCREEN") == Emphasis.SCREEN

    def test_only_screen_and_webcam_shots_are_styled(self):
        person = Box(0.4, 0.2, 0.1, 0.2)
        for shot in (
            ShotLayout(0, 5000, LayoutType.TALKING_HEAD, people=[person], emphasis=Emphasis.FACE),
            ShotLayout(0, 5000, LayoutType.TWO_SHOT, people=[person, person], emphasis=Emphasis.FACE),
            ShotLayout(0, 5000, LayoutType.SCREEN, screen_box=Box(0, 0, 1, 1), emphasis=Emphasis.SCREEN),
            ShotLayout(0, 5000, LayoutType.SCREEN_CAM, emphasis=Emphasis.FACE),  # no webcam box
        ):
            assert choose_shot_style(shot) is None
            assert style_shot(shot, [(0, 5000, Emphasis.FACE)]) == [shot]

    def test_other_layouts_keep_their_framing_graph(self):
        person = Box(0.4, 0.2, 0.1, 0.2)
        shots = [
            ShotLayout(0, 5000, LayoutType.TALKING_HEAD, people=[person], focus_path=[(0, 0.5, 0.4)]),
            ShotLayout(0, 5000, LayoutType.SCREEN),
            ShotLayout(0, 5000, LayoutType.TWO_SHOT, people=[Box(0.2, 0.3, 0.1, 0.2), Box(0.7, 0.3, 0.1, 0.2)]),
        ]
        before = [shot_chain(0, shot, SRC_W, SRC_H, OUT_W, OUT_H) for shot in shots]
        plan = apply_shot_styles(ClipLayoutPlan(shots, SRC_W, SRC_H), [(0, 5000, Emphasis.FACE)])
        assert [s.shot_style for s in plan.shots] == [None, None, None]
        assert [shot_chain(0, s, SRC_W, SRC_H, OUT_W, OUT_H) for s in plan.shots] == before


class TestFocusBeats:
    def test_beats_cover_the_clip_in_order(self):
        raw = [
            {"start_time": 10, "end_time": 16, "on": "both"},
            {"start_time": 16, "end_time": 24, "on": "face"},
            {"start_time": 24, "end_time": 30, "on": "screen"},
        ]
        assert parse_focus_beats(raw, 10_000, 30_000) == [
            (10_000, 16_000, "both"), (16_000, 24_000, "face"), (24_000, 30_000, "screen")]

    def test_gaps_overlaps_and_the_clip_edges_are_repaired(self):
        raw = [
            {"start_time": 12, "end_time": 20, "on": "face"},     # gap 10-12 before it
            {"start_time": 18, "end_time": 26, "on": "screen"},   # overlaps: the earlier beat keeps 18-20
            {"start_time": 26, "end_time": 99, "on": "face"},     # runs past the clip
        ]
        assert parse_focus_beats(raw, 10_000, 30_000) == [
            (10_000, 12_000, "both"), (12_000, 20_000, "face"), (20_000, 26_000, "screen"), (26_000, 30_000, "face")]

    def test_a_trailing_gap_is_unclear(self):
        beats = parse_focus_beats([{"start_time": 10, "end_time": 20, "on": "face"}], 10_000, 30_000)
        assert beats == [(10_000, 20_000, "face"), (20_000, 30_000, "both")]

    def test_unknown_labels_become_both_and_neighbours_join(self):
        raw = [
            {"start_time": 0, "end_time": 5, "on": "both"},
            {"start_time": 5, "end_time": 10, "on": "angry"},
        ]
        assert parse_focus_beats(raw, 0, 10_000) == [(0, 10_000, "both")]

    def test_a_flicker_is_absorbed_by_its_neighbour(self):
        raw = [
            {"start_time": 0, "end_time": 6, "on": "screen"},
            {"start_time": 6, "end_time": 6.8, "on": "face"},     # 0.8 s: too short to be a cut
            {"start_time": 6.8, "end_time": 12, "on": "screen"},
        ]
        assert parse_focus_beats(raw, 0, 12_000) == [(0, 12_000, "screen")]
        assert MIN_STYLE_SHOT_MS == 1500
        first_short = [{"start_time": 0, "end_time": 1, "on": "face"}, {"start_time": 1, "end_time": 9, "on": "screen"}]
        assert parse_focus_beats(first_short, 0, 9_000) == [(0, 9_000, "screen")]

    @pytest.mark.parametrize("raw", [
        None, "face", 5, [], {}, [None], ["face"], [{}], [{"start_time": "0", "end_time": "5", "on": "face"}],
        [{"start_time": float("nan"), "end_time": 5, "on": "face"}], [{"start_time": True, "end_time": 5, "on": "face"}],
        [{"start_time": 8, "end_time": 3, "on": "face"}], [{"start_time": 50, "end_time": 60, "on": "face"}],
    ])
    def test_nothing_usable_means_no_beats_and_so_a_stack(self, raw):
        assert parse_focus_beats(raw, 0, 10_000) == []
        assert emphasis_at([], 4000) == Emphasis.BOTH

    BAD_TIMES = [
        1e308, -1e308, 10**400, -(10**400), float("inf"), float("-inf"), float("nan"),
        MAX_FOCUS_SECONDS + 1, "5", None, [5], True,
    ]

    @pytest.mark.parametrize("bad", BAD_TIMES, ids=repr)
    @pytest.mark.parametrize("field", ["start_time", "end_time"])
    def test_a_bad_time_drops_its_beat_and_never_raises(self, bad, field):
        beat = {"start_time": 0, "end_time": 5, "on": "screen", field: bad}
        assert parse_focus_beats([beat], 0, 10_000) == []
        # The good beat beside it survives; the dropped one's time is the unclear gap (both).
        good = {"start_time": 5, "end_time": 10, "on": "face"}
        assert parse_focus_beats([beat, good], 0, 10_000) == [(0, 5000, "both"), (5000, 10_000, "face")]

    def test_a_bad_beat_means_the_shot_falls_back_to_a_stack(self):
        beats = parse_focus_beats([{"start_time": 0, "end_time": 1e308, "on": "screen"}], 0, 6000)
        assert beats == []
        assert [p.shot_style for p in style_shot(screen_cam(0, 6000), beats)] == [ShotStyle.STACK]

    def test_labels_hold_before_and_after_the_beats_for_the_padded_window(self):
        beats = [(2000, 6000, "face"), (6000, 9000, "screen")]
        assert [emphasis_at(beats, t) for t in (0, 1999, 2000, 5999, 6000, 8999, 9000, 15_000)] == [
            "face", "face", "face", "face", "screen", "screen", "screen", "screen"]

    def test_beats_move_onto_the_render_window_clock(self):
        assert beats_to_window([(10_000, 16_000, "face")], 8_500) == [(1_500, 7_500, "face")]


class TestStyleShot:
    def test_a_shot_is_split_where_the_moment_changes(self):
        beats = [(0, 5000, "both"), (5000, 9000, "screen"), (9000, 14_000, "face")]
        pieces = style_shot(screen_cam(0, 14_000), beats)
        assert [(p.start_ms, p.end_ms, p.emphasis, p.shot_style) for p in pieces] == [
            (0, 5000, "both", "stack"), (5000, 9000, "screen", "inset"), (9000, 14_000, "face", "cut_camera")]

    def test_a_cut_too_close_to_a_shot_edge_is_dropped(self):
        beats = [(0, 5000, "both"), (5000, 14_000, "face")]
        pieces = style_shot(screen_cam(4000, 5800), beats)  # 5000 would leave 0.8 s after it
        assert len(pieces) == 1 and pieces[0].emphasis == "both"  # the midpoint (4900) is still in the first beat
        assert pieces[0].start_ms == 4000 and pieces[0].end_ms == 5800

    def test_no_labels_make_every_screen_cam_shot_a_stack(self):
        plan = apply_shot_styles(ClipLayoutPlan([screen_cam(0, 4000), screen_cam(4000, 9000)], SRC_W, SRC_H), [])
        assert [s.shot_style for s in plan.shots] == [ShotStyle.STACK, ShotStyle.STACK]
        assert [s.emphasis for s in plan.shots] == [Emphasis.BOTH, Emphasis.BOTH]

    def test_styling_never_changes_the_source_shot(self):
        original = screen_cam(0, 14_000)
        style_shot(original, [(0, 7000, "face"), (7000, 14_000, "screen")])
        assert original.shot_style is None and original.emphasis is None

    def test_the_summary_reports_the_style_only_when_there_is_one(self):
        assert "shot_style" not in screen_cam().summary()
        assert styled(ShotStyle.INSET, Emphasis.SCREEN).summary()["shot_style"] == "inset"


# ------------------------------------------------------------------
# 3. Geometry, the face safe zone, captions
# ------------------------------------------------------------------

CAM_PLACEMENTS = {
    "stand-in (top right)": (CAM, FACE),
    "bottom left, small": (Box(0.02, 0.62, 0.2, 0.2), Box(0.08, 0.66, 0.05, 0.1)),
    "bottom right, large": (Box(0.55, 0.5, 0.42, 0.47), Box(0.7, 0.58, 0.12, 0.2)),
    "tiny corner": (Box(0.9, 0.02, 0.08, 0.08), Box(0.92, 0.03, 0.03, 0.05)),
    "face low in its panel": (CAM, Box(0.84, 0.2, 0.05, 0.05)),
}
ALL_STYLES = [
    (ShotStyle.CUT_CAMERA, Emphasis.FACE), (ShotStyle.CUT_SCREEN, Emphasis.SCREEN),
    (ShotStyle.STACK, Emphasis.BOTH), (ShotStyle.STACK, Emphasis.FACE), (ShotStyle.STACK, Emphasis.SCREEN),
    (ShotStyle.INSET, Emphasis.SCREEN), (ShotStyle.INSET, Emphasis.BOTH), (ShotStyle.INSET, Emphasis.FACE),
]


class TestFaceSafeZone:
    @pytest.mark.parametrize("out_w, out_h", [(1080, 1920), (720, 1280)])
    @pytest.mark.parametrize("placement", CAM_PLACEMENTS)
    @pytest.mark.parametrize("style, emphasis", ALL_STYLES)
    def test_no_picture_and_no_face_reaches_below_y_1330(self, style, emphasis, placement, out_w, out_h):
        cam, face = CAM_PLACEMENTS[placement]
        shot = styled(style, emphasis, cam=cam, face=face)
        limit = FACE_SAFE_BOTTOM_Y * out_h / 1920
        layout = style_layout(shot, SRC_W, SRC_H, out_w, out_h)
        for panel in layout.panels:
            assert panel.dest[1] + panel.dest[3] <= limit, (panel.kind, panel.dest)
            assert panel.dest[1] >= STYLE_TOP_Y * out_h / 1920 - 1 or style in (ShotStyle.CUT_CAMERA, ShotStyle.CUT_SCREEN)
        faces = face_rects(shot, [face], 3000, SRC_W, SRC_H, out_w, out_h)
        for x0, y0, x1, y1 in faces:
            assert y1 <= limit
        views = shot_views(shot, 3000, SRC_W, SRC_H, out_w, out_h)
        assert all(dest[1] + dest[3] <= limit for _, dest in views)

    def test_the_stand_in_face_is_on_screen_in_every_camera_style(self):
        for style, emphasis in ((ShotStyle.CUT_CAMERA, Emphasis.FACE), (ShotStyle.STACK, Emphasis.BOTH),
                                (ShotStyle.INSET, Emphasis.SCREEN)):
            faces = face_rects(styled(style, emphasis), [FACE], 3000, SRC_W, SRC_H, OUT_W, OUT_H)
            assert len(faces) == 1, style
            x0, y0, x1, y1 = faces[0]
            assert 0 <= x0 < x1 <= OUT_W and 300 <= y0 < y1 <= 1330, (style, faces)

    def test_negative_control_the_classic_stack_puts_the_face_under_the_app_ui(self):
        # Today's screen_cam stack ends at the frame bottom: the stand-in head spans y 1343-1729.
        classic = screen_cam()
        faces = face_rects(classic, [FACE], 3000, SRC_W, SRC_H, OUT_W, OUT_H)
        assert faces and max(y1 for _, _, _, y1 in faces) > FACE_SAFE_BOTTOM_Y

    def test_panel_geometry_matches_the_approved_mockups(self):
        cut_cam = style_layout(styled(ShotStyle.CUT_CAMERA, Emphasis.FACE), SRC_W, SRC_H, OUT_W, OUT_H)
        cut_screen = style_layout(styled(ShotStyle.CUT_SCREEN, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        assert cut_cam.panels[0].slot == cut_screen.panels[0].slot == (0, 640, 1080, 680)
        for emphasis, screen_h in ((Emphasis.SCREEN, 600), (Emphasis.BOTH, 540), (Emphasis.FACE, 480)):
            stack = style_layout(styled(ShotStyle.STACK, emphasis), SRC_W, SRC_H, OUT_W, OUT_H)
            screen, cam = stack.panels
            assert screen.slot == (0, 300, 1080, screen_h) == (0, STYLE_TOP_Y, 1080, STACK_SCREEN_H[emphasis])
            assert cam.slot == (0, 300 + screen_h, 1080, 1030 - screen_h)
            assert stack.seam_y == 300 + screen_h and cam.slot[1] + cam.slot[3] == 1330
        screen_inset = style_layout(styled(ShotStyle.INSET, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        face_inset = style_layout(styled(ShotStyle.INSET, Emphasis.FACE), SRC_W, SRC_H, OUT_W, OUT_H)
        assert screen_inset.panels[0].slot == (0, 300, 1080, 1030)
        assert screen_inset.panels[1].dest == (40, 900, 400, 400) and screen_inset.panels[1].inset
        assert face_inset.panels[1].dest == (40, 680, 620, 620)

    def test_a_small_webcam_gets_a_smaller_inset_not_a_blown_up_one(self):
        shot = styled(ShotStyle.INSET, Emphasis.SCREEN, cam=Box(0.9, 0.02, 0.05, 0.08), face=Box(0.91, 0.03, 0.02, 0.04))
        camera = style_layout(shot, SRC_W, SRC_H, OUT_W, OUT_H).panels[1]
        assert camera.fit is not None and camera.dest[2] < 400
        assert camera.dest[1] + camera.dest[3] == 1300  # still hugging the corner

    def test_the_stack_webcam_panel_never_asks_for_more_than_the_upscale_cap(self):
        shot = styled(ShotStyle.STACK, Emphasis.FACE, cam=Box(0.8, 0.02, 0.1, 0.1), face=Box(0.83, 0.04, 0.04, 0.06))
        cam = style_layout(shot, SRC_W, SRC_H, OUT_W, OUT_H).panels[1]
        assert cam.slot[3] >= 0.3 * 1030 - 2  # keeps its share; panel_fit letterboxes the small camera
        assert cam.fit is not None


class TestCaptions:
    @pytest.mark.parametrize("style, emphasis", ALL_STYLES)
    def test_captions_sit_at_y_1380_below_every_style(self, style, emphasis):
        shot = styled(style, emphasis)
        assert caption_anchor(shot, SRC_W, SRC_H, OUT_W, OUT_H) == (5, 1380) == (5, STYLE_CAPTION_Y)
        # Whatever the preset's own anchor says.
        assert caption_anchor(shot, SRC_W, SRC_H, OUT_W, OUT_H, anchor_y=900) == (5, 1380)
        assert caption_anchor(shot, SRC_W, SRC_H, 720, 1280) == (5, 920)

    def test_a_visible_face_does_not_push_the_caption_off_1380(self):
        for style, emphasis in ALL_STYLES:
            shot = styled(style, emphasis)
            rects = tuple(face_rects(shot, [FACE], 3000, SRC_W, SRC_H, OUT_W, OUT_H))
            zones = [FaceZone(0, 6000, rects)] if rects else []
            placer = CaptionPlacer([(10**9, 5, 1380)], zones, OUT_W, OUT_H, top_limit=0.45)
            assert placer(0, 2000, 800, 140) == (5, 1380), (style, emphasis, rects)

    def test_unstyled_stacks_keep_their_seam_anchor(self):
        classic = screen_cam()
        assert caption_anchor(classic, SRC_W, SRC_H, OUT_W, OUT_H)[1] == 1218


class TestFootageRecord:
    def test_styled_shots_report_their_extent_panels_inset_and_faces(self):
        record = shot_footage(styled(ShotStyle.INSET, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        border = INSET_BORDER
        assert (record["footage_top"], record["footage_bottom"], record["shot_style"]) == (300, 1330, "inset")
        assert record["inset"] == [40 - border, 900 - border, 400 + 2 * border, 400 + 2 * border]
        assert record["panels"][0] == [0, 300, 1080, 1030]
        assert record["faces"] and all(f[3] <= 1330 for f in record["faces"])
        cut = shot_footage(styled(ShotStyle.CUT_SCREEN, Emphasis.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        assert (cut["footage_top"], cut["footage_bottom"], cut["inset"], cut["faces"]) == (640, 1320, None, [])
        assert footage_top(styled(ShotStyle.STACK), SRC_W, SRC_H, OUT_W, OUT_H) == 300

    def test_classic_shots_report_the_same_top_as_before(self):
        classic = shot_footage(screen_cam(), SRC_W, SRC_H, OUT_W, OUT_H)
        assert classic["footage_top"] == 0 and classic["shot_style"] is None and classic["inset"] is None
        letterbox = shot_footage(ShotLayout(0, 4000, LayoutType.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H)
        assert (letterbox["footage_top"], letterbox["footage_bottom"]) == (656, 1264)


# ------------------------------------------------------------------
# 4. Real FFmpeg renders of every style
# ------------------------------------------------------------------


def ffmpeg_binaries():
    found = []
    for candidate in (ENGINE_FFMPEG, os.environ.get("TEST_FFMPEG"), shutil.which("ffmpeg")):
        if candidate and os.path.isfile(candidate) and candidate not in found:
            found.append(candidate)
    return found


BG, CAM_FILL, FACE_FILL, BORDER, SEAM = (96, 140, 210), (205, 60, 60), (250, 250, 250), (0xE0, 0x7A, 0x10), (0x20, 0x30, 0x60)
TEST_LOOK = ShotLook("0x%02X%02X%02X" % SEAM, "0x%02X%02X%02X" % BORDER)  # colours no other part of the frame has


def stand_in_frame(path):
    """1920x1080: a blue 'screen', a red camera panel top-right with a white head."""
    image = Image.new("RGB", (SRC_W, SRC_H), BG)
    image.paste(CAM_FILL, (1416, 24, 1416 + 480, 24 + 270))
    image.paste(FACE_FILL, (1600, 72, 1712, 200))
    image.save(path)


def render_frame(binary, source_png, shot, out_png, t=1.0):
    plan = ClipLayoutPlan([shot], SRC_W, SRC_H)
    shot.end_ms = 3000
    graph = build_layout_graph(plan, OUT_W, OUT_H, look=TEST_LOOK)
    result = subprocess.run(
        [binary, "-hide_banner", "-v", "error", "-y", "-framerate", "30", "-loop", "1", "-t", "3", "-i", source_png,
         "-filter_complex", graph, "-map", "[base]", "-ss", str(t), "-frames:v", "1", out_png],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr[-1500:]
    image = Image.open(out_png).convert("RGB")
    assert image.size == (OUT_W, OUT_H)
    return image


def close(pixel, color, tol=14):
    return all(abs(a - b) <= tol for a, b in zip(pixel, color))


@pytest.mark.skipif(not ffmpeg_binaries(), reason="no FFmpeg available")
@pytest.mark.parametrize("binary", ffmpeg_binaries() or [None])
class TestRealRenders:
    @pytest.fixture
    def source(self, tmp_path):
        path = str(tmp_path / "source.png")
        stand_in_frame(path)
        return path

    def render(self, binary, source, tmp_path, shot):
        return render_frame(binary, source, shot, str(tmp_path / f"{shot.shot_style}.png"))

    def test_cut_camera_is_one_band_of_the_face_over_a_blurred_fill(self, binary, source, tmp_path):
        image = self.render(binary, source, tmp_path, styled(ShotStyle.CUT_CAMERA, Emphasis.FACE))
        assert close(image.getpixel((20, 650)), CAM_FILL)              # band top: camera
        assert close(image.getpixel((20, 1310)), CAM_FILL)             # band bottom: camera
        assert not close(image.getpixel((20, 600)), CAM_FILL, 60)      # above: fill, not the camera
        assert not close(image.getpixel((20, 1340)), CAM_FILL, 60)     # below: fill
        assert close(image.getpixel((540, 980)), FACE_FILL, 30) or close(image.getpixel((540, 900)), FACE_FILL, 30)

    def test_cut_screen_is_one_band_of_the_punched_in_screen_without_the_camera(self, binary, source, tmp_path):
        image = self.render(binary, source, tmp_path, styled(ShotStyle.CUT_SCREEN, Emphasis.SCREEN, face=None))
        for x, y in ((20, 650), (540, 980), (1060, 1310)):
            assert close(image.getpixel((x, y)), BG), (x, y)
            assert not close(image.getpixel((x, y)), CAM_FILL, 80)

    def test_stack_has_the_screen_over_the_camera_a_seam_and_a_free_strip_above(self, binary, source, tmp_path):
        image = self.render(binary, source, tmp_path, styled(ShotStyle.STACK, Emphasis.BOTH))
        assert close(image.getpixel((20, 310)), BG)                    # screen panel top
        assert close(image.getpixel((540, 840)), SEAM, 10)            # the seam: 300 + 540
        assert close(image.getpixel((20, 1320)), CAM_FILL)             # camera panel bottom, above 1330
        assert not close(image.getpixel((20, 1340)), CAM_FILL, 60)     # nothing of the camera below 1330
        fill = image.getpixel((20, 250))
        assert sum(fill) < sum(BG) - 20                                # the strip above 300 is the darkened fill

    def test_inset_floats_a_rounded_bordered_camera_over_the_screen(self, binary, source, tmp_path):
        shot = styled(ShotStyle.INSET, Emphasis.SCREEN)
        image = self.render(binary, source, tmp_path, shot)
        x, y, w, h = shot_footage(shot, SRC_W, SRC_H, OUT_W, OUT_H)["inset"]
        assert close(image.getpixel((20, 310)), BG) and close(image.getpixel((1060, 1320)), BG)  # screen fills 300-1330
        assert close(image.getpixel((x + w // 2, y + 2)), BORDER, 24)              # border, top edge
        assert close(image.getpixel((x + 2, y + h // 2)), BORDER, 24)              # border, left edge
        assert close(image.getpixel((x + w // 2, y + 12)), CAM_FILL, 24)          # picture inside it
        assert not close(image.getpixel((x, y)), BORDER, 60)                       # the outer corner is rounded off
        assert not close(image.getpixel((x + w - 1, y + h - 1)), BORDER, 60)
        assert y + h <= 1330

    def test_a_stack_and_a_cut_join_into_one_stream_with_the_right_pieces(self, binary, source, tmp_path):
        a = styled(ShotStyle.STACK, Emphasis.BOTH, start=0, end=1500)
        b = styled(ShotStyle.INSET, Emphasis.SCREEN, start=1500, end=3000)
        plan = ClipLayoutPlan([a, b], SRC_W, SRC_H)
        graph = build_layout_graph(plan, OUT_W, OUT_H, look=TEST_LOOK)
        out = str(tmp_path / "join.png")
        done = subprocess.run(
            [binary, "-hide_banner", "-v", "error", "-y", "-framerate", "30", "-loop", "1", "-t", "3", "-i", source,
             "-filter_complex", graph, "-map", "[base]", "-ss", "2.2", "-frames:v", "1", out],
            capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr[-1500:]
        image = Image.open(out).convert("RGB")
        x, y, w, h = shot_footage(b, SRC_W, SRC_H, OUT_W, OUT_H)["inset"]
        assert close(image.getpixel((x + w // 2, y + 2)), BORDER, 24)


# ------------------------------------------------------------------
# 5. The planner's labels, and no new model calls
# ------------------------------------------------------------------


class TestPlannerLabels:
    def test_the_default_schema_and_prompt_are_untouched(self):
        assert clip_plan_schema(False) is CLIP_PLAN_SCHEMA
        assert "focus" not in CLIP_PLAN_SCHEMA["properties"]["clips"]["items"]["properties"]

    def test_the_focus_schema_is_strict_and_requires_the_labels(self):
        item = clip_plan_schema(False, focus=True)["properties"]["clips"]["items"]
        assert "focus" in item["required"] and set(item["required"]) == set(item["properties"])
        beat = item["properties"]["focus"]["items"]
        assert beat["additionalProperties"] is False and set(beat["required"]) == {"start_time", "end_time", "on"}
        assert beat["properties"]["on"]["enum"] == ["face", "screen", "both"]
        assert "focus" in clip_plan_schema(True, focus=True)["properties"]["clips"]["items"]["properties"]
        assert "skip" in clip_plan_schema(True, focus=True)["properties"]["clips"]["items"]["properties"]
        assert "focus" not in CLIP_PLAN_SCHEMA["properties"]["clips"]["items"]["properties"], "the shared schema is not mutated"

    def plan(self, planner, responses, **kwargs):
        client = FakeClient(responses)
        planner._http_client = client
        result = asyncio.run(planner.plan_clips(
            transcript_result=make_transcript(300), video_metadata=SimpleNamespace(duration_seconds=300),
            max_clips=3, auto_clip_count=False, min_duration_seconds=15, max_duration_seconds=60, **kwargs))
        return result, client

    def test_beats_come_back_with_the_clip_and_reach_the_segment(self):
        focus = [{"start_time": 10, "end_time": 25, "on": "face"}, {"start_time": 25, "end_time": 40, "on": "screen"}]
        body = json.dumps({"clips": [{**clip(10, 40), "focus": focus}]})
        result, client = self.plan(make_planner(), [(200, completion(body))], focus_beats=True)
        segment = result.segments[0]
        labels = [b[2] for b in segment.focus_beats_ms]
        assert labels[:2] == ["face", "screen"]
        # Beats are contiguous over the whole clip, boundary-snapping included (an extension is unclear: both).
        assert segment.focus_beats_ms[0][0] == segment.start_time_ms
        assert segment.focus_beats_ms[-1][1] == segment.end_time_ms
        assert all(a[1] == b[0] for a, b in zip(segment.focus_beats_ms, segment.focus_beats_ms[1:]))
        schema = client.payloads[0]["response_format"]["json_schema"]["schema"]
        assert "focus" in schema["properties"]["clips"]["items"]["properties"]
        system = client.payloads[0]["messages"][0]["content"]
        assert "SCREEN + WEBCAM FOCUS" in (system if isinstance(system, str) else json.dumps(system))

    def test_a_missing_or_malformed_answer_leaves_no_beats(self):
        body = json.dumps({"clips": [{**clip(10, 40), "focus": "face"}]})
        result, _ = self.plan(make_planner(), [(200, completion(body))], focus_beats=True)
        assert result.segments[0].focus_beats_ms == []
        body = json.dumps({"clips": [clip(10, 40)]})
        result, _ = self.plan(make_planner(), [(200, completion(body))], focus_beats=True)
        assert result.segments[0].focus_beats_ms == []

    @pytest.mark.parametrize("bad_end", [1e308, 10**400], ids=["finite_float_overflows_ms", "large_json_integer"])
    def test_a_bad_beat_never_rejects_the_clip_plan(self, bad_end):
        # These raised inside the parser and invalidated the whole (retryable) answer.
        # Built through the response parser itself: no planning call, no model.
        planner = make_planner()
        planner._current_focus = True
        planner._current_min_duration, planner._current_max_duration = 15, 60
        payload = {"clips": [{**clip(10, 40), "focus": [{"start_time": 10, "end_time": bad_end, "on": "screen"}]}]}
        response = {"choices": [{"message": {"content": json.dumps(payload)}, "finish_reason": "stop"}]}
        result = planner._parse_clip_plan_response(response)
        assert len(result.segments) == 1
        assert result.segments[0].focus_beats_ms == []

    def test_without_the_flag_nothing_is_asked_or_kept(self):
        body = json.dumps({"clips": [{**clip(10, 40), "focus": [{"start_time": 10, "end_time": 40, "on": "face"}]}]})
        result, client = self.plan(make_planner(), [(200, completion(body))])
        assert result.segments[0].focus_beats_ms == []
        schema = client.payloads[0]["response_format"]["json_schema"]["schema"]
        assert schema == CLIP_PLAN_SCHEMA
        assert "SCREEN + WEBCAM FOCUS" not in json.dumps(client.payloads[0]["messages"])

    def test_asking_for_labels_is_the_same_single_model_call(self):
        body = json.dumps({"clips": [clip(10, 40)]})
        _, plain = self.plan(make_planner(), [(200, completion(body))])
        _, labelled = self.plan(make_planner(), [(200, completion(body))], focus_beats=True)
        assert len(plain.payloads) == len(labelled.payloads) == 1
        assert FOCUS_PROMPT.strip().startswith("## SCREEN + WEBCAM FOCUS")


# ------------------------------------------------------------------
# 5b. Every styled crop stays inside the source
# ------------------------------------------------------------------

SMALL_SOURCES = [(320, 180), (321, 181)]
BOUNDS_SHOT_CAM = Box(0.75, 0.02, 0.24, 0.24)  # no detected face: the crops come from the boxes alone


def bounds_shot(style, emphasis) -> ShotLayout:
    return ShotLayout(
        0, 3000, LayoutType.SCREEN_CAM, screen_box=Box(0, 0, 1, 1), cam_box=BOUNDS_SHOT_CAM,
        emphasis=emphasis, shot_style=style,
    )


def assert_inside(crop, src_w, src_h):
    w, h, x, y = crop
    assert w > 0 and h > 0 and x >= 0 and y >= 0, crop
    assert x + w <= src_w and y + h <= src_h, (crop, src_w, src_h)


class TestSourceBounds:
    @pytest.mark.parametrize("src_w, src_h", SMALL_SOURCES)
    @pytest.mark.parametrize("out_w, out_h", [(1080, 1920), (720, 1280)])
    @pytest.mark.parametrize("style, emphasis", ALL_STYLES)
    def test_every_styled_crop_is_inside_a_small_or_odd_source(self, style, emphasis, out_w, out_h, src_w, src_h):
        for panel in style_layout(bounds_shot(style, emphasis), src_w, src_h, out_w, out_h).panels:
            assert_inside(panel.crop, src_w, src_h)

    def test_the_review_case_a_screen_cut_on_320x180_started_at_y_2(self):
        # Before the clamp: (284, 180, 16, 2) on 320x180, and (286, 180, 16, 2) on 321x181: bottom 182.
        for src_w, src_h in SMALL_SOURCES:
            panel = style_layout(bounds_shot(ShotStyle.CUT_SCREEN, Emphasis.SCREEN), src_w, src_h, 1080, 1920).panels[0]
            assert_inside(panel.crop, src_w, src_h)
            assert panel.crop[3] == 0 and panel.crop[1] == src_h // 2 * 2

    def test_the_clamp_moves_the_origin_and_only_shrinks_what_cannot_fit(self):
        assert clamp_crop((284, 180, 16, 2), 320, 180) == (284, 180, 16, 0)
        assert clamp_crop((286, 180, 16, 2), 321, 181) == (286, 180, 16, 0)
        assert clamp_crop((100, 80, 40, 20), 1920, 1080) == (100, 80, 40, 20)   # already inside: untouched
        assert clamp_crop((100, 80, 1900, 1070), 1920, 1080) == (100, 80, 1820, 1000)
        assert clamp_crop((500, 400, -6, -4), 320, 181) == (320, 180, 0, 0)     # larger than the source
        assert clamp_crop((2, 2, 0, 0), 2, 2) == (2, 2, 0, 0)

    @pytest.mark.parametrize("src_w, src_h", [(320, 180), (321, 181), (1920, 1080)])
    @pytest.mark.parametrize("cam", [BOUNDS_SHOT_CAM, Box(0.9, 0.9, 0.2, 0.2), Box(0, 0, 0.05, 0.05)],
                             ids=["top-right", "off-the-corner", "tiny"])
    @pytest.mark.parametrize("style, emphasis", ALL_STYLES)
    def test_crops_stay_inside_for_any_webcam_box(self, style, emphasis, cam, src_w, src_h):
        shot = replace(bounds_shot(style, emphasis), cam_box=cam)
        for panel in style_layout(shot, src_w, src_h, OUT_W, OUT_H).panels:
            assert_inside(panel.crop, src_w, src_h)

    @pytest.mark.parametrize("src_w, src_h", SMALL_SOURCES)
    @pytest.mark.parametrize("binary", ffmpeg_binaries() or [None])
    @pytest.mark.parametrize("style, emphasis", ALL_STYLES)
    def test_every_style_renders_on_a_small_or_odd_source(self, binary, style, emphasis, src_w, src_h, tmp_path):
        if binary is None:
            pytest.skip("no ffmpeg binary available")
        source = str(tmp_path / "small.png")
        Image.new("RGB", (src_w, src_h), BG).save(source)
        plan = ClipLayoutPlan([bounds_shot(style, emphasis)], src_w, src_h)
        graph = build_layout_graph(plan, OUT_W, OUT_H)
        out = str(tmp_path / "out.png")
        done = subprocess.run(
            [binary, "-hide_banner", "-v", "error", "-y", "-framerate", "30", "-loop", "1", "-t", "3", "-i", source,
             "-filter_complex", graph, "-map", "[base]", "-ss", "1", "-frames:v", "1", out],
            capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr[-1500:]
        assert Image.open(out).size == (OUT_W, OUT_H)


# ------------------------------------------------------------------
# 6. Rendering service and pipeline plumbing
# ------------------------------------------------------------------


def _service(monkeypatch, plan):
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    service = RenderingService()

    async def dims(_path):
        return SRC_W, SRC_H

    async def plan_layout(request, src_w, src_h, window_start_ms, window_ms):
        return plan

    rendered = []

    async def render_edit(request, step_plan, *args):
        rendered.append(step_plan)
        with open(request.output_path, "wb") as f:
            f.write(b"\0" * 64)

    monkeypatch.setattr(service, "_get_video_dimensions", dims)
    monkeypatch.setattr(service, "_plan_layout", plan_layout)
    monkeypatch.setattr(service, "_render_edit", render_edit)
    return service, rendered


def _request(tmp_path, **kwargs):
    return RenderRequest(
        video_path="src.mp4", output_path=str(tmp_path / "clip.mp4"), start_time_ms=20_000, end_time_ms=34_000,
        source_width=SRC_W, source_height=SRC_H, pacing="natural", apply_padding=False, **kwargs)


class TestRenderingService:
    def forbid_model_calls(self, monkeypatch):
        calls = []

        async def boom(*args, **kwargs):
            calls.append(args)
            raise AssertionError("shot styles must not call a model")

        for module in (layout_analyzer_module, planner_module):
            monkeypatch.setattr(module, "cli_chat_completion", boom)
            monkeypatch.setattr(module, "chat_completion", boom)
        monkeypatch.setattr(rendering_module.LayoutAnalyzer, "_vision_classify", boom)
        return calls

    def test_labels_become_styled_shots_on_the_window_clock_with_no_model_call(self, monkeypatch, tmp_path):
        calls = self.forbid_model_calls(monkeypatch)
        plan = ClipLayoutPlan([screen_cam(0, 14_000)], SRC_W, SRC_H)
        service, rendered = _service(monkeypatch, plan)
        beats = [(20_000, 25_000, "both"), (25_000, 29_000, "screen"), (29_000, 34_000, "face")]
        result = asyncio.run(service.render_clip(_request(tmp_path, shot_styles=True, focus_beats_ms=beats)))
        assert calls == []
        shots = rendered[0].shots
        assert [(s.start_ms, s.end_ms, s.shot_style) for s in shots] == [
            (0, 5000, "stack"), (5000, 9000, "inset"), (9000, 14_000, "cut_camera")]
        assert [s["shot_style"] for s in result.footage_shots] == ["stack", "inset", "cut_camera"]
        assert [s["footage_top"] for s in result.footage_shots] == [300, 300, 640]
        assert result.layout_shots[1]["shot_style"] == "inset"

    def test_the_padded_window_extends_the_first_and_last_labels(self, monkeypatch, tmp_path):
        plan = ClipLayoutPlan([screen_cam(0, 17_000)], SRC_W, SRC_H)
        service, rendered = _service(monkeypatch, plan)
        request = _request(tmp_path, shot_styles=True, focus_beats_ms=[(20_000, 27_000, "face"), (27_000, 34_000, "screen")])
        request.apply_padding = True
        asyncio.run(service.render_clip(request))
        assert [s.emphasis for s in rendered[0].shots][0] == "face" and [s.emphasis for s in rendered[0].shots][-1] == "screen"

    def test_without_the_option_the_classic_stack_is_rendered(self, monkeypatch, tmp_path):
        plan = ClipLayoutPlan([screen_cam(0, 14_000)], SRC_W, SRC_H)
        service, rendered = _service(monkeypatch, plan)
        beats = [(20_000, 27_000, "face"), (27_000, 34_000, "screen")]
        result = asyncio.run(service.render_clip(_request(tmp_path, focus_beats_ms=beats)))
        assert [s.shot_style for s in rendered[0].shots] == [None]
        assert result.footage_shots[0]["shot_style"] is None and result.footage_shots[0]["footage_top"] == 0

    def test_an_unlabeled_clip_is_all_stack(self, monkeypatch, tmp_path):
        plan = ClipLayoutPlan([screen_cam(0, 7000), screen_cam(7000, 14_000, face=None)], SRC_W, SRC_H)
        service, rendered = _service(monkeypatch, plan)
        asyncio.run(service.render_clip(_request(tmp_path, shot_styles=True)))
        assert [s.shot_style for s in rendered[0].shots] == ["stack", "stack"]

    def test_talking_head_and_letterbox_shots_are_left_alone(self, monkeypatch, tmp_path):
        head = ShotLayout(0, 7000, LayoutType.TALKING_HEAD, people=[Box(0.4, 0.2, 0.1, 0.2)], focus_path=[(0, 0.45, 0.3)])
        plan = ClipLayoutPlan([head, ShotLayout(7000, 14_000, LayoutType.SCREEN)], SRC_W, SRC_H)
        service, rendered = _service(monkeypatch, plan)
        asyncio.run(service.render_clip(_request(tmp_path, shot_styles=True, focus_beats_ms=[(20_000, 34_000, "face")])))
        assert [s.shot_style for s in rendered[0].shots] == [None, None]


class TestPipelinePlumbing:
    def test_the_option_reaches_the_planner_and_every_render(self, monkeypatch, tmp_path):
        from clip_engine.services import ai_clipping_pipeline as pipeline_module
        from clip_engine.services.ai_clipping_pipeline import AIClippingPipeline, ClippingJobRequest, JobStatus
        from clip_engine.services.rendering_service import RenderResult
        from clip_engine.services.transcription_service import TranscriptionResult, TranscriptSegment, TranscriptWord

        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        settings = pipeline_module.get_settings()
        monkeypatch.setattr(settings, "local_mode", True)
        monkeypatch.setattr(settings, "local_output_dir", str(tmp_path / "out"))
        pipeline = AIClippingPipeline()
        pipeline.local_mode = True
        plan_kwargs, requests = [], []

        async def download(url, output_dir):
            meta = SimpleNamespace(title="T", duration_seconds=300.0, width=1920, height=1080)
            return SimpleNamespace(video_path=str(tmp_path / "src.mp4"), metadata=meta, file_size_bytes=1)

        async def transcribe(video_path, work_dir, keyterms=None, **_range):
            words = [TranscriptWord("hi", 0, 500)]
            return TranscriptionResult(segments=[TranscriptSegment(0, 500, "hi", words=words)], full_text="hi")

        async def plan(**kwargs):
            plan_kwargs.append(kwargs)
            segment = ClipPlanSegment(0, 30_000, 0.9)
            segment.summary = "Planner words"
            segment.focus_beats_ms = [(0, 30_000, "face")]
            from clip_engine.services.intelligence_planner import ClipPlanResponse
            return ClipPlanResponse(segments=[segment], total_clips=1)

        async def render(request):
            requests.append(request)
            open(request.output_path, "wb").write(b"mp4")
            return RenderResult(output_path=request.output_path, file_size_bytes=3, duration_ms=28_000, layout_type="screen")

        monkeypatch.setattr(pipeline.video_downloader, "download_video", download)
        monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
        monkeypatch.setattr(pipeline.intelligence_planner, "plan_clips", plan)
        monkeypatch.setattr(pipeline.rendering_service, "render_clip", render)
        monkeypatch.setattr(settings.__class__, "temp_directory", property(lambda self: str(tmp_path / "work")))
        monkeypatch.setattr(pipeline, "_update_progress", lambda *args, **kwargs: None)

        off = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="off")))
        on = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="on", shot_styles=True)))
        assert off.status == on.status == JobStatus.COMPLETED
        assert [k["focus_beats"] for k in plan_kwargs] == [False, True]
        assert [r.shot_styles for r in requests] == [False, True]
        assert requests[1].focus_beats_ms == [(0, 30_000, "face")]
        assert len(plan_kwargs) == 2, "one planner call per job, with or without the option"
