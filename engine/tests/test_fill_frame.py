"""
A directed Short fills the vertical frame.

The first round's directed shots sat in the 300-1330 band: a face in a 16:9 strip a third of the frame tall, a third of
the frame blurred fill, zoomed screen text cut on both sides and the inset over it. A directed shot (`fill_frame`) now
uses the whole 1080x1920: the camera fills the frame on a face beat; on a screen beat the camera is on top and the
screen runs under it to the bottom, scaled so the thing talked about is whole and ends above the captions; under the
hook card the screen starts below the card with a small inset clear of that thing.

Geometry first (two output sizes), then the moves, the plumbing, and real FFmpeg renders measured on pixels.
"""

import os
import shutil
import subprocess
from dataclasses import replace

import pytest
from PIL import Image

from clip_engine.services.layout_analyzer import Box, ClipLayoutPlan, Emphasis, LayoutType, ShotLayout, ShotStyle
from clip_engine.services.layout_renderer import (
    CARD_CLEAR_Y,
    CUT_BAND_H,
    CUT_BAND_Y,
    FACE_SAFE_BOTTOM_Y,
    FILL_CARD_FOREHEAD_SHARE,
    FILL_FACE_MAX_UPSCALE,
    FILL_FACE_MIN_BOTTOM_Y,
    FILL_FACE_TOP_H,
    FILL_FACE_TOP_MAX_H,
    FILL_LINE_BOTTOM_Y,
    FILL_WIDEST_SOURCE_W,
    MAX_UPSCALE,
    build_layout_graph,
    fill_cam_crop,
    shot_footage,
    style_footage_span,
    style_layout,
)
from clip_engine.services.shot_direction import Direction, to_beats
from clip_engine.services.shot_styles import apply_card_safe, apply_shot_styles

SRC_W, SRC_H = 1920, 1080
SIZES = [(1080, 1920), (720, 1280)]
# A test stream: a 492x344 webcam overlay top right with the face in it, a chat panel under and beside it.
CAM = Box(1292 / SRC_W, 12 / SRC_H, 492 / SRC_W, 344 / SRC_H)
FACE = Box(1522 / SRC_W, 107 / SRC_H, 90 / SRC_W, 120 / SRC_H)
SCREEN = Box(400 / SRC_W, 60 / SRC_H, 1210 / SRC_W, 900 / SRC_H)
LINE = Box(0.484, 0.655, 0.321, 0.047)       # a 616 px line low on the screen ("so therefore she can deduce...")
MESSAGE = Box(0.218, 0.625, 0.597, 0.195)    # a 1146 px whole message, wider than the widest slice
HIGH = Box(0.25, 0.12, 0.15, 0.05)           # a short phrase near the top of the screen, left of the webcam


def ref(value, out_h):
    """A length of the 1920-high reference frame on this output."""
    return value * out_h / 1920


def directed(style, emphasis, **kwargs) -> ShotLayout:
    shot = ShotLayout(0, 4000, LayoutType.SCREEN_CAM, screen_box=SCREEN, cam_box=CAM, cam_face=FACE,
                      emphasis=emphasis, shot_style=style, moving=True, fill_frame=True)
    return replace(shot, **kwargs)


def layout(shot, out_w=1080, out_h=1920):
    return style_layout(shot, SRC_W, SRC_H, out_w, out_h)


def panel(shot, kind, out_w=1080, out_h=1920):
    return next(p for p in layout(shot, out_w, out_h).panels if p.kind == kind and not p.inset)


def face_rect(crop, slot):
    """The face's (x0, y0, x1, y1) on the output for a camera crop shown in `slot`."""
    w, h, x, y = crop
    sx, sy = slot[2] / w, slot[3] / h
    fx0, fy0 = FACE.x * SRC_W, FACE.y * SRC_H
    fx1, fy1 = fx0 + FACE.w * SRC_W, fy0 + FACE.h * SRC_H
    return slot[0] + (fx0 - x) * sx, slot[1] + (fy0 - y) * sy, slot[0] + (fx1 - x) * sx, slot[1] + (fy1 - y) * sy


def look_rect(box, crop, slot):
    """Where a look box lands on the output for a screen crop shown in `slot`."""
    w, h, x, y = crop
    scale = slot[2] / w
    bx, by = box.x * SRC_W, box.y * SRC_H
    return slot[0] + (bx - x) * scale, slot[1] + (by - y) * scale, slot[0] + (bx + box.w * SRC_W - x) * scale, \
        slot[1] + (by + box.h * SRC_H - y) * scale


def overlaps_cam(crop):
    w, h, x, y = crop
    cx0, cy0 = CAM.x * SRC_W, CAM.y * SRC_H
    return x < cx0 + CAM.w * SRC_W and x + w > cx0 and y < cy0 + CAM.h * SRC_H and y + h > cy0


def key_crops(p):
    return [p.crop] + ([p.move.start, p.move.mid, p.move.end] if p.move else [])


def card_face(crop, slot, face):
    """(top, forehead line, bottom) output y of a face box for a camera crop shown in `slot`: the card may cover the
    top FILL_CARD_FOREHEAD_SHARE of the box, never the forehead line or below."""
    w, h, x, y = crop
    scale = slot[3] / h
    y0, y1 = slot[1] + (face.y * SRC_H - y) * scale, slot[1] + ((face.y + face.h) * SRC_H - y) * scale
    return y0, y0 + (y1 - y0) * FILL_CARD_FOREHEAD_SHARE, y1


# ------------------------------------------------------------------
# 1. Which shots fill the frame
# ------------------------------------------------------------------


class TestWhichShots:
    def test_directed_shots_fill_the_frame_and_a_screen_beat_with_a_face_is_drawn_as_the_split(self):
        directions = [Direction(0, 3000, "face"), Direction(3000, 6000, "screen", "a line", LINE),
                      Direction(6000, 9000, "both")]
        base = ShotLayout(0, 9000, LayoutType.SCREEN_CAM, screen_box=SCREEN, cam_box=CAM, cam_face=FACE)
        plan = apply_shot_styles(ClipLayoutPlan([base], SRC_W, SRC_H), to_beats(directions), directions)
        assert [(s.shot_style, s.fill_frame) for s in plan.shots] == [
            (ShotStyle.CUT_CAMERA, True), (ShotStyle.STACK, True), (ShotStyle.STACK, True)]

    def test_a_screen_beat_with_nobody_in_the_webcam_is_the_screen_alone(self):
        directions = [Direction(0, 4000, "screen")]
        base = ShotLayout(0, 4000, LayoutType.SCREEN_CAM, screen_box=SCREEN, cam_box=CAM, cam_face=None)
        plan = apply_shot_styles(ClipLayoutPlan([base], SRC_W, SRC_H), to_beats(directions), directions)
        assert plan.shots[0].shot_style == ShotStyle.CUT_SCREEN and plan.shots[0].fill_frame

    def test_without_a_director_nothing_changes(self):
        base = ShotLayout(0, 4000, LayoutType.SCREEN_CAM, screen_box=SCREEN, cam_box=CAM, cam_face=FACE)
        plan = apply_shot_styles(ClipLayoutPlan([base], SRC_W, SRC_H), [(0, 4000, Emphasis.SCREEN)])
        assert plan.shots[0].shot_style == ShotStyle.INSET and not plan.shots[0].fill_frame
        assert layout(plan.shots[0]).panels[0].slot[1] == 300   # the band composition of shot styles

    def test_the_still_fallback_keeps_the_composition(self):
        shot = directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE)
        still = replace(shot, moving=False)
        assert [p.slot for p in layout(still).panels] == [p.slot for p in layout(shot).panels]
        assert all(p.move is None for p in layout(still).panels)

    def test_the_summary_says_the_shot_fills_the_frame(self):
        assert directed(ShotStyle.CUT_CAMERA, Emphasis.FACE).summary()["fill_frame"] is True
        assert "fill_frame" not in replace(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), fill_frame=False).summary()


# ------------------------------------------------------------------
# 2. Face beats
# ------------------------------------------------------------------


@pytest.mark.parametrize("out_w,out_h", SIZES)
class TestFaceBeat:
    def test_the_camera_fills_the_whole_frame_within_the_cap(self, out_w, out_h):
        p = panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), "cam", out_w, out_h)
        assert p.slot == p.dest == (0, 0, out_w, out_h) and p.fit is None
        assert out_w / p.crop[0] <= FILL_FACE_MAX_UPSCALE * 1.01
        assert p.crop[0] / p.crop[1] == pytest.approx(out_w / out_h, rel=0.02)

    def test_the_face_is_big_and_stays_above_the_app_ui(self, out_w, out_h):
        p = panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), "cam", out_w, out_h)
        x0, y0, x1, y1 = face_rect(p.crop, p.slot)
        assert y1 <= ref(FACE_SAFE_BOTTOM_Y, out_h) + 2
        assert x1 - x0 >= 0.4 * out_w                    # a vertical Short shows the face big (the band showed ~0.17)

    def test_every_framing_of_the_move_keeps_the_face_above_the_app_ui_and_within_the_cap(self, out_w, out_h):
        for part in range(4):
            p = panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, part=part), "cam", out_w, out_h)
            for crop in key_crops(p):
                w, h, x, y = crop
                assert CAM.x * SRC_W - 1 <= x and x + w <= (CAM.x + CAM.w) * SRC_W + 1
                assert out_w / w <= FILL_FACE_MAX_UPSCALE * 1.02
                assert face_rect(crop, p.slot)[3] <= ref(FACE_SAFE_BOTTOM_Y, out_h) + 2

    def test_under_the_card_the_face_starts_below_the_card(self, out_w, out_h):
        high = Box(FACE.x, 40 / SRC_H, FACE.w, 110 / SRC_H)       # high in the webcam: the card would cover the eyes
        for face, moved in ((FACE, None), (high, True)):
            for part in range(4):
                shot = directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, card_safe=True, cam_face=face, part=part)
                p = panel(shot, "cam", out_w, out_h)
                # Every framing of the move, not only the one it starts from. A push or punch-in anchored
                # on the chin grows the face upward; on `high` part 1 put the eyes at y 584-623, behind the card.
                for crop in key_crops(p):
                    y0, q25, y1 = card_face(crop, p.dest, face)
                    # The card may lie over the forehead (the top quarter of a face box), never lower.
                    assert q25 >= ref(CARD_CLEAR_Y, out_h) - 2, (part, crop)
                    assert y1 <= ref(FACE_SAFE_BOTTOM_Y, out_h) + 2, (part, crop)
                assert p.slot[1] + p.slot[3] == out_h
                if moved is not None:
                    assert (0 < p.slot[1] < ref(CARD_CLEAR_Y, out_h)) == moved
            # The high face keeps its moves under the card: it starts lower instead.
            if face is high:
                assert panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, card_safe=True, cam_face=high, part=1),
                             "cam", out_w, out_h).move is not None

    def test_no_face_under_the_card_ever_has_the_card_over_its_eyes(self, out_w, out_h):
        # A sweep of face boxes through the webcam, every part of a hold: whatever the composition (moved
        # down, the move dropped, the band), every key framing keeps all but the forehead below the card.
        for fy in range(20, 240, 20):
            for fh in range(80, 260, 30):
                if fy + fh > 350:
                    continue
                face = Box(1522 / SRC_W, fy / SRC_H, 90 / SRC_W, fh / SRC_H)
                for part in range(4):
                    p = panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, card_safe=True, cam_face=face, part=part),
                              "cam", out_w, out_h)
                    if p.dest[1] >= ref(CARD_CLEAR_Y, out_h) - 2:
                        continue                                    # the band: no footage reaches the card's rows
                    for crop in key_crops(p):
                        _, q25, y1 = card_face(crop, p.dest, face)
                        assert q25 >= ref(CARD_CLEAR_Y, out_h) - 2, (fy, fh, part, p.slot, crop)
                        assert y1 <= ref(FACE_SAFE_BOTTOM_Y, out_h) + 2, (fy, fh, part, p.slot, crop)

    def test_a_face_that_cannot_clear_the_card_keeps_the_band_below_it_while_the_card_is_up(self, out_w, out_h):
        # A face is big in the webcam, no start clears the card, and filling from the top put the card over the
        # eyes. While the card is up such a beat is the band below the card; after the card the same face fills.
        tall = Box(FACE.x, 40 / SRC_H, FACE.w, 200 / SRC_H)       # a face box from high in the webcam to near its foot
        band = (0, int(ref(CUT_BAND_Y, out_h)) // 2 * 2, out_w, int(ref(CUT_BAND_H, out_h)) // 2 * 2)
        for face in (tall, None):
            shot = directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, card_safe=True, cam_face=face)
            p = panel(shot, "cam", out_w, out_h)
            assert p.slot == band and p.slot[1] >= ref(CARD_CLEAR_Y, out_h) - 2
            assert shot_footage(shot, SRC_W, SRC_H, out_w, out_h)["footage_top"] == band[1]
        after = panel(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, cam_face=tall), "cam", out_w, out_h)
        assert after.slot[1] == 0 and after.slot[3] >= ref(FILL_FACE_MIN_BOTTOM_Y, out_h) - 2

    def test_the_webcam_overlays_border_is_trimmed_off(self, out_w, out_h):
        for shot in (directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), directed(ShotStyle.STACK, Emphasis.SCREEN)):
            w, h, x, y = panel(shot, "cam", out_w, out_h).crop
            assert x >= CAM.x * SRC_W + 1 and y >= CAM.y * SRC_H + 1
            assert x + w <= (CAM.x + CAM.w) * SRC_W - 1 and y + h <= (CAM.y + CAM.h) * SRC_H - 1

    def test_a_webcam_too_small_to_fill_the_frame_keeps_the_band(self, out_w, out_h):
        small = directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, cam_box=Box(0.9, 0.0, 0.05, 0.05),
                         cam_face=Box(0.915, 0.01, 0.02, 0.03))
        p = panel(small, "cam", out_w, out_h)
        assert p.slot[1] == int(ref(CUT_BAND_Y, out_h)) // 2 * 2 and p.slot[3] == int(ref(CUT_BAND_H, out_h)) // 2 * 2

    def test_a_short_webcam_box_over_a_low_face_keeps_a_picture_down_to_behind_the_app_ui(self, out_w, out_h):
        # The vision box of a real webcam was a few rows short and the chin sits low in the
        # webcam, so the whole height could not fill within the cap and the face beat went back to the 16:9 band.
        rough = Box(1325 / SRC_W, 30 / SRC_H, 576 / SRC_W, 305 / SRC_H)
        low = Box(1500 / SRC_W, 95 / SRC_H, 120 / SRC_W, 155 / SRC_H)
        for card_safe in (False,):          # under the card this face cannot clear it: the band (test above)
            shot = directed(ShotStyle.CUT_CAMERA, Emphasis.FACE, cam_box=rough, cam_face=low, card_safe=card_safe)
            p = panel(shot, "cam", out_w, out_h)
            w, h, x, y = p.crop
            bottom = p.slot[1] + p.slot[3]
            assert p.slot[0] == 0 and p.slot[2] == out_w
            assert ref(FILL_FACE_MIN_BOTTOM_Y, out_h) - 2 <= bottom <= out_h
            assert bottom < out_h or out_w < 1080           # a 720 output fills it all within the same pixel cap
            assert p.slot[3] / h <= FILL_FACE_MAX_UPSCALE * 1.01
            assert p.slot[1] + ((low.y + low.h) * SRC_H - y) * p.slot[3] / h <= ref(FACE_SAFE_BOTTOM_Y, out_h) + 2
            record = shot_footage(shot, SRC_W, SRC_H, out_w, out_h)
            assert record["footage_bottom"] == bottom and record["shot_style"] == ShotStyle.CUT_CAMERA


def test_fill_cam_crop_tightens_rather_than_dropping_a_low_face_into_the_app_ui():
    cam = (1000.0, 0.0, 600.0, 400.0)
    low_face = (1250.0, 200.0, 100.0, 130.0)            # chin 70 px above the webcam's bottom edge
    crop = fill_cam_crop(cam, low_face, 1080, 1920, 20.0, 1330)
    assert crop is not None
    w, h, x, y = crop
    assert h < 400                                      # tighter than the whole webcam height
    assert (low_face[1] + low_face[3] - y) * 1920 / h <= 1332
    assert fill_cam_crop(cam, low_face, 1080, 1920, 3.0, 1330) is None   # within a low cap it cannot fill


# ------------------------------------------------------------------
# 3. Screen beats
# ------------------------------------------------------------------


@pytest.mark.parametrize("out_w,out_h", SIZES)
class TestScreenBeat:
    def test_the_camera_is_on_top_and_the_screen_under_it(self, out_w, out_h):
        result = layout(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE), out_w, out_h)
        screen, camera = result.panels
        assert screen.kind == "screen" and camera.kind == "cam"     # reported like a classic stack
        assert camera.slot[:3] == (0, 0, out_w) and camera.fit is None
        assert screen.slot[1] == camera.slot[3] == result.seam_y
        assert camera.slot[3] >= ref(FILL_FACE_TOP_H[Emphasis.SCREEN], out_h) - 2
        assert face_rect(camera.crop, camera.slot)[3] <= camera.slot[3]
        assert out_w / camera.crop[0] <= MAX_UPSCALE * 1.01

    def test_the_line_is_shown_whole_and_ends_above_the_captions(self, out_w, out_h):
        screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE), "screen", out_w, out_h)
        x0, y0, x1, y1 = look_rect(LINE, screen.crop, screen.slot)
        assert 0 <= x0 and x1 <= out_w                                # whole: neither end is cut
        assert screen.slot[1] <= y0 and y1 <= ref(FILL_LINE_BOTTOM_Y, out_h) + 2
        assert out_w / screen.crop[0] >= 1.5 * out_w / 1080           # and zoomed: 17.5 px text reads at 26+ px

    def test_the_line_stays_whole_through_every_framing_of_the_move(self, out_w, out_h):
        for part in range(4):
            screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE, part=part), "screen", out_w, out_h)
            for crop in key_crops(screen):
                x0, _, x1, _ = look_rect(LINE, crop, (0, screen.slot[1], out_w, screen.slot[3]))
                assert x0 >= -1 and x1 <= out_w + 1, (part, crop)
                assert not overlaps_cam(crop)

    def test_the_move_comes_in_onto_the_thing_from_wider_when_the_source_has_room(self, out_w, out_h):
        screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=HIGH), "screen", out_w, out_h)
        assert screen.move is not None and screen.move.start[0] > screen.move.mid[0] >= screen.move.end[0]
        assert screen.move.mid == screen.crop and screen.move.ramp_ms > 0
        # A line whose rows are all in use (the webcam above it, the source's end below) drifts in instead.
        low = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE), "screen", out_w, out_h)
        assert low.move is not None and low.move.start == low.crop and low.move.end[0] < low.crop[0]

    def test_a_thing_wider_than_the_widest_slice_starts_at_its_left_edge(self, out_w, out_h):
        screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=MESSAGE), "screen", out_w, out_h)
        w = screen.crop[0]
        assert w == pytest.approx(FILL_WIDEST_SOURCE_W, abs=4)
        assert screen.crop[2] <= MESSAGE.x * SRC_W <= screen.crop[2] + 0.06 * w

    def test_the_screen_reaches_the_bottom_of_the_frame_when_the_source_has_the_rows(self, out_w, out_h):
        for box in (None, HIGH):
            screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=box), "screen", out_w, out_h)
            assert screen.slot[1] + screen.slot[3] == out_h, box

    def test_where_the_screen_runs_out_the_camera_grows_and_the_line_still_clears_the_captions(self, out_w, out_h):
        result = layout(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=MESSAGE), out_w, out_h)
        screen, camera = result.panels
        assert ref(FILL_FACE_TOP_H[Emphasis.SCREEN], out_h) < camera.slot[3] <= ref(FILL_FACE_TOP_MAX_H, out_h) + 2
        assert look_rect(MESSAGE, screen.crop, screen.slot)[3] <= ref(FILL_LINE_BOTTOM_Y, out_h) + 2

    def test_no_screen_crop_shows_the_webcam_a_second_time(self, out_w, out_h):
        for box in (None, LINE, MESSAGE, HIGH):
            for part in range(3):
                screen = panel(directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=box, part=part), "screen", out_w, out_h)
                assert not any(overlaps_cam(crop) for crop in key_crops(screen)), (box, part)

    def test_a_both_beat_gives_the_face_more_of_the_frame(self, out_w, out_h):
        screen_beat = panel(directed(ShotStyle.STACK, Emphasis.SCREEN), "cam", out_w, out_h)
        both_beat = panel(directed(ShotStyle.STACK, Emphasis.BOTH), "cam", out_w, out_h)
        assert both_beat.slot[3] > screen_beat.slot[3]

    def test_a_both_beat_on_a_short_webcam_box_keeps_the_filled_frame(self, out_w, out_h):
        # A measured webcam box (576x305): the 820 px camera picture of a "both" beat needs
        # x2.83 > MAX_UPSCALE, and the beat (also every gap in the director's beats) fell back to the 300-1330 band.
        # It now gets the tallest camera picture within the cap, never less than a screen beat's.
        rough = Box(1325 / SRC_W, 30 / SRC_H, 576 / SRC_W, 305 / SRC_H)
        low = Box(1500 / SRC_W, 95 / SRC_H, 120 / SRC_W, 155 / SRC_H)
        both = layout(directed(ShotStyle.STACK, Emphasis.BOTH, cam_box=rough, cam_face=low, look_box=HIGH), out_w, out_h)
        screen_beat = layout(directed(ShotStyle.STACK, Emphasis.SCREEN, cam_box=rough, cam_face=low, look_box=HIGH),
                             out_w, out_h)
        screen, camera = both.panels
        assert both.style == ShotStyle.STACK and camera.slot[:3] == (0, 0, out_w) and screen.slot[1] == camera.slot[3]
        assert ref(FILL_FACE_TOP_H[Emphasis.SCREEN], out_h) - 2 <= camera.slot[3] < ref(FILL_FACE_TOP_H[Emphasis.BOTH], out_h)
        assert camera.slot[3] >= screen_beat.panels[1].slot[3]
        assert out_w / camera.crop[0] <= MAX_UPSCALE * 1.01 and camera.fit is None
        assert screen.slot[1] + screen.slot[3] >= out_h - 4         # filled to the bottom (even-pixel rounding), no band
        for part in range(4):
            moving = panel(directed(ShotStyle.STACK, Emphasis.BOTH, cam_box=rough, cam_face=low, part=part), "cam",
                           out_w, out_h)
            assert moving.slot[1] == 0 and all(out_w / c[0] <= MAX_UPSCALE * 1.02 for c in key_crops(moving))

    def test_under_the_card_the_screen_starts_below_it_and_the_inset_keeps_off_the_line(self, out_w, out_h):
        shot = apply_card_safe(ClipLayoutPlan([directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE)], SRC_W, SRC_H),
                               10_000).shots[0]
        result = layout(shot, out_w, out_h)
        screen, inset = result.panels
        assert result.style == ShotStyle.INSET and inset.inset
        assert screen.slot[1] == int(ref(CARD_CLEAR_Y, out_h)) // 2 * 2
        lx0, ly0, lx1, ly1 = look_rect(LINE, screen.crop, screen.slot)
        x, y, w, h = inset.slot
        assert not (x < lx1 and x + w > lx0 and y < ly1 and y + h > ly0)
        assert y >= screen.slot[1] and y + h <= ref(FACE_SAFE_BOTTOM_Y, out_h)
        assert 0 <= lx0 and lx1 <= out_w

    def test_a_thing_past_the_screen_boxs_edge_is_shown_whole(self, out_w, out_h):
        # The vision screen box is rough. A thumbnail sat partly under the stream's
        # right-hand panels, past the box's edge: a middle outside the box dropped the target and a crop clamped to the
        # box cut it, so the picture showed its neighbour.
        narrow = Box(400 / SRC_W, 60 / SRC_H, 800 / SRC_W, 900 / SRC_H)       # the screen box ends at x 1200
        for x0 in (1050, 1080):                                               # middle inside the box, then past it
            thumb = Box(x0 / SRC_W, 700 / SRC_H, 260 / SRC_W, 150 / SRC_H)
            for style, card_safe in ((ShotStyle.STACK, False), (ShotStyle.INSET, True)):
                shot = directed(style, Emphasis.SCREEN, look_box=thumb, screen_box=narrow, card_safe=card_safe)
                screen = panel(shot, "screen", out_w, out_h)
                for crop in key_crops(screen):
                    w, h, x, y = crop
                    assert x <= thumb.x * SRC_W and (thumb.x + thumb.w) * SRC_W <= x + w + 1, (x0, style, crop)

    def test_under_the_card_a_thing_no_inset_corner_keeps_clear_of_shows_without_the_inset(self, out_w, out_h):
        wide = Box(SCREEN.x, 0.5, SCREEN.w * 0.9, 0.3)              # a big thumbnail across the screen
        shot = directed(ShotStyle.INSET, Emphasis.BOTH, look_box=wide, card_safe=True)
        result = layout(shot, out_w, out_h)
        assert result.style == ShotStyle.CUT_SCREEN and [p.kind for p in result.panels] == ["screen"]
        record = shot_footage(shot, SRC_W, SRC_H, out_w, out_h)
        assert record["shot_style"] == ShotStyle.CUT_SCREEN and record["inset"] is None   # the watermark rule reads it

    def test_the_footage_record_starts_at_the_top_and_names_the_faces(self, out_w, out_h):
        shot = directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE)
        record = shot_footage(shot, SRC_W, SRC_H, out_w, out_h)
        assert record["footage_top"] == 0 and record["shot_style"] == ShotStyle.STACK and record["inset"] is None
        assert len(record["panels"]) == 2 and record["panels"][1][1] == 0      # the camera picture, second, on top
        assert record["faces"] and record["faces"][0][3] <= record["panels"][1][3]
        assert style_footage_span(shot, out_h, SRC_W, SRC_H, out_w) == (record["footage_top"], record["footage_bottom"])


def test_the_footage_span_of_a_fill_shot_needs_the_sizes():
    with pytest.raises(ValueError):
        style_footage_span(directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), 1920)


# ------------------------------------------------------------------
# 4. Real FFmpeg renders (pixels)
# ------------------------------------------------------------------

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_FFMPEG = os.path.join(ENGINE, "..", "engine-bin", "ffmpeg")
BG, CAM_FILL, FACE_FILL, TARGET = (96, 140, 210), (205, 60, 60), (250, 250, 250), (20, 220, 60)
TARGET_PX = (930, 707, 600, 52)   # the green line on the stand-in screen (LINE, rounded)


def ffmpeg_binaries():
    found = []
    for candidate in (ENGINE_FFMPEG, os.environ.get("TEST_FFMPEG"), shutil.which("ffmpeg")):
        if candidate and os.path.isfile(candidate) and candidate not in found:
            found.append(candidate)
    return found


def stand_in(path):
    """1920x1080: a blue screen with a green line low on it, the red webcam top right with a white face."""
    image = Image.new("RGB", (SRC_W, SRC_H), BG)
    x, y, w, h = TARGET_PX
    image.paste(TARGET, (x, y, x + w, y + h))
    image.paste(CAM_FILL, (1292, 12, 1292 + 492, 12 + 344))
    image.paste(FACE_FILL, (1522, 107, 1522 + 90, 107 + 120))
    image.save(path)


def render(binary, source, shot, tmp_path, t=3.8):
    graph = build_layout_graph(ClipLayoutPlan([shot], SRC_W, SRC_H), 1080, 1920)
    out = str(tmp_path / "frame.png")
    result = subprocess.run(
        [binary, "-hide_banner", "-v", "error", "-y", "-framerate", "30", "-loop", "1", "-t", "4", "-i", source,
         "-filter_complex", graph, "-map", "[base]", "-ss", str(t), "-frames:v", "1", out],
        capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-1500:]
    return Image.open(out).convert("RGB")


def near(pixel, color, tol=45):
    return all(abs(a - b) <= tol for a, b in zip(pixel, color))


def bbox_of(image, color, region):
    x0, y0, x1, y1 = region
    pixels = image.load()
    hits = [(x, y) for y in range(y0, y1, 2) for x in range(x0, x1, 2) if near(pixels[x, y], color)]
    if not hits:
        return None
    return min(p[0] for p in hits), min(p[1] for p in hits), max(p[0] for p in hits), max(p[1] for p in hits)


@pytest.mark.skipif(not ffmpeg_binaries(), reason="no FFmpeg available")
@pytest.mark.parametrize("binary", ffmpeg_binaries() or [None])
class TestRealRenders:
    @pytest.fixture
    def source(self, tmp_path):
        path = str(tmp_path / "source.png")
        stand_in(path)
        return path

    def test_a_face_beat_is_camera_from_the_top_of_the_frame_to_the_bottom(self, binary, source, tmp_path):
        image = render(binary, source, directed(ShotStyle.CUT_CAMERA, Emphasis.FACE), tmp_path)
        for y in (10, 300, 960, 1500, 1910):
            row = [image.getpixel((x, y)) for x in (20, 540, 1060)]
            assert all(near(p, CAM_FILL) or near(p, FACE_FILL) for p in row), (y, row)
        face = bbox_of(image, FACE_FILL, (0, 0, 1080, 1920))
        assert face is not None and face[2] - face[0] > 400 and face[3] <= FACE_SAFE_BOTTOM_Y + 4

    def test_a_screen_beat_shows_the_line_whole_under_the_camera_and_screen_to_the_bottom(self, binary, source, tmp_path):
        image = render(binary, source, directed(ShotStyle.STACK, Emphasis.SCREEN, look_box=LINE), tmp_path)
        assert near(image.getpixel((20, 20)), CAM_FILL)                     # the camera picture on top
        line = bbox_of(image, TARGET, (0, 600, 1080, 1920))
        assert line is not None
        assert line[0] > 4 and line[2] < 1076, line                         # whole: both ends inside the frame
        assert line[3] <= FILL_LINE_BOTTOM_Y + 4 and line[2] - line[0] > 800, line
        assert not any(near(image.getpixel((x, y)), CAM_FILL) for x in range(0, 1080, 40) for y in range(700, 1900, 40))
