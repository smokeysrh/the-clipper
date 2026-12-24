"""
Layout Renderer - turns a ClipLayoutPlan into an FFmpeg filter graph.

Each shot is trimmed from the source and framed with its own layout, then the
shots are concatenated back into one 9:16 stream:

    talking_head  full-frame crop that pans with the speaker
    two_shot      each person in their own panel, stacked
    screen_cam    screen (zoomed on the active area) over the webcam
    screen        whole frame over a blurred copy of itself

Also provides per-shot positions for captions, the title card and the
channel banner so they never sit on top of a face or cut across a seam.

Everything here is pure string/number math so it can be unit tested without
FFmpeg.
"""

import math
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Optional

from clip_engine.services.layout_analyzer import Box, ClipLayoutPlan, Emphasis, LayoutType, ShotLayout, ShotStyle
from clip_engine.services.shot_styles import parse_emphasis
from clip_engine.services.video_speed import speed_audio_filter, validate_video_speed

# Two people get equal space. Screen shares start with more room for the
# screen; a smaller webcam can move the seam farther down.
TWO_SHOT_TOP_RATIO = 0.5
SCREEN_CAM_TOP_RATIO = 0.6
MAX_SCREEN_CAM_TOP_RATIO = 0.7
# Never upscale a crop more than this (beyond it faces/text turn to mush).
MAX_UPSCALE = 2.6
# How much of a face-box height a person crop spans (head + shoulders).
PERSON_CROP_FACE_MULT = 3.2
# Where the face sits vertically inside a person crop (0 = top).
PERSON_FACE_Y = 0.40
# Margin around the webcam box kept out of the screen panel (share of its size).
AVOID_MARGIN = 0.15
# A screen crop is never narrower than this many source pixels on a 1920 px wide source
# (scaled with the source's width): on a 1080 px wide frame that is about x1.7, so 17.5 px
# screen text reaches about 30 px. It replaced a floor of 60% of the screen's height, which
# on a wide panel kept the zoom near x1 (16-18 px text).
REFERENCE_SOURCE_W = 1920
MIN_SCREEN_SOURCE_W = 620
# Shot styles also cap the crop here (x1.61 on 1080 wide, 17.5 px text -> 28 px).
SCREEN_READABLE_SOURCE_W = 670


def min_screen_source_w(src_w: int) -> float:
    """Narrowest screen crop (source px) for a source this wide."""
    return MIN_SCREEN_SOURCE_W * src_w / REFERENCE_SOURCE_W


def readable_screen_source_w(src_w: int) -> float:
    """Widest screen crop (source px) a shot style allows for a source this wide."""
    return SCREEN_READABLE_SOURCE_W * src_w / REFERENCE_SOURCE_W


def even(value: float) -> int:
    """Round down to an even integer (yuv420p needs even dimensions)."""
    return max(2, int(value) // 2 * 2)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def piecewise_expr(points: list[tuple[float, float]]) -> str:
    """Piecewise-linear FFmpeg expression of `t` through (t_sec, value) points."""
    if not points:
        return "0"
    points = sorted(points)
    expr = f"{points[-1][1]:.1f}"
    for (t0, v0), (t1, v1) in reversed(list(zip(points, points[1:]))):
        span = max(t1 - t0, 1e-3)
        expr = f"if(lt(t,{t1:.3f}),{v0:.1f}+({v1 - v0:.1f})*(t-{t0:.3f})/{span:.3f},{expr})"
    return expr


def step_expr(boundaries: list[float], values: list[float]) -> str:
    """Step-function expression: values[i] until boundaries[i], last value after."""
    expr = f"{values[-1]:.0f}"
    for boundary, value in reversed(list(zip(boundaries, values[:-1]))):
        expr = f"if(lt(t,{boundary:.3f}),{value:.0f},{expr})"
    return expr


# ------------------------------------------------------------------
# Crop geometry (all in source pixels)
# ------------------------------------------------------------------


def _fill_crop_path(
    shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int,
) -> tuple[int, int, list[tuple[float, float]], list[tuple[float, float]]]:
    """Crop size and its (t_sec, x) / (t_sec, y) keyframes in window time."""
    target = out_w / out_h
    if src_w / src_h > target:
        crop_h = even(src_h)
        crop_w = even(src_h * target)
    else:
        crop_w = even(src_w)
        crop_h = even(src_w / target)

    path = shot.focus_path or [(0, 0.5, 0.5)]
    xs, ys = [], []
    for t_ms, cx, cy in path:
        t = (shot.start_ms + t_ms) / 1000
        xs.append((t, _clamp(cx * src_w - crop_w / 2, 0, src_w - crop_w)))
        ys.append((t, _clamp(cy * src_h - crop_h * PERSON_FACE_Y, 0, src_h - crop_h)))
    return crop_w, crop_h, xs, ys


def fill_crop(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int, str, str]:
    """9:16 crop that follows the shot's focus path. Returns (w, h, x_expr, y_expr).

    Expressions are in window time (`t` before the piece's timestamps are
    reset), so the path is offset by the shot's start.
    """
    crop_w, crop_h, xs, ys = _fill_crop_path(shot, src_w, src_h, out_w, out_h)
    x_expr = piecewise_expr(xs) if crop_w < src_w else "0"
    y_expr = piecewise_expr(ys) if crop_h < src_h else "0"
    return crop_w, crop_h, x_expr, y_expr


def path_value_at(points: list[tuple[float, float]], t: float) -> float:
    """Value of piecewise_expr(points) at time t (held flat past either end)."""
    points = sorted(points)
    if t <= points[0][0]:
        return points[0][1]
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t < t1:
            return v0 + (v1 - v0) * (t - t0) / max(t1 - t0, 1e-3)
    return points[-1][1]


def _fit_rect(cx: float, cy: float, w: float, h: float, bounds: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Place a w x h rect centered on (cx, cy), shifted to stay inside bounds (x, y, w, h)."""
    bx, by, bw, bh = bounds
    w, h = min(w, bw), min(h, bh)
    x = _clamp(cx - w / 2, bx, bx + bw - w)
    y = _clamp(cy - h / 2, by, by + bh - h)
    return even(w), even(h), even(x), even(y)


def person_crop(
    face: Box,
    src_w: int,
    src_h: int,
    panel_w: int,
    panel_h: int,
    x_bounds: Optional[tuple[float, float]] = None,
) -> tuple[int, int, int, int]:
    """Head-and-shoulders crop for one person, at the panel's aspect ratio.

    `x_bounds` (source px) keeps the crop on this person's side of a
    two-shot so the neighbour doesn't bleed in. Near a frame edge the crop
    tightens (within MAX_UPSCALE) instead of pushing the face off-center.
    """
    aspect = panel_w / panel_h
    min_h = panel_h / MAX_UPSCALE
    x0, x1 = x_bounds or (0, src_w)
    fx, fy = face.cx * src_w, face.cy * src_h

    crop_h = _clamp(face.h * src_h * PERSON_CROP_FACE_MULT, min_h, src_h)
    crop_h = min(crop_h, max((x1 - x0) / aspect, min_h))
    # Keep the face between 25% and 58% of the panel height.
    crop_h = min(crop_h, max((src_h - fy) / (1 - 0.58), min_h), max(fy / 0.25, min_h))
    crop_w = crop_h * aspect

    bounds = (x0, 0, x1 - x0, src_h) if crop_w <= x1 - x0 else (0, 0, src_w, src_h)
    cy = fy + crop_h * (0.5 - PERSON_FACE_Y)
    return _fit_rect(fx, cy, crop_w, crop_h, bounds)


def cam_crop(cam: Box, face: Optional[Box], src_w: int, src_h: int, panel_w: int, panel_h: int) -> tuple[int, int, int, int]:
    """Crop inside the webcam overlay, centered on the face.

    At the panel's aspect when filling the panel stays within MAX_UPSCALE.
    A webcam too small for that keeps as much of the overlay as fits the
    panel at MAX_UPSCALE instead; `panel_fit` then letterboxes it over a
    blurred fill rather than blowing the face up to mush.
    """
    aspect = panel_w / panel_h
    bounds = (cam.x * src_w, cam.y * src_h, cam.w * src_w, cam.h * src_h)
    bw, bh = bounds[2], bounds[3]
    if bw / bh > aspect:
        crop_h, crop_w = bh, bh * aspect
    else:
        crop_w, crop_h = bw, bw / aspect
    if panel_w / crop_w > MAX_UPSCALE:
        crop_w, crop_h = min(bw, panel_w / MAX_UPSCALE), min(bh, panel_h / MAX_UPSCALE)
    fx = (face.cx if face else cam.cx) * src_w
    fy = (face.cy if face else cam.cy) * src_h
    return _fit_rect(fx, fy + crop_h * (0.5 - PERSON_FACE_Y), crop_w, crop_h, bounds)


def panel_fit(rect: tuple[int, int, int, int], panel_w: int, panel_h: int) -> Optional[tuple[int, int]]:
    """Scaled size of a crop that can't fill its panel within MAX_UPSCALE, else None."""
    w, h = rect[0], rect[1]
    fill = max(panel_w / w, panel_h / h)
    if fill <= MAX_UPSCALE * 1.02 and abs(w / h - panel_w / panel_h) <= 0.02 * panel_w / panel_h:
        return None
    scale = min(panel_w / w, panel_h / h, MAX_UPSCALE)
    return even(w * scale), even(h * scale)


def stacked_panel_heights(shot: ShotLayout, src_h: int, out_h: int) -> tuple[int, int]:
    """Return even top/bottom heights for one stacked shot.

    A webcam's source height limits how tall its destination can be before it
    must be enlarged beyond MAX_UPSCALE. Keep at least 30% for the webcam;
    panel_fit will letterbox overlays that are smaller still (or too narrow).
    The same seam is used by the graph and caption placement.
    """
    if shot.layout != LayoutType.SCREEN_CAM or shot.cam_box is None:
        top_h = even(out_h * TWO_SHOT_TOP_RATIO)
    else:
        preferred_bottom = out_h - even(out_h * SCREEN_CAM_TOP_RATIO)
        minimum_bottom = out_h - even(out_h * MAX_SCREEN_CAM_TOP_RATIO)
        webcam_budget = even(shot.cam_box.h * src_h * MAX_UPSCALE)
        bottom_h = max(minimum_bottom, min(preferred_bottom, webcam_budget))
        top_h = out_h - bottom_h
    return top_h, out_h - top_h


def screen_crop(
    screen: Optional[Box],
    focus: Optional[Box],
    src_w: int,
    src_h: int,
    panel_w: int,
    panel_h: int,
    avoid: Optional[Box] = None,
    readable: bool = False,
) -> tuple[int, int, int, int]:
    """Crop of the screen at the panel's aspect, covering the focus area if known.

    `avoid` (the webcam overlay) is slid out of the crop horizontally when the
    screen has room, so the webcam doesn't show twice.

    The crop is never narrower than MIN_SCREEN_SOURCE_W source pixels (scaled with the
    source's width), so the panel zooms to about 1.7x on a 1080-wide frame: text of 17.5 px
    reaches about 30 px. `readable` (the shot styles) also never lets the crop grow past
    SCREEN_READABLE_SOURCE_W, so a big focus box cannot turn the text back into mush, and
    punches in on the middle of the screen when no focus box is known. When the focus box
    is wider than that slice, the slice starts at the box's left edge (where text begins).
    """
    aspect = panel_w / panel_h
    screen = screen or Box(0, 0, 1, 1)
    bounds = (screen.x * src_w, screen.y * src_h, screen.w * src_w, screen.h * src_h)
    bw, bh = bounds[2], bounds[3]

    # Largest panel-aspect crop that fits the screen...
    if bw / bh > aspect:
        max_h, max_w = bh, bh * aspect
    else:
        max_w, max_h = bw, bw / aspect
    crop_w, crop_h = max_w, max_h
    cx, cy = bounds[0] + bw / 2, bounds[1] + bh / 2

    if focus is not None or readable:
        # ...shrunk to the focus area (padded), but never past MAX_UPSCALE and never
        # below the minimum source width, which keeps text readable.
        need_w = 0.0
        if focus is not None:
            fw, fh = focus.w * src_w * 1.1, focus.h * src_h * 1.1
            need_w = max(fw, fh * aspect)
            cx, cy = focus.cx * src_w, focus.cy * src_h
        min_w = min(max(panel_w / MAX_UPSCALE, min_screen_source_w(src_w)), max_w)
        crop_w = _clamp(need_w, min_w, max_w)
        if readable:
            cap_w = max(readable_screen_source_w(src_w), min_w)
            if focus is not None and focus.w * src_w > cap_w:
                # A pane wider than the readable slice: start at its left edge, where lines of
                # text and code begin, rather than showing the middle of every line.
                cx = focus.x * src_w + min(crop_w, cap_w) / 2
            crop_w = min(crop_w, cap_w)
        crop_h = crop_w / aspect
    w, h, x, y = _fit_rect(cx, cy, crop_w, crop_h, bounds)

    if avoid is not None:
        # Overlay boxes are estimates and overlays have borders/shadows: keep
        # a margin so no sliver of the webcam lands in the screen panel.
        mx, my = avoid.w * AVOID_MARGIN * src_w, avoid.h * AVOID_MARGIN * src_h
        ax0, ax1 = avoid.x * src_w - mx, (avoid.x + avoid.w) * src_w + mx
        ay0, ay1 = avoid.y * src_h - my, (avoid.y + avoid.h) * src_h + my
        if x < ax1 and x + w > ax0 and y < ay1 and y + h > ay0:
            on_right = avoid.cx * src_w > x + w / 2
            if on_right and ax0 - w >= bounds[0]:
                x = even(ax0 - w)          # webcam on the right: slide left
            elif not on_right and ax1 + w <= bounds[0] + bw:
                x = even(ax1)              # webcam on the left: slide right
            else:
                # No room to slide: narrow the crop to the webcam's edge if
                # that stays within MAX_UPSCALE, keeping the panel's aspect.
                room = (ax0 - bounds[0]) if on_right else (bounds[0] + bw - ax1)
                if room >= panel_w / MAX_UPSCALE:
                    new_w = even(room)
                    new_h = even(new_w / aspect)
                    x = even(bounds[0]) if on_right else even(ax1)
                    y = even(_clamp(y + (h - new_h) / 2, bounds[1], bounds[1] + bh - new_h))
                    w, h = new_w, new_h
        # A centered webcam leaves too little room on either side. Screen
        # shares often have usable content above it, so crop vertically before
        # allowing the same webcam to appear in both panels. Keep the output
        # resolution budget when choosing either side.
        if x < ax1 and x + w > ax0 and y < ay1 and y + h > ay0:
            min_h = panel_h / MAX_UPSCALE
            choices = []
            for top, bottom in ((bounds[1], ay0), (ay1, bounds[1] + bh)):
                available_h = bottom - top
                candidate_h = min(h, available_h, bw / aspect)
                if candidate_h < min_h:
                    continue
                candidate_w = candidate_h * aspect
                candidate_x = _clamp(cx - candidate_w / 2, bounds[0], bounds[0] + bw - candidate_w)
                candidate_y = _clamp(cy - candidate_h / 2, top, bottom - candidate_h)
                choices.append((candidate_h, (even(candidate_w), even(candidate_h), even(candidate_x), even(candidate_y))))
            if choices:
                _, (w, h, x, y) = max(choices, key=lambda choice: choice[0])
    return w, h, x, y


# ------------------------------------------------------------------
# Filter graph
# ------------------------------------------------------------------


@dataclass(frozen=True)
class ShotLook:
    """The two colours a styled shot draws itself: the line between stacked panels and the border of an inset
    webcam. The defaults are neutral; a theme (`clip_engine.themes`) sets its own through the caption style."""

    seam_color: str = "0x1C1C1E"
    inset_border_color: str = "0xFFFFFF"

    @classmethod
    def from_caption_style(cls, style: object) -> "ShotLook":
        """The look a caption style carries (`seam_color`, `inset_border_color`; None keeps the default)."""
        default = cls()
        return cls(
            seam_color=_ffmpeg_color(getattr(style, "seam_color", None)) or default.seam_color,
            inset_border_color=_ffmpeg_color(getattr(style, "inset_border_color", None)) or default.inset_border_color,
        )


def _ffmpeg_color(value: Optional[str]) -> Optional[str]:
    """`#RRGGBB` as FFmpeg's `0xRRGGBB`; None for no colour. Anything else is refused: the value lands in a filter graph."""
    if value is None:
        return None
    if len(value) != 7 or not value.startswith("#") or any(c not in "0123456789abcdefABCDEF" for c in value[1:]):
        raise ValueError(f"A look colour must be #RRGGBB, got {value!r}")
    return "0x" + value[1:].upper()


DEFAULT_LOOK = ShotLook()


def _crop(rect: tuple[int, int, int, int]) -> str:
    w, h, x, y = rect
    return f"crop={w}:{h}:{x}:{y}"


def letterbox_geometry(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """(scaled video height, y offset) of the fit layout."""
    scaled_h = min(out_h, even(out_w * src_h / src_w + 1))
    return scaled_h, (out_h - scaled_h) // 2


def shot_chain(
    i: int, shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int, landscape: bool = False,
    clock: Optional[tuple[int, int]] = None, look: ShotLook = DEFAULT_LOOK,
) -> str:
    """Filters from [t{i}] (a trimmed piece) to [v{i}] (framed, out_w x out_h).

    `clock` is (ms of this shot played in earlier pieces of it, ms it plays in all), so a slow move
    continues across the pieces that pacing cuts a shot into; None means the piece is the whole shot.
    """
    scale = "flags=lanczos"
    if landscape:
        # Within 1% of 16:9 (e.g. 1920x1088 encodes) a direct scale is invisible.
        if abs(src_w / src_h - out_w / out_h) < 0.01 * out_w / out_h:
            return f"[t{i}]scale={out_w}:{out_h}:{scale},setsar=1[v{i}]"
        # 4:3, vertical or other shapes: whole frame over a blurred fill of
        # itself instead of black bars.
        bg_w, bg_h = even(out_w // 4), even(out_h // 4)
        return (
            f"[t{i}]split=2[lb{i}][lf{i}];"
            f"[lb{i}]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,crop={bg_w}:{bg_h},"
            f"gblur=sigma=10,lutyuv=y=val-20,scale={out_w}:{out_h}[lbg{i}];"
            f"[lf{i}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:{scale}[lfg{i}];"
            f"[lbg{i}][lfg{i}]overlay=(W-w)/2:(H-h)/2,setsar=1[v{i}]"
        )
    if shot.layout == LayoutType.TALKING_HEAD:
        w, h, x_expr, y_expr = fill_crop(shot, src_w, src_h, out_w, out_h)
        return (
            f"[t{i}]crop=w={w}:h={h}:x='{x_expr}':y='{y_expr}',"
            f"scale={out_w}:{out_h}:{scale},setsar=1[v{i}]"
        )
    if is_styled(shot):
        return _styled_chain(i, shot, src_w, src_h, out_w, out_h, clock, look)

    top_h, bottom_h = stacked_panel_heights(shot, src_h, out_h)
    if shot.layout == LayoutType.TWO_SHOT and len(shot.people) >= 2:
        left, right = shot.people[0], shot.people[1]
        mid = (left.cx + right.cx) / 2 * src_w
        return (
            f"[t{i}]split=2[pa{i}][pb{i}];"
            f"[pa{i}]{_crop(person_crop(left, src_w, src_h, out_w, top_h, (0, mid)))},"
            f"scale={out_w}:{top_h}:{scale}[top{i}];"
            f"[pb{i}]{_crop(person_crop(right, src_w, src_h, out_w, bottom_h, (mid, src_w)))},"
            f"scale={out_w}:{bottom_h}:{scale}[bot{i}];"
            f"[top{i}][bot{i}]vstack=inputs=2,setsar=1[v{i}]"
        )
    if shot.layout == LayoutType.SCREEN_CAM and shot.cam_box is not None:
        cam_rect = cam_crop(shot.cam_box, shot.cam_face, src_w, src_h, out_w, bottom_h)
        fit = panel_fit(cam_rect, out_w, bottom_h)
        cam_panel = _cam_panel_chain(str(i), f"sb{i}", f"bot{i}", cam_rect, fit, out_w, bottom_h)
        return (
            f"[t{i}]split=2[sa{i}][sb{i}];"
            f"[sa{i}]{_crop(screen_crop(shot.screen_box, shot.screen_focus, src_w, src_h, out_w, top_h, shot.cam_box))},"
            f"scale={out_w}:{top_h}:{scale}[top{i}];"
            f"{cam_panel};"
            f"[top{i}][bot{i}]vstack=inputs=2,setsar=1[v{i}]"
        )

    # Fit: whole frame over a blurred, darkened fill of itself.
    scaled_h, overlay_y = letterbox_geometry(src_w, src_h, out_w, out_h)
    return (
        f"[t{i}]split=2[bi{i}][fi{i}];"
        f"{_blurred_fill(f'bi{i}', f'bg{i}', src_w, src_h, out_w, out_h)};"
        f"[fi{i}]scale={out_w}:{scaled_h}:{scale}[fg{i}];"
        f"[bg{i}][fg{i}]overlay=0:{overlay_y},setsar=1[v{i}]"
    )


def _blurred_fill(src_label: str, dst_label: str, src_w: int, src_h: int, out_w: int, out_h: int) -> str:
    """Filters from [src_label] to [dst_label]: the frame's middle, blurred and darkened, out_w x out_h."""
    bg_w = min(src_w, even(src_h * out_w / out_h))
    bg_h = min(src_h, even(src_w * out_h / out_w)) if bg_w == src_w else src_h
    return (
        f"[{src_label}]crop={bg_w}:{bg_h}:{(src_w - bg_w) // 2}:{(src_h - bg_h) // 2},"
        # Blur at quarter size then upscale: same look, ~16x cheaper than a
        # sigma-40 blur at full 1080x1920.
        f"scale={out_w // 4}:{out_h // 4},gblur=sigma=10,lutyuv=y=val-20,"
        f"scale={out_w}:{out_h}[{dst_label}]"
    )


def _cam_panel_chain(
    tag: str, src_label: str, dst_label: str, cam_rect: tuple[int, int, int, int],
    fit: Optional[tuple[int, int]], panel_w: int, panel_h: int,
) -> str:
    """Filters from [src_label] to [dst_label]: the webcam crop as a panel_w x panel_h picture.

    `tag` keeps the helper's intermediate labels unique within the graph.
    """
    scale = "flags=lanczos"
    if fit is None:
        return f"[{src_label}]{_crop(cam_rect)},scale={panel_w}:{panel_h}:{scale}[{dst_label}]"
    # Small webcam: show it at MAX_UPSCALE over a blurred fill of itself.
    fit_w, fit_h = fit
    bg_w, bg_h = even(panel_w // 4), even(panel_h // 4)
    return (
        f"[{src_label}]{_crop(cam_rect)},split=2[cb{tag}][cf{tag}];"
        f"[cb{tag}]scale={bg_w}:{bg_h}:force_original_aspect_ratio=increase,crop={bg_w}:{bg_h},"
        f"gblur=sigma=10,lutyuv=y=val-20,scale={panel_w}:{panel_h}[cbg{tag}];"
        f"[cf{tag}]scale={fit_w}:{fit_h}:{scale}[cfg{tag}];"
        f"[cbg{tag}][cfg{tag}]overlay={(panel_w - fit_w) // 2}:{(panel_h - fit_h) // 2}[{dst_label}]"
    )


# ------------------------------------------------------------------
# Shot styles (opt-in: shot_styles.choose_shot_style sets ShotLayout.shot_style)
# ------------------------------------------------------------------

# Geometry is in px of a 1080x1920 frame and scales with the output height.
STYLE_REF_H = 1920
# Panels start here: the hook card never reaches above it.
STYLE_TOP_Y = 300
# Panels, faces and insets end here: the apps' own UI covers the frame below it.
FACE_SAFE_BOTTOM_Y = 1330
# Caption centre of every styled shot.
STYLE_CAPTION_Y = 1380
# CUT: one band, centred on the letterbox band of a 16:9 source.
CUT_BAND_Y, CUT_BAND_H = 640, 680
# STACK: screen height inside the 300-1330 stack, by emphasis; the camera gets the rest.
STACK_SCREEN_H = {Emphasis.SCREEN: 600, Emphasis.BOTH: 540, Emphasis.FACE: 480}
# A webcam panel keeps at least this share of the stack (panel_fit letterboxes smaller ones).
STACK_MIN_CAM_SHARE = 0.3
SEAM_H = 6
# INSET: a square camera in the bottom-left corner of the screen panel.
INSET_SIZE = {Emphasis.SCREEN: 400, Emphasis.BOTH: 620, Emphasis.FACE: 620}
INSET_X, INSET_BOTTOM_GAP = 40, 30
INSET_BORDER, INSET_RADIUS = 6, 28
# The rounded masks are one frame looped; their rate only has to be valid.
MASK_FPS = 30
MASK_FRAME_S = 0.034

# Hook card: the card lies over the frame down to y 630 (plus its shadow) while it is up.
# Footage composed under it (ShotLayout.card_safe) starts here, which is where a CUT band starts anyway.
CARD_CLEAR_Y = CUT_BAND_Y
# The camera inset of a card-safe inset: the screen band is only 690 px high, so the inset is smaller.
INSET_BAND_SIZE = 300

# Slow moves. Crop sizes are shares of the framing the
# shot had, so a move never goes wider than the framing a viewer was already given, except a focus on a big thing.
# A calm hold pushes in this far over its length; the second framing of a long hold is a tight punch-in.
PUSH_SCALE = 0.93
PUNCH_START_SCALE, PUNCH_END_SCALE = 0.84, 0.78
# Focus on a thing being talked about: padded box, never upscaled past the engine-wide cap (MAX_UPSCALE; a number or a
# button on a 1080p screen still reads at x2.6), at most this wide in source px on a 1920 px source, ramped in over
# FOCUS_RAMP_MS and then drifting in a little further until the beat ends.
FOCUS_PAD = 1.18
FOCUS_MAX_UPSCALE = MAX_UPSCALE
FOCUS_WIDE_SOURCE_W = 960
FOCUS_RAMP_MS = 900
FOCUS_HOLD_SCALE = 0.95
# A move whose crop differs from the framing by less than this share is no move.
MOVE_MIN_CHANGE = 0.02
# Supersampling keeps a slow move from shimmering: FFmpeg rounds a crop's origin to whole pixels, so the moving crop
# is scaled to this many times the panel, cropped, then scaled down by area. Dropped when it would make a huge canvas.
MOVE_SUPERSAMPLE = 2
MOVE_MAX_CANVAS_W = 3600

# Fill the vertical frame. The 300-1330 band left a third
# of the frame as blurred fill and put a face in a 16:9 strip; a directed shot uses the whole 1080x1920 instead:
#   face beat    the camera fills the frame, the face's bottom edge above FACE_SAFE_BOTTOM_Y;
#   screen beat  the camera on top (FILL_FACE_TOP_H), the screen under it to the bottom of the frame, scaled so the
#                thing being talked about is shown whole and ends above the caption band;
#   under the card  the screen from CARD_CLEAR_Y down with a small camera inset placed clear of that thing.
# A webcam overlay is small (about 345 px tall on a 1080p stream), so a face that fills the frame is upscaled about x5.6;
# the cap is set for that (a webcam that needs more gives a shorter picture, _fill_face, or the band).
FILL_FACE_MAX_UPSCALE = 6.2
# Share of the webcam box trimmed from each side before a camera crop fills a panel: the box the vision call returns
# takes in the overlay's border, which would show as a coloured line along the frame's edge.
FILL_CAM_BORDER_TRIM = 0.025
# A face beat whose webcam cannot fill the whole height keeps the tallest picture that does, ending no higher than
# this (1920 reference): the blurred strip under it lies behind the captions (1240 on) and the app's controls.
FILL_FACE_MIN_BOTTOM_Y = 1560
# The camera picture above a screen, by the beat's emphasis (a "both" beat gives the face more of the frame; 820 keeps
# a 345 px tall webcam within MAX_UPSCALE).
FILL_FACE_TOP_H = {Emphasis.SCREEN: 620, Emphasis.BOTH: 820, Emphasis.FACE: 820}
# Where the screen runs out before the bottom of the frame, the camera picture grows in these steps up to this height.
FILL_FACE_GROW_STEP = 40
FILL_FACE_TOP_MAX_H = 900
# Under the hook card a frame-filling camera starts lower, in these steps, until the face clears the card: all of it
# but its top FILL_CARD_FOREHEAD_SHARE (a face box runs from the hairline; the card may lie over the forehead, never
# over the eyes).
FILL_CARD_FACE_STEP = 8
FILL_CARD_FOREHEAD_SHARE = 0.25
# The thing being talked about ends above this y: a two-line caption band reaches 1240.
FILL_LINE_BOTTOM_Y = 1230
# ... and starts at least this far below the camera picture above it.
FILL_LINE_CONTEXT = 40
# Width padding around the thing (share of its width): it is shown whole with a little margin.
FILL_LINE_PAD = 1.08
# The screen is never shown wider than this many source px on a 1920 px source (x0.9 on a 1080 px frame), so a very
# wide thing is cut at its right end rather than shrunk to unreadable text. A thing wider than that starts at its left
# edge, where lines of text begin. The director's brief asks for boxes that fit (shot_direction.EDITING_BRIEF).
FILL_WIDEST_SOURCE_W = 1200
# The move onto the thing starts this much wider (share of the final width) and ends this much tighter, never so tight
# that the thing stops being whole.
FILL_PULL_SCALE = 0.9
FILL_DRIFT_SCALE = 0.96

XYWH = tuple[int, int, int, int]
Crop = tuple[int, int, int, int]  # (w, h, x, y) in source px, as the crop filter takes it


@dataclass(frozen=True)
class PanelMove:
    """A slow move of one panel's crop: `start` to `mid` over `ramp_ms` (0 means the whole shot), then on to `end` over
    the rest of the shot. Both legs ease in and out; a calm hold has mid == end."""

    start: Crop
    mid: Crop
    end: Crop
    ramp_ms: int = 0


@dataclass(frozen=True)
class StylePanel:
    """One picture of a styled shot."""

    kind: str                # "screen" | "cam"
    crop: tuple[int, int, int, int]  # (w, h, x, y) in source px, as the crop filter takes it
    slot: XYWH               # the output area the panel owns
    dest: XYWH               # where the picture lands (smaller than the slot for a letterboxed webcam)
    fit: Optional[tuple[int, int]] = None  # panel_fit size when the webcam can't fill its slot
    inset: bool = False      # drawn over the screen with a rounded border
    move: Optional[PanelMove] = None  # the crop moves slowly (a directed shot); `crop` is then the framing it began from


@dataclass(frozen=True)
class StyleLayout:
    style: str
    panels: tuple[StylePanel, ...]
    seam_y: Optional[int] = None  # y of the line between stacked panels


def _px(value: float, out_h: int) -> int:
    """A 1920-high reference length on this output, even."""
    return even(value * out_h / STYLE_REF_H)


def is_styled(shot: ShotLayout) -> bool:
    """Whether shot_chain draws this shot in one of the shot styles (it needs a webcam box)."""
    return bool(shot.shot_style) and shot.layout == LayoutType.SCREEN_CAM and shot.cam_box is not None


def style_footage_span(shot: ShotLayout, out_h: int, src_w: int = 0, src_h: int = 0, out_w: int = 0) -> tuple[int, int]:
    """(top, bottom) output y of a styled shot's footage. A fill-frame shot's span depends on its crops, so it needs the
    source and output sizes."""
    if shot.fill_frame:
        if not (src_w and src_h and out_w):
            raise ValueError("A fill-frame shot's footage span needs the source and output sizes")
        panels = [p for p in style_layout(shot, src_w, src_h, out_w, out_h).panels if not p.inset]
        return min(p.dest[1] for p in panels), max(p.dest[1] + p.dest[3] for p in panels)
    if shot.shot_style in (ShotStyle.CUT_CAMERA, ShotStyle.CUT_SCREEN):
        top = _px(CUT_BAND_Y, out_h)
        return top, top + _px(CUT_BAND_H, out_h)
    top = _px(CARD_CLEAR_Y if shot.card_safe else STYLE_TOP_Y, out_h)
    return top, _px(FACE_SAFE_BOTTOM_Y, out_h)


def clamp_crop(rect: tuple[int, int, int, int], src_w: int, src_h: int) -> tuple[int, int, int, int]:
    """Pull a (w, h, x, y) crop inside a src_w x src_h source: the one clamp every styled crop
    goes through. Size is capped at the source (even where it can be), the origin is then
    moved so the crop ends at or before the source edge. Origins may be 0 (`even` is for
    sizes: its floor of 2 pushes a crop off the top/left edge)."""
    w, h, x, y = rect
    w, h = min(w, max(2, src_w // 2 * 2), src_w), min(h, max(2, src_h // 2 * 2), src_h)
    x = max(0, min(x, src_w - w)) // 2 * 2
    y = max(0, min(y, src_h - h)) // 2 * 2
    return w, h, x, y


def _scaled_crop(crop: Crop, scale: float, anchor: tuple[float, float], bounds: tuple[float, float, float, float],
                 panel_w: int, max_upscale: float = MAX_UPSCALE) -> Crop:
    """The crop shrunk to `scale` of its size around `anchor` (source px: the point that keeps its place in the
    picture), inside `bounds`, never so small that the panel needs more than `max_upscale` to fill."""
    w, h, x, y = crop
    scale = max(scale, panel_w / max_upscale / w) if w else scale
    if scale >= 1:
        return crop
    cx, cy = x + w / 2, y + h / 2
    ax, ay = anchor
    return _fit_rect(ax + (cx - ax) * scale, ay + (cy - ay) * scale, w * scale, h * scale, bounds)


def _differs(a: Crop, b: Crop) -> bool:
    """Whether two crops differ by more than MOVE_MIN_CHANGE of the first's size in size or position."""
    return (abs(a[0] - b[0]) > MOVE_MIN_CHANGE * a[0] or abs(a[1] - b[1]) > MOVE_MIN_CHANGE * a[1]
            or abs(a[2] - b[2]) > MOVE_MIN_CHANGE * a[0] or abs(a[3] - b[3]) > MOVE_MIN_CHANGE * a[1])


def _calm_move(crop: Crop, panel_w: int, bounds: tuple[float, float, float, float],
               anchor: tuple[float, float], part: int, max_upscale: float = MAX_UPSCALE) -> Optional[PanelMove]:
    """A hold's slow move. Framings alternate by `part`: a gentle push in, a tight punch-in (the cut that re-frames a
    long hold or a jump cut), a pull back out, another punch-in. None when the crop has no room to move."""
    def scaled(scale: float) -> Crop:
        return _scaled_crop(crop, scale, anchor, bounds, panel_w, max_upscale)

    kind = part % 4
    if kind == 0:
        start, end = crop, scaled(PUSH_SCALE)
    elif kind == 2:
        start, end = scaled(PUSH_SCALE), crop
    else:
        start, end = scaled(PUNCH_START_SCALE), scaled(PUNCH_END_SCALE)
    return PanelMove(start, end, end) if _differs(start, end) else None


def _clear_of(crop: Crop, cam: Optional[tuple[float, float, float, float]],
              bounds: tuple[float, float, float, float]) -> Optional[Crop]:
    """The crop moved off the webcam overlay (`cam` is x0, y0, x1, y1 with its margin) inside `bounds`, or None when
    it cannot be, so a zoom never shows the webcam a second time."""
    if cam is None:
        return crop
    w, h, x, y = crop
    cx0, cy0, cx1, cy1 = cam
    if not (x < cx1 and x + w > cx0 and y < cy1 and y + h > cy0):
        return crop
    bx, by, bw, bh = bounds
    for nx, ny in ((cx0 - w, y), (cx1, y), (x, cy0 - h), (x, cy1)):
        if bx <= nx and nx + w <= bx + bw and by <= ny and ny + h <= by + bh:
            return even(w), even(h), even(nx), even(ny)
    return None


def _focus_move(
    box: Box, base: Crop, slot: XYWH, src_w: int, src_h: int, bounds: tuple[float, float, float, float],
    cam: Optional[tuple[float, float, float, float]], part: int,
) -> Optional[PanelMove]:
    """The camera moves onto the thing the speaker is talking about (`box`, normalized to the source frame).

    The target crop has the panel's aspect, holds the padded box, is never narrower than FOCUS_MAX_UPSCALE allows nor
    wider than FOCUS_WIDE_SOURCE_W, and stays off the webcam. The first framing of the beat ramps from the shot's
    base crop onto it and then drifts a little further in; later framings of the same beat start on it. None when the
    box is not on the screen, sits on the webcam or the move would be too small to see.
    """
    panel_w, panel_h = slot[2], slot[3]
    aspect = panel_w / panel_h
    bx, by, bw, bh = box.x * src_w, box.y * src_h, box.w * src_w, box.h * src_h
    cx, cy = bx + bw / 2, by + bh / 2
    sx, sy, sw, sh = bounds
    if not (sx <= cx <= sx + sw and sy <= cy <= sy + sh):
        return None
    if cam is not None:
        overlap_w = min(bx + bw, cam[2]) - max(bx, cam[0])
        overlap_h = min(by + bh, cam[3]) - max(by, cam[1])
        if overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h > 0.4 * bw * bh:
            return None
    need_w = max(bw * FOCUS_PAD, bh * FOCUS_PAD * aspect)
    widest = min(FOCUS_WIDE_SOURCE_W * src_w / REFERENCE_SOURCE_W, sw, sh * aspect)
    width = _clamp(need_w, min(panel_w / FOCUS_MAX_UPSCALE, widest), widest)
    target = _clear_of(_fit_rect(cx, cy, width, width / aspect, bounds), cam, bounds)
    if target is None:
        return None
    target = clamp_crop(target, src_w, src_h)
    hold = _scaled_crop(target, FOCUS_HOLD_SCALE, (target[2] + target[0] / 2, target[3] + target[1] / 2), bounds,
                        panel_w, FOCUS_MAX_UPSCALE)
    if part == 0:
        return PanelMove(base, target, hold, FOCUS_RAMP_MS) if _differs(base, target) else None
    # A later framing of the same beat stays on the thing (it must not jump back to the screen's own centre).
    return PanelMove(target, hold, hold)


def _px_rect(box: Box, src_w: int, src_h: int) -> tuple[float, float, float, float]:
    return box.x * src_w, box.y * src_h, box.w * src_w, box.h * src_h


def _look_target(box: Optional[Box], src_w: int, src_h: int,
                 cam: Optional[tuple[float, float, float, float]]) -> Optional[tuple[float, float, float, float]]:
    """The thing being talked about as (x, y, w, h) source px, or None when there is none, its middle is off the
    source frame, or it lies mostly on the webcam overlay (`cam` is x0, y0, x1, y1 with its margin).

    The vision call's screen box is not a limit: it is rough, and in one real run it ended left of a thumbnail that sat
    partly under the stream's right-hand panels, so the named thumbnail was dropped and its
    neighbour was framed instead. The director saw the frame and named the thing; the webcam check still keeps it off the
    camera."""
    if box is None:
        return None
    bx, by, bw, bh = _px_rect(box, src_w, src_h)
    if not (0 <= bx + bw / 2 <= src_w and 0 <= by + bh / 2 <= src_h):
        return None
    if cam is not None:
        overlap_w = min(bx + bw, cam[2]) - max(bx, cam[0])
        overlap_h = min(by + bh, cam[3]) - max(by, cam[1])
        if overlap_w > 0 and overlap_h > 0 and overlap_w * overlap_h > 0.4 * bw * bh:
            return None
    return bx, by, bw, bh


def fill_cam_crop(
    cam: tuple[float, float, float, float], face: Optional[tuple[float, float, float, float]],
    panel_w: int, panel_h: int, max_upscale: float, face_bottom_max: float,
) -> Optional[Crop]:
    """Camera crop (w, h, x, y; source px) that FILLS a panel_w x panel_h panel, never letterboxed.

    `cam` and `face` are (x, y, w, h) source px. The crop has the panel's aspect, is as large as the webcam allows,
    centres the face across and puts it PERSON_FACE_Y down where the webcam leaves room. The face's bottom edge lands no
    lower than `face_bottom_max` (panel px): when the largest crop would put it lower, the crop tightens (the face moves
    up in the picture). None when filling the panel needs more than `max_upscale`.
    """
    cx, cy, cw, ch = cam
    aspect = panel_w / panel_h
    w, h = (ch * aspect, ch) if cw / ch > aspect else (cw, cw / aspect)
    fx = face[0] + face[2] / 2 if face else cx + cw / 2
    fy = face[1] + face[3] / 2 if face else cy + ch / 2
    share = face_bottom_max / panel_h
    if face is not None and share < 1:
        face_bottom = face[1] + face[3]
        # A crop ending at the webcam's bottom edge puts the face's bottom at (fb - y) / h of the picture.
        h = min(h, (cy + ch - face_bottom) / (1 - share))
        w = h * aspect
    if w <= 0 or h <= 0 or panel_w / w > max_upscale * 1.001:
        return None
    w, h = even(w), even(h)  # sizes first: the face's place is worked out on the size the crop really has
    if face is not None and share < 1:
        # An even origin must exist between the face's limit and the webcam's bottom edge: tighten by 2 px until it does.
        while h > 2 and math.ceil((face[1] + face[3] - share * h) / 2) * 2 + h > cy + ch:
            h -= 2
        w = even(h * aspect)
        if panel_w / w > max_upscale * 1.001:
            return None
    y = fy - h * PERSON_FACE_Y
    if face is not None and share < 1:
        y = max(y, face[1] + face[3] - share * h)
    x = _clamp(fx - w / 2, cx, cx + cw - w)
    y = _clamp(y, cy, cy + ch - h)
    # Rounded down to even, an origin could drop the face a pixel below its limit: round it up when that still fits.
    y_even = math.ceil(y / 2) * 2
    return w, h, even(x), y_even if y_even + h <= cy + ch else int(y) // 2 * 2


@dataclass(frozen=True)
class FillScreen:
    """The screen picture of a fill-frame shot: its crop, its slot on the output, the source area a move may use, the
    point a move keeps in place and where the thing being talked about lands on the output (x, y, w, h), if any."""

    crop: Crop
    slot: XYWH
    bounds: tuple[float, float, float, float]
    anchor: tuple[float, float]
    target: Optional[tuple[float, float, float, float]]
    look: Optional[XYWH]


def fill_screen(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int, top: int,
                cam: Optional[tuple[float, float, float, float]]) -> FillScreen:
    """The screen from output y `top` down to the bottom of the frame.

    With a thing to look at, the scale shows it whole (FILL_LINE_PAD), never wider than FILL_WIDEST_SOURCE_W nor tighter
    than MAX_UPSCALE, and it lands as low as it may (its bottom at FILL_LINE_BOTTOM_Y, above the captions) so the
    screen below it reaches the bottom of the frame. Without one, the readable slice around the screen's focus. Across,
    the crop stays on the screen; up and down it may use the whole source (the stream's own bars), but never the rows of
    the webcam overlay (`cam`: x0, y0, x1, y1 with its margin). Where the source ends first the picture ends and the
    blurred fill shows below it.
    """
    sx, sy, sw, sh = _px_rect(shot.screen_box or Box(0, 0, 1, 1), src_w, src_h)
    line_bottom = _px(FILL_LINE_BOTTOM_Y, out_h)
    context = _px(FILL_LINE_CONTEXT, out_h)
    target = _look_target(shot.look_box, src_w, src_h, cam)
    widest = min(sw, FILL_WIDEST_SOURCE_W * src_w / REFERENCE_SOURCE_W)
    # Across, the crop stays on the screen, widened to take in the whole thing talked about: the vision call's screen
    # box is as rough as its webcam box, and a thing past its edge was cut or pushed out of the picture.
    h_lo, h_hi = sx, sx + sw
    if target is not None:
        margin = target[2] * (FILL_LINE_PAD - 1) / 2
        h_lo = max(0.0, min(h_lo, target[0] - margin))
        h_hi = min(float(src_w), max(h_hi, target[0] + target[2] + margin))
        widest = min(h_hi - h_lo, FILL_WIDEST_SOURCE_W * src_w / REFERENCE_SOURCE_W)
    if target is not None:
        bx, by, bw, bh = target
        scale = out_w / max(bw * FILL_LINE_PAD, 1.0)
        scale = min(scale, (line_bottom - top - context) / max(bh, 1.0))  # a tall thing fits under the picture above
        ax, ay = bx + bw / 2, by + bh / 2
    else:
        scale = out_w / min(readable_screen_source_w(src_w), sw)
        focus = shot.screen_focus
        ax, ay = (focus.cx * src_w, focus.cy * src_h) if focus is not None else (sx + sw / 2, sy + sh / 2)
    scale = _clamp(scale, out_w / widest, MAX_UPSCALE)
    crop_w = out_w / scale
    if target is not None and target[2] * FILL_LINE_PAD > crop_w:
        x = target[0] - target[2] * (FILL_LINE_PAD - 1) / 2  # wider than the picture: from its left edge, where text begins
    else:
        x = ax - crop_w / 2
    x = _clamp(x, h_lo, h_hi - crop_w)
    # Up and down: the whole source, less the webcam's rows when the crop's columns reach it. A crop that can slide
    # sideways off the webcam's columns (keeping the thing whole) does that first, so it keeps every row.
    v_top, v_bottom = 0.0, float(src_h)
    if cam is not None and x < cam[2] and x + crop_w > cam[0]:
        for slid in (cam[0] - crop_w, cam[2]):
            inside = h_lo <= slid <= h_hi - crop_w
            whole = target is None or (slid <= target[0] and target[0] + target[2] <= slid + crop_w)
            if inside and whole:
                x = slid
                break
    if cam is not None and x < cam[2] and x + crop_w > cam[0]:
        if ay >= cam[3]:
            v_top = max(v_top, cam[3])
        elif ay <= cam[1]:
            v_bottom = min(v_bottom, cam[1])
    # Where the thing's middle lands: low enough that the screen fills the frame, its bottom above the captions.
    if target is not None:
        half = target[3] * scale / 2
        land = max(line_bottom - half, top + context + half)
    else:
        land = (top + line_bottom) / 2
    y = ay - (land - top) / scale
    if target is None:
        y = min(y, v_bottom - (out_h - top) / scale)  # nothing named: reaching the bottom of the frame comes first
    y = max(v_top, y)
    rows = min((out_h - top) / scale, v_bottom - y)
    panel_h = max(2, min(out_h - top, even(rows * scale)))
    crop = clamp_crop((even(crop_w), even(panel_h / scale), even(x), even(y)), src_w, src_h)
    look = None
    if target is not None:
        bx, by, bw, bh = target
        look = (round((bx - crop[2]) * scale), round(top + (by - crop[3]) * scale), round(bw * scale), round(bh * scale))
    return FillScreen(crop, (0, top, out_w, panel_h), (h_lo, v_top, h_hi - h_lo, v_bottom - v_top), (ax, ay), target, look)


def _widened(crop: Crop, factor: float, bounds: tuple[float, float, float, float]) -> Crop:
    """The crop `factor` (> 1) times larger around its middle, at its own aspect, as large as `bounds` allow."""
    w, h, x, y = crop
    aspect = w / h
    bx, by, bw, bh = bounds
    new_w = min(w * factor, bw, bh * aspect)
    new_w = max(new_w, w)
    return _fit_rect(x + w / 2, y + h / 2, new_w, new_w / aspect, bounds)


def _fill_screen_move(screen: FillScreen, part: int) -> Optional[PanelMove]:
    """The move of a fill-frame screen picture. Onto the thing being talked about: the first framing comes in from a
    little wider (FILL_PULL_SCALE) over FOCUS_RAMP_MS and then drifts in, but never so far that the thing is cut; later
    framings of the same beat drift in or back out on it. Without a thing, the calm moves of every hold."""
    crop = screen.crop
    if screen.target is None:
        center = (crop[2] + crop[0] / 2, crop[3] + crop[1] / 2)
        return _calm_move(crop, screen.slot[2], screen.bounds, center, part)
    bx, _, bw, _ = screen.target
    drift = max(FILL_DRIFT_SCALE, min(1.0, bw * 1.01 / crop[0]))
    anchor = (bx + bw / 2, crop[3] + crop[1] / 2)
    tight = _scaled_crop(crop, drift, anchor, screen.bounds, screen.slot[2])
    if part == 0:
        wide = _widened(crop, 1 / FILL_PULL_SCALE, screen.bounds)
        if _differs(wide, crop):
            return PanelMove(wide, crop, tight, FOCUS_RAMP_MS)
        return PanelMove(crop, tight, tight) if _differs(crop, tight) else None
    if not _differs(crop, tight):
        return None
    return PanelMove(crop, tight, tight) if part % 2 else PanelMove(tight, crop, crop)


def _fill_inset(look: Optional[XYWH], top: int, out_w: int, out_h: int) -> Optional[tuple[int, int, int]]:
    """(x, y, size) of the camera inset over a fill-frame screen under the card: in the first corner of the screen's
    visible part (top right, top left, bottom left, bottom right) that does not cover the thing being talked about,
    bottom left when nothing is named. None when every corner would cover it: the thing comes first."""
    size, gap = _px(INSET_BAND_SIZE, out_h), _px(INSET_BOTTOM_GAP, out_h)
    left, right = _px(INSET_X, out_h), out_w - _px(INSET_X, out_h) - size
    upper, lower = top + gap, _px(FACE_SAFE_BOTTOM_Y, out_h) - gap - size
    corners = [(right, upper), (left, upper), (left, lower), (right, lower)]
    if look is None:
        return left, lower, size
    lx, ly, lw, lh = look
    for x, y in corners:
        if not (x - gap < lx + lw and x + size + gap > lx and y - gap < ly + lh and y + size + gap > ly):
            return x, y, size
    return None


def _fill_style_layout(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> Optional[StyleLayout]:
    """A directed shot on the whole vertical frame, or None when this source cannot fill it (the
    caller then draws the band composition).

        CUT camera     the camera fills the frame; under the card too, which then lies over the top of the head
        CUT screen     the screen from the top (from CARD_CLEAR_Y under the card) to the bottom of the frame
        STACK / INSET  the camera on top (FILL_FACE_TOP_H by emphasis), a seam, the screen under it; under the
                       card the screen from CARD_CLEAR_Y with a small camera inset clear of the thing talked about

    Panels are reported screen first, camera second, like a classic stack, whatever their order on the frame.
    """
    style, cam = shot.shot_style, shot.cam_box
    if cam is None:
        return None
    # The webcam box includes the overlay's own border; a crop that fills the frame trims it off.
    raw = _px_rect(cam, src_w, src_h)
    trim_x, trim_y = raw[2] * FILL_CAM_BORDER_TRIM, raw[3] * FILL_CAM_BORDER_TRIM
    cam_px = (raw[0] + trim_x, raw[1] + trim_y, raw[2] - 2 * trim_x, raw[3] - 2 * trim_y)
    face_px = _px_rect(shot.cam_face, src_w, src_h) if shot.cam_face is not None else None
    cam_avoid = (
        raw[0] - raw[2] * AVOID_MARGIN, raw[1] - raw[3] * AVOID_MARGIN,
        raw[0] + raw[2] * (1 + AVOID_MARGIN), raw[1] + raw[3] * (1 + AVOID_MARGIN),
    )
    emphasis = parse_emphasis(shot.emphasis)

    def face_anchor(crop: Crop) -> tuple[float, float]:
        if face_px is not None:
            return face_px[0] + face_px[2] / 2, face_px[1] + face_px[3]  # the chin stays put: a push never lowers it
        return crop[2] + crop[0] / 2, crop[3] + crop[1] * PERSON_FACE_Y

    if style == ShotStyle.CUT_CAMERA:
        safe_bottom = _px(FACE_SAFE_BOTTOM_Y, out_h)
        moving = shot.moving

        def face_move(crop: Crop) -> Optional[PanelMove]:
            return _calm_move(crop, out_w, cam_px, face_anchor(crop), shot.part, FILL_FACE_MAX_UPSCALE) if moving else None

        top = 0
        if shot.card_safe:
            # Under the card the face must clear it through every framing of its move (a push or a
            # punch-in anchored on the chin grows the face upward, behind the card); a move no start keeps clear is
            # dropped before the frame is. Without a face box nobody knows where the eyes are: the band.
            if face_px is None:
                return None
            card_bottom = _px(CARD_CLEAR_Y, out_h)
            below = _face_below_card(cam_px, face_px, out_w, out_h, card_bottom, safe_bottom, face_move)
            if below is None and moving:
                moving = False
                below = _face_below_card(cam_px, face_px, out_w, out_h, card_bottom, safe_bottom, face_move)
            if below is None:
                return None
            top = below
        filled = _fill_face(cam_px, face_px, out_w, out_h, top, safe_bottom)
        if filled is None:
            return None
        crop, height = filled
        move = face_move(crop)
        slot = (0, top, out_w, height)
        return StyleLayout(style, (StylePanel("cam", clamp_crop(crop, src_w, src_h), slot, slot, move=move),))

    def screen_panel(top: int) -> tuple[StylePanel, FillScreen]:
        screen = fill_screen(shot, src_w, src_h, out_w, out_h, top, cam_avoid)
        move = _fill_screen_move(screen, shot.part) if shot.moving else None
        return StylePanel("screen", screen.crop, screen.slot, screen.slot, move=move), screen

    card_top = _px(CARD_CLEAR_Y, out_h)
    if style == ShotStyle.CUT_SCREEN:
        panel, _ = screen_panel(card_top if shot.card_safe else 0)
        return StyleLayout(style, (panel,))

    if shot.card_safe:
        panel, screen = screen_panel(card_top)
        corner = _fill_inset(screen.look, card_top, out_w, out_h)
        if corner is None:
            return StyleLayout(ShotStyle.CUT_SCREEN, (panel,))
        x, y, size = corner
        crop = clamp_crop(cam_crop(cam, shot.cam_face, src_w, src_h, size, size), src_w, src_h)
        fit = panel_fit(crop, size, size)
        w, h = fit or (size, size)
        camera = StylePanel("cam", crop, (x, y, size, size), (x, y + size - h, w, h), fit, inset=True)
        return StyleLayout(ShotStyle.INSET, (panel, camera))

    face_h = _px(FILL_FACE_TOP_H[emphasis], out_h)
    # A webcam too short to fill a "both" beat's taller picture within MAX_UPSCALE gets the tallest picture it can
    # fill, down to a screen beat's (a measured 576x305 box used to send every "both" beat, and every gap
    # in the director's beats, back to the band).
    floor_h = _px(min(FILL_FACE_TOP_H.values()), out_h)
    while face_h - _px(FILL_FACE_GROW_STEP, out_h) >= floor_h \
            and fill_cam_crop(cam_px, face_px, out_w, face_h, MAX_UPSCALE, face_h) is None:
        face_h -= _px(FILL_FACE_GROW_STEP, out_h)
    panel, screen = screen_panel(face_h)
    # Where the screen runs out before the bottom of the frame (the webcam's rows above a low line, a wide thing shown
    # small), the camera picture grows and pushes the screen down, while the thing still ends above the captions and
    # the camera still fills its picture within MAX_UPSCALE.
    line_bottom = _px(FILL_LINE_BOTTOM_Y, out_h)
    taller = face_h + _px(FILL_FACE_GROW_STEP, out_h)
    while panel.dest[1] + panel.dest[3] < out_h and taller <= _px(FILL_FACE_TOP_MAX_H, out_h):
        if fill_cam_crop(cam_px, face_px, out_w, taller, MAX_UPSCALE, taller) is None:
            break
        bigger, bigger_screen = screen_panel(taller)
        if bigger_screen.look is not None and bigger_screen.look[1] + bigger_screen.look[3] > line_bottom:
            break
        if bigger.dest[1] + bigger.dest[3] <= panel.dest[1] + panel.dest[3]:
            break
        face_h, panel, screen = taller, bigger, bigger_screen
        taller += _px(FILL_FACE_GROW_STEP, out_h)
    slot = (0, 0, out_w, face_h)
    crop = fill_cam_crop(cam_px, face_px, out_w, face_h, MAX_UPSCALE, face_h)
    if crop is None:
        return None
    crop = clamp_crop(crop, src_w, src_h)
    move = None
    if shot.moving:
        move = _calm_move(crop, out_w, cam_px, face_anchor(crop), shot.part)
    camera = StylePanel("cam", crop, slot, slot, move=move)
    return StyleLayout(ShotStyle.STACK, (panel, camera), seam_y=face_h)


def _fill_face(cam: tuple[float, float, float, float], face: Optional[tuple[float, float, float, float]],
               out_w: int, out_h: int, top: int, safe_bottom: int) -> Optional[tuple[Crop, int]]:
    """(crop, picture height) of a face beat's camera filling the frame from output y `top` down.

    The whole height when the webcam allows it within FILL_FACE_MAX_UPSCALE with the face's bottom above
    `safe_bottom`. Otherwise the tallest picture that does (FILL_CARD_FACE_STEP apart), ending no higher than
    FILL_FACE_MIN_BOTTOM_Y: the blurred strip under it then lies behind the captions and the app's own controls. The
    vision call's webcam box is rough, and a speaker's face often sits low in a webcam, so a box a few rows short used to
    send the whole beat back to the 16:9 band. None when not even that fits.
    """
    step = max(2, _px(FILL_CARD_FACE_STEP, out_h))
    lowest = _px(FILL_FACE_MIN_BOTTOM_Y, out_h)
    for bottom in range(out_h, lowest - 1, -step):
        crop = fill_cam_crop(cam, face, out_w, bottom - top, FILL_FACE_MAX_UPSCALE, safe_bottom - top)
        if crop is not None:
            return crop, bottom - top
    return None


def _face_below_card(cam: tuple[float, float, float, float], face: tuple[float, float, float, float],
                     out_w: int, out_h: int, card_bottom: int, safe_bottom: int,
                     move_of: Callable[[Crop], Optional[PanelMove]] = lambda crop: None) -> Optional[int]:
    """Output y where a frame-filling camera starts while the hook card is up: the smallest offset (FILL_CARD_FACE_STEP
    apart) that puts the face below the card, all but its top FILL_CARD_FOREHEAD_SHARE, with its bottom still above
    `safe_bottom`, in the framing it starts from and in every key framing of its move (`move_of` gives the move of a
    crop; a punch-in anchored on the chin grows the face upward by up to 1 / PUNCH_END_SCALE). The strip above is the
    blurred fill the card lies on. None when no offset does both: a face big or low in the webcam would have
    the card over its eyes, so the caller drops the move or keeps the band below the card for the card's seconds."""
    step = max(2, _px(FILL_CARD_FACE_STEP, out_h))
    for top in range(0, card_bottom, step):
        filled = _fill_face(cam, face, out_w, out_h, top, safe_bottom)
        if filled is None:
            break
        crop, height = filled
        move = move_of(crop)
        framings = [crop] + ([move.start, move.mid, move.end] if move is not None else [])
        if all(_face_clears_card(framing, face, top, height, card_bottom, safe_bottom) for framing in framings):
            return top
    return None


def _face_clears_card(crop: Crop, face: tuple[float, float, float, float], top: int, height: int, card_bottom: int,
                      safe_bottom: int) -> bool:
    """Whether a camera crop shown from output y `top`, `height` tall, puts the face (x, y, w, h source px) below the
    card, all but its forehead, and its bottom edge above `safe_bottom` (2 px of rounding allowed there: a move's
    framings are rounded to even pixels around the chin)."""
    scale = height / crop[1]
    forehead = top + (face[1] + face[3] * FILL_CARD_FOREHEAD_SHARE - crop[3]) * scale
    chin = top + (face[1] + face[3] - crop[3]) * scale
    return forehead >= card_bottom and chin <= safe_bottom + 2


def style_layout(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> StyleLayout:
    """Panels of a styled screen + webcam shot, on the output frame.

    Everything sits between STYLE_TOP_Y and FACE_SAFE_BOTTOM_Y, so a face never reaches the
    app UI below the safe zone. The screen crop and the webcam crop are the classic
    screen_crop and cam_crop at each panel's aspect, clamped to the source by clamp_crop.

    A shot under the hook card (`card_safe`) is composed below the card's rows: a STACK or INSET becomes
    an inset in the band from CARD_CLEAR_Y down (a CUT already sits there). A shot the direction step marked `moving`
    gets a slow move on its main picture (`StylePanel.move`): onto the thing being talked about when the director
    named one, otherwise a gentle push, a tight punch-in or a pull-out by its `part`.

    A directed shot (`fill_frame`) uses the whole vertical frame instead (`_fill_style_layout`); a
    source whose webcam is too small for that keeps the band composition below.
    """
    style, cam = shot.shot_style, shot.cam_box
    if style not in ShotStyle.ALL or cam is None:
        raise ValueError(f"Not a styled screen + webcam shot: {style!r}")
    if shot.fill_frame:
        filled = _fill_style_layout(shot, src_w, src_h, out_w, out_h)
        if filled is not None:
            return filled
    emphasis = parse_emphasis(shot.emphasis)
    band = shot.card_safe and style in (ShotStyle.STACK, ShotStyle.INSET)
    if band:
        style = ShotStyle.INSET
    top, bottom = _px(CARD_CLEAR_Y if band else STYLE_TOP_Y, out_h), _px(FACE_SAFE_BOTTOM_Y, out_h)
    screen_bounds = _px_rect(shot.screen_box or Box(0, 0, 1, 1), src_w, src_h)
    cam_bounds = _px_rect(cam, src_w, src_h)
    cam_avoid = (
        cam_bounds[0] - cam_bounds[2] * AVOID_MARGIN, cam_bounds[1] - cam_bounds[3] * AVOID_MARGIN,
        cam_bounds[0] + cam_bounds[2] * (1 + AVOID_MARGIN), cam_bounds[1] + cam_bounds[3] * (1 + AVOID_MARGIN),
    )

    def screen_panel(slot: XYWH) -> StylePanel:
        crop = clamp_crop(screen_crop(
            shot.screen_box, shot.screen_focus, src_w, src_h, slot[2], slot[3], cam, readable=True,
        ), src_w, src_h)
        move = None
        if shot.moving:
            if shot.look_box is not None:
                move = _focus_move(shot.look_box, crop, slot, src_w, src_h, screen_bounds, cam_avoid, shot.part)
            if move is None:
                move = _calm_move(crop, slot[2], screen_bounds, (crop[2] + crop[0] / 2, crop[3] + crop[1] / 2), shot.part)
        return StylePanel("screen", crop, slot, slot, move=move)

    def cam_panel(slot: XYWH) -> StylePanel:
        crop = clamp_crop(cam_crop(cam, shot.cam_face, src_w, src_h, slot[2], slot[3]), src_w, src_h)
        fit = panel_fit(crop, slot[2], slot[3])
        dest = slot if fit is None else (
            slot[0] + (slot[2] - fit[0]) // 2, slot[1] + (slot[3] - fit[1]) // 2, fit[0], fit[1],
        )
        move = None
        if shot.moving and fit is None:
            # The face keeps its place in the picture while the crop tightens around it.
            move = _calm_move(crop, slot[2], cam_bounds, (crop[2] + crop[0] / 2, crop[3] + crop[1] * PERSON_FACE_Y), shot.part)
        return StylePanel("cam", crop, slot, dest, fit, move=move)

    if style in (ShotStyle.CUT_CAMERA, ShotStyle.CUT_SCREEN):
        band_slot = (0, _px(CUT_BAND_Y, out_h), out_w, _px(CUT_BAND_H, out_h))
        panel = cam_panel(band_slot) if style == ShotStyle.CUT_CAMERA else screen_panel(band_slot)
        return StyleLayout(style, (panel,))

    if style == ShotStyle.STACK:
        total = bottom - top
        cam_h = total - _px(STACK_SCREEN_H[emphasis], out_h)
        budget = even(cam.h * src_h * MAX_UPSCALE)  # a small webcam can't fill more without mush
        cam_h = even(max(total * STACK_MIN_CAM_SHARE, min(cam_h, budget)))
        screen_h = total - cam_h
        return StyleLayout(
            style,
            (screen_panel((0, top, out_w, screen_h)), cam_panel((0, top + screen_h, out_w, cam_h))),
            seam_y=top + screen_h,
        )

    # INSET: the screen fills the safe zone, the camera hugs its bottom-left corner.
    size = _px(INSET_BAND_SIZE if band else INSET_SIZE[emphasis], out_h)
    x, y = _px(INSET_X, out_h), bottom - _px(INSET_BOTTOM_GAP, out_h) - size
    crop = clamp_crop(cam_crop(cam, shot.cam_face, src_w, src_h, size, size), src_w, src_h)
    fit = panel_fit(crop, size, size)
    w, h = fit or (size, size)
    camera = StylePanel("cam", crop, (x, y, size, size), (x, y + size - h, w, h), fit, inset=True)
    return StyleLayout(style, (screen_panel((0, top, out_w, bottom - top)), camera))


def _rounded_mask(label: str, w: int, h: int, inset: int, radius: int) -> str:
    """One looped gray frame, white inside a rounded rectangle `inset` px in from the edges."""
    half_w, half_h = f"(W/2-{inset}-{radius})", f"(H/2-{inset}-{radius})"
    expr = (
        f"255*clip({radius}+0.5-hypot(max(abs(X+0.5-W/2)-{half_w},0),max(abs(Y+0.5-H/2)-{half_h},0)),0,1)"
    )
    # geq runs on one frame, then loop repeats it: geq on every frame of a clip costs minutes.
    return (
        f"color=c=white:s={w}x{h}:r={MASK_FPS}:d={MASK_FRAME_S},format=gray,"
        f"geq=lum='{expr}',loop=loop=-1:size=1[{label}]"
    )


def _inset_chain(
    tag: str, src_label: str, dst_label: str, panel: StylePanel, out_h: int, look: ShotLook = DEFAULT_LOOK,
) -> str:
    """Filters from [src_label] to [dst_label]: the webcam crop as a rounded picture inside a
    rounded border, with alpha. The picture's own radius is INSET_RADIUS, the border's
    outer radius is INSET_RADIUS + the border width, so the border has an even width."""
    border = max(2, _px(INSET_BORDER, out_h))
    radius = max(2, _px(INSET_RADIUS, out_h))
    w, h = panel.dest[2], panel.dest[3]
    ring_w, ring_h = w + 2 * border, h + 2 * border
    return (
        f"[{src_label}]{_crop(panel.crop)},scale={w}:{h}:flags=lanczos,"
        f"pad={ring_w}:{ring_h}:{border}:{border}:color={look.inset_border_color},format=yuv420p,split=2[ia{tag}][ib{tag}];"
        f"[ib{tag}]drawbox=x=0:y=0:w=iw:h=ih:color={look.inset_border_color}:t=fill[is{tag}];"
        f"{_rounded_mask(f'io{tag}', ring_w, ring_h, 0, radius + border)};"
        f"[is{tag}][io{tag}]alphamerge=shortest=1[ir{tag}];"
        f"{_rounded_mask(f'ii{tag}', ring_w, ring_h, border, radius)};"
        f"[ia{tag}][ii{tag}]alphamerge=shortest=1[ip{tag}];"
        f"[ir{tag}][ip{tag}]overlay=0:0:format=auto[{dst_label}]"
    )


def _ease(var: int, progress: str) -> str:
    """FFmpeg expression statements that leave the eased (smoothstep) value of `progress` (0..1) in variable `var`."""
    return f"st({var},clip({progress},0,1));st({var},ld({var})*ld({var})*(3-2*ld({var})));"


def _move_value(index: int, move: PanelMove) -> str:
    """Expression for one crop channel (0 w, 1 h, 2 x, 3 y) over a move: start + (mid - start) * leg 1 + (end - mid) * leg 2,
    with the two eased legs in variables 1 and 2 (set up by `_move_prelude`)."""
    start, mid, end = move.start[index], move.mid[index], move.end[index]
    expr = f"{start}+({mid}-{start})*ld(1)"
    if end != mid:
        expr += f"+({end}-{mid})*ld(2)"
    return f"({expr})"


def _move_prelude(move: PanelMove, clock: tuple[int, int]) -> str:
    """Statements that put the move's two eased progress values in variables 1 and 2.

    `clock` is (ms of this shot already played in earlier pieces of it, ms the shot plays in all): a shot cut into
    several pieces by pacing keeps one continuous move. The first leg takes `ramp_ms` (the whole shot when 0), the
    second leg the rest.
    """
    played, total = clock
    total = max(total, 1)
    ramp = move.ramp_ms if 0 < move.ramp_ms < total else total
    now = f"(t+{played / 1000:.3f})"
    prelude = _ease(1, f"{now}/{ramp / 1000:.3f}")
    if move.end != move.mid and ramp < total:
        prelude += _ease(2, f"({now}-{ramp / 1000:.3f})/{(total - ramp) / 1000:.3f}")
    elif move.end != move.mid:
        prelude += "st(2,0);"
    return prelude


def _moving_crop_chain(
    src_label: str, dst_label: str, panel: StylePanel, dest_w: int, dest_h: int, clock: tuple[int, int],
) -> str:
    """Filters from [src_label] to [dst_label]: the panel's crop moving slowly as `panel.move` says, as a dest_w x dest_h picture.

    FFmpeg's crop cannot change size per frame, so the union of the move's crops is cut out once, scaled by an
    expression of the frame time (`eval=frame`) to the size the crop has at that moment, then cut to the panel with
    an expression of the time for its origin. A supersampled canvas (MOVE_SUPERSAMPLE) is cut and then scaled down by
    area, so the whole-pixel rounding of the crop origin does not show as shimmer.
    """
    move = panel.move
    if move is None:
        raise ValueError("The panel has no move")
    keys = (move.start, move.mid, move.end)
    ux = min(k[2] for k in keys)
    uy = min(k[3] for k in keys)
    ux1 = max(k[2] + k[0] for k in keys)
    uy1 = max(k[3] + k[1] for k in keys)
    uw, uh = even(ux1 - ux), even(uy1 - uy)
    # The picture is scaled to COVER the canvas at every instant: a crop whose shape differs a little from the panel's
    # (a box clamped to the screen's edge, a whole-pixel rounding) must never scale to less than the canvas, which
    # FFmpeg refuses at configure time and the render would fall back to a letterbox.
    widest_scale = max(max(dest_w / k[0], dest_h / k[1]) for k in keys)
    supersample = MOVE_SUPERSAMPLE if uw * widest_scale * MOVE_SUPERSAMPLE <= MOVE_MAX_CANVAS_W else 1
    prelude = _move_prelude(move, clock)
    width_expr, height_expr = _move_value(0, move), _move_value(1, move)
    x_expr, y_expr = _move_value(2, move), _move_value(3, move)
    canvas_w, canvas_h = dest_w * supersample, dest_h * supersample
    # Variable 3: pixels of canvas per source pixel at this instant. Statements are repeated in each option because
    # FFmpeg evaluates every option expression on its own.
    scale_now = f"{prelude}st(3,max({canvas_w}/{width_expr},{canvas_h}/{height_expr}));"
    chain = (
        f"[{src_label}]crop={uw}:{uh}:{ux}:{uy},"
        # Rounded up to even: the scaled union must never come out smaller than the canvas cut from it.
        f"scale=w='{scale_now}ceil({uw}*ld(3)/2)*2':"
        f"h='{scale_now}ceil({uh}*ld(3)/2)*2':eval=frame:flags=bicubic,"
        # The canvas is centred on the middle of the crop, so a crop of another shape keeps what it is about in view.
        f"crop={canvas_w}:{canvas_h}:"
        f"x='{scale_now}(({x_expr})+({width_expr})/2-{ux})*ld(3)-{canvas_w}/2':"
        f"y='{scale_now}(({y_expr})+({height_expr})/2-{uy})*ld(3)-{canvas_h}/2':exact=1"
    )
    if supersample > 1:
        chain += f",scale={dest_w}:{dest_h}:flags=area"
    return f"{chain}[{dst_label}]"


def _styled_chain(
    i: int, shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int, clock: Optional[tuple[int, int]] = None,
    look: ShotLook = DEFAULT_LOOK,
) -> str:
    """Filters from [t{i}] to [v{i}] for a styled shot: the panels over a blurred fill of the frame.

    `clock` is (ms of the shot played in earlier pieces, ms it plays in all) for a shot with a slow move; None means
    this piece is the whole shot.
    """
    layout = style_layout(shot, src_w, src_h, out_w, out_h)
    count = len(layout.panels)
    moving = any(panel.move is not None for panel in layout.panels)
    clock = clock or (0, max(1, shot.end_ms - shot.start_ms))
    # A move reads the frame's time, so this piece's clock starts at 0 (other graphs keep the window clock).
    head = f"[t{i}]setpts=PTS-STARTPTS," if moving else f"[t{i}]"
    parts = [
        f"{head}split={count + 1}[sf{i}]" + "".join(f"[sp{i}_{n}]" for n in range(count)),
        _blurred_fill(f"sf{i}", f"bg{i}", src_w, src_h, out_w, out_h),
    ]
    current = f"bg{i}"
    for n, panel in enumerate(layout.panels):
        tag, src_label, panel_label = f"{i}_{n}", f"sp{i}_{n}", f"pn{i}_{n}"
        x, y, w, h = panel.slot
        if panel.inset:
            parts.append(_inset_chain(tag, src_label, panel_label, panel, out_h, look))
            border = max(2, _px(INSET_BORDER, out_h))
            x, y = panel.dest[0] - border, panel.dest[1] - border
        elif panel.move is not None:
            parts.append(_moving_crop_chain(src_label, panel_label, panel, w, h, clock))
        elif panel.kind == "cam":
            parts.append(_cam_panel_chain(tag, src_label, panel_label, panel.crop, panel.fit, w, h))
        else:
            parts.append(f"[{src_label}]{_crop(panel.crop)},scale={w}:{h}:flags=lanczos[{panel_label}]")
        parts.append(f"[{current}][{panel_label}]overlay={x}:{y}[o{i}_{n}]")
        current = f"o{i}_{n}"
    tail = f"[{current}]"
    if layout.seam_y is not None:
        seam_h = max(2, _px(SEAM_H, out_h))
        tail += f"drawbox=x=0:y={layout.seam_y - seam_h // 2}:w={out_w}:h={seam_h}:color={look.seam_color}:t=fill,"
    parts.append(f"{tail}setsar=1[v{i}]")
    return ";".join(parts)


def timeline_pieces(plan: ClipLayoutPlan, keeps: Optional[list[tuple[int, int]]] = None) -> list[tuple[int, int, int]]:
    """(shot index, start_ms, end_ms) for every kept piece of every shot, in order."""
    window_end = plan.shots[-1].end_ms
    keeps = [(0, window_end)] if keeps is None else keeps
    pieces = []
    for i, shot in enumerate(plan.shots):
        for k_start, k_end in keeps:
            s_, e_ = max(shot.start_ms, k_start), min(shot.end_ms, k_end)
            if e_ > s_:
                pieces.append((i, s_, e_))
    return pieces


# Audio polish: platform loudness target and click-free edges. The explicit
# aformat pins the channel layout: without it FFmpeg 6.x can't negotiate one
# between loudnorm and the AAC encoder on split/stacked graphs ("Cannot
# select channel layout"), which failed every smart render. The source is
# pinned too, before asplit/concat: a source with an unknown channel layout
# fails that negotiation earlier, at the concat.
AUDIO_FORMAT = "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
# Preserve the window's clock, including delayed starts and missing packets.
# Resetting each stream to STARTPTS would erase their relative offset.
AUDIO_SYNC = "aresample=48000:async=1:first_pts=0:min_hard_comp=0.001"
LOUDNESS_TARGET = "I=-14:TP=-1.5:LRA=11"
# Some FFmpeg versions emit NaNs when normalizing short digital silence.
# Preserve silence and finite samples; never feed invalid floats to AAC.
FINITE_AUDIO = "aeval='if(isnan(val(ch))+isinf(val(ch)),0,val(ch))':c=same"
LOUDNESS_FILTER = f"loudnorm={LOUDNESS_TARGET},aresample=48000,{FINITE_AUDIO},{AUDIO_FORMAT}"


def measured_loudness_filter(measured: dict) -> Optional[str]:
    """Second pass of two-pass loudnorm: a linear gain from a first-pass
    measurement (FFmpeg's print_format=json output). Unlike single-pass
    dynamic mode it can't pump over a long clip. None if the measurement is
    unusable (e.g. digital silence)."""
    keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    try:
        values = {k: float(measured[k]) for k in keys}
    except (KeyError, TypeError, ValueError):
        return None
    if any(v != v or abs(v) == float("inf") for v in values.values()) or values["input_i"] < -70:
        return None
    return (
        f"loudnorm={LOUDNESS_TARGET}"
        f":measured_I={values['input_i']:.2f}:measured_TP={values['input_tp']:.2f}"
        f":measured_LRA={values['input_lra']:.2f}:measured_thresh={values['input_thresh']:.2f}"
        f":offset={values['target_offset']:.2f}:linear=true,"
        f"aresample=48000,{FINITE_AUDIO},{AUDIO_FORMAT}"
    )
EDGE_FADE_S = 0.012
START_FADE_S = 0.03
END_FADE_S = 0.08


def _audio_fades(duration_s: float, first: bool, last: bool) -> str:
    fade_in = START_FADE_S if first else EDGE_FADE_S
    fade_out = END_FADE_S if last else EDGE_FADE_S
    if duration_s <= fade_in + fade_out:
        return ""
    return (
        f",afade=t=in:st=0:d={fade_in}"
        f",afade=t=out:st={duration_s - fade_out:.3f}:d={fade_out}"
    )


def build_layout_graph(
    plan: ClipLayoutPlan,
    out_w: int,
    out_h: int,
    keeps: Optional[list[tuple[int, int]]] = None,
    with_audio: bool = False,
    landscape: bool = False,
    fps: str = "30",
    loudness_filter: Optional[str] = None,
    video_speed: float = 1.0,
    look: ShotLook = DEFAULT_LOOK,
) -> str:
    """Filter graph from [0:v] (and [0:a]) to [base] (and [aout]).

    `fps` is the output frame rate (a number or rational like "30000/1001");
    `loudness_filter` replaces the default single-pass loudnorm.

    Video uses a single frame grid before trimming. Piece lengths are rounded
    on the cumulative output timeline, so rounding never accumulates at cuts.
    Audio uses the same window clock and exact keep intervals; framing changes
    must neither splice speech nor add concat's longest-stream padding.
    """
    validate_video_speed(video_speed)
    src_w, src_h = plan.source_width, plan.source_height
    pieces = timeline_pieces(plan, keeps)
    window_end = plan.shots[-1].end_ms
    if not pieces:
        raise ValueError("The edit contains no video")
    rate = Fraction(fps)
    if rate <= 0:
        raise ValueError("Frame rate must be positive")

    def frame_at(ms: int) -> int:
        return int(Fraction(ms, 1000) * rate + Fraction(1, 2))

    # Use differences of rounded totals, never a sum of rounded durations.
    # Sub-frame layout slivers may contribute no frame but retain their audio.
    shot_played_ms: dict[int, int] = {}
    for i, start, end in pieces:
        shot_played_ms[i] = shot_played_ms.get(i, 0) + (end - start)
    video_pieces = []
    elapsed_ms = frame_end = 0
    earlier_ms: dict[int, int] = {}
    for i, start, end in pieces:
        # Quantize the removed time once. Independently rounding source and
        # destination starts can shift a frame twice at the same edit.
        start_frame = frame_at(start - elapsed_ms) + frame_end
        elapsed_ms += end - start
        next_frame = frame_at(elapsed_ms)
        count = next_frame - frame_end
        if count:
            # (shot, first frame, frames, ms of the shot played before this piece, ms it plays in all): a slow
            # move runs on the shot's own played time, so it carries across the pieces pacing cuts it into.
            video_pieces.append((i, start_frame, count, earlier_ms.get(i, 0), shot_played_ms[i]))
        earlier_ms[i] = earlier_ms.get(i, 0) + (end - start)
        frame_end = next_frame
    if not video_pieces:
        raise ValueError("The edit is shorter than one video frame")
    n = len(video_pieces)
    # Fill delayed/sparse video using its timestamps, without speeding it up.
    # Tail padding is bounded by the requested window and trimmed per piece.
    parts: list[str] = [
        f"[0:v]fps={fps}:start_time=0:round=near,"
        f"tpad=stop_mode=clone:stop_duration={window_end / 1000:.3f}[clocked]"
    ]
    if n == 1:
        parts.append("[clocked]null[s0]")
    else:
        parts.append(f"[clocked]split={n}" + "".join(f"[s{k}]" for k in range(n)))
    for k, (i, start_frame, count, played_ms, total_ms) in enumerate(video_pieces):
        parts.append(f"[s{k}]trim=start_frame={start_frame}:end_frame={start_frame + count}[t{k}]")
        chain = shot_chain(k, plan.shots[i], src_w, src_h, out_w, out_h, landscape, clock=(played_ms, total_ms), look=look)
        parts.append(chain[: chain.rindex(f"[v{k}]")] + f"[c{k}]")
        parts.append(f"[c{k}]setpts=PTS-STARTPTS[v{k}]")

    inputs = "".join(f"[v{k}]" for k in range(n))
    # Concat uses a microsecond time base; re-establish exact rational frame
    # timestamps instead of propagating its rounding across long edits.
    parts.append(f"{inputs}concat=n={n}:v=1:a=0,settb=expr=1/({fps}),setpts=N,fps={fps}[base]")

    if with_audio:
        audio_keeps = [(0, window_end)] if keeps is None else keeps
        audio_n = len(audio_keeps)
        # apad cannot produce samples when the selected window contains zero
        # audio packets. A finite silent bed also covers that valid case.
        parts.append(f"anullsrc=r=48000:cl=stereo:d={window_end / 1000:.3f}[silence]")
        parts.append(f"[0:a:0]{AUDIO_FORMAT},{AUDIO_SYNC}[clocked_audio]")
        source_audio = (
            f"[silence][clocked_audio]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"atrim=end={window_end / 1000:.3f}"
        )
        if audio_n == 1:
            parts.append(f"{source_audio}[as0]")
        else:
            parts.append(f"{source_audio},asplit={audio_n}" + "".join(f"[as{k}]" for k in range(audio_n)))
        for k, (start, end) in enumerate(audio_keeps):
            fades = _audio_fades((end - start) / 1000, k == 0, k == audio_n - 1)
            parts.append(
                f"[as{k}]atrim=start={start / 1000:.3f}:end={end / 1000:.3f},"
                f"asetpts=PTS-{start / 1000:.3f}/TB{fades}[a{k}]"
            )
        inputs = "".join(f"[a{k}]" for k in range(audio_n))
        # The input resampler has already materialized source offsets/gaps,
        # and concat has applied the exact sample edits. Rebuild the final
        # clock from those samples AFTER loudnorm: its buffered EOF flush can
        # leave a PTS jump when the edit ends between its 100 ms blocks. AAC
        # then encodes that jump as an overlong packet, delaying the tail.
        # Resetting timestamps here preserves all content and source silence;
        # doing it before AUDIO_SYNC would erase legitimate source offsets.
        parts.append(
            f"{inputs}concat=n={audio_n}:v=0:a=1,{loudness_filter or LOUDNESS_FILTER},"
            f"{speed_audio_filter(video_speed, sum(end - start for start, end in audio_keeps))}"
            "asettb=1/48000,asetpts=N[aout]"
        )
    return ";".join(parts)


# ------------------------------------------------------------------
# Overlay placement per layout (output pixels)
# ------------------------------------------------------------------

# Captions on a full-frame speaker sit in the lower third, clear of the face
# and above the platform UI.
FILL_CAPTION_Y = 1340
FILL_BANNER_Y = 1590
TOP_TITLE_Y = 110


def caption_anchor(
    shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int, anchor_y: Optional[int] = None,
) -> tuple[int, int]:
    """(ASS alignment, y) for captions during this shot.

    `anchor_y` (CaptionStyle.anchor_y, px of a 1920 px frame) centres captions there on
    full-frame and letterboxed shots; stacked layouts keep their seam. Styled shots
    (shot styles) always put captions at STYLE_CAPTION_Y, below their footage.
    """
    if is_styled(shot):
        return 5, round(STYLE_CAPTION_Y * out_h / STYLE_REF_H)
    if shot.layout == LayoutType.TWO_SHOT or (shot.layout == LayoutType.SCREEN_CAM and shot.cam_box is not None):
        return 5, stacked_panel_heights(shot, src_h, out_h)[0]  # centered on the seam
    if anchor_y is not None:
        return 5, round(anchor_y * out_h / 1920)
    if shot.layout in (LayoutType.SCREEN, LayoutType.SCREEN_CAM):
        scaled_h, overlay_y = letterbox_geometry(src_w, src_h, out_w, out_h)
        bar = out_h - (overlay_y + scaled_h)
        if bar >= 200:
            return 2, out_h - int(bar * 0.55)
    return 5, int(out_h * FILL_CAPTION_Y / 1920)


def footage_top(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> int:
    """Output y where this shot's footage starts: 0 when it fills the frame (full-frame or stacked
    panels), the letterbox offset when it sits in a band over blurred bars. Mirrors shot_chain,
    including its fall-through to the fit layout when a stacked layout lacks people or a webcam.
    A styled shot (shot styles) starts at its band (CUT) or at the top of the safe zone."""
    if is_styled(shot):
        return style_footage_span(shot, out_h, src_w, src_h, out_w)[0]
    stacked = (shot.layout == LayoutType.TWO_SHOT and len(shot.people) >= 2) or (
        shot.layout == LayoutType.SCREEN_CAM and shot.cam_box is not None)
    if shot.layout == LayoutType.TALKING_HEAD or stacked:
        return 0
    return letterbox_geometry(src_w, src_h, out_w, out_h)[1]


def title_y(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int, title_h: int) -> int:
    if shot.layout == LayoutType.SCREEN:
        _, overlay_y = letterbox_geometry(src_w, src_h, out_w, out_h)
        if overlay_y > title_h + 20:
            return max(10, overlay_y // 2 - title_h // 2)
    return int(out_h * TOP_TITLE_Y / 1920)


def banner_y(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> int:
    if shot.layout == LayoutType.SCREEN:
        scaled_h, overlay_y = letterbox_geometry(src_w, src_h, out_w, out_h)
        if out_h - (overlay_y + scaled_h) >= 120:
            return overlay_y + scaled_h + 25
    return int(out_h * FILL_BANNER_Y / 1920)


def per_shot_expr(plan: ClipLayoutPlan, values: list[float]) -> str:
    """Expression of `t` that takes values[i] during shot i."""
    if len(set(values)) == 1:
        return f"{values[0]:.0f}"
    boundaries = [s.end_ms / 1000 for s in plan.shots[:-1]]
    return step_expr(boundaries, values)


# ------------------------------------------------------------------
# Faces on the output frame, for caption placement
# ------------------------------------------------------------------

# (x0, y0, x1, y1) in output pixels.
Rect = tuple[int, int, int, int]

# Detections are 1/ANALYSIS_FPS (250 ms) apart. Each one covers this long on
# either side, so a missed frame doesn't open a gap a caption could drop into.
FACE_HOLD_MS = 375
# Faces shorter than this on the output are background (posters, crowds).
MIN_ZONE_FACE_PX = 48


@dataclass(frozen=True)
class FaceZone:
    """Faces visible on the output frame during [start_ms, end_ms) of output time."""

    start_ms: int
    end_ms: int
    rects: tuple[Rect, ...]


def shot_views(
    shot: ShotLayout, t_ms: int, src_w: int, src_h: int, out_w: int, out_h: int,
) -> list[tuple[tuple[float, float, float, float], tuple[int, int, int, int]]]:
    """Where the source lands on the output at window time t_ms.

    One (source crop, output rect) pair per panel, both as (x, y, w, h). Mirrors
    the 9:16 branches of shot_chain.
    """
    if shot.layout == LayoutType.TALKING_HEAD:
        crop_w, crop_h, xs, ys = _fill_crop_path(shot, src_w, src_h, out_w, out_h)
        t = t_ms / 1000
        x = path_value_at(xs, t) if crop_w < src_w else 0
        y = path_value_at(ys, t) if crop_h < src_h else 0
        return [((x, y, crop_w, crop_h), (0, 0, out_w, out_h))]

    top_h, bottom_h = stacked_panel_heights(shot, src_h, out_h)
    if is_styled(shot):
        # Where each picture of the styled shot lands. Mirrors _styled_chain.
        return [
            ((p.crop[2], p.crop[3], p.crop[0], p.crop[1]), p.dest)
            for p in style_layout(shot, src_w, src_h, out_w, out_h).panels
        ]
    if shot.layout == LayoutType.TWO_SHOT and len(shot.people) >= 2:
        left, right = shot.people[0], shot.people[1]
        mid = (left.cx + right.cx) / 2 * src_w
        top = person_crop(left, src_w, src_h, out_w, top_h, (0, mid))
        bottom = person_crop(right, src_w, src_h, out_w, bottom_h, (mid, src_w))
        return [
            ((top[2], top[3], top[0], top[1]), (0, 0, out_w, top_h)),
            ((bottom[2], bottom[3], bottom[0], bottom[1]), (0, top_h, out_w, bottom_h)),
        ]
    if shot.layout == LayoutType.SCREEN_CAM and shot.cam_box is not None:
        screen = screen_crop(shot.screen_box, shot.screen_focus, src_w, src_h, out_w, top_h, shot.cam_box)
        cam = cam_crop(shot.cam_box, shot.cam_face, src_w, src_h, out_w, bottom_h)
        fit = panel_fit(cam, out_w, bottom_h)
        if fit is None:
            cam_dest = (0, top_h, out_w, bottom_h)
        else:
            cam_dest = ((out_w - fit[0]) // 2, top_h + (bottom_h - fit[1]) // 2, fit[0], fit[1])
        return [
            ((screen[2], screen[3], screen[0], screen[1]), (0, 0, out_w, top_h)),
            ((cam[2], cam[3], cam[0], cam[1]), cam_dest),
        ]

    scaled_h, overlay_y = letterbox_geometry(src_w, src_h, out_w, out_h)
    return [((0, 0, src_w, src_h), (0, overlay_y, out_w, scaled_h))]


def face_rects(
    shot: ShotLayout, faces: list[Box], t_ms: int, src_w: int, src_h: int, out_w: int, out_h: int,
) -> list[Rect]:
    """Output-pixel rects of the faces (normalized source boxes) visible at t_ms."""
    rects: list[Rect] = []
    for (cx, cy, cw, ch), (dx, dy, dw, dh) in shot_views(shot, t_ms, src_w, src_h, out_w, out_h):
        sx, sy = dw / cw, dh / ch
        for face in faces:
            x0 = max(dx + (face.x * src_w - cx) * sx, dx)
            y0 = max(dy + (face.y * src_h - cy) * sy, dy)
            x1 = min(dx + ((face.x + face.w) * src_w - cx) * sx, dx + dw)
            y1 = min(dy + ((face.y + face.h) * src_h - cy) * sy, dy + dh)
            # Faces cut off by the crop still count by their visible part, but
            # not a sliver at the panel edge or a face in the background.
            if x1 - x0 >= MIN_ZONE_FACE_PX / 2 and (face.h * src_h * sy) >= MIN_ZONE_FACE_PX and y1 > y0:
                rects.append((round(x0), round(y0), round(x1), round(y1)))
    return rects


def _shot_faces(shot: ShotLayout) -> list[Box]:
    """The shot's summary face boxes, for shots the detector never saw a face in."""
    if shot.layout in (LayoutType.TALKING_HEAD, LayoutType.TWO_SHOT):
        return list(shot.people)
    if shot.layout == LayoutType.SCREEN_CAM and shot.cam_face is not None:
        return [shot.cam_face]
    return []


def shot_footage(shot: ShotLayout, src_w: int, src_h: int, out_w: int, out_h: int) -> dict:
    """Where one shot's footage sits on the output frame, for a caller that overlays it later.

    `footage_top` / `footage_bottom`: the footage's vertical extent (0 at the top for a
    full-frame or stacked shot, the band for a letterboxed one). `panels`: each picture's
    [x, y, w, h]. `inset`: the camera inset with its border, or None. `faces`: [x0, y0, x1, y1]
    of the faces visible mid-shot. `shot_style`: the style chosen for the shot, or None.
    """
    mid = (shot.start_ms + shot.end_ms) // 2
    panels = [list(dest) for _, dest in shot_views(shot, mid, src_w, src_h, out_w, out_h)]
    inset = None
    style = shot.shot_style if is_styled(shot) else None
    if is_styled(shot):
        top, bottom = style_footage_span(shot, out_h, src_w, src_h, out_w)
        border = max(2, _px(INSET_BORDER, out_h))
        layout = style_layout(shot, src_w, src_h, out_w, out_h)
        if shot.fill_frame:
            style = layout.style  # a fill-frame shot may be drawn as another style (an inset with no clear corner)
        for panel in layout.panels:
            if panel.inset:
                x, y, w, h = panel.dest
                inset = [x - border, y - border, w + 2 * border, h + 2 * border]
    else:
        top = footage_top(shot, src_w, src_h, out_w, out_h)
        bottom = max((y + h for _, y, _, h in panels), default=out_h)
    faces = face_rects(shot, _shot_faces(shot), mid, src_w, src_h, out_w, out_h)
    return {
        "footage_top": top,
        "footage_bottom": bottom,
        "shot_style": style,
        "panels": panels,
        "inset": inset,
        "faces": [list(rect) for rect in faces],
    }


def face_zones(plan: ClipLayoutPlan, time_map, out_w: int, out_h: int) -> list[FaceZone]:
    """Faces on the output frame over the edited timeline (9:16 only).

    `plan` is in window time (not remapped); `time_map` moves each detection
    onto the output timeline and drops time the edit cut. A shot where the
    detector saw no face (e.g. a vision-refined shot) falls back to its
    summary boxes for its whole length.
    """
    src_w, src_h = plan.source_width, plan.source_height
    samples = sorted(plan.face_samples, key=lambda s: s[0])
    zones: list[FaceZone] = []
    for shot in plan.shots:
        in_shot = [(t, faces) for t, faces in samples if shot.start_ms <= t < shot.end_ms]
        hold = FACE_HOLD_MS
        if not any(faces for _, faces in in_shot):
            in_shot = [((shot.start_ms + shot.end_ms) // 2, _shot_faces(shot))]
            hold = shot.end_ms - shot.start_ms
        for t, faces in in_shot:
            rects = tuple(face_rects(shot, faces, t, src_w, src_h, out_w, out_h)) if faces else ()
            if not rects:
                continue
            for keep_start, keep_end in time_map.pieces_within(shot.start_ms, shot.end_ms):
                lo, hi = max(keep_start, t - hold), min(keep_end, t + hold)
                if hi > lo:
                    zones.append(FaceZone(time_map.to_output(lo), time_map.to_output(hi), rects))
    return sorted(zones, key=lambda z: z.start_ms)


# Band a moved caption stays in (share of the height): below the title card
# (y 110, up to ~140 px tall) and above the channel banner / platform UI.
CAPTION_TOP_LIMIT = 0.15
CAPTION_BOTTOM_LIMIT = 0.80
# Room kept around a face (share of its size). Detector boxes run from the
# brows to the chin: hair needs more room above than the chin below, and a
# close-up's chin needs no more than a fixed margin.
FACE_PAD_X = 0.15
FACE_PAD_TOP = 0.25
FACE_PAD_BOTTOM = 0.12
MAX_FACE_PAD_BOTTOM_PX = 40
CAPTION_FACE_GAP = 12


class CaptionPlacer:
    """Picks each caption group's position so it doesn't cover a face.

    A group starts at its shot's anchor (caption_anchor). If that would cover
    a face visible at any time while the group is up, it moves just below or
    above the faces, whichever is nearer the anchor, inside the band clear of
    the title and banner. Later groups in the same shot keep a moved position
    while it stays clear, so captions don't hop between phrases. If no spot
    is clear, the one covering the least face wins.
    """

    def __init__(
        self, anchors: list[tuple[int, int, int]], zones: list[FaceZone], out_w: int, out_h: int,
        top_limit: Optional[float] = None,
    ):
        self.top_limit = CAPTION_TOP_LIMIT if top_limit is None else top_limit
        self.anchors = anchors  # (until_ms, alignment, y), as for CaptionGeneratorService._apply_anchors
        self.zones = sorted(zones, key=lambda z: z.start_ms)
        self._starts = [z.start_ms for z in self.zones]
        self._longest = max((z.end_ms - z.start_ms for z in self.zones), default=0)
        self.out_w, self.out_h = out_w, out_h
        self._last: Optional[tuple[int, float]] = None  # (anchor index, center y)

    def faces_during(self, start_ms: int, end_ms: int) -> list[Rect]:
        first = bisect_left(self._starts, start_ms - self._longest)
        last = bisect_left(self._starts, end_ms)
        return [r for z in self.zones[first:last] if z.end_ms > start_ms for r in z.rects]

    def __call__(self, start_ms: int, end_ms: int, block_w: int, block_h: int) -> tuple[int, int]:
        """(ASS alignment, y) for a caption block on screen during [start_ms, end_ms)."""
        index = next((i for i, (until, _, _) in enumerate(self.anchors) if start_ms < until), len(self.anchors) - 1)
        _, alignment, anchor_y = self.anchors[index]
        half = block_h / 2
        default = anchor_y - half if alignment in (1, 2, 3) else anchor_y + half if alignment in (7, 8, 9) else anchor_y

        left, right = (self.out_w - block_w) / 2, (self.out_w + block_w) / 2
        faces, keep_clear = [], []
        for x0, y0, x1, y1 in self.faces_during(start_ms, end_ms):
            w, h = x1 - x0, y1 - y0
            if x1 + w * FACE_PAD_X > left and x0 - w * FACE_PAD_X < right:
                faces.append((y0, y1))
                keep_clear.append((
                    y0 - h * FACE_PAD_TOP - CAPTION_FACE_GAP,
                    y1 + min(h * FACE_PAD_BOTTOM, MAX_FACE_PAD_BOTTOM_PX) + CAPTION_FACE_GAP,
                ))

        top, bottom = self.out_h * self.top_limit + half, self.out_h * CAPTION_BOTTOM_LIMIT - half
        if top > bottom:
            top = bottom = self.out_h / 2

        def in_band(c: float) -> float:
            return min(max(c, top), bottom)

        def overlap(c: float, spans: list[tuple[float, float]]) -> float:
            return sum(max(0.0, min(c + half, b) - max(c - half, a)) for a, b in spans)

        # (center, tier): the previous spot beats the anchor, which beats the rest.
        candidates = [(default, 1)]
        if self._last is not None and self._last[0] == index:
            candidates.append((self._last[1], 0))
        for a, b in keep_clear:
            candidates += [(in_band(b + half), 2), (in_band(a - half), 2)]
        candidates += [(top, 2), (bottom, 2)]

        center, _ = min(candidates, key=lambda c: (
            4 * overlap(c[0], faces) + overlap(c[0], keep_clear), c[1], abs(c[0] - default),
        ))
        self._last = (index, center)
        if center == default:
            return alignment, anchor_y
        return 5, round(center)
