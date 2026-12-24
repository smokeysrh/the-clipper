"""
Shot styles for screen + webcam footage.

Build-in-public footage is a screen with a webcam overlay. Each shot of a clip is
composed in whichever of four ways fits its moment (geometry lives in
layout_renderer; this module only decides which one):

    face moment              CUT, camera   one band, the face fills it
    screen moment            INSET         screen fills the frame, a small face in a corner
    screen, nobody visible   CUT, screen   one band, the screen punched in
    both / unclear           STACK         screen over camera (the default)

The moment's emphasis (face, screen or both) is labelled by the planner call that
already runs, per beat of each clip, from the transcript and its audio events
(laughter, speaker turns). Nothing here makes a model call. Anything the planner
did not label, or labelled with something else, counts as "both", so unclear
means STACK.

Opt-in: only shots with a webcam box (layout screen_cam) are styled, and only when
the job asks for shot styles. Talking-head, two-shot and letterbox shots keep their
framing.

Pure functions, unit tested without FFmpeg.
"""

import math
from dataclasses import replace
from typing import Any, Optional

from clip_engine.services.layout_analyzer import ClipLayoutPlan, Emphasis, LayoutType, ShotLayout, ShotStyle

# A styled shot (and a planner beat) shorter than this reads as a flicker, not a cut.
MIN_STYLE_SHOT_MS = 1500
# A shot that starts this little before the end of the card-safe span, and runs on past it, starts at the span's end
# instead: its first moments go to the shot before it, still under
# the card, so the cut lands as the card goes rather than holding the band for the whole shot.
CARD_SLIVER_MS = 600

# A focus time beyond this many seconds (about 11.6 days) is not a position in any real
# source; the beat is dropped rather than trusted.
MAX_FOCUS_SECONDS = 1_000_000

# (start_ms, end_ms, Emphasis), contiguous and ordered.
Beat = tuple[int, int, str]


def parse_emphasis(value: Any) -> str:
    """A planner label as an Emphasis; anything unrecognised is BOTH (unclear means STACK)."""
    if isinstance(value, str):
        label = value.strip().lower()
        if label in Emphasis.ALL:
            return label
    return Emphasis.BOTH


def _seconds_to_ms(value: Any) -> Optional[int]:
    """A planner time in seconds as whole ms, or None when it cannot be a time in a source.

    Never raises: focus is optional data, and one bad beat must not reject the clip plan.
    Rejects wrong types, NaN/inf, and anything beyond MAX_FOCUS_SECONDS in either direction
    (this also covers JSON ints too large for a float, which make math.isfinite raise).
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value) or abs(value) > MAX_FOCUS_SECONDS:
            return None
        return int(round(value * 1000))
    except (OverflowError, ValueError):
        return None


def parse_focus_beats(
    raw: Any, start_ms: int, end_ms: int, min_beat_ms: int = MIN_STYLE_SHOT_MS,
) -> list[Beat]:
    """The planner's `focus` list for one clip, as contiguous beats covering [start_ms, end_ms).

    `raw` is a list of {"start_time", "end_time", "on"} (seconds of the source, the
    planner's units). Malformed entries are dropped, ranges are clipped to the clip and
    cut where they overlap, gaps become BOTH, beats shorter than `min_beat_ms` are
    absorbed by a neighbour, and neighbours with the same label are joined. Returns []
    when nothing usable came back (every shot then renders as STACK).
    """
    if not isinstance(raw, list) or end_ms <= start_ms:
        return []
    entries: list[tuple[int, int, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        s, e = _seconds_to_ms(item.get("start_time")), _seconds_to_ms(item.get("end_time"))
        if s is None or e is None:
            continue
        s, e = max(s, start_ms), min(e, end_ms)
        if e > s:
            entries.append((s, e, parse_emphasis(item.get("on"))))
    if not entries:
        return []

    # Order, cut overlaps (the earlier beat keeps the contested time), fill gaps with BOTH.
    beats: list[Beat] = []
    cursor = start_ms
    for s, e, label in sorted(entries, key=lambda b: (b[0], b[1])):
        s = max(s, cursor)
        if e <= s:
            continue
        if s > cursor:
            beats.append((cursor, s, Emphasis.BOTH))
        beats.append((s, e, label))
        cursor = e
    if cursor < end_ms:
        beats.append((cursor, end_ms, Emphasis.BOTH))

    return _join_same(_absorb_short(beats, min_beat_ms))


def _absorb_short(beats: list[Beat], min_beat_ms: int) -> list[Beat]:
    """Give each beat shorter than the minimum to its previous neighbour (the next, for the first)."""
    beats = list(beats)
    while len(beats) > 1:
        index = next((i for i, (s, e, _) in enumerate(beats) if e - s < min_beat_ms), None)
        if index is None:
            break
        s, e, _ = beats[index]
        if index > 0:
            prev = beats[index - 1]
            beats[index - 1] = (prev[0], e, prev[2])
        else:
            nxt = beats[1]
            beats[1] = (s, nxt[1], nxt[2])
        del beats[index]
    return beats


def _join_same(beats: list[Beat]) -> list[Beat]:
    joined: list[Beat] = []
    for s, e, label in beats:
        if joined and joined[-1][2] == label:
            joined[-1] = (joined[-1][0], e, label)
        else:
            joined.append((s, e, label))
    return joined


def emphasis_at(beats: list[Beat], t_ms: int) -> str:
    """The label covering t_ms. Before the first beat or after the last, the nearest one
    (a render window is padded past the clip); no beats at all is BOTH."""
    if not beats:
        return Emphasis.BOTH
    for s, e, label in beats:
        if s <= t_ms < e:
            return label
    return beats[0][2] if t_ms < beats[0][0] else beats[-1][2]


def choose_shot_style(shot: ShotLayout) -> Optional[str]:
    """The style for one shot from its emphasis, or None when the shot keeps its classic framing.

    Only screen + webcam shots are styled. Unlabeled or unknown emphasis is BOTH, so a shot
    the planner said nothing about is a STACK.

        face    -> CUT, camera
        screen  -> INSET when a face is visible (a small face still helps the viewer),
                   CUT, screen when there is nobody to show
        both    -> STACK

    A fill-frame shot shows a visible face above the screen instead of in an inset:
    screen -> STACK, which the layout renderer draws as the camera on top and the screen under it to the bottom.
    """
    if shot.layout != LayoutType.SCREEN_CAM or shot.cam_box is None:
        return None
    emphasis = parse_emphasis(shot.emphasis)
    if emphasis == Emphasis.FACE:
        return ShotStyle.CUT_CAMERA
    if emphasis == Emphasis.SCREEN:
        if shot.cam_face is None:
            return ShotStyle.CUT_SCREEN
        return ShotStyle.STACK if shot.fill_frame else ShotStyle.INSET
    return ShotStyle.STACK


def _cut_points(shot: ShotLayout, beats: list[Beat], min_ms: int) -> list[int]:
    """Beat boundaries inside the shot that leave both sides at least `min_ms` long."""
    cuts: list[int] = []
    last = shot.start_ms
    for boundary in (b[0] for b in beats[1:]):
        if boundary - last >= min_ms and shot.end_ms - boundary >= min_ms:
            cuts.append(boundary)
            last = boundary
    return cuts


def _direction_at(directions: Optional[list], t_ms: int):
    """The direction (shot_direction.Direction, duck-typed here: this module must not import it) covering t_ms, or
    None when there are none."""
    if not directions:
        return None
    for direction in directions:
        if direction.start_ms <= t_ms < direction.end_ms:
            return direction
    return directions[0] if t_ms < directions[0].start_ms else directions[-1]


def style_shot(
    shot: ShotLayout, beats: list[Beat], min_ms: int = MIN_STYLE_SHOT_MS, directions: Optional[list] = None,
) -> list[ShotLayout]:
    """The shot split where the moment changes, each piece labelled and styled.

    `directions` carry what each beat looks at and which framing of a longer hold
    it is; a piece takes the direction under its middle, and neighbouring pieces with the same label stay separate
    when their directions differ. Shots without a webcam are returned as they are.
    """
    if shot.layout != LayoutType.SCREEN_CAM or shot.cam_box is None:
        return [shot]
    edges = [shot.start_ms, *_cut_points(shot, beats, min_ms), shot.end_ms]
    pieces: list[ShotLayout] = []
    piece_directions: list = []
    for start, end in zip(edges, edges[1:]):
        middle = (start + end) // 2
        emphasis = emphasis_at(beats, middle)
        direction = _direction_at(directions, middle)
        if pieces and pieces[-1].emphasis == emphasis and piece_directions[-1] is direction:
            pieces[-1].end_ms = end
            continue
        piece = replace(shot, start_ms=start, end_ms=end, emphasis=emphasis)
        if direction is not None:
            piece.look_at, piece.look_box, piece.part, piece.moving = direction.look_at, direction.box, direction.part, True
            piece.fill_frame = True
        piece.shot_style = choose_shot_style(piece)
        pieces.append(piece)
        piece_directions.append(direction)
    return pieces


def apply_shot_styles(plan: ClipLayoutPlan, beats: list[Beat], directions: Optional[list] = None) -> ClipLayoutPlan:
    """Plan with every screen + webcam shot split at the moment boundaries and styled.

    `beats` (and `directions`, when the director gave them) are in window time (the plan's own clock). The plan is
    changed in place and returned.
    """
    shots: list[ShotLayout] = []
    for shot in plan.shots:
        shots.extend(style_shot(shot, beats, directions=directions))
    plan.shots = shots
    return plan


def _same_footage(a: ShotLayout, b: ShotLayout) -> bool:
    """Whether two neighbouring shots are pieces of one analysed shot (style_shot splits one shot by beat): the same
    layout over the same source boxes, so one can run on over the other's time."""
    return (a.layout, a.cam_box, a.cam_face, a.screen_box) == (b.layout, b.cam_box, b.cam_face, b.screen_box)


def _below_card(shot: ShotLayout) -> ShotLayout:
    shot.card_safe = True
    if shot.shot_style == ShotStyle.STACK:
        shot.shot_style = ShotStyle.INSET  # a stack's screen would start under the card; an inset's lower band does not
    return shot


def apply_card_safe(plan: ClipLayoutPlan, boundary_ms: int, min_ms: int = MIN_STYLE_SHOT_MS,
                    sliver_ms: int = CARD_SLIVER_MS) -> ClipLayoutPlan:
    """Compose the shots under the hook card below the card.

    The hook card lies over y 300-640 of the frame for the first seconds, which is where a STACK's screen and an
    INSET's screen start; a viewer could not see what the card covered. Every styled shot that starts before
    `boundary_ms` (window time: where the card can last until) is marked `card_safe`, and the layout renderer then
    puts its footage under the card's rows: a STACK or INSET becomes an inset in the lower band, a CUT is already
    there. A shot that runs past the boundary is split there when both halves are at least `min_ms`; otherwise the
    whole shot stays below the card (a sliver of footage under a card that is still up is the fault being fixed, and a
    shot is never longer than a few seconds).

    A shot that starts less than `sliver_ms` before the boundary and runs on past it for at least `min_ms` starts at
    the boundary instead: holding the band for its whole length cost a directed shot its full frame for seconds after
    the card had gone, and composing it as a shot after the card while the card was still up put the
    card over the speaker's eyes. The time before the boundary goes to the shot before it when that is the same
    footage (the cut then lands as the card goes), else it is a short piece of its own below the card. No shot that
    starts before the boundary is ever left without `card_safe`. Changed in place and returned.
    """
    shots: list[ShotLayout] = []
    for shot in plan.shots:
        if not shot.shot_style or shot.start_ms >= boundary_ms:
            shots.append(shot)
            continue
        if boundary_ms - shot.start_ms < sliver_ms and shot.end_ms - boundary_ms >= min_ms:
            before = shots[-1] if shots else None
            if before is not None and before.card_safe and before.end_ms == shot.start_ms and _same_footage(before, shot):
                before.end_ms = boundary_ms
            else:
                shots.append(_below_card(replace(shot, end_ms=boundary_ms)))
            shot.start_ms = boundary_ms
            shots.append(shot)
            continue
        if boundary_ms - shot.start_ms >= min_ms and shot.end_ms - boundary_ms >= min_ms:
            later = replace(shot, start_ms=boundary_ms)
            shot.end_ms = boundary_ms
            shots += [shot, later]
        else:
            shots.append(shot)
        _below_card(shot)
    plan.shots = shots
    return plan


def beats_to_window(beats_ms: list[Beat], window_start_ms: int) -> list[Beat]:
    """Source-time beats (as the planner gives them) on the render window's clock."""
    return [(s - window_start_ms, e - window_start_ms, label) for s, e, label in beats_ms]
