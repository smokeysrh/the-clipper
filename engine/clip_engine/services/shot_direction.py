"""
Shot direction: what the picture does while someone speaks.

Shot styles picked one composition per moment from coarse planner labels and then held it. The
result was that the picture just sat there: one stack for a whole clip, the camera never came in
for a reaction, nothing zoomed to what was being talked about, and the title card lay over the top of the footage.
This module is the pure half of the answer (no FFmpeg, no model call):

    - the editing brief the planner and the director call both carry (`EDITING_BRIEF`),
    - reading a director answer into `Direction`s (beats with an optional thing to look at),
    - the rhythm rules code enforces whatever the model says: a framing is never held longer than `MAX_HOLD_MS`,
      and a jump cut is always a change of framing, so it reads as an edit and not as a glitch,
    - a words-only fallback for when no model answer is usable,
    - the clock a director answer is given on (the clip with its planned jump cuts taken out).

The renderer (`layout_renderer`) turns a `Direction` into a slow push, a pull-out, a tight punch-in or a move onto
the thing being talked about; `shot_styles.apply_shot_styles` splits the shots where directions change.
"""

import math
import re
from dataclasses import dataclass, replace
from typing import Any, Optional

from clip_engine.services.layout_analyzer import Box, Emphasis, _box_from_1000
from clip_engine.services.shot_styles import MIN_STYLE_SHOT_MS, Beat, _seconds_to_ms, parse_emphasis

# A direction (and so a shot) shorter than this reads as a flicker; same floor as the shot styles.
MIN_DIRECTION_MS = MIN_STYLE_SHOT_MS
# The picture changes at least this often: a framing held longer is split and the later part re-framed.
MAX_HOLD_MS = 6000
# A look-at box larger than this share of the frame is "the whole screen": no target, no move.
MAX_LOOK_AREA = 0.45
# ... or smaller than this share of the frame's width or height: a speck, not a thing.
MIN_LOOK_SIDE = 0.03
# Director answers hold at most this many beats (a 90 s Short at one beat per 2 s is 45).
MAX_DIRECTION_BEATS = 60
# A "both" beat is the rare case (a reaction and its cause are one moment); over this share the answer is flat.
MAX_BOTH_SHARE = 0.5

EDITING_BRIEF = """## HOW THE PICTURE FOLLOWS THE WORDS

This is a vertical Short cut from a stream: a screen recording with the presenter's webcam in a corner. The picture is part of the story. For every moment decide what the viewer should be looking at, and change it when the words change what matters. Cut to a face because something is felt. Cut to the screen because something is being pointed at. Never cut because time has passed.

Label each beat "on":
- "face": the presenter's face carries the moment. A reaction or laugh, a joke's delivery and its last word, an admission or opinion ("I think", "honestly", "I was wrong"), talking straight to the viewer ("you", "listen", "here's the thing"), an opening line that is said to the viewer, the closing line. Hold it long enough to read the expression.
- "screen": something on the screen is the subject. "look", "this", "here", "see", "it says", a name or a number being read out, a result, an error, a page or list being described.
- "both": only when a reaction and the thing it reacts to are one moment (pointing at it while laughing). Rare, at most one beat in four.

Rhythm: the picture changes at a natural beat of the speech, about every 2 to 5 seconds, and never stays on one view longer than 6 seconds (the engine re-frames a longer hold itself). A 15 second Short usually has 4 to 6 beats, a 45 second one 10 to 14. Cuts land where a phrase starts, not in the middle of a word. Alternating mechanically (face, screen, face, screen) is as bad as never cutting: every cut needs a reason in the words, and a stretch where one view is right is one beat.

look_at: for a "screen" beat, name the specific thing being talked about at that moment and say where it is: {"what": "the THE INTERN thumbnail", "frame": <image number>, "box": [ymin, xmin, ymax, xmax]}. The box is in 0-1000 of the full frame, taken from the image closest in time, as tight as the thing allows with a little context. The engine zooms the picture onto it, so a box around the whole window or around the webcam is wrong; use null when the whole screen is the point or nothing specific is named. The phone frame shows a strip of the screen about half the stream's width at a readable size and the engine shows the box whole, so box the line, phrase, number or item being read or pointed at, not the whole message or panel it sits in: a box under about 350 wide is shown at full reading size, a wider one with smaller text, and over 620 its right end is cut. When the speaker moves from one thing to the next, make that a new beat with its own box.

The engine handles the rest: a title card covers the top of the picture for the first seconds (the footage is placed below it), captions sit at the bottom, and a long hold is re-framed.
"""


@dataclass(frozen=True)
class Direction:
    """One beat of the edit. Times are ms on whichever clock the list was built on (see `KeptClock`)."""

    start_ms: int
    end_ms: int
    on: str
    look_at: Optional[str] = None
    box: Optional[Box] = None
    # Which framing of a longer hold this is (0 the first). Parts alternate between a calm and a tight framing.
    part: int = 0
    why: Optional[str] = None

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def same_target(self, other: "Direction") -> bool:
        """Whether two neighbours are one continuing thing (so they may be joined into one beat)."""
        if self.on != other.on:
            return False
        if self.box is None and other.box is None:
            return True
        if self.box is None or other.box is None:
            return False
        return (abs(self.box.cx - other.box.cx) < 0.04 and abs(self.box.cy - other.box.cy) < 0.04
                and 0.8 <= self.box.w / max(other.box.w, 1e-6) <= 1.25)


class KeptClock:
    """The clip's clock with its planned jump cuts taken out: the time a viewer counts, before tight pacing trims
    dead air. A director answer is given on this clock; the render plan is in window time (the clip with its jumps
    still in it)."""

    def __init__(self, window_ms: int, skips: list[tuple[int, int]]):
        self.window_ms = window_ms
        cursor = 0
        self.stretches: list[tuple[int, int, int]] = []  # (window start, window end, kept offset)
        kept = 0
        for start, end in sorted((max(0, s), min(window_ms, e)) for s, e in skips):
            if end <= cursor or end <= start:
                continue
            start = max(start, cursor)
            if start > cursor:
                self.stretches.append((cursor, start, kept))
                kept += start - cursor
            cursor = end
        if cursor < window_ms:
            self.stretches.append((cursor, window_ms, kept))
            kept += window_ms - cursor
        self.total_ms = kept

    @property
    def joins_kept(self) -> list[int]:
        """Where the jump cuts land on this clock."""
        return [offset for _, _, offset in self.stretches[1:]]

    def to_window(self, kept_ms: int) -> int:
        """Window time of a kept-clock instant; at a join, the start of the stretch that follows."""
        kept_ms = max(0, min(kept_ms, self.total_ms))
        for start, end, offset in self.stretches:
            if kept_ms < offset + (end - start):
                return start + kept_ms - offset
        return self.stretches[-1][1] if self.stretches else self.window_ms

    def to_kept(self, window_ms: int) -> int:
        """Kept-clock time of a window instant; an instant inside a jump maps to the join."""
        for start, end, offset in self.stretches:
            if window_ms < start:
                return offset
            if window_ms <= end:
                return offset + window_ms - start
        return self.total_ms


# ---------------------------------------------------------------------------
# Reading an answer
# ---------------------------------------------------------------------------


def _look_target(raw: Any) -> tuple[Optional[str], Optional[Box]]:
    """(what, box) from a beat's `look_at`; the box is dropped when it cannot be a thing on a screen."""
    if not isinstance(raw, dict):
        return (raw.strip()[:120] or None, None) if isinstance(raw, str) else (None, None)
    what = raw.get("what")
    what = what.strip()[:120] if isinstance(what, str) and what.strip() else None
    values = raw.get("box")
    box = _box_from_1000(values) if isinstance(values, list) else None
    if box is not None and (box.area > MAX_LOOK_AREA or box.w < MIN_LOOK_SIDE or box.h < MIN_LOOK_SIDE):
        box = None
    return what, box


def parse_directions(raw: Any, total_ms: int, min_ms: int = MIN_DIRECTION_MS) -> list[Direction]:
    """A director answer's beats as contiguous directions covering [0, total_ms), or [] when nothing is usable.

    Never raises: the answer is untrusted model output. Malformed beats are dropped, ranges are clipped to the clip and
    cut where they overlap (the earlier beat keeps the contested time), gaps become "both", beats shorter than `min_ms`
    are absorbed by a neighbour, and neighbours that are one continuing thing are joined.
    """
    if not isinstance(raw, list) or total_ms <= 0:
        return []
    entries: list[Direction] = []
    for item in raw[:MAX_DIRECTION_BEATS]:
        if not isinstance(item, dict):
            continue
        start, end = _seconds_to_ms(item.get("start")), _seconds_to_ms(item.get("end"))
        if start is None or end is None:
            continue
        start, end = max(start, 0), min(end, total_ms)
        if end <= start:
            continue
        what, box = _look_target(item.get("look_at"))
        on = parse_emphasis(item.get("on"))
        if on == Emphasis.FACE:
            what, box = None, None  # a face beat has no screen target
        why = item.get("why")
        entries.append(Direction(start, end, on, what, box, 0, why.strip()[:80] if isinstance(why, str) else None))
    if not entries:
        return []

    directions: list[Direction] = []
    cursor = 0
    for entry in sorted(entries, key=lambda d: (d.start_ms, d.end_ms)):
        start = max(entry.start_ms, cursor)
        if entry.end_ms <= start:
            continue
        if start > cursor:
            directions.append(Direction(cursor, start, Emphasis.BOTH))
        directions.append(Direction(start, entry.end_ms, entry.on, entry.look_at, entry.box, 0, entry.why))
        cursor = entry.end_ms
    if cursor < total_ms:
        directions.append(Direction(cursor, total_ms, Emphasis.BOTH))
    return _join_continuing(_absorb_short(directions, min_ms))


def _absorb_short(directions: list[Direction], min_ms: int) -> list[Direction]:
    """Give each beat shorter than the minimum to its previous neighbour (the next, for the first)."""
    items = list(directions)
    while len(items) > 1:
        index = next((i for i, d in enumerate(items) if d.duration_ms < min_ms), None)
        if index is None:
            break
        short = items[index]
        if index > 0:
            prev = items[index - 1]
            items[index - 1] = Direction(prev.start_ms, short.end_ms, prev.on, prev.look_at, prev.box, prev.part, prev.why)
        else:
            nxt = items[1]
            items[1] = Direction(short.start_ms, nxt.end_ms, nxt.on, nxt.look_at, nxt.box, nxt.part, nxt.why)
        del items[index]
    return items


def _join_continuing(directions: list[Direction]) -> list[Direction]:
    joined: list[Direction] = []
    for direction in directions:
        if joined and joined[-1].same_target(direction):
            last = joined[-1]
            joined[-1] = Direction(last.start_ms, direction.end_ms, last.on, last.look_at, last.box, 0, last.why)
        else:
            joined.append(direction)
    return joined


def from_beats(beats: list[Beat]) -> list[Direction]:
    """The planner's face/screen/both beats as directions (no targets)."""
    return [Direction(start, end, label) for start, end, label in beats]


def to_beats(directions: list[Direction]) -> list[Beat]:
    """Directions as shot-style beats. Neighbours with the same label stay separate: they differ in target or part."""
    return [(d.start_ms, d.end_ms, d.on) for d in directions]


def is_flat(directions: list[Direction], total_ms: int) -> bool:
    """A model answer that does not edit: a clip longer than a hold that is mostly "both" (the answer for "I cannot
    tell"; a gap the answer left also counts as "both"). Such an answer is replaced by the next source.

    One view for most or all of a clip is a choice, not a missing edit: a monologue to camera is all
    "face", and the brief itself says a stretch where one view is right is one beat. The rhythm rules re-frame a long
    hold (push, punch-in, pull-out), so such an edit still moves; replacing it with the words-only edit cut a face
    Short to an unrelated desktop on every "look" or "this"."""
    if not directions or total_ms <= MAX_HOLD_MS:
        return False
    both = sum(d.duration_ms for d in directions if d.on == Emphasis.BOTH)
    return both > MAX_BOTH_SHARE * total_ms


# ---------------------------------------------------------------------------
# Rhythm
# ---------------------------------------------------------------------------


def enforce_rhythm(
    directions: list[Direction], joins_ms: list[int], max_hold_ms: int = MAX_HOLD_MS, min_ms: int = MIN_DIRECTION_MS,
) -> list[Direction]:
    """Split every beat at the jump cuts inside it and into holds no longer than `max_hold_ms`.

    Each split piece is a new framing of the same beat (`part` counts up), so a jump cut shows as an edit and a long
    explanation does not sit on one crop. A split never leaves a piece shorter than `min_ms`. `joins_ms` and the
    directions are on the same clock.
    """
    out: list[Direction] = []
    for direction in directions:
        cuts = [j for j in sorted(joins_ms) if direction.start_ms + min_ms <= j <= direction.end_ms - min_ms]
        edges = [direction.start_ms, *cuts, direction.end_ms]
        spans: list[tuple[int, int]] = []
        for start, end in zip(edges, edges[1:]):
            length = end - start
            count = max(1, min(length // min_ms, math.ceil(length / max_hold_ms)))
            step = length / count
            spans += [(round(start + step * i), round(start + step * (i + 1)) if i < count - 1 else end) for i in range(count)]
        for index, (start, end) in enumerate(spans):
            out.append(Direction(start, end, direction.on, direction.look_at, direction.box, direction.part + index, direction.why))
    return out


# ---------------------------------------------------------------------------
# Words-only fallback
# ---------------------------------------------------------------------------

# Words that point at the screen, and words that are about the presenter or the viewer.
SCREEN_CUES = frozenset({
    "look", "see", "here", "this", "these", "shows", "showing", "says", "said", "screen", "thumbnail", "thumbnails",
    "page", "list", "chart", "code", "file", "error", "output", "result", "results", "window", "tab", "message",
})
FACE_CUES = frozenset({
    "i", "i'm", "i've", "i'd", "honestly", "you", "you're", "we", "my", "me", "feel", "think", "love", "hate",
    "funny", "crazy", "wild", "insane", "bro", "dude", "wow", "oh", "okay",
})
PAUSE_BREAK_MS = 450
TARGET_CHUNK_MS = 3500
_WORD = re.compile(r"[a-z0-9']+")


def heuristic_directions(
    words: list[tuple[int, int, str]], total_ms: int, laughter: Optional[list[tuple[int, int]]] = None,
) -> list[Direction]:
    """A words-only edit for when no model answer is usable: phrases, labelled by what they say.

    `words` are (start_ms, end_ms, text) on the kept clock. A phrase that points at the screen goes to the screen, one
    that is about the speaker, a laugh or the last phrase goes to the face, anything else changes from the view
    before it. Coarse by design; it only has to keep the picture from sitting still.
    """
    if total_ms <= 0:
        return []
    if not words:
        half = total_ms // 2
        return [Direction(0, half, Emphasis.FACE), Direction(half, total_ms, Emphasis.SCREEN)] if total_ms >= 2 * MIN_DIRECTION_MS else []
    chunks: list[list[tuple[int, int, str]]] = [[]]
    for index, word in enumerate(words):
        chunks[-1].append(word)
        gap = words[index + 1][0] - word[1] if index + 1 < len(words) else 0
        length = word[1] - chunks[-1][0][0]
        ends_sentence = word[2].rstrip().endswith((".", "?", "!"))
        if (gap >= PAUSE_BREAK_MS or ends_sentence) and length >= TARGET_CHUNK_MS * 0.6 or length >= TARGET_CHUNK_MS * 1.6:
            chunks.append([])
    chunks = [c for c in chunks if c]
    labelled: list[Direction] = []
    for index, chunk in enumerate(chunks):
        start = 0 if index == 0 else chunk[0][0]
        end = total_ms if index == len(chunks) - 1 else chunks[index + 1][0][0]
        tokens = {t for _, _, text in chunk for t in _WORD.findall(text.lower())}
        laughing = any(chunk[0][0] <= le and ls <= chunk[-1][1] for ls, le in (laughter or []))
        if index == len(chunks) - 1 or laughing or (tokens & FACE_CUES and not tokens & SCREEN_CUES):
            label = Emphasis.FACE
        elif tokens & SCREEN_CUES:
            label = Emphasis.SCREEN
        else:
            previous = labelled[-1].on if labelled else Emphasis.SCREEN
            label = Emphasis.FACE if previous == Emphasis.SCREEN else Emphasis.SCREEN
        labelled.append(Direction(start, end, label))
    # Neighbours with one label are not joined: the later one is a new framing of the same view (a cut that
    # re-frames), so the picture still changes at every phrase.
    for index in range(1, len(labelled)):
        if labelled[index].on == labelled[index - 1].on:
            labelled[index] = replace(labelled[index], part=labelled[index - 1].part + 1)
    return _absorb_short(labelled, MIN_DIRECTION_MS)


def direction_at(directions: list[Direction], t_ms: int) -> Optional[Direction]:
    """The direction covering t_ms; before the first or after the last, the nearest one; None for an empty list."""
    if not directions:
        return None
    for direction in directions:
        if direction.start_ms <= t_ms < direction.end_ms:
            return direction
    return directions[0] if t_ms < directions[0].start_ms else directions[-1]


def to_window(directions: list[Direction], clock: KeptClock) -> list[Direction]:
    """Kept-clock directions on the render plan's window clock, contiguous: the stretch a jump cut removes belongs to
    the beat before it (it is cut out anyway), so no gap opens between shots."""
    if not directions:
        return []
    starts = [0] + [clock.to_window(d.start_ms) for d in directions[1:]]
    ends = starts[1:] + [clock.window_ms]
    return [
        Direction(start, max(end, start + 1), d.on, d.look_at, d.box, d.part, d.why)
        for d, start, end in zip(directions, starts, ends)
    ]


def describe(directions: list[Direction]) -> list[dict[str, Any]]:
    """The edit as plain data for logs and the bridge result (ms on the clock the list was built on)."""
    return [
        {"start_ms": d.start_ms, "end_ms": d.end_ms, "on": d.on, "look_at": d.look_at, "part": d.part,
         "box": d.box.to_list() if d.box else None, "why": d.why}
        for d in directions
    ]
