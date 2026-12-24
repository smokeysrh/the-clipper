"""Jump cuts inside one Short.

A Short is no longer one unbroken stretch of the stream. The planner (build-in-public preset) may list "skip" ranges
inside a clip: the flat middle between a setup and its payoff, which the render cuts out so the viewer gets the
important parts joined together. A re-cut of a queued Short uses the same machinery with the pieces chosen by the
caller (`ClippingJobRequest.recut`).

This module is the pure part: it turns the ranges a planner or a person gives (rough seconds) into cut points that
never split a word, and checks the shape of the result (how long a skip and a kept piece are, how many skips).
`refine_*` use the audio's own level curve, because Whisper word times are only good to a word or so and a cut
must land in the pause, not on a syllable. Nothing here makes a model call.

Times are source milliseconds unless a name says otherwise.
"""

import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from clip_engine.services.media_process import MEDIA_INPUT_OPTIONS, media_process
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord

logger = logging.getLogger(__name__)

# A jump cut that removes less than this is pacing's job (tight pacing already cuts pauses).
MIN_SKIP_MS = 3000
# Each stretch that stays between jump cuts must be long enough to register as a beat, not a flash.
MIN_PIECE_MS = 2500
# One Short, one or two jumps: more reads as a montage, not as an edit.
MAX_SKIPS = 3
# The whole stretch of the stream one Short may reach across (kept pieces plus skips). The render decodes the gaps,
# so this bounds the time one render can take.
MAX_WINDOW_MS = 15 * 60 * 1000

# A kept piece opens this long before its first word and closes this long after its last, so no word is clipped;
# never into the neighbouring word (WORD_GUARD_MS).
CUT_LEAD_MS = 100
CUT_TAIL_MS = 150
WORD_GUARD_MS = 40
# A word counts as inside a piece only when it starts (for an end) or ends (for a start) this far past the given time:
# the planner reads times to 0.1 s, and a word that starts 30 ms before the time is the next one.
EDGE_TOLERANCE_MS = 60
# Word timings can stretch over silence; a cut never moves further than this from the time it was asked for.
MAX_MOVE_MS = 1200

# Audio refinement: level curve in HOP_MS steps; speech starts where a step is ONSET_RISE_DB over the local floor
# after at least QUIET_RUN_MS of quiet; the cut sits AUDIO_LEAD_MS before an onset / AUDIO_TAIL_MS after an offset.
HOP_MS = 10
REFINE_RADIUS_MS = 300
# A person's own times are trusted further than a word timing: the speech edge nearest to the time he gave, this far.
RECUT_RADIUS_MS = 600
ONSET_RISE_DB = 9.0
QUIET_RUN_MS = 80
AUDIO_LEAD_MS = 70
AUDIO_TAIL_MS = 120
AUDIO_GUARD_MS = 40
FLOOR_PERCENTILE = 20
SAMPLE_RATE = 16000
HOP_SAMPLES = SAMPLE_RATE * HOP_MS // 1000
READ_CHUNK_BYTES = 1 << 20
AUDIO_TIMEOUT_SECONDS = 120

Range = tuple[int, int]


def parse_ranges(raw: Any) -> list[Range]:
    """The planner's `skip` list ({start_time, end_time} in seconds) as ordered, merged ms ranges.

    Anything that is not a pair of finite numbers with end after start is dropped: skips are optional data and one
    bad entry must not reject the clip.
    """
    if not isinstance(raw, list):
        return []
    ranges: list[Range] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        start, end = _seconds_to_ms(item.get("start_time")), _seconds_to_ms(item.get("end_time"))
        if start is not None and end is not None and end > start:
            ranges.append((start, end))
    return merge_ranges(ranges)


def _seconds_to_ms(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        if not math.isfinite(value) or abs(value) > 1_000_000:
            return None
        return int(round(value * 1000))
    except (OverflowError, ValueError):
        return None


def merge_ranges(ranges: Iterable[Range]) -> list[Range]:
    merged: list[Range] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def total_ms(ranges: Iterable[Range]) -> int:
    return sum(end - start for start, end in ranges)


def words_of(segments: Sequence[TranscriptSegment]) -> list[TranscriptWord]:
    """Every timed word of the transcript in time order. A segment without word timings counts as one word, so a
    transcript with segment times only still gives cut points that fall between lines."""
    words: list[TranscriptWord] = []
    for segment in segments:
        if segment.words:
            words.extend(segment.words)
        elif segment.text and segment.end_time_ms > segment.start_time_ms:
            words.append(TranscriptWord(word=segment.text, start_time_ms=segment.start_time_ms,
                                        end_time_ms=segment.end_time_ms))
    return sorted(words, key=lambda word: (word.start_time_ms, word.end_time_ms))


def said_before(segments: Sequence[TranscriptSegment], ceiling_ms: int) -> list[TranscriptSegment]:
    """The transcript without anything said from `ceiling_ms` on: a word is kept only when
    its midpoint is before it (the moment's own last word survives Whisper ending it a little late; a next word that
    starts just before the ceiling is mostly after it and goes), and a kept word or segment ends by the ceiling. A
    segment without word timings is kept only when it ends by then (which of its words come after the ceiling is
    unknown). What renders captions and pacing from it can never show such a word."""
    kept: list[TranscriptSegment] = []
    for segment in segments:
        if not segment.words:
            if segment.end_time_ms <= ceiling_ms:
                kept.append(segment)
            continue
        words = [word for word in segment.words if (word.start_time_ms + word.end_time_ms) / 2 < ceiling_ms]
        if not words:
            continue
        words = [replace(word, end_time_ms=min(word.end_time_ms, ceiling_ms)) for word in words]
        if words == list(segment.words) and segment.end_time_ms <= ceiling_ms:
            kept.append(segment)
        elif len(words) == len(segment.words):
            kept.append(replace(segment, end_time_ms=min(segment.end_time_ms, ceiling_ms), words=words))
        else:
            kept.append(replace(segment, end_time_ms=words[-1].end_time_ms, words=words,
                                text=" ".join(word.word.strip() for word in words)))
    return kept


def next_word_start(segments: Sequence[TranscriptSegment], end_ms: int, ceiling_ms: int) -> Optional[int]:
    """Where the first word said from `end_ms` up to `ceiling_ms` starts, or None. A render with an end
    ceiling stops there too: the plan already stopped before that word (cut_out, refine_plan), and the render's audio
    padding must not walk back into it."""
    starts = [word.start_time_ms for word in words_of(segments) if end_ms <= word.start_time_ms < ceiling_ms]
    return min(starts, default=None)


def cut_out(time_ms: int, words: Sequence[TranscriptWord]) -> int:
    """Where a kept piece that should end around `time_ms` ends: a beat after the last word that starts before it
    (a word it cuts into stays whole), never into the next word. With no word before it the time stays."""
    last = None
    following = None
    for word in words:
        if word.start_time_ms < time_ms - EDGE_TOLERANCE_MS:
            last = word
        elif following is None:
            following = word
            break
    if last is None:
        return time_ms
    end = last.end_time_ms + CUT_TAIL_MS
    if following is not None:
        end = min(end, max(last.end_time_ms, following.start_time_ms - WORD_GUARD_MS))
    return min(end, time_ms + MAX_MOVE_MS)


def cut_in(time_ms: int, words: Sequence[TranscriptWord]) -> int:
    """Where a kept piece that should start around `time_ms` starts: a beat before the first word that ends after it
    (a word it cuts into stays whole), never back into the previous word. With no word after it the time stays."""
    first = None
    previous = None
    for word in words:
        if word.end_time_ms > time_ms + EDGE_TOLERANCE_MS:
            first = word
            break
        previous = word
    if first is None:
        return time_ms
    start = first.start_time_ms - CUT_LEAD_MS
    if previous is not None:
        start = max(start, min(first.start_time_ms, previous.end_time_ms + WORD_GUARD_MS))
    return max(start, time_ms - MAX_MOVE_MS)


def clean_skips(raw: Iterable[Range], start_ms: int, end_ms: int, words: Sequence[TranscriptWord]) -> list[Range]:
    """Validated jump cuts for a clip window [start_ms, end_ms], in source ms.

    Each range is moved so the piece before it ends and the piece after it starts on whole words (`cut_out`,
    `cut_in`), then kept only when it is long enough to be worth a jump (MIN_SKIP_MS) and leaves every piece around
    it long enough (MIN_PIECE_MS). Overlaps merge; at most MAX_SKIPS survive, the longest first. Pure and
    deterministic. A transcript with no words leaves the ranges as given (still clipped to the window).
    """
    snapped: list[Range] = []
    for skip_start, skip_end in raw:
        skip_start, skip_end = max(skip_start, start_ms), min(skip_end, end_ms)
        if words:
            skip_start, skip_end = cut_out(skip_start, words), cut_in(skip_end, words)
        if skip_end - skip_start >= MIN_SKIP_MS:
            snapped.append((skip_start, skip_end))
    ranges = merge_ranges(snapped)
    if len(ranges) > MAX_SKIPS:
        ranges = sorted(sorted(ranges, key=lambda r: r[0] - r[1])[:MAX_SKIPS])
    return _with_long_pieces(ranges, start_ms, end_ms)


def _with_long_pieces(skips: list[Range], start_ms: int, end_ms: int) -> list[Range]:
    """Drop the shortest skip until every kept piece is at least MIN_PIECE_MS (a skip next to a sliver is no cut, and
    a skip at the very start or end of the window is a trim, which the clip's own start and end already say)."""
    skips = list(skips)
    while skips:
        points = [start_ms, *(point for skip in skips for point in skip), end_ms]
        pieces = list(zip(points[0::2], points[1::2]))
        if all(end - start >= MIN_PIECE_MS for start, end in pieces):
            return skips
        short = min((i for i, (start, end) in enumerate(pieces) if end - start < MIN_PIECE_MS),
                    key=lambda i: pieces[i][1] - pieces[i][0])
        # Piece i lies between skip i-1 and skip i; give up the shorter of the two that bound it.
        bounding = [i for i in (short - 1, short) if 0 <= i < len(skips)]
        skips.pop(min(bounding, key=lambda i: skips[i][1] - skips[i][0]))
    return skips


def pieces_from_skips(start_ms: int, end_ms: int, skips: Sequence[Range]) -> list[Range]:
    """The stretches of [start_ms, end_ms] that stay, in order."""
    pieces: list[Range] = []
    cursor = start_ms
    for skip_start, skip_end in sorted(skips):
        if skip_start > cursor:
            pieces.append((cursor, skip_start))
        cursor = max(cursor, skip_end)
    if end_ms > cursor:
        pieces.append((cursor, end_ms))
    return pieces


def runtime_ms(start_ms: int, end_ms: int, skips: Sequence[Range]) -> int:
    """How long the Short runs before pacing: the window minus its skips."""
    return end_ms - start_ms - total_ms(skips)


@dataclass(frozen=True)
class RecutPlan:
    """A re-cut as the renderer takes it: one window and the skips that join its pieces.

    `anchors` are the times a person gave for the window's start and end and for each skip's two edges (same order as
    `skips`), when the plan came from `plan_recut`: audio refinement trusts them over word timings, which Whisper
    stretches across a pause. `end_ceiling_ms` is the latest source time the Short may reach: no step
    moves the window's end past it (None: no ceiling)."""

    start_ms: int
    end_ms: int
    skips: list[Range]
    anchors: Optional[tuple[int, int, tuple[Range, ...]]] = None
    end_ceiling_ms: Optional[int] = None

    @property
    def pieces(self) -> list[Range]:
        return pieces_from_skips(self.start_ms, self.end_ms, self.skips)


class RecutError(ValueError):
    """The caller's pieces cannot make a Short; the message says why in plain words."""


MAX_RECUT_PIECES = 6
MIN_RECUT_PIECE_MS = 1000


def plan_recut(pieces: Sequence[Range], words: Sequence[TranscriptWord],
               end_ceiling_ms: Optional[int] = None) -> RecutPlan:
    """The pieces a caller chose, in source ms and in the order they play, as a window plus skips.

    Pieces must be in source order and may not overlap (a Short plays the stream forwards). The first piece opens and
    the last closes on whole words; each join is a skip between two cut points on whole words. A join narrower than
    MIN_SKIP_MS is not a jump (the pieces are then one piece with its pause left to pacing): the two pieces merge.
    With `end_ceiling_ms` (the words said right after the last piece must never be in the Short) the
    last piece may not end past it and its closing beat (`cut_out`'s tail) stops there.
    """
    if not pieces:
        raise RecutError("no pieces were given")
    if len(pieces) > MAX_RECUT_PIECES:
        raise RecutError(f"{len(pieces)} pieces is too many for one Short (the limit is {MAX_RECUT_PIECES})")
    ordered = [(int(start), int(end)) for start, end in pieces]
    for start, end in ordered:
        if start < 0 or end - start < MIN_RECUT_PIECE_MS:
            raise RecutError(f"a piece must run at least {MIN_RECUT_PIECE_MS // 1000} s (got {start / 1000:.2f}-{end / 1000:.2f})")
    for (_a, previous_end), (next_start, _b) in zip(ordered, ordered[1:]):
        if next_start < previous_end:
            raise RecutError("pieces must be in the order they happen in the stream and may not overlap")
    if end_ceiling_ms is not None and ordered[-1][1] > end_ceiling_ms:
        raise RecutError(f"the last piece ends at {ordered[-1][1] / 1000:.2f}, past the end ceiling "
                         f"({end_ceiling_ms / 1000:.2f})")
    start = cut_in(ordered[0][0], words) if words else ordered[0][0]
    end = cut_out(ordered[-1][1], words) if words else ordered[-1][1]
    if end_ceiling_ms is not None:
        end = min(end, end_ceiling_ms)
    if end <= start:
        raise RecutError("the last piece ends before the first one starts")
    gaps = [(a_end, b_start) for (_s, a_end), (b_start, _e) in zip(ordered, ordered[1:])]
    skips = []
    anchored: list[Range] = []
    for gap_start, gap_end in gaps:
        raw_gap = (gap_start, gap_end)
        if words:
            gap_start, gap_end = cut_out(gap_start, words), cut_in(gap_end, words)
        if gap_end - gap_start >= MIN_SKIP_MS:
            skips.append((gap_start, gap_end))
            anchored.append(raw_gap)
    if end - start > MAX_WINDOW_MS:
        raise RecutError(f"the pieces reach across {(end - start) / 60000:.0f} minutes of the stream (the limit is "
                         f"{MAX_WINDOW_MS // 60000})")
    merged = merge_ranges(skips)
    anchors = (ordered[0][0], ordered[-1][1], tuple(anchored)) if len(merged) == len(skips) else None
    return RecutPlan(start_ms=start, end_ms=end, skips=merged, anchors=anchors, end_ceiling_ms=end_ceiling_ms)


# ---------------------------------------------------------------------------
# Audio refinement
# ---------------------------------------------------------------------------

def hop_levels(pcm: np.ndarray) -> np.ndarray:
    """dBFS of each whole HOP_MS block of int16 samples."""
    blocks = len(pcm) // HOP_SAMPLES
    if blocks == 0:
        return np.empty(0)
    frames = pcm[:blocks * HOP_SAMPLES].astype(np.float64).reshape(blocks, HOP_SAMPLES) / 32768.0
    return 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-9)


def measure_levels(video_path: str, start_ms: int, end_ms: int) -> np.ndarray:
    """Full-band levels of the source's first audio stream between start_ms and end_ms, one value per HOP_MS."""
    start_ms = max(0, start_ms)
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", f"{start_ms / 1000:.3f}",
               *MEDIA_INPUT_OPTIONS, "-i", video_path, "-t", f"{max(0, end_ms - start_ms) / 1000:.3f}",
               "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    data = b""
    with media_process(command, timeout=AUDIO_TIMEOUT_SECONDS) as (process, _stderr):
        while chunk := process.stdout.read(READ_CHUNK_BYTES):
            data += chunk
    if process.returncode:
        raise RuntimeError("audio level measurement failed")
    usable = len(data) - len(data) % 2
    return hop_levels(np.frombuffer(data[:usable], dtype="<i2"))


def _window(levels: np.ndarray, base_ms: int, target_ms: int, radius_ms: int) -> tuple[int, np.ndarray]:
    first = max(0, (target_ms - radius_ms - base_ms) // HOP_MS)
    last = min(len(levels), (target_ms + radius_ms - base_ms) // HOP_MS + 1)
    return first, levels[first:last]


def refine_start(levels: np.ndarray, base_ms: int, target_ms: int, radius_ms: int = REFINE_RADIUS_MS) -> int:
    """A piece that starts around `target_ms` starts AUDIO_LEAD_MS before the speech onset nearest to it.

    `levels` is the level curve (dB, one value per HOP_MS) from `base_ms`. An onset is the first step ON the local
    floor + ONSET_RISE_DB after at least QUIET_RUN_MS under it. With no onset in reach (the target is mid-speech, or
    the stretch is all quiet) the target stays: refinement only ever moves a cut into the pause beside a word.
    """
    first, window = _window(levels, base_ms, target_ms, radius_ms)
    quiet_steps = QUIET_RUN_MS // HOP_MS
    if len(window) < quiet_steps + 2:
        return target_ms
    threshold = float(np.percentile(window, FLOOR_PERCENTILE)) + ONSET_RISE_DB
    loud = window >= threshold
    onsets = [i for i in range(quiet_steps, len(window)) if loud[i] and not loud[i - quiet_steps:i].any()]
    if not onsets:
        return target_ms
    nearest = min(onsets, key=lambda i: abs(base_ms + (first + i) * HOP_MS - target_ms))
    return base_ms + (first + nearest) * HOP_MS - AUDIO_LEAD_MS


def refine_end(levels: np.ndarray, base_ms: int, target_ms: int, radius_ms: int = REFINE_RADIUS_MS) -> int:
    """A piece that ends around `target_ms` ends AUDIO_TAIL_MS after the speech offset nearest to it (less when the
    next sound is nearer than that). An offset is the first step under the local floor + ONSET_RISE_DB after a loud
    one that stays under it for QUIET_RUN_MS. With none in reach the target stays."""
    first, window = _window(levels, base_ms, target_ms, radius_ms)
    quiet_steps = QUIET_RUN_MS // HOP_MS
    if len(window) < quiet_steps + 2:
        return target_ms
    threshold = float(np.percentile(window, FLOOR_PERCENTILE)) + ONSET_RISE_DB
    loud = window >= threshold
    offsets = [i for i in range(1, len(window) - quiet_steps + 1)
               if loud[i - 1] and not loud[i:i + quiet_steps].any()]
    if not offsets:
        return target_ms
    nearest = min(offsets, key=lambda i: abs(base_ms + (first + i) * HOP_MS - target_ms))
    offset_ms = base_ms + (first + nearest) * HOP_MS
    quiet_run = next((j for j in range(nearest, len(window)) if loud[j]), len(window)) - nearest
    room_ms = quiet_run * HOP_MS - AUDIO_GUARD_MS
    return offset_ms + max(0, min(AUDIO_TAIL_MS, room_ms))


def refine_plan(video_path: str, plan: RecutPlan, outer: bool = True,
                words: Optional[Sequence[TranscriptWord]] = None) -> RecutPlan:
    """The plan with its cut points moved into the pause beside their word, by the audio's level curve.

    `outer` False leaves the window's own start and end alone (the planner's edges have their own rules: payoff fit
    and sentence snapping) and refines only the jump cuts. Never raises for audio trouble (an optional refinement,
    like the planner's audio peaks): a source whose audio cannot be read keeps the word-based cut points. A skip that
    would end up too short or outside the window makes the plan keep its word-based points. The plan's
    `end_ceiling_ms` holds: the audio's speech edge never moves the end past it.
    """
    pad = REFINE_RADIUS_MS + 200
    edges = [plan.start_ms, plan.end_ms] + [point for skip in plan.skips for point in skip]
    anchors = plan.anchors if plan.anchors is not None and len(plan.anchors[2]) == len(plan.skips) else None
    if anchors is not None:
        edges += [anchors[0], anchors[1]] + [point for skip in anchors[2] for point in skip]
    try:
        base = max(0, min(edges) - pad - (RECUT_RADIUS_MS if anchors else 0))
        levels = measure_levels(video_path, base, max(edges) + pad + (RECUT_RADIUS_MS if anchors else 0))
    except Exception as error:  # noqa: BLE001 - optional refinement: keep the word-based cut points
        logger.warning("Jump-cut audio refinement skipped (%s)", type(error).__name__)
        return plan
    if anchors is None:
        start = refine_start(levels, base, plan.start_ms) if outer else plan.start_ms
        end = refine_end(levels, base, plan.end_ms) if outer else plan.end_ms
        skips = [(refine_end(levels, base, skip_start), refine_start(levels, base, skip_end))
                 for skip_start, skip_end in plan.skips]
    else:
        start = _anchored(refine_start, levels, base, anchors[0], plan.start_ms)
        end = _anchored(refine_end, levels, base, anchors[1], plan.end_ms)
        skips = [(_anchored(refine_end, levels, base, wanted[0], skip[0]), _anchored(refine_start, levels, base, wanted[1], skip[1]))
                 for wanted, skip in zip(anchors[2], plan.skips)]
    if plan.end_ceiling_ms is not None:
        end = min(end, plan.end_ceiling_ms)
    skips = [(a, b) for a, b in skips if b - a >= MIN_SKIP_MS and start < a and b < end]
    if words:
        # a piece that ends never reaches the next word's start: the captions would flash a word the audio barely has
        end = _not_into_next_word(end, plan.end_ms, words)
        skips = [(_not_into_next_word(a, word_a, words), b) for (a, b), (word_a, _word_b) in zip(skips, plan.skips)] \
            if len(skips) == len(plan.skips) else skips
    if end <= start:
        return plan
    refined = RecutPlan(start_ms=start, end_ms=end, skips=merge_ranges(skips))
    if len(refined.skips) != len(plan.skips):
        logger.warning("Jump-cut audio refinement dropped a skip; keeping the word-based cut points")
        return plan
    return RecutPlan(start_ms=refined.start_ms, end_ms=refined.end_ms, skips=refined.skips, anchors=plan.anchors,
                     end_ceiling_ms=plan.end_ceiling_ms)


def _not_into_next_word(point_ms: int, word_point_ms: int, words: Sequence[TranscriptWord]) -> int:
    """A cut that ends a piece, held back at the start of the first word that begins after the word-based end
    (`word_point_ms`) and before the audio-refined `point_ms`; never earlier than the word-based end itself."""
    for word in words:
        if word_point_ms - WORD_GUARD_MS <= word.start_time_ms < point_ms:
            return max(word_point_ms, word.start_time_ms)
    return point_ms


def _anchored(refiner: Any, levels: np.ndarray, base_ms: int, wanted_ms: int, word_ms: int) -> int:
    """A cut point for a time a person gave: the speech edge nearest to it within RECUT_RADIUS_MS; when the audio has
    none there, the word-based point refined as usual."""
    moved = refiner(levels, base_ms, wanted_ms, RECUT_RADIUS_MS)
    return moved if moved != wanted_ms else refiner(levels, base_ms, word_ms)
