"""
Clip Editor - decides which parts of a clip's timeline to keep.

"Tight" pacing removes dead air and filler words ("um", "uh") the way a
short-form editor would, while protecting moments that only look like
silence: screen demos, laughter and applause.

All times here are milliseconds from the start of the render window. The
result is a list of keep intervals plus a TimeMap that converts window time
to output time, which captions, layout switches and overlays share so
everything stays in sync after the cuts.
"""

import re
from dataclasses import dataclass
from typing import Optional, Union

from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout
from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord


class Pacing:
    TIGHT = "tight"      # cut dead air and filler words
    NATURAL = "natural"  # keep the original timing

    ALL = (TIGHT, NATURAL)


# Only pure hesitation sounds: words like "like", "so" or "ah" often carry meaning.
FILLER_WORDS = frozenset({"um", "uh", "uhm", "umm", "uhh", "erm", "er", "hmm", "hm", "mm", "mhm"})

# Longest pause kept as-is, per layout. Silence on a talking head is dead air;
# on a screen recording it is usually something happening on screen.
MAX_PAUSE_MS = {
    LayoutType.TALKING_HEAD: 700,
    LayoutType.TWO_SHOT: 700,
    LayoutType.SCREEN_CAM: 2000,
    LayoutType.SCREEN: None,  # never cut
}
# How much of a removed pause survives (split across both sides of the cut),
# so speech keeps a natural breath instead of machine-gun jump cuts.
KEEP_PAUSE_MS = 260
# Silence kept before the first and after the last word.
LEAD_IN_MS = 120
TAIL_MS = 380
# Cuts shorter than this aren't worth a jump; pieces shorter than this look glitchy.
MIN_CUT_MS = 200
MIN_PIECE_MS = 400
# Cut points land on this grid so every video piece is a whole number of frames.
FRAME_MS = 1000 / 30
# Longform episodes breathe more: a 700 ms limit over 15 minutes is hundreds
# of jump cuts. Pauses up to this stay, and a cut one keeps more of its air.
LONGFORM_MIN_PAUSE_MS = 1300
LONGFORM_KEEP_PAUSE_MS = 450
# Measured speech. Whisper stretches a word's timing over the pause next to it, so a thinking pause in
# the middle of a sentence reads as part of a word and no word gap shows it. With measured speech the pauses are the
# silences between measured speech instead. A word with less measured speech than this inside its timing is one the
# measurement did not hear: its speech is the measured sound inside its timing. Such a word timing with no measured
# sound in it either is a pause Whisper stretched a word over only when it is longer than STRETCHED_WORD_MS; a
# shorter one is a real word too quiet to measure, and stays whole.
MIN_VOICED_MS = 50
STRETCHED_WORD_MS = 500


def is_filler(word: str) -> bool:
    return re.sub(r"[^a-z]", "", word.lower()) in FILLER_WORDS


def _snap(t: float) -> int:
    return int(round(round(t / FRAME_MS) * FRAME_MS))


@dataclass
class WindowWord:
    start_ms: int
    end_ms: int
    text: str


def window_words(segments: list[TranscriptSegment], window_start_ms: int, window_ms: int) -> list[WindowWord]:
    """Words inside the window, in window time."""
    words: list[WindowWord] = []
    for seg in segments:
        for w in seg.words:
            s, e = w.start_time_ms - window_start_ms, w.end_time_ms - window_start_ms
            if e > 0 and s < window_ms:
                words.append(WindowWord(max(0, s), min(window_ms, e), w.word))
    words.sort(key=lambda w: w.start_ms)
    return words


def reaction_intervals(segments: list[TranscriptSegment], window_start_ms: int, window_ms: int) -> list[tuple[int, int]]:
    """Gaps right after sentences that drew a reaction (laughter, applause)."""
    protected = []
    ordered = sorted(segments, key=lambda s: s.start_time_ms)
    for seg, nxt in zip(ordered, ordered[1:] + [None]):
        if not getattr(seg, "audio_events", None):
            continue
        start = seg.end_time_ms - window_start_ms
        end = (nxt.start_time_ms if nxt else seg.end_time_ms + 3000) - window_start_ms
        if end > 0 and start < window_ms:
            protected.append((max(0, start), min(window_ms, end)))
    return protected


def range_intervals(ranges_ms: list[tuple[int, int]], window_start_ms: int, window_ms: int) -> list[tuple[int, int]]:
    """Source-time ranges that touch the window, as window-time intervals (clipped to it)."""
    protected = []
    for start, end in ranges_ms:
        start, end = start - window_start_ms, end - window_start_ms
        if end > 0 and start < window_ms:
            protected.append((max(0, start), min(window_ms, end)))
    return protected


# Pause threshold when shot content is unknown (analysis failed or skipped):
# the screen+webcam limit, so a silent demo isn't jump-cut like dead air.
UNKNOWN_MAX_PAUSE_MS = MAX_PAUSE_MS[LayoutType.SCREEN_CAM]


def _max_pause_at(plan: Optional[ClipLayoutPlan], t_ms: int) -> Optional[int]:
    """Pause threshold for the shot playing at t_ms."""
    if plan is None:
        return UNKNOWN_MAX_PAUSE_MS
    shot: Optional[ShotLayout] = next((s for s in plan.shots if s.start_ms <= t_ms < s.end_ms), None)
    layout = (shot.detected_layout or shot.layout) if shot else LayoutType.TALKING_HEAD
    return MAX_PAUSE_MS.get(layout, MAX_PAUSE_MS[LayoutType.TALKING_HEAD])


def measured_silences(
    words: list[WindowWord],
    speech_ms: list[tuple[int, int]],
    sound_ms: Optional[list[tuple[int, int]]] = None,
) -> list[tuple[int, int]]:
    """Silences between the first word's start and the last word's end, from measured speech.

    Speech is every measured speech stretch, every stretch of measured sound that touches one (a soft start or a
    trailing consonant the speech measure cut short), and the sound inside the timing of each word the speech measure
    did not hear (under MIN_VOICED_MS of its timing is measured speech): a quiet "Let's" or a short "Cool". Sound
    anywhere else (a breath, a click in the pause) never holds a pause open. A word timing longer than
    STRETCHED_WORD_MS with no sound in it either is one Whisper stretched over a pause: the word itself is in the
    speech next to it. A shorter one, or any unheard word when no sound was measured at all, is kept whole: a missing
    measurement never deletes a word.
    """
    if not words:
        return []
    heard = sorted(speech_ms)
    sound = sorted(sound_ms or [])
    evidence = list(heard)
    evidence += [(start, end) for start, end in sound if any(min(end, b) >= max(start, a) for a, b in heard)]
    for word in words:
        voiced = sum(max(0, min(word.end_ms, end) - max(word.start_ms, start)) for start, end in heard)
        if voiced < MIN_VOICED_MS:
            inside = [
                (max(start, word.start_ms), min(end, word.end_ms)) for start, end in sound
                if min(end, word.end_ms) > max(start, word.start_ms)
            ]
            if not inside and (word.end_ms - word.start_ms <= STRETCHED_WORD_MS or not sound):
                inside = [(word.start_ms, word.end_ms)]
            evidence += inside
    merged: list[list[int]] = []
    for start, end in sorted(evidence):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    first, last = min(w.start_ms for w in words), max(w.end_ms for w in words)
    silences = []
    for (_, start), (end, _) in zip(merged, merged[1:]):
        start, end = max(start, first), min(end, last)
        if end > start:
            silences.append((start, end))
    return silences


def _without(
    intervals: list[tuple[int, int]],
    cuts: list[tuple[int, int]],
    min_remnant: int = 0,
) -> list[tuple[int, int]]:
    """`intervals` with every `cuts` interval taken out (exact: no frame grid). A piece a cut trimmed that is shorter
    than `min_remnant` goes too (Silero's padding past a cut filler); an interval no cut touches stays whole."""
    for c_start, c_end in cuts:
        kept: list[tuple[int, int]] = []
        for start, end in intervals:
            if end <= c_start or start >= c_end:
                kept.append((start, end))
                continue
            for p_start, p_end in ((start, min(end, c_start)), (max(start, c_end), end)):
                if p_end > p_start and p_end - p_start >= min_remnant:
                    kept.append((p_start, p_end))
        intervals = kept
    return intervals


def compute_keep_intervals(
    words: list[WindowWord],
    window_ms: int,
    plan: Optional[ClipLayoutPlan] = None,
    protected: Optional[list[tuple[int, int]]] = None,
    longform: bool = False,
    pause_cap_ms: Optional[int] = None,
    speech_ms: Optional[list[tuple[int, int]]] = None,
    sound_ms: Optional[list[tuple[int, int]]] = None,
) -> list[tuple[int, int]]:
    """Intervals of the window to keep under tight pacing.

    `longform` keeps pauses up to LONGFORM_MIN_PAUSE_MS (fillers are still cut).
    `pause_cap_ms` lowers every layout's pause limit to at most that (a screen + webcam shot keeps
    pauses up to 2 s by default, which is more than a Short can spare). With it, a pause between two spoken words on
    a screen-only shot is cut too (the speaker is talking, so the silence is dead air); without it a screen-only
    shot is never cut, and its lead-in and tail never are: silence there is the screen doing something. A pause past
    the limit is cut down to KEEP_PAUSE_MS.
    `speech_ms` and `sound_ms` are measured speech and measured sound in window time: when given, the
    pauses between words are the measured silences (`measured_silences`) instead of the gaps between word timings;
    fillers, lead-in and tail still go by the words.
    """
    protected = protected or []
    keep_pause_ms = LONGFORM_KEEP_PAUSE_MS if longform else KEEP_PAUSE_MS

    def pause_limit(t_ms: int, between_words: bool = False) -> Optional[int]:
        threshold = _max_pause_at(plan, t_ms)
        if longform:
            return None if threshold is None else max(threshold, LONGFORM_MIN_PAUSE_MS)
        if pause_cap_ms is not None and threshold is None and between_words:
            return pause_cap_ms
        if threshold is not None and pause_cap_ms is not None:
            return min(threshold, pause_cap_ms)
        return threshold

    spoken = sorted((w for w in words if not is_filler(w.text)), key=lambda w: (w.start_ms, w.end_ms))
    if not spoken:
        return [(0, window_ms)]
    # Speech spans: words that overlap or nest (a sustained word under short ones) are ONE span of speech, so a
    # pause is only ever the silence between spans, never a "gap" that lies inside another word.
    spans: list[list[int]] = []
    for word in spoken:
        if spans and word.start_ms < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], word.end_ms)
        else:
            spans.append([word.start_ms, word.end_ms])

    cuts: list[tuple[int, int]] = []

    def propose(gap_start: int, gap_end: int, keep_ms: int, threshold: Optional[int]) -> None:
        if threshold is None or gap_end - gap_start <= max(threshold, keep_ms):
            return
        cuts.append((gap_start + keep_ms // 2, gap_end - keep_ms // 2))

    # Lead-in and tail silence.
    first_start, last_end = spans[0][0], spans[-1][1]
    lead_threshold = pause_limit(first_start)
    if lead_threshold is not None and first_start > LEAD_IN_MS + MIN_CUT_MS:
        cuts.append((0, first_start - LEAD_IN_MS))
    tail_threshold = pause_limit(last_end)
    if tail_threshold is not None and window_ms - last_end > TAIL_MS + MIN_CUT_MS:
        cuts.append((last_end + TAIL_MS, window_ms))

    # Pauses between words. A gap that swallowed a filler word is always
    # compressed; plain pauses only past the layout's threshold. With measured
    # speech the plain pauses are the measured silences (after this loop), so
    # only a gap that holds a filler goes by the word timings here.
    all_words = sorted(words, key=lambda w: w.start_ms)
    filler_cuts: list[tuple[int, int]] = []
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        fillers = [
            w for w in all_words
            if prev_end <= w.start_ms and w.end_ms <= next_start and is_filler(w.text)
        ]
        if speech_ms is not None and not fillers:
            continue
        threshold = pause_limit(prev_end, between_words=True)
        if fillers and threshold is not None:
            threshold = 0
        before = len(cuts)
        propose(prev_end, next_start, keep_pause_ms, threshold)
        if fillers and len(cuts) > before:
            # Frame rounding must remove each filler in full. Otherwise its
            # first/last syllable can remain audible after the jump cut.
            cut_start, cut_end = cuts[-1]
            cuts[-1] = (
                min(cut_start, fillers[0].start_ms - FRAME_MS),
                max(cut_end, fillers[-1].end_ms + FRAME_MS),
            )
            filler_cuts.append(cuts[-1])
    if speech_ms is not None:
        # Silero hears "um" as speech. A filler that is cut is no speech here, so the pause beside it and the filler
        # go as one cut; otherwise the breath left at its edge makes a sliver that undoes the filler cut. Silero pads
        # speech by 30 ms on a 32 ms grid (and sound by 20 ms on 20 ms frames), so a stub under MIN_VOICED_MS just
        # outside the filler cut is that padding, not speech.
        heard = _without(speech_ms, filler_cuts, min_remnant=MIN_VOICED_MS)
        sound = _without(sound_ms or [], filler_cuts, min_remnant=MIN_VOICED_MS)
        for gap_start, gap_end in measured_silences(spoken, heard, sound):
            propose(gap_start, gap_end, keep_pause_ms, pause_limit(gap_start, between_words=True))

    # Never cut into protected moments; drop cuts too short to matter. Overlapping cuts (a filler beside a measured
    # pause) are one cut first: snapped one by one, the second's remainder can fall under MIN_CUT_MS and be dropped,
    # leaving part of the filler in.
    joined: list[tuple[int, int]] = []
    for start, end in sorted(cuts):
        if joined and start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    trimmed: list[tuple[int, int]] = []
    for start, end in joined:
        for p_start, p_end in protected:
            if start < p_end and end > p_start:
                if p_start - start >= MIN_CUT_MS:
                    trimmed.append((start, p_start))
                start = max(start, p_end)
                if start >= end:
                    break
        if end - start >= MIN_CUT_MS:
            trimmed.append((start, end))

    # Snap to the frame grid, then invert cuts into keeps.
    keeps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in sorted(trimmed):
        start = _snap(max(start, cursor))
        # A cut through the end of the window must stay flush with that end.
        # Snapping it backward creates a sub-frame tail that the sliver merge
        # then glues to the previous piece, undoing the whole tail cut.
        end = window_ms if end >= window_ms else _snap(end)
        if end - start < MIN_CUT_MS:
            continue
        if start > cursor:
            keeps.append((cursor, start))
        cursor = end
    if cursor < window_ms:
        keeps.append((cursor, window_ms))

    # Absorb slivers: a tiny piece is glued back to its neighbour.
    merged: list[tuple[int, int]] = []
    for piece in keeps:
        if merged and piece[1] - piece[0] < MIN_PIECE_MS:
            # Restore the gap before the sliver rather than show a flash.
            merged[-1] = (merged[-1][0], piece[1])
        else:
            merged.append(piece)
    if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_PIECE_MS:
        merged[:2] = [(merged[0][0], merged[1][1])]
    return merged or [(0, window_ms)]


def subtract_intervals(
    keeps: list[tuple[int, int]],
    cuts: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """`keeps` with every `cuts` interval removed; pieces under MIN_PIECE_MS drop.

    Used for planner-chosen skips (tangents cut out of a longform episode),
    which apply on top of pacing and at natural timing alike.
    """
    result = keeps
    for c_start, c_end in sorted(cuts):
        c_start, c_end = _snap(c_start), _snap(c_end)
        if c_end <= c_start:
            continue
        pieces = []
        for k_start, k_end in result:
            if c_end <= k_start or c_start >= k_end:
                pieces.append((k_start, k_end))
                continue
            if c_start - k_start >= MIN_PIECE_MS:
                pieces.append((k_start, c_start))
            if k_end - c_end >= MIN_PIECE_MS:
                pieces.append((c_end, k_end))
        result = pieces
    return result or keeps


class TimeMap:
    """Maps window time to output time for a list of keep intervals."""

    def __init__(self, keeps: list[tuple[int, int]], window_ms: Optional[int] = None):
        self.keeps = keeps
        # The final keep can end before the window does when only trailing
        # silence was cut. The keeps alone cannot reveal that tail cut.
        self.window_ms = window_ms if window_ms is not None else (keeps[-1][1] if keeps else 0)
        self._offsets = []
        total = 0
        for start, end in keeps:
            self._offsets.append(total)
            total += end - start
        self.output_ms = total

    @property
    def removed_ms(self) -> int:
        return self.window_ms - self.output_ms

    @property
    def has_cuts(self) -> bool:
        return self.removed_ms > 0

    @property
    def cut_count(self) -> int:
        if not self.has_cuts or not self.keeps:
            return 0
        return (
            len(self.keeps) - 1
            + int(self.keeps[0][0] > 0)
            + int(self.keeps[-1][1] < self.window_ms)
        )

    def to_output(self, t_ms: int) -> Optional[int]:
        """Output time of a window instant, or None if it was cut."""
        for (start, end), offset in zip(self.keeps, self._offsets):
            if start <= t_ms <= end:
                return offset + t_ms - start
        return None

    def to_output_clamped(self, t_ms: int) -> int:
        """Output time of a window instant; cut instants map to the next kept frame."""
        for (start, end), offset in zip(self.keeps, self._offsets):
            if t_ms < start:
                return offset
            if t_ms <= end:
                return offset + t_ms - start
        return self.output_ms

    def to_window(self, output_ms: int) -> int:
        """Window time at which the edit's output reaches `output_ms` (the inverse of `to_output`); past the end, the
        end of the last kept stretch (the window's end when nothing was kept)."""
        for (start, end), offset in zip(self.keeps, self._offsets):
            if output_ms < offset + (end - start):
                return start + max(0, output_ms - offset)
        return self.keeps[-1][1] if self.keeps else self.window_ms

    def pieces_within(self, start_ms: int, end_ms: int) -> list[tuple[int, int]]:
        """Kept sub-intervals of [start_ms, end_ms)."""
        pieces = []
        for k_start, k_end in self.keeps:
            s, e = max(start_ms, k_start), min(end_ms, k_end)
            if e - s > 0:
                pieces.append((s, e))
        return pieces


def remap_plan(plan: ClipLayoutPlan, time_map: TimeMap) -> ClipLayoutPlan:
    """Copy of the plan with shot boundaries in output time (for overlays/captions)."""
    shots = []
    for shot in plan.shots:
        start, end = time_map.to_output_clamped(shot.start_ms), time_map.to_output_clamped(shot.end_ms)
        if end > start:
            copy = ShotLayout(**{**shot.__dict__})
            copy.start_ms, copy.end_ms = start, end
            shots.append(copy)
    if shots:
        shots[-1].end_ms = time_map.output_ms
    return ClipLayoutPlan(
        shots=shots or plan.shots[:1],
        source_width=plan.source_width,
        source_height=plan.source_height,
        vision_cost_usd=plan.vision_cost_usd,
    )


def remap_segments(
    segments: list[TranscriptSegment],
    window_start_ms: int,
    time_map: TimeMap,
    clip_end_ms: Optional[int] = None,
) -> list[TranscriptSegment]:
    """Transcript with filler words dropped and word times moved to output time.

    Times stay absolute (window_start + output offset) so the caption
    generator's clip-relative math is unchanged.

    `clip_end_ms` is the clip's own end (source ms). The window plays a little
    past it (audio padding), long enough for the next sentence's first word to
    start there. A word that starts at or after the clip's end is not part of
    the clip and is left out, so no caption shows it; one that starts before it
    stays, however far it runs on.
    """
    def said_in_clip(item: Union[TranscriptSegment, TranscriptWord]) -> bool:
        return clip_end_ms is None or item.start_time_ms < clip_end_ms

    remapped: list[TranscriptSegment] = []
    for seg in segments:
        if not seg.words:
            # Segment-level transcript (no word timings): keep it whole.
            start = time_map.to_output_clamped(seg.start_time_ms - window_start_ms)
            end = time_map.to_output_clamped(seg.end_time_ms - window_start_ms)
            text = seg.text
            if text and end > start and said_in_clip(seg):
                remapped.append(TranscriptSegment(
                    start_time_ms=window_start_ms + start, end_time_ms=window_start_ms + end,
                    text=text, speaker_label=seg.speaker_label,
                ))
            continue
        words = []
        for w in seg.words:
            if not said_in_clip(w):
                continue
            # Only hide a filler when the corresponding audio was removed.
            # Protected reactions and short gaps can leave it audible.
            relative_start = w.start_time_ms - window_start_ms
            relative_end = w.end_time_ms - window_start_ms
            pieces = time_map.pieces_within(relative_start, relative_end)
            if not pieces:
                continue
            # From the kept pieces: a measured-silence cut can take either end of a word timing Whisper stretched
            # over a pause, and the caption still runs for what is left of the word.
            start = time_map.to_output_clamped(pieces[0][0])
            end = time_map.to_output_clamped(pieces[-1][1])
            words.append(TranscriptWord(
                word=w.word,
                start_time_ms=window_start_ms + start,
                end_time_ms=window_start_ms + max(end, start + 1),
            ))
        if not words:
            continue
        remapped.append(TranscriptSegment(
            start_time_ms=words[0].start_time_ms,
            end_time_ms=words[-1].end_time_ms,
            text=" ".join(w.word for w in words),
            speaker_label=seg.speaker_label,
            words=words,
            audio_events=list(getattr(seg, "audio_events", []) or []),
        ))
    return remapped
