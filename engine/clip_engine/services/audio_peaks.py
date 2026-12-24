"""Audio energy peaks for clip planning.

The transcript says what was said, not how the room reacted. Laughter, cheering and raised excitement are loud,
sustained moments in the voice band. This module finds them with ffmpeg and numpy alone: no model, no network, and
the same answer every time for the same file.

How: the audio is band-limited to the voice range (explosions and music mostly live outside it), the level is
measured every 100 ms, and a moment counts as a peak when it stays well above the loudness of the surrounding
minute. The planner reads the peaks as events in the transcript; tight pacing treats them as protected
(laughter is not dead air). A peak says "something loud and sustained happened", not "this was laughter": the
planner still has to confirm it from the words and the frames.
"""

import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from clip_engine.services.media_process import MEDIA_INPUT_OPTIONS, MediaProcessError, media_process

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
HOP_MS = 100
HOP_SAMPLES = SAMPLE_RATE * HOP_MS // 1000
# Voice band: laughter, shouting and excited speech sit here; most game and music energy does not.
VOICE_BAND_FILTER = "highpass=f=250,lowpass=f=3800"
READ_CHUNK_BYTES = 1 << 20
AUDIO_TIMEOUT_SECONDS = 2 * 60 * 60

# A hop is "loud" when its smoothed level is this far above the median level around it...
PEAK_MIN_DB_OVER = 7.0
# ...and above this absolute floor, so quiet room noise never reads as a reaction.
SILENCE_FLOOR_DB = -48.0
SMOOTH_HOPS = 3
BASELINE_WINDOW_HOPS = 600  # 60 s each side of a block
BASELINE_BLOCK_HOPS = 50
# Loud hops closer together than this are one moment; shorter moments than MIN_PEAK_MS are claps and bumps.
MERGE_GAP_HOPS = 4
MIN_PEAK_MS = 500
MAX_PEAK_MS = 8000
# Keep the strongest few: a planner told about hundreds of "peaks" learns to ignore them.
PEAKS_PER_MINUTE = 1.5
MIN_PEAK_BUDGET = 12
STRONG_DB_OVER = 12.0


@dataclass(frozen=True)
class AudioPeak:
    """A loud, sustained moment in the voice band, in source time."""

    start_ms: int
    end_ms: int
    db_over: float  # the strongest hop's level over its surroundings, in dB

    @property
    def mid_ms(self) -> int:
        return (self.start_ms + self.end_ms) // 2

    @property
    def strength(self) -> str:
        return "strong" if self.db_over >= STRONG_DB_OVER else "moderate"


class SignalList(list):
    """An empty result from an optional planning signal that could not be produced, with the reason in `note`.

    It compares and iterates as the plain empty list the callers already handle; the job reads `.note` to show
    that the plan was made without this signal.
    """

    def __init__(self, iterable=(), note: Optional[str] = None):
        super().__init__(iterable)
        self.note = note


def peak_budget(duration_seconds: float) -> int:
    """How many peaks a source of this length may report."""
    return max(MIN_PEAK_BUDGET, math.ceil(max(0.0, duration_seconds) / 60.0 * PEAKS_PER_MINUTE))


def _rolling_baseline(levels: np.ndarray) -> np.ndarray:
    """Median level of the surrounding minute, held per block (cheap, and good enough for a loudness floor)."""
    baseline = np.empty_like(levels)
    for block_start in range(0, len(levels), BASELINE_BLOCK_HOPS):
        block_end = min(len(levels), block_start + BASELINE_BLOCK_HOPS)
        lo = max(0, block_start - BASELINE_WINDOW_HOPS)
        hi = min(len(levels), block_end + BASELINE_WINDOW_HOPS)
        baseline[block_start:block_end] = float(np.median(levels[lo:hi]))
    return baseline


def find_peaks(levels_db: np.ndarray, *, offset_ms: int = 0, budget: Optional[int] = None) -> list[AudioPeak]:
    """Peaks in a series of per-hop levels (dBFS, one value per HOP_MS), sorted by time.

    Pure function of its input. `offset_ms` is where the series starts in source time.
    """
    if len(levels_db) == 0:
        return []
    levels = np.asarray(levels_db, dtype=np.float64)
    kernel = np.ones(SMOOTH_HOPS) / SMOOTH_HOPS
    smooth = np.convolve(np.pad(levels, (SMOOTH_HOPS // 2, SMOOTH_HOPS - 1 - SMOOTH_HOPS // 2), mode="edge"),
                         kernel, mode="valid")
    over = smooth - _rolling_baseline(smooth)
    loud = (over >= PEAK_MIN_DB_OVER) & (smooth >= SILENCE_FLOOR_DB)

    runs: list[list[int]] = []
    for index in np.flatnonzero(loud):
        if runs and index - runs[-1][1] <= MERGE_GAP_HOPS:
            runs[-1][1] = int(index)
        else:
            runs.append([int(index), int(index)])

    peaks = []
    for first, last in runs:
        start_ms = offset_ms + first * HOP_MS
        end_ms = offset_ms + (last + 1) * HOP_MS
        if end_ms - start_ms < MIN_PEAK_MS:
            continue
        end_ms = min(end_ms, start_ms + MAX_PEAK_MS)
        peaks.append(AudioPeak(start_ms=start_ms, end_ms=end_ms, db_over=round(float(over[first:last + 1].max()), 1)))

    if budget is not None and len(peaks) > budget:
        peaks = sorted(sorted(peaks, key=lambda p: (-p.db_over, p.start_ms))[:budget], key=lambda p: p.start_ms)
    return peaks


def hop_levels_db(pcm: np.ndarray) -> np.ndarray:
    """dBFS of each whole HOP_SAMPLES block of int16 samples (a trailing partial block is ignored)."""
    blocks = len(pcm) // HOP_SAMPLES
    if blocks == 0:
        return np.empty(0)
    frames = pcm[:blocks * HOP_SAMPLES].astype(np.float64).reshape(blocks, HOP_SAMPLES) / 32768.0
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return 20.0 * np.log10(rms + 1e-9)


def measure_levels(video_path: str, start_seconds: Optional[float] = None,
                   end_seconds: Optional[float] = None) -> np.ndarray:
    """Per-hop voice-band levels of the source's first audio stream, streamed so memory stays flat on long streams."""
    command = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start_seconds:
        command += ["-ss", f"{start_seconds:.3f}"]
    command += [*MEDIA_INPUT_OPTIONS, "-i", video_path]
    if end_seconds is not None:
        command += ["-t", f"{max(0.0, end_seconds - (start_seconds or 0.0)):.3f}"]
    command += ["-map", "0:a:0", "-vn", "-af", VOICE_BAND_FILTER, "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-f", "s16le", "-"]
    levels: list[np.ndarray] = []
    carry = b""
    with media_process(command, timeout=AUDIO_TIMEOUT_SECONDS) as (process, _stderr):
        while chunk := process.stdout.read(READ_CHUNK_BYTES):
            data = carry + chunk
            usable = len(data) - len(data) % (2 * HOP_SAMPLES)
            if usable:
                levels.append(hop_levels_db(np.frombuffer(data[:usable], dtype="<i2")))
            carry = data[usable:]
    if process.returncode:
        raise MediaProcessError("Audio level measurement failed")
    return np.concatenate(levels) if levels else np.empty(0)


def detect_audio_peaks(video_path: str, duration_seconds: float, start_seconds: Optional[float] = None,
                       end_seconds: Optional[float] = None) -> list[AudioPeak]:
    """Peaks in the source's audio; an empty list (and a warning) when the audio cannot be measured.

    An optional signal, so it never raises: a source with no audio track, a failing ffmpeg, odd
    audio or an analysis error anywhere in here gives an empty list whose `.note` says why, and the job plans from
    the words. Only `Exception` is caught, so a cancelled job (`CancelledError`, `KeyboardInterrupt`) still stops.
    """
    try:
        levels = measure_levels(video_path, start_seconds, end_seconds)
        span = (end_seconds if end_seconds is not None else duration_seconds) - (start_seconds or 0.0)
        peaks = find_peaks(levels, offset_ms=round((start_seconds or 0.0) * 1000), budget=peak_budget(span))
    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning
        logger.warning("Audio peak detection skipped (%s)", type(error).__name__)
        return SignalList(note=f"audio peaks unavailable ({type(error).__name__}); planned from the words alone")
    logger.info("Audio peaks: %d of %d hops measured (%s)", len(peaks), len(levels),
                ", ".join(f"{p.start_ms / 1000:.1f}s+{p.db_over:g}dB" for p in peaks[:12]) or "none")
    return peaks
