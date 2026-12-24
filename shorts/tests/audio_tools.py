"""Audio measurement for the sound-and-emoji tests, standard library only: decode a clip's audio to raw
samples with the engine's ffmpeg and look at one frequency over short frames (Goertzel), so a test can say when a tone
began, stopped or came back, to the millisecond, instead of trusting the filter graph."""

from __future__ import annotations

import array
import math
import re
import subprocess
from pathlib import Path

from stream_fixtures import state

RATE = 16000
FRAME_S = 0.01
FLOOR_DB = -120.0


def ffmpeg_path() -> str:
    import clip_job  # imported late: it reads SHORTS_ENGINE_DIR when stream_state loads

    return str(clip_job.ENGINE_BIN / "ffmpeg")


def decode(path: Path, start: float = 0.0, length: float | None = None) -> array.array:
    """Mono 16 kHz signed samples of a file's audio (or of [start, start + length])."""
    cmd = [ffmpeg_path(), "-nostdin", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if length is not None:
        cmd += ["-t", f"{length:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    done = subprocess.run(cmd, env=state.child_env(), capture_output=True, check=True, timeout=300)
    samples = array.array("h")
    samples.frombytes(done.stdout[:len(done.stdout) // 2 * 2])
    return samples


def tone_db(samples: array.array, frequency: float, start_s: float, end_s: float) -> float:
    """Level (dBFS, a sine of full scale reads about -3) of `frequency` in samples[start_s:end_s] (Goertzel)."""
    first, last = int(start_s * RATE), min(len(samples), int(end_s * RATE))
    count = last - first
    if count <= 0:
        return FLOOR_DB
    coefficient = 2 * math.cos(2 * math.pi * frequency / RATE)
    previous = before = 0.0
    for index in range(first, last):
        current = samples[index] / 32768.0 + coefficient * previous - before
        before, previous = previous, current
    power = previous * previous + before * before - coefficient * previous * before
    amplitude = 2 * math.sqrt(max(power, 0.0)) / count  # peak amplitude of the matching sine
    return 20 * math.log10(amplitude) if amplitude > 1e-9 else FLOOR_DB


def tone_track(samples: array.array, frequency: float, start_s: float, end_s: float) -> list[tuple[float, float]]:
    """[(time, dB)] of one tone every FRAME_S between start_s and end_s."""
    steps = int(round((end_s - start_s) / FRAME_S))
    return [(start_s + step * FRAME_S, tone_db(samples, frequency, start_s + step * FRAME_S, start_s + (step + 1) * FRAME_S))
            for step in range(steps)]


def first_time(track: list[tuple[float, float]], predicate) -> float | None:
    return next((time for time, level in track if predicate(level)), None)


def lag_ms(before: array.array, after: array.array, start_s: float, length_s: float, max_lag_ms: float = 20.0) -> float:
    """How many milliseconds `after` runs behind `before` around a broadband sound (cross-correlation over a window)."""
    first, last = int(start_s * RATE), int((start_s + length_s) * RATE)
    reach = int(max_lag_ms / 1000 * RATE)
    best_lag, best_score = 0, None
    for lag in range(-reach, reach + 1):
        score = sum(before[i] * after[i + lag] for i in range(first, last))
        if best_score is None or score > best_score:
            best_lag, best_score = lag, score
    return best_lag * 1000.0 / RATE


def mean_volume_db(path: Path, start: float, length: float) -> float:
    """ffmpeg's volumedetect mean volume (dBFS, RMS-like) over a window of a file."""
    done = subprocess.run([ffmpeg_path(), "-nostdin", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(path),
                           "-vn", "-af", "volumedetect", "-f", "null", "-"], env=state.child_env(), capture_output=True,
                          text=True, check=True, timeout=300)
    found = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?) dB", done.stderr)
    return float(found.group(1)) if found else FLOOR_DB
