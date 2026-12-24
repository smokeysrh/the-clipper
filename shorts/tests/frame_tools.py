"""Frame reading for the overlay tests: decode one frame of a clip to raw RGB with the engine's FFmpeg and look
at pixels in plain Python (the test interpreter has no Pillow). The conversion uses the BT.709 matrix and TV
range the clips are tagged with, which is how a player shows them."""

from __future__ import annotations

import subprocess
from pathlib import Path

from stream_fixtures import state

WIDTH, HEIGHT = 1080, 1920
SPARK = (0xFB, 0xA1, 0x02)


def ffmpeg_path() -> str:
    import clip_job  # imported late: it reads SHORTS_ENGINE_DIR when stream_state loads

    return str(clip_job.ENGINE_BIN / "ffmpeg")


def frame_rgb(video: Path, seconds: float) -> bytes:
    done = subprocess.run(
        [ffmpeg_path(), "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(video), "-frames:v", "1",
         "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-"],
        env=state.child_env(), capture_output=True, check=True, timeout=120)
    if len(done.stdout) != WIDTH * HEIGHT * 3:
        raise AssertionError(f"expected a {WIDTH}x{HEIGHT} frame at {seconds}s, got {len(done.stdout)} bytes")
    return done.stdout


def pixel(frame: bytes, x: int, y: int) -> tuple[int, int, int]:
    offset = (y * WIDTH + x) * 3
    return frame[offset], frame[offset + 1], frame[offset + 2]


def near(color: tuple[int, int, int], target: tuple[int, int, int], tolerance: int) -> bool:
    return all(abs(color[i] - target[i]) <= tolerance for i in range(3))


def count_near(frame: bytes, box: tuple[int, int, int, int], target: tuple[int, int, int], tolerance: int = 10,
               step: int = 2) -> int:
    x0, y0, x1, y1 = box
    return sum(1 for y in range(y0, y1, step) for x in range(x0, x1, step) if near(pixel(frame, x, y), target, tolerance))


def mean_abs_diff(first: bytes, second: bytes, box: tuple[int, int, int, int], step: int = 3) -> float:
    x0, y0, x1, y1 = box
    total = samples = 0
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            a, b = pixel(first, x, y), pixel(second, x, y)
            total += abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])
            samples += 3
    return total / samples


def audio_md5(video: Path) -> str:
    """MD5 of the audio packets as stored (stream copy): equal md5 means the audio was copied untouched."""
    done = subprocess.run([ffmpeg_path(), "-v", "error", "-i", str(video), "-map", "0:a:0", "-c", "copy", "-f", "md5", "-"],
                          env=state.child_env(), capture_output=True, text=True, check=True, timeout=120)
    return done.stdout.strip()
