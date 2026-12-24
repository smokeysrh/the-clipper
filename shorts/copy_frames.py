"""Frames for the copy call: the copy model sees the clip, not only its words.

clip_job.py's one batched copy call per attempt gets a few still frames from each clip next to the timed transcript,
so a hook can name what is on screen. No extra model call: the frames ride in the same call as image parts.

Which frames: 3 to 6 per clip (more for a longer clip), weighted to the two places a Short is won or lost. The
opening (the first second must already have something happening) and the payoff (the clip ends right
after the punchline, so the last spoken line is where the payoff sits). The payoff is found from the timed
transcript: the last `[seconds]` marker is where the final run of words starts. Pure functions here; the ffmpeg
run is `extract_frames`, which takes the binary and environment from clip_job.py.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

FRAMES_MIN = 3
FRAMES_MAX = 6
SECONDS_PER_EXTRA_FRAME = 20.0  # 3 frames up to 20 s, then one more per 20 s, capped at FRAMES_MAX
OPENING_SECONDS = 0.5  # the first frame: what the viewer sees at once
SECOND_OPENING_SECONDS = 3.0  # the opening beat, before the hook card has been read
END_MARGIN_SECONDS = 0.8  # the last frame sits this far before the cut, so it is still the payoff and never a black tail
PAYOFF_AFTER_START_SECONDS = 0.4  # into the final spoken run: the line is landing
SETUP_BEFORE_PAYOFF_SECONDS = 1.5  # the beat before the payoff: what the line is answering
NO_TRANSCRIPT_PAYOFF_SHARE = 0.8  # without word timings the payoff is assumed to start four fifths in
MIN_FRAME_GAP_SECONDS = 1.0  # two frames closer than this show the same thing
FRAME_WIDTH_PX = 540  # half of the 1080 px clip: on-screen text stays readable, the call stays small
FRAME_JPEG_QUALITY = "4"  # ffmpeg mjpeg -q:v (2 best, 31 worst)
FRAME_TIMEOUT_SECONDS = 120
FRAME_EXTENSION = ".jpg"
JPEG_MAGIC = b"\xff\xd8\xff"
TIMING_MARKER = re.compile(r"\[(\d+(?:\.\d+)?)\]")
EVEN_SPLITS = (0.25, 0.75, 0.4, 0.6, 0.15, 0.9, 0.5)  # fallback positions when the priority list is too crowded


def frame_count(duration_s: float) -> int:
    """How many frames a clip of this length gets: 3 to 6, one more for every 20 s."""
    return max(FRAMES_MIN, min(FRAMES_MAX, FRAMES_MIN + int(max(duration_s, 0.0) // SECONDS_PER_EXTRA_FRAME)))


def payoff_start(duration_s: float, timed_transcript: str | None) -> float:
    """Seconds into the clip where the payoff (the final spoken run) starts: the last time marker of the timed
    transcript, or four fifths in when the clip has no word timings."""
    markers = [float(value) for value in TIMING_MARKER.findall(timed_transcript or "")]
    if markers and 0.0 <= markers[-1] <= duration_s:
        return markers[-1]
    return duration_s * NO_TRANSCRIPT_PAYOFF_SHARE


def frame_times(duration_s: float, timed_transcript: str | None = None) -> list[float]:
    """The seconds to grab frames at, ascending, each at least MIN_FRAME_GAP_SECONDS from the next and inside the clip.

    Priority order (the first `frame_count` that fit): the opening, the payoff landing, the last moment before the cut,
    the second opening beat, the setup before the payoff, the middle. A clip too crowded for the list is filled with
    evenly spread positions, so a clip always gets `frame_count` frames.
    """
    if not duration_s or duration_s <= 0:
        return []
    want = frame_count(duration_s)
    last = max(duration_s - END_MARGIN_SECONDS, 0.0)
    payoff = payoff_start(duration_s, timed_transcript)
    priority = [min(OPENING_SECONDS, duration_s / 4), payoff + PAYOFF_AFTER_START_SECONDS, last,
                SECOND_OPENING_SECONDS, payoff - SETUP_BEFORE_PAYOFF_SECONDS, duration_s / 2]
    chosen: list[float] = []
    for moment in [*priority, *(duration_s * share for share in EVEN_SPLITS)]:
        moment = round(min(max(moment, 0.0), last), 2)
        if all(abs(moment - taken) >= MIN_FRAME_GAP_SECONDS for taken in chosen):
            chosen.append(moment)
        if len(chosen) == want:
            break
    return sorted(chosen)


def frame_name(key: str, index: int) -> str:
    return f"{key}-{index:02d}{FRAME_EXTENSION}"


def extract_frames(ffmpeg: str | Path, env: dict, clip: Path, key: str, duration_s: float,
                   timed_transcript: str | None, out_dir: Path) -> tuple[list[dict], list[str]]:
    """Grab the clip's frames into `out_dir`. Returns ([{seconds, path}...] in time order, [problem...]).

    Frame trouble never fails the job: a frame that cannot be made is a problem line for the copy
    log, and the caller titles the clip from its words (the model still has the transcript). That covers ffmpeg
    missing or not runnable (the first spawn error ends this clip's grab, since every later frame would fail the
    same way), a timeout, a frames folder that is a file or cannot be created, and a frame file that cannot be read
    or removed. What counts as a frame does not loosen: a picture without JPEG magic is dropped, never passed on."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return [], [f"{key}: the frames folder can't be used ({os_reason(error)})"]
    frames, problems = [], []
    for index, moment in enumerate(frame_times(duration_s, timed_transcript), 1):
        target = out_dir / frame_name(key, index)
        cmd = [str(ffmpeg), "-nostdin", "-v", "error", "-y", "-ss", f"{moment:.2f}", "-i", str(clip), "-frames:v", "1",
               "-vf", f"scale={FRAME_WIDTH_PX}:-2", "-q:v", FRAME_JPEG_QUALITY, str(target)]
        try:
            done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=FRAME_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            problems.append(f"{key}: the frame at {moment:.1f} s timed out")
            continue
        except (OSError, subprocess.SubprocessError) as error:  # ffmpeg missing, not executable, cannot be started
            problems.append(f"{key}: ffmpeg could not be run ({os_reason(error)})")
            break
        try:
            is_picture = done.returncode == 0 and target.is_file() and target.read_bytes()[:3] == JPEG_MAGIC
            reason = (done.stderr.strip().splitlines() or ["no picture was written"])[-1][:160]
        except OSError as error:
            is_picture, reason = False, f"the file could not be read: {os_reason(error)}"
        if not is_picture:
            problems.append(f"{key}: no frame at {moment:.1f} s ({reason})")
            try:
                target.unlink(missing_ok=True)
            except OSError as error:  # never listed as a frame; the folder goes with the work folder
                problems.append(f"{key}: the unusable file {target.name} could not be removed ({os_reason(error)})")
            continue
        frames.append({"seconds": moment, "path": str(target)})
    return frames, problems


def os_reason(error: Exception) -> str:
    """A short reason for the copy log: the OS's own wording when there is one."""
    return (getattr(error, "strerror", None) or type(error).__name__)[:160]
