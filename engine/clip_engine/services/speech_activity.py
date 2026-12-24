"""
Measured speech for tight pacing.

Whisper's word timings stretch a word over the pause next to it, so a thinking pause in the middle of a sentence
reads as part of a word and tight pacing never sees it. This measures where speech actually is in a clip's window
with Silero VAD, which faster-whisper ships: `whisper_worker.py --speech-only` in the local Whisper environment, the
same interpreter and environment local transcription uses (`local_whisper`), so the engine's own Python gains no
dependency. The worker measures speech (Silero VAD) and sound (the voice band's level), which shows the short and
quiet words Silero misses and the soft starts it is late for.

Only the pieces of the window that play are measured (a jump cut's skip is neither decoded nor part of the room's
floor), each extracted on the render's own audio clock, and the answer comes back in window time.

An optional signal, like the audio peaks: any failure (no local Whisper environment, a source without audio, ffmpeg or
the worker failing or running past SPEECH_TIMEOUT_SECONDS, malformed output) is a warning in the log and None, and
pacing then finds pauses from the word timings alone. A cancelled job stops both child processes and still cancels.
"""

import asyncio
import json
import logging
import math
import os
import tempfile
import wave
from typing import NamedTuple, Optional, Sequence

from clip_engine.services.jump_cuts import pieces_from_skips
from clip_engine.services.local_whisper import STDERR_TAIL_BYTES, WORKER_PATH, worker_environment
from clip_engine.services.media_process import MEDIA_INPUT_OPTIONS, media_child_env
from clip_engine.services.process_tree import terminate_process

logger = logging.getLogger(__name__)

SPEECH_SAMPLE_RATE = 16000
# Silero reads 90 s of audio in 0.7 s on a desktop machine and a Short's window extracts in about as long. This
# bounds the whole measurement, so a wedged ffmpeg or worker costs a clip a minute at most.
SPEECH_TIMEOUT_SECONDS = 60
# How much of a failing tool's stderr the warning quotes, and the read size while it runs.
STDERR_LOG_CHARS = 1000
STDERR_READ_BYTES = 1 << 16


class MeasuredSpeech(NamedTuple):
    """Stretches in window ms, in order: speech (Silero VAD) and sound (the voice band's level)."""

    speech: list[tuple[int, int]]
    sound: list[tuple[int, int]]


class SpeechMeasureError(RuntimeError):
    """ffmpeg or the speech worker failed; the message carries its exit code and stderr tail."""


def _stretches(value: object, played_ms: int) -> list[tuple[int, int]]:
    if not isinstance(value, list):
        raise ValueError("no speech list")
    found = []
    for item in value:
        if not (isinstance(item, list) and len(item) == 2
                and all(type(number) in (int, float) and math.isfinite(number) for number in item)):
            raise ValueError("a speech stretch is not two numbers")
        start, end = max(0, round(item[0] * 1000)), min(played_ms, round(item[1] * 1000))
        if end > start:
            found.append((start, end))
    return sorted(found)


def parse_speech(raw: str, played_ms: int) -> MeasuredSpeech:
    """The worker's {"speech": [[start, end], ...], "sound": [...]} (seconds) in ms; ValueError if malformed."""
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    return MeasuredSpeech(_stretches(data.get("speech"), played_ms), _stretches(data.get("sound"), played_ms))


def to_window(stretches: list[tuple[int, int]], pieces: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Stretches on the played audio (the pieces back to back) in window ms; one that spans a join is split there."""
    found, offset = [], 0
    for piece_start, piece_end in pieces:
        for start, end in stretches:
            start, end = max(start, offset), min(end, offset + piece_end - piece_start)
            if end > start:
                found.append((piece_start + start - offset, piece_start + end - offset))
        offset += piece_end - piece_start
    return sorted(found)


async def _run(command: list[str], env: dict[str, str], what: str) -> None:
    """Run a child to its end keeping a bounded stderr tail; stop it and its descendants when cancelled (the timeout
    cancels too). SpeechMeasureError, with the exit code and stderr tail, when it fails."""
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE, env=env)
    tail = bytearray()

    async def read_stderr() -> None:
        assert process.stderr is not None
        while chunk := await process.stderr.read(STDERR_READ_BYTES):
            tail.extend(chunk)
            del tail[:-STDERR_TAIL_BYTES]

    try:
        await asyncio.gather(read_stderr(), process.wait())
    except BaseException:
        await terminate_process(process)
        raise
    if process.returncode != 0:
        stderr = tail.decode("utf-8", errors="replace").strip()[-STDERR_LOG_CHARS:]
        raise SpeechMeasureError(f"{what} exited {process.returncode}: {stderr or '(no stderr)'}")


def _pcm(path: str, samples: int) -> bytes:
    """A piece's 16-bit mono samples, padded with silence or trimmed to exactly `samples`, so the clocks line up."""
    with wave.open(path, "rb") as handle:
        frames = handle.readframes(samples)
    return frames + b"\0\0" * (samples - len(frames) // 2)


async def _measure(video_path: str, window_start_ms: int, pieces: list[tuple[int, int]], python: str,
                   work: str) -> MeasuredSpeech:
    audio_path, output_path = os.path.join(work, "played.wav"), os.path.join(work, "speech.json")
    played = bytearray()
    for index, (start, end) in enumerate(pieces):
        piece_path = os.path.join(work, f"piece-{index}.wav")
        # The render's audio clock (rendering_service, transcription_service): seek and bound the input, and
        # materialize a delayed audio start or a dropped packet as silence, so stretches land where the render plays.
        await _run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-accurate_seek", "-ss", f"{(window_start_ms + start) / 1000:.3f}", "-t", f"{(end - start) / 1000:.3f}",
            *MEDIA_INPUT_OPTIONS, "-i", video_path,
            "-map", "0:a:0", "-vn",
            "-af", f"aresample={SPEECH_SAMPLE_RATE}:async=1:first_pts=0:min_hard_comp=0.001",
            "-ac", "1", "-ar", str(SPEECH_SAMPLE_RATE), "-c:a", "pcm_s16le", piece_path,
        ], media_child_env(), "ffmpeg")
        played += _pcm(piece_path, round((end - start) * SPEECH_SAMPLE_RATE / 1000))
    with wave.open(audio_path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SPEECH_SAMPLE_RATE)
        handle.writeframes(bytes(played))
    await _run([python, WORKER_PATH, "--speech-only", "--audio", audio_path, "--output", output_path],
               worker_environment(python), "speech worker")
    with open(output_path, encoding="utf-8") as handle:
        measured = parse_speech(handle.read(), sum(end - start for start, end in pieces))
    return MeasuredSpeech(to_window(measured.speech, pieces), to_window(measured.sound, pieces))


async def measure_speech(video_path: str, window_start_ms: int, window_ms: int, python: str,
                         work_dir: Optional[str] = None,
                         skips: Sequence[tuple[int, int]] = ()) -> Optional[MeasuredSpeech]:
    """Speech in the window [window_start_ms, window_start_ms + window_ms) of the source, in window ms, measured on
    the pieces that play (the window minus `skips`, in window ms).

    None when it cannot be measured; never raises an `Exception` (a cancelled job still stops).
    """
    if not os.path.isfile(python):
        logger.warning("Measured speech skipped: no local Whisper environment; pauses come from the word timings")
        return None
    pieces = pieces_from_skips(0, window_ms, skips)
    try:
        with tempfile.TemporaryDirectory(prefix="clip-speech-", dir=work_dir) as work:
            measured = await asyncio.wait_for(_measure(video_path, window_start_ms, pieces, python, work),
                                              timeout=SPEECH_TIMEOUT_SECONDS)
    except Exception as error:  # noqa: BLE001 - optional signal: every failure falls back to the word timings
        logger.warning("Measured speech skipped (%s: %s); pauses come from the word timings",
                       type(error).__name__, str(error) or f"over {SPEECH_TIMEOUT_SECONDS} s")
        return None
    logger.info("Measured speech: %d stretches, %.1fs of %.1fs played", len(measured.speech),
                sum(end - start for start, end in measured.speech) / 1000,
                sum(end - start for start, end in pieces) / 1000)
    return measured
