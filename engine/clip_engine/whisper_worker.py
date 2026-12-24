#!/usr/bin/env python3
"""
Local speech-to-text worker.

Runs faster-whisper on a 16 kHz mono WAV and writes word-level timings as
JSON. It is launched by `clip_engine.services.local_whisper` with the Python
interpreter of the per-user Whisper environment, NOT with the engine's own
interpreter, so this file must stay standalone: standard library plus
faster-whisper only, and no imports from `clip_engine`.

Protocol:
  stdout  JSON lines: {"type": "progress", "percent": 0-100}
  stderr  diagnostics (never contains audio text)
  --output  JSON: {"text", "language", "duration", "device", "model",
                    "words": [{"word", "start", "end"}]}   seconds on the
                    audio's own clock
  --speech-only no transcription: --output is
                    {"speech": [[start, end], ...], "sound": [[start, end], ...]},
                    in seconds, in order: Silero VAD's speech stretches (through
                    faster-whisper) and where the voice band is well over the
                    audio's floor. Tight pacing finds pauses with them.

Robustness:
  * A CUDA failure while transcribing (not only while loading) is retried
    once on CPU.
  * Audio longer than one window is decoded and transcribed in bounded
    windows, so memory does not grow with the length of the recording. The
    windows are the hosted path's (`TranscriptionService.transcribe_audio`):
    300 s core, 1 s overlap each side, one owner per word. See
    `transcribe_windowed` for the one change to how a cut is stitched.
"""

import argparse
import gc
import json
import math
import subprocess
import sys
import wave

# A fp16 large-v3-turbo needs about this much free GPU memory (MiB).
MIN_GPU_FREE_MIB = 3500
PROGRESS_STEP_PERCENT = 2
# Window rules shared with the hosted path (transcription_service.py).
WINDOW_CORE_SECONDS = 300
WINDOW_OVERLAP_SECONDS = 1.0
# Windowing reads 16 kHz mono 16-bit PCM, which is what the engine extracts.
WAV_SAMPLE_RATE = 16000
WAV_SAMPLE_WIDTH_BYTES = 2
INT16_FULL_SCALE = 32768.0
# ctranslate2 reports every CUDA/cuBLAS/cuDNN problem as a RuntimeError whose
# message names the library. Matching on that keeps host-memory errors and
# real bugs from being retried as if they were GPU trouble.
CUDA_FAILURE_MARKERS = ("cuda", "cublas", "cudnn")
# --speech-only: a silence of 100 ms already ends a speech stretch
# and each stretch is padded by 30 ms, so a pause between two stretches is
# measured nearly whole. faster-whisper's transcription defaults (2 s, 400 ms)
# would hide every thinking pause.
SPEECH_VAD_OPTIONS = {"threshold": 0.5, "min_silence_duration_ms": 100, "speech_pad_ms": 30}
# Sound: where the voice band's level (250-3800 Hz, dBFS, 20 ms frames) is
# SOUND_OVER_FLOOR_DB over the room's floor, joined over dips of 100 ms and
# padded by 20 ms. Silero misses short or soft words and lags soft onsets (a test stream:
# a 0.1 s "Cool" it read at 0.08, 0.2 s of "However" before it reached 0.5); the
# level shows them, and pacing keeps that sound when it touches speech or lies
# in a word Silero did not hear. The floor is the quietest SOUND_FLOOR_SECONDS
# (any clip with a pause worth cutting holds that much room tone, however dense
# the talk), never below SOUND_SILENCE_DBFS: a noise gate's digital silence
# would otherwise pull it so low that the room's hum reads as sound.
SOUND_FRAME_SECONDS = 0.02
SOUND_BAND_HZ = (250, 3800)
SOUND_FLOOR_SECONDS = 0.2
SOUND_SILENCE_DBFS = -60.0
SOUND_OVER_FLOOR_DB = 10
SOUND_JOIN_SECONDS = 0.1
SOUND_PAD_SECONDS = 0.02


def emit(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def pick_cuda_device() -> "int | None":
    """Index of the GPU with the most free memory, or None when none qualifies.

    Uses nvidia-smi so a display-attached card that is already busy does not
    win over an idle one.
    """
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    best: "tuple[int, int] | None" = None
    for line in output.splitlines():
        try:
            index_text, free_text = (part.strip() for part in line.split(","))
            index, free = int(index_text), int(free_text)
        except ValueError:
            continue
        if free >= MIN_GPU_FREE_MIB and (best is None or free > best[1]):
            best = (index, free)
    return best[0] if best else None


def load_model(name: str, device: str):
    from faster_whisper import WhisperModel

    if device in ("auto", "cuda"):
        index = pick_cuda_device()
        if index is not None:
            try:
                model = WhisperModel(name, device="cuda", device_index=index, compute_type="float16")
                return model, f"cuda:{index}"
            except Exception as error:  # noqa: BLE001 - any CUDA/driver failure falls back
                print(f"CUDA model load failed ({type(error).__name__}); using CPU", file=sys.stderr)
        elif device == "cuda":
            print("No GPU with enough free memory; using CPU", file=sys.stderr)
    return WhisperModel(name, device="cpu", compute_type="int8"), "cpu"


class Progress:
    """Emits a progress line when the percentage moved at least one step."""

    def __init__(self) -> None:
        self.last = -PROGRESS_STEP_PERCENT

    def report(self, percent: int) -> None:
        if percent >= self.last + PROGRESS_STEP_PERCENT:
            self.last = percent
            emit({"type": "progress", "percent": percent})


def collect_words(segments, duration: float, progress: "Progress | None" = None) -> "tuple[list[dict], list[str]]":
    """Flatten segment words into clean, monotonic, in-range word records."""
    words: list[dict] = []
    texts: list[str] = []
    last_end = 0.0
    for segment in segments:
        if duration > 0 and progress is not None:
            progress.report(min(99, int(segment.end / duration * 100)))
        texts.append(segment.text.strip())
        for word in segment.words or []:
            text = " ".join(word.word.split())
            if not text:
                continue
            start = max(float(word.start), last_end)
            end = min(max(float(word.end), start), duration)
            start = min(start, end)
            words.append({"word": text, "start": round(start, 3), "end": round(end, 3)})
            last_end = start
    return words, texts


def is_cuda_failure(error: BaseException) -> bool:
    """True for a GPU runtime failure that a CPU run can be expected to avoid."""
    return isinstance(error, RuntimeError) and any(
        marker in str(error).lower() for marker in CUDA_FAILURE_MARKERS)


class Recognizer:
    """A loaded model that moves to CPU, once, if CUDA fails while transcribing."""

    def __init__(self, name: str, device: str) -> None:
        self.name = name
        self.model, self.device = load_model(name, device)

    def run(self, task):
        """Return `task(model)`; on a CUDA failure, retry it once on CPU.

        `task` must consume everything lazy (faster-whisper decodes while its
        segment generator is iterated, so that is where CUDA errors surface)
        and must be safe to run again. After the fallback `device` is "cpu",
        so a second failure is never retried.
        """
        try:
            return task(self.model)
        except Exception as error:  # noqa: BLE001 - classified below; anything else is re-raised
            if not (self.device.startswith("cuda") and is_cuda_failure(error)):
                raise
            print(f"CUDA failed while transcribing ({type(error).__name__}); retrying on CPU",
                  file=sys.stderr)
        # Drop the GPU model first so its memory is free before the CPU load.
        self.model = None
        gc.collect()
        self.model, self.device = load_model(self.name, "cpu")
        print(f"Whisper model {self.name} reloaded on {self.device}", file=sys.stderr)
        return task(self.model)


def transcribe_audio(model, audio, args, language: "str | None", progress: "Progress | None" = None):
    """One faster-whisper pass over a path or a sample array.

    Returns (words, texts, info), with times on the audio's own clock.
    """
    segments, info = model.transcribe(
        audio,
        language=language or None,
        word_timestamps=True,
        # VAD skips silence and music, which is where Whisper hallucinates.
        vad_filter=True,
        beam_size=5,
        # Each window decodes on its own: one bad stretch cannot repeat itself.
        condition_on_previous_text=False,
        initial_prompt=args.initial_prompt or None,
    )
    words, texts = collect_words(segments, float(info.duration), progress)
    return words, texts, info


def open_windowable_wav(path: str) -> "wave.Wave_read | None":
    """The WAV reader when `path` is 16 kHz mono 16-bit PCM and longer than a window.

    None means "transcribe the file in one pass", which is also the safe
    answer for anything this does not recognize.
    """
    try:
        handle = wave.open(path, "rb")
    except (wave.Error, EOFError, OSError):
        return None
    if (handle.getnchannels() != 1 or handle.getsampwidth() != WAV_SAMPLE_WIDTH_BYTES
            or handle.getframerate() != WAV_SAMPLE_RATE
            or handle.getnframes() <= WINDOW_CORE_SECONDS * WAV_SAMPLE_RATE):
        handle.close()
        return None
    return handle


def read_window(handle: "wave.Wave_read", start: float, end: float):
    """Samples in [start, end) seconds as the float32 array faster-whisper expects."""
    import numpy as np

    handle.setpos(round(start * WAV_SAMPLE_RATE))
    raw = handle.readframes(round((end - start) * WAV_SAMPLE_RATE))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / INT16_FULL_SCALE


def transcribe_windowed(recognizer: Recognizer, handle: "wave.Wave_read", args, progress: Progress) -> dict:
    """Transcribe in bounded windows; only one window of audio is in memory.

    Same overlap rules as the hosted path: a 300 s core per window with 1 s of
    context either side, and each word kept by exactly one window. The hosted
    path decides that from the word's midpoint against the window's own core.
    Whisper times one word differently in two overlapping windows by a few
    hundredths of a second, so for a word sitting on a cut that test can
    keep it twice or lose it (seen on 3 h of real faster-whisper output).
    Here a window only decides the far edge (midpoint before its core end);
    its near edge is where the previous window's kept words stopped, so the
    seam has no gap and no repeat, and every word keeps its source-clock time.
    """
    duration = handle.getnframes() / WAV_SAMPLE_RATE
    window_count = math.ceil(duration / WINDOW_CORE_SECONDS)
    words: list[dict] = []
    texts: list[str] = []
    language = args.language or None
    detected = None
    for index in range(window_count):
        core_start = index * WINDOW_CORE_SECONDS
        # The last core is open-ended so a zero-length word at the very end is kept.
        core_end = math.inf if index == window_count - 1 else core_start + WINDOW_CORE_SECONDS
        start = max(0.0, core_start - WINDOW_OVERLAP_SECONDS)
        end = min(duration, core_start + WINDOW_CORE_SECONDS + WINDOW_OVERLAP_SECONDS)
        audio = read_window(handle, start, end)
        window_words, _, info = recognizer.run(
            lambda model, audio=audio: transcribe_audio(model, audio, args, language))
        del audio
        seam = words[-1]["end"] if words else 0.0
        last_start = words[-1]["start"] if words else 0.0
        owned = []
        for word in window_words:
            word_start = round(word["start"] + start, 3)
            word_end = round(word["end"] + start, 3)
            midpoint = (word_start + word_end) / 2
            if seam <= midpoint < core_end:
                word_start = max(word_start, last_start)
                owned.append({"word": word["word"], "start": word_start, "end": max(word_end, word_start)})
                last_start = word_start
        if owned:
            # Lock the language on the first window that has speech so the
            # windows cannot disagree with each other.
            language = language or info.language
        detected = detected or info.language
        words.extend(owned)
        texts.append(" ".join(word["word"] for word in owned))
        progress.report(min(99, int(end / duration * 100)))
    return {"text": " ".join(part for part in texts if part), "language": language or detected,
            "duration": duration, "words": words}


def transcribe_whole(recognizer: Recognizer, args, progress: Progress) -> dict:
    """One pass over the file (short audio, or a format windowing does not read)."""
    words, texts, info = recognizer.run(
        lambda model: transcribe_audio(model, args.audio, args, args.language, progress))
    return {"text": " ".join(part for part in texts if part), "language": info.language,
            "duration": float(info.duration), "words": words}


def band_power(audio):
    """Mean square of the voice band (SOUND_BAND_HZ) in each whole SOUND_FRAME_SECONDS frame of float samples in
    [-1, 1] (Parseval over a Hann window, so 10 * log10 of it is dBFS: a full-scale sine in the band reads -3)."""
    import numpy as np

    hop = round(WAV_SAMPLE_RATE * SOUND_FRAME_SECONDS)
    count = len(audio) // hop
    window = np.hanning(hop)
    frames = np.asarray(audio[: count * hop], dtype=np.float64).reshape(count, hop) * window
    frequencies = np.fft.rfftfreq(hop, 1 / WAV_SAMPLE_RATE)
    band = (frequencies >= SOUND_BAND_HZ[0]) & (frequencies <= SOUND_BAND_HZ[1])
    power = np.abs(np.fft.rfft(frames, axis=1)[:, band]) ** 2
    return 2 * power.sum(axis=1) / (hop * np.sum(window ** 2))


def sound_stretches(audio) -> "list[list[float]]":
    """[start, end] seconds where the audio's voice band is SOUND_OVER_FLOOR_DB over the room's floor."""
    import numpy as np

    power = band_power(audio)
    if len(power) == 0:
        return []
    span = min(len(power), round(SOUND_FLOOR_SECONDS / SOUND_FRAME_SECONDS))
    quietest = np.convolve(power, np.ones(span) / span, mode="valid").min()
    floor = max(10 * np.log10(quietest + 1e-12), SOUND_SILENCE_DBFS)
    loud = np.flatnonzero(10 * np.log10(power + 1e-12) >= floor + SOUND_OVER_FLOOR_DB)
    joined: "list[list[float]]" = []
    for index in loud.tolist():
        start, end = index * SOUND_FRAME_SECONDS, (index + 1) * SOUND_FRAME_SECONDS
        if joined and start - joined[-1][1] <= SOUND_JOIN_SECONDS + 1e-9:
            joined[-1][1] = end
        else:
            joined.append([start, end])
    duration = len(audio) / WAV_SAMPLE_RATE
    return [[round(max(0.0, start - SOUND_PAD_SECONDS), 3), round(min(duration, end + SOUND_PAD_SECONDS), 3)]
            for start, end in joined]


def speech_stretches(audio_path: str) -> "dict[str, list[list[float]]]":
    """Measured speech in the audio as [start, end] seconds, in order: no Whisper model.

    "speech" is Silero VAD's (SPEECH_VAD_OPTIONS), "sound" the voice-band level's (sound_stretches)."""
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    audio = decode_audio(audio_path, sampling_rate=WAV_SAMPLE_RATE)
    found = get_speech_timestamps(audio, VadOptions(**SPEECH_VAD_OPTIONS), sampling_rate=WAV_SAMPLE_RATE)
    return {"speech": [[round(item["start"] / WAV_SAMPLE_RATE, 3), round(item["end"] / WAV_SAMPLE_RATE, 3)]
                       for item in found],
            "sound": sound_stretches(audio)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--language", default=None)
    parser.add_argument("--initial-prompt", default=None)
    parser.add_argument("--speech-only", action="store_true")
    args = parser.parse_args()

    if args.speech_only:
        stretches = speech_stretches(args.audio)
        with open(args.output, "w", encoding="utf-8") as output:
            json.dump(stretches, output)
        return 0
    recognizer = Recognizer(args.model, args.device)
    print(f"Whisper model {args.model} loaded on {recognizer.device}", file=sys.stderr)
    emit({"type": "progress", "percent": 0})
    progress = Progress()
    handle = open_windowable_wav(args.audio)
    if handle is None:
        result = transcribe_whole(recognizer, args, progress)
    else:
        with handle:
            result = transcribe_windowed(recognizer, handle, args, progress)
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump({**result, "device": recognizer.device, "model": args.model}, output)
    emit({"type": "progress", "percent": 100})
    return 0


if __name__ == "__main__":
    sys.exit(main())
