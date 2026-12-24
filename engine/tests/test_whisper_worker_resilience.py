"""Local Whisper worker: CPU retry after a CUDA failure mid-transcription, and bounded-window transcription.

faster-whisper is replaced by a fake model that "hears" a known word timeline, so the worker's real
orchestration (model load, window slicing, retry, ownership, JSON output) runs end to end.
"""
import json
import sys
import types
import wave

import numpy as np
import pytest

from clip_engine import whisper_worker

RATE = whisper_worker.WAV_SAMPLE_RATE
TEST_CORE_SECONDS = 10  # small windows keep the fixtures tiny; the rules are identical
CUDA_OOM = "CUDA failed with error out of memory"


def word_timeline(duration, step=0.5, length=0.4):
    """Evenly spaced words; some straddle the 10 s window cuts."""
    count = int(duration / step)
    return [(f"w{i}", round(i * step + 0.05, 3), round(i * step + 0.05 + length, 3)) for i in range(count)]


# Words that begin just before a cut and end just after it, so both overlapping windows hear them whole.
def with_cut_straddlers(words):
    return sorted([*words, ("cut-a", 9.8, 10.3), ("cut-b", 19.7, 20.4)], key=lambda w: w[1])


def write_marked_wav(path, seconds):
    """Sample value = the second it sits in, so the fake model can tell where a window starts."""
    samples = np.repeat(np.arange(seconds, dtype=np.int16), RATE)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(RATE)
        handle.writeframes(samples.tobytes())
    return str(path)


class FakeRuntime:
    """Stands in for the faster_whisper module; records loads and calls."""

    def __init__(self, timeline, cuda_fails_from=None, cuda_error=CUDA_OOM, cpu_error=None, jitter=None):
        self.timeline = timeline
        self.jitter = jitter or {}  # (word, window start) → (start, end) that window hears instead
        self.cuda_fails_from = cuda_fails_from  # window start (s) from which CUDA inference raises
        self.cuda_error = cuda_error
        self.cpu_error = cpu_error
        self.loads: list[str] = []
        self.calls: list[tuple[str, float, float]] = []  # (device, window start, window seconds)
        runtime = self

        class WhisperModel:
            def __init__(self, name, device, device_index=0, compute_type="float16"):
                self.device = device
                runtime.loads.append(device if device == "cpu" else f"{device}:{device_index}")

            def transcribe(self, audio, **options):
                if isinstance(audio, str):
                    with wave.open(audio, "rb") as handle:
                        start, seconds = 0.0, handle.getnframes() / RATE
                else:
                    start, seconds = float(round(float(audio[0]) * 32768)), len(audio) / RATE
                runtime.calls.append((self.device, start, seconds))
                words = [(w, *runtime.jitter.get((w, start), (s, e))) for w, s, e in runtime.timeline]
                words = [(w, s - start, e - start) for w, s, e in words if s >= start and e <= start + seconds]
                broken = self.device == "cuda" and runtime.cuda_fails_from is not None \
                    and start >= runtime.cuda_fails_from
                failure = runtime.cuda_error if broken else (runtime.cpu_error if self.device == "cpu" else None)

                def segments():
                    if failure:  # lazy, like the real decoder: the error surfaces while iterating
                        raise RuntimeError(failure)
                    if words:
                        yield types.SimpleNamespace(
                            text=" ".join(w for w, _, _ in words), end=words[-1][2],
                            words=[types.SimpleNamespace(word=w, start=s, end=e) for w, s, e in words])

                return segments(), types.SimpleNamespace(duration=seconds, language="en")

        self.module = types.SimpleNamespace(WhisperModel=WhisperModel)


def run_worker(monkeypatch, tmp_path, audio, runtime, device="auto", gpu=1):
    monkeypatch.setitem(sys.modules, "faster_whisper", runtime.module)
    monkeypatch.setattr(whisper_worker, "pick_cuda_device", lambda: gpu)
    monkeypatch.setattr(whisper_worker, "WINDOW_CORE_SECONDS", TEST_CORE_SECONDS)
    output = tmp_path / "words.json"
    monkeypatch.setattr(sys, "argv", ["whisper_worker.py", "--audio", audio, "--output", str(output),
                                      "--model", "tiny", "--device", device])
    assert whisper_worker.main() == 0
    return json.loads(output.read_text())


def spoken(result):
    return [(w["word"], w["start"], w["end"]) for w in result["words"]]


# --- CUDA failure while transcribing ------------------------------------------------

def test_cuda_failure_during_transcription_finishes_on_cpu(monkeypatch, tmp_path):
    timeline = word_timeline(8.0)
    audio = write_marked_wav(tmp_path / "short.wav", 8)  # shorter than a window: whole-file path
    runtime = FakeRuntime(timeline, cuda_fails_from=0)
    result = run_worker(monkeypatch, tmp_path, audio, runtime)
    assert runtime.loads == ["cuda:1", "cpu"]
    assert [call[0] for call in runtime.calls] == ["cuda", "cpu"]  # tried once on the GPU, once on CPU
    assert result["device"] == "cpu"
    assert spoken(result) == timeline


def test_windowed_run_keeps_finished_windows_and_resumes_on_cpu(monkeypatch, tmp_path):
    timeline = with_cut_straddlers(word_timeline(35.0))
    audio = write_marked_wav(tmp_path / "long.wav", 35)
    runtime = FakeRuntime(timeline, cuda_fails_from=19)  # window 0 (0-11 s) and window 1 (9-21 s) start below 19 → GPU
    result = run_worker(monkeypatch, tmp_path, audio, runtime)
    devices = [call[0] for call in runtime.calls]
    assert devices.count("cuda") >= 2 and devices.count("cpu") >= 1
    assert devices.index("cpu") > 0                      # earlier windows were not redone
    assert runtime.loads == ["cuda:1", "cpu"]            # the CPU model is loaded once, not per window
    assert result["device"] == "cpu"
    assert spoken(result) == timeline


def test_a_non_cuda_error_is_not_retried(monkeypatch, tmp_path):
    runtime = FakeRuntime(word_timeline(8.0), cuda_fails_from=0, cuda_error="invalid audio buffer")
    audio = write_marked_wav(tmp_path / "short.wav", 8)
    with pytest.raises(RuntimeError, match="invalid audio buffer"):
        run_worker(monkeypatch, tmp_path, audio, runtime)
    assert runtime.loads == ["cuda:1"]


def test_a_cuda_looking_error_on_cpu_is_not_retried_again(monkeypatch, tmp_path):
    runtime = FakeRuntime(word_timeline(8.0), cuda_fails_from=0, cpu_error=CUDA_OOM)
    audio = write_marked_wav(tmp_path / "short.wav", 8)
    with pytest.raises(RuntimeError, match="CUDA"):
        run_worker(monkeypatch, tmp_path, audio, runtime)
    assert [call[0] for call in runtime.calls] == ["cuda", "cpu"]  # exactly one retry


def test_cpu_device_never_attempts_cuda(monkeypatch, tmp_path):
    runtime = FakeRuntime(word_timeline(8.0))
    audio = write_marked_wav(tmp_path / "short.wav", 8)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    assert runtime.loads == ["cpu"] and result["device"] == "cpu"


def test_cuda_failure_classifier():
    assert whisper_worker.is_cuda_failure(RuntimeError("CUDA failed with error out of memory"))
    assert whisper_worker.is_cuda_failure(RuntimeError("cuDNN error: CUDNN_STATUS_INTERNAL_ERROR"))
    assert whisper_worker.is_cuda_failure(RuntimeError("Library libcublas.so.12 is not found"))
    assert not whisper_worker.is_cuda_failure(RuntimeError("std::bad_alloc"))  # host RAM, a CPU rerun won't help
    assert not whisper_worker.is_cuda_failure(MemoryError("CUDA"))             # only runtime errors qualify
    assert not whisper_worker.is_cuda_failure(ValueError("cuda"))


# --- bounded windows ----------------------------------------------------------------

def test_long_audio_is_transcribed_in_bounded_windows_without_shifting_or_duplicating_words(monkeypatch, tmp_path):
    timeline = with_cut_straddlers(word_timeline(35.0))
    audio = write_marked_wav(tmp_path / "long.wav", 35)
    runtime = FakeRuntime(timeline)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    assert len(runtime.calls) == 4  # ceil(35 / 10)
    limit = TEST_CORE_SECONDS + 2 * whisper_worker.WINDOW_OVERLAP_SECONDS
    assert all(seconds <= limit for _, _, seconds in runtime.calls)  # memory is bounded by the window
    assert [start for _, start, _ in runtime.calls] == [0.0, 9.0, 19.0, 29.0]  # 1 s of context before each core
    assert spoken(result) == timeline                                 # each word once, on the source clock
    assert result["duration"] == pytest.approx(35.0)
    assert result["text"] == " ".join(w[0] for w in timeline)
    assert result["language"] == "en"


def test_each_word_belongs_to_the_window_holding_its_midpoint(monkeypatch, tmp_path):
    # cut-a spans 9.8-10.3 (midpoint 10.05 → window 1); w at 9.45-9.85 (midpoint 9.65 → window 0).
    timeline = sorted([("early", 9.45, 9.85), ("late", 10.0, 10.2), ("cut-a", 9.8, 10.3)], key=lambda w: w[1])
    audio = write_marked_wav(tmp_path / "long.wav", 25)
    result = run_worker(monkeypatch, tmp_path, audio, FakeRuntime(timeline), device="cpu")
    assert [w["word"] for w in result["words"]] == ["early", "cut-a", "late"]


def test_a_word_on_a_cut_that_two_windows_time_differently_is_kept_once(monkeypatch, tmp_path):
    # Window 0 hears "and" at 9.90-10.06 (midpoint 9.98, its own); window 1 hears it at 9.94-10.08 (10.01,
    # which looks like window 1's by the midpoint test alone). It is one word and must appear once.
    timeline = [("pre", 9.0, 9.5), ("and", 9.9, 10.06), ("post", 10.5, 10.9)]
    runtime = FakeRuntime(timeline, jitter={("and", 9.0): (9.94, 10.08)})
    audio = write_marked_wav(tmp_path / "long.wav", 25)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    assert [w["word"] for w in result["words"]] == ["pre", "and", "post"]


def test_a_word_on_a_cut_that_neither_window_claims_is_not_lost(monkeypatch, tmp_path):
    # Window 0 times "parts" at 9.95-10.07 (midpoint 10.01, past its core end); window 1 times it at
    # 9.90-10.08 (9.99, before its core start). Midpoints alone leave it with no owner.
    timeline = [("pre", 9.0, 9.5), ("parts", 9.95, 10.07), ("post", 10.5, 10.9)]
    runtime = FakeRuntime(timeline, jitter={("parts", 9.0): (9.90, 10.08)})
    audio = write_marked_wav(tmp_path / "long.wav", 25)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    assert [w["word"] for w in result["words"]] == ["pre", "parts", "post"]


def test_windowed_words_stay_monotonic(monkeypatch, tmp_path):
    timeline = with_cut_straddlers(word_timeline(35.0))
    audio = write_marked_wav(tmp_path / "long.wav", 35)
    result = run_worker(monkeypatch, tmp_path, audio, FakeRuntime(timeline), device="cpu")
    starts = [w["start"] for w in result["words"]]
    assert starts == sorted(starts)
    assert all(w["start"] <= w["end"] <= result["duration"] for w in result["words"])


def test_audio_within_one_window_is_transcribed_in_a_single_pass(monkeypatch, tmp_path):
    runtime = FakeRuntime(word_timeline(8.0))
    audio = write_marked_wav(tmp_path / "short.wav", 8)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    assert runtime.calls == [("cpu", 0.0, 8.0)]
    assert spoken(result) == word_timeline(8.0)


def test_language_is_locked_after_the_first_window_with_speech(monkeypatch, tmp_path):
    seen: list = []
    runtime = FakeRuntime([("hola", 12.0, 12.4)])
    original = runtime.module.WhisperModel.transcribe

    def spy(self, audio, **options):
        seen.append(options["language"])
        segments, info = original(self, audio, **options)
        info.language = "es" if len(seen) == 1 else "xx"  # a later window would guess differently
        return segments, info

    monkeypatch.setattr(runtime.module.WhisperModel, "transcribe", spy)
    audio = write_marked_wav(tmp_path / "long.wav", 35)
    result = run_worker(monkeypatch, tmp_path, audio, runtime, device="cpu")
    # Window 0 has no speech so nothing locks; window 1 hears "hola" and reports "xx" (call 2);
    # that first spoken window's language is then pinned for the remaining windows.
    assert seen == [None, None, "xx", "xx"]
    assert result["language"] == "xx"


def test_an_explicit_language_is_used_for_every_window(monkeypatch, tmp_path):
    seen: list = []
    runtime = FakeRuntime(word_timeline(35.0))
    original = runtime.module.WhisperModel.transcribe

    def spy(self, audio, **options):
        seen.append(options["language"])
        return original(self, audio, **options)

    monkeypatch.setattr(runtime.module.WhisperModel, "transcribe", spy)
    audio = write_marked_wav(tmp_path / "long.wav", 35)
    monkeypatch.setitem(sys.modules, "faster_whisper", runtime.module)
    monkeypatch.setattr(whisper_worker, "pick_cuda_device", lambda: None)
    monkeypatch.setattr(whisper_worker, "WINDOW_CORE_SECONDS", TEST_CORE_SECONDS)
    output = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["w", "--audio", audio, "--output", str(output), "--device", "cpu",
                                      "--language", "de"])
    assert whisper_worker.main() == 0
    assert seen == ["de"] * 4


def test_non_wav_input_falls_back_to_a_single_pass(monkeypatch, tmp_path):
    path = tmp_path / "audio.mp3"
    path.write_bytes(b"not a wav")
    monkeypatch.setattr(whisper_worker, "WINDOW_CORE_SECONDS", TEST_CORE_SECONDS)
    assert whisper_worker.open_windowable_wav(str(path)) is None
