"""Local Whisper: worker word cleanup, process handling and mapping into the engine's transcript types."""
import asyncio
import json
import os
import stat
import sys
import time
import types
import wave

import pytest

from clip_engine.config import Settings
from clip_engine.services import local_whisper
from clip_engine.services.local_whisper import (
    LocalWhisperError, build_worker_command, parse_worker_output, run_local_whisper, whisper_library_dirs,
    worker_environment,
)
from clip_engine.services.transcription_service import TranscriptionError, TranscriptionService
from clip_engine import whisper_worker


def run(coro):
    return asyncio.run(coro)


def fake_python(tmp_path, body, name="python"):
    """A stand-in interpreter: `python worker.py --output X ...` runs `body` with $OUT set."""
    path = tmp_path / name
    path.write_text(
        '#!/bin/sh\nOUT=""\nwhile [ $# -gt 0 ]; do if [ "$1" = "--output" ]; then OUT="$2"; fi; shift; done\n' + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def silence(path, seconds=2.0):
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * int(16000 * seconds))
    return str(path)


WORDS = {
    "text": "Hello there. How are you",
    "language": "en",
    "duration": 2.0,
    "device": "cuda:1",
    "words": [
        {"word": "Hello", "start": 0.0, "end": 0.4}, {"word": "there.", "start": 0.4, "end": 0.9},
        {"word": "How", "start": 1.0, "end": 1.2}, {"word": "are", "start": 1.2, "end": 1.4},
        {"word": "you", "start": 1.4, "end": 1.9},
    ],
}


def settings(python, **overrides):
    return Settings(_env_file=None, transcription_backend="local-whisper", whisper_python=python, **overrides)


def service(python, **overrides):
    svc = TranscriptionService()
    svc.settings = settings(python, **overrides)
    return svc


# --- worker ---------------------------------------------------------------------

def segment(text, words, end):
    return types.SimpleNamespace(
        text=text, end=end,
        words=[types.SimpleNamespace(word=w, start=s, end=e) for w, s, e in words])


def test_worker_cleans_words_into_monotonic_in_range_records(capsys):
    segments = [
        segment(" Hi there.", [(" Hi", 0.0, 0.5), (" there.", 0.4, 0.9), ("  ", 1.0, 1.1)], 1.0),
        segment(" Overrun", [(" Overrun", 9.7, 12.0)], 12.0),
    ]
    words, texts = whisper_worker.collect_words(segments, 10.0, whisper_worker.Progress())
    assert [w["word"] for w in words] == ["Hi", "there.", "Overrun"]
    assert words[1]["start"] >= words[0]["start"]            # overlapping start is pushed forward
    assert all(w["start"] <= w["end"] <= 10.0 for w in words)  # clamped to the audio length
    assert texts == ["Hi there.", "Overrun"]
    progress = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert progress and progress[0]["type"] == "progress"


def test_worker_picks_the_gpu_with_most_free_memory(monkeypatch):
    def fake_run(*args, **kwargs):
        return types.SimpleNamespace(stdout="0, 6715\n1, 15957\n")
    monkeypatch.setattr(whisper_worker.subprocess, "run", fake_run)
    assert whisper_worker.pick_cuda_device() == 1
    monkeypatch.setattr(whisper_worker.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(stdout="0, 900\n"))
    assert whisper_worker.pick_cuda_device() is None  # too little free memory to load the model


def test_worker_without_nvidia_smi_means_cpu(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError()
    monkeypatch.setattr(whisper_worker.subprocess, "run", missing)
    assert whisper_worker.pick_cuda_device() is None


# --- launcher -------------------------------------------------------------------

def test_command_passes_language_and_vocabulary_only_when_set():
    base = build_worker_command("/py", "/a.wav", "/o.json", "large-v3-turbo", "auto", None, None)
    assert "--language" not in base and "--initial-prompt" not in base
    full = build_worker_command("/py", "/a.wav", "/o.json", "m", "cuda", "en", "Vocabulary: The Clipper")
    assert full[full.index("--language") + 1] == "en" and full[full.index("--device") + 1] == "cuda"
    assert "--language" not in build_worker_command("/py", "/a.wav", "/o.json", "m", "auto", "auto", None)


def test_library_dirs_found_in_the_venv_and_put_on_ld_library_path(tmp_path):
    lib = tmp_path / "venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cudnn" / "lib"
    lib.mkdir(parents=True)
    python = str(tmp_path / "venv" / "bin" / "python")
    assert whisper_library_dirs(python) == [str(lib)]
    assert worker_environment(python)["LD_LIBRARY_PATH"] == str(lib)


def test_worker_environment_hides_provider_keys(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "leak")
    assert "leak" not in " ".join(worker_environment("/nope/bin/python").values())


def test_parse_worker_output_rejects_malformed_json():
    for raw in ("not json", "[]", json.dumps({"text": "x"}), json.dumps({"words": [], "text": 5})):
        with pytest.raises(LocalWhisperError) as info:
            parse_worker_output(raw)
        assert info.value.reason == "whisper_invalid_output"


def test_missing_environment_is_reported_as_not_set_up(tmp_path):
    audio = silence(tmp_path / "a.wav")
    with pytest.raises(LocalWhisperError) as info:
        run(run_local_whisper(audio, python=str(tmp_path / "none"), model="m", device="auto", language=None,
                              initial_prompt=None, timeout_seconds=5))
    assert info.value.reason == "whisper_unavailable"


def test_worker_crash_keeps_stderr_out_of_the_error(tmp_path):
    audio = silence(tmp_path / "a.wav")
    python = fake_python(tmp_path, "echo 'secret /home/user/clip.mp4' >&2\nexit 3\n")
    with pytest.raises(LocalWhisperError) as info:
        run(run_local_whisper(audio, python=python, model="m", device="auto", language=None,
                              initial_prompt=None, timeout_seconds=5))
    assert info.value.reason == "whisper_failed" and "secret" not in str(info.value)


def test_worker_timeout_stops_the_worker(tmp_path):
    audio = silence(tmp_path / "a.wav")
    python = fake_python(tmp_path, "exec sleep 20\n")
    started = time.monotonic()
    with pytest.raises(LocalWhisperError) as info:
        run(run_local_whisper(audio, python=python, model="m", device="auto", language=None,
                              initial_prompt=None, timeout_seconds=1))
    assert info.value.reason == "whisper_timeout"
    assert time.monotonic() - started < 15


# --- mapping into transcript types ------------------------------------------------

def worker_python(tmp_path, payload=WORDS, extra=""):
    return fake_python(tmp_path, f"""{extra}
echo '{{"type": "progress", "percent": 50}}'
cat > "$OUT" <<'EOF'
{json.dumps(payload)}
EOF
""")


def test_transcribe_audio_maps_words_into_word_synced_segments(tmp_path):
    audio = silence(tmp_path / "a.wav")
    messages = []
    svc = service(worker_python(tmp_path))
    svc.progress_callback = messages.append
    result = run(svc.transcribe_audio(audio))
    assert [s.text for s in result.segments] == ["Hello there.", "How are you"]
    first = result.segments[0]
    assert [(w.word, w.start_time_ms, w.end_time_ms) for w in first.words] == [
        ("Hello", 0, 400), ("there.", 400, 900)]
    assert (first.start_time_ms, first.end_time_ms) == (0, 900)
    assert result.provider == "local-whisper" and result.language == "en"
    assert result.model == "faster-whisper/large-v3-turbo"
    assert result.api_costs.estimated_cost_usd == 0.0 and not result.api_costs.cost_incomplete
    assert result.api_costs.provider == "local-whisper"
    assert any("50%" in m for m in messages)


def test_transcribe_audio_shifts_to_the_source_timeline_for_trimmed_ranges(tmp_path):
    audio = silence(tmp_path / "a.wav")
    result = run(service(worker_python(tmp_path)).transcribe_audio(audio, timeline_offset_seconds=60.0))
    word = result.segments[0].words[0]
    assert (word.start_time_ms, word.end_time_ms) == (60000, 60400)
    assert result.segments[1].start_time_ms == 61000


def test_transcribe_audio_never_needs_an_openrouter_key(tmp_path):
    audio = silence(tmp_path / "a.wav")
    svc = service(worker_python(tmp_path), openrouter_api_key=None)
    assert run(svc.transcribe_audio(audio)).segments


def test_vocabulary_and_language_reach_the_worker(tmp_path):
    audio = silence(tmp_path / "a.wav")
    args_file = tmp_path / "args"
    python = worker_python(tmp_path)
    wrapper = tmp_path / "wrap"
    wrapper.write_text(f'#!/bin/sh\necho "$@" > {args_file}\nexec {python} "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    run(service(str(wrapper)).transcribe_audio(audio, language="en", keyterms=["The Clipper", "Example Studio"]))
    recorded = args_file.read_text()
    assert "--language en" in recorded and "Vocabulary: The Clipper, Example Studio" in recorded


def test_silent_audio_gives_no_segments_instead_of_an_error(tmp_path):
    audio = silence(tmp_path / "a.wav")
    result = run(service(worker_python(tmp_path, {**WORDS, "text": "", "words": []})).transcribe_audio(audio))
    assert result.segments == []


def test_text_without_words_is_a_missing_timestamps_error(tmp_path):
    audio = silence(tmp_path / "a.wav")
    with pytest.raises(TranscriptionError) as info:
        run(service(worker_python(tmp_path, {**WORDS, "words": []})).transcribe_audio(audio))
    assert info.value.reason == "missing_word_timestamps"


def test_failures_surface_as_transcription_errors_with_stable_reasons(tmp_path):
    audio = silence(tmp_path / "a.wav")
    with pytest.raises(TranscriptionError) as info:
        run(service(str(tmp_path / "absent")).transcribe_audio(audio))
    assert info.value.reason == "whisper_unavailable"
    from clip_engine.error_policy import safe_failure_code, safe_processing_error
    assert safe_processing_error(info.value) == "Local transcription is not set up"
    assert safe_failure_code(info.value) == "transcription.whisper_unavailable"


def test_openrouter_backend_is_untouched_by_default():
    assert Settings(_env_file=None).transcription_backend == "openrouter"
    assert Settings(_env_file=None).transcription_model == "microsoft/mai-transcribe-2"
    assert Settings(_env_file=None).transcription_provider == "openrouter"
