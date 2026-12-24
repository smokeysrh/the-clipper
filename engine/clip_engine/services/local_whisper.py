"""
Local speech-to-text through faster-whisper.

The engine's own Python stays lean: faster-whisper, CTranslate2 and the CUDA
libraries live in a separate per-user environment (created by
`scripts/setup-local-whisper.sh`). This module launches `whisper_worker.py`
with that interpreter and returns word timings in the same shape the hosted
speech API produced, so the existing parser maps them into `TranscriptWord`.
"""

import asyncio
import glob
import json
import logging
import os
import tempfile
from typing import Callable, Optional

from clip_engine.services.process_tree import terminate_process

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_PYTHON = os.path.join(
    "~", ".local", "share", "the-clipper", "whisper-venv", "bin", "python")
WORKER_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "whisper_worker.py")
WORKER_ENV_ALLOWLIST = (
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR",
    "XDG_CACHE_HOME", "XDG_DATA_HOME", "HF_HOME", "HF_HUB_OFFLINE",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY",
)
STDERR_TAIL_BYTES = 4000


class LocalWhisperError(Exception):
    """Local transcription failed. `reason` is a stable machine-readable code."""

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


def resolve_whisper_python(configured: str = "") -> str:
    """The interpreter that has faster-whisper installed."""
    return os.path.expanduser(configured or DEFAULT_WHISPER_PYTHON)


def whisper_library_dirs(python: str) -> list[str]:
    """CUDA library directories shipped as pip packages inside the whisper venv.

    CTranslate2 loads libcublas/libcudnn by soname; the pip wheels put them
    under site-packages/nvidia/*/lib, which is not on the loader path.
    """
    root = os.path.dirname(os.path.dirname(python))
    pattern = os.path.join(root, "lib", "python3*", "site-packages", "nvidia", "*", "lib")
    return sorted(glob.glob(pattern))


def worker_environment(python: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in WORKER_ENV_ALLOWLIST if os.environ.get(key)}
    libraries = whisper_library_dirs(python)
    if libraries:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libraries)
    return env


def build_worker_command(
    python: str, audio_path: str, output_path: str, model: str, device: str,
    language: Optional[str], initial_prompt: Optional[str],
) -> list[str]:
    cmd = [python, WORKER_PATH, "--audio", audio_path, "--output", output_path,
           "--model", model, "--device", device]
    if language and language != "auto":
        cmd += ["--language", language]
    if initial_prompt:
        cmd += ["--initial-prompt", initial_prompt]
    return cmd


def parse_worker_output(raw: str) -> dict:
    """Validate the worker's JSON and return it as a transcription response."""
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        raise LocalWhisperError("Local transcription returned invalid output", "whisper_invalid_output") from None
    if not isinstance(data, dict) or not isinstance(data.get("words"), list) or not isinstance(data.get("text"), str):
        raise LocalWhisperError("Local transcription returned invalid output", "whisper_invalid_output")
    return {
        "text": data["text"],
        "language": data.get("language") if isinstance(data.get("language"), str) else None,
        "words": [
            {"word": w.get("word"), "start": w.get("start"), "end": w.get("end")}
            for w in data["words"] if isinstance(w, dict)
        ],
        "device": data.get("device"),
    }


async def run_local_whisper(
    audio_path: str,
    *,
    python: str,
    model: str,
    device: str,
    language: Optional[str],
    initial_prompt: Optional[str],
    timeout_seconds: float,
    progress: Optional[Callable[[str], None]] = None,
) -> dict:
    """Transcribe `audio_path` locally and return `{text, language, words, device}`."""
    if not os.path.isfile(python):
        raise LocalWhisperError(
            "Local Whisper is not set up. Run scripts/setup-local-whisper.sh to install it.",
            "whisper_unavailable")
    with tempfile.TemporaryDirectory(prefix="clip-whisper-", dir=os.path.dirname(audio_path)) as work:
        output_path = os.path.join(work, "words.json")
        cmd = build_worker_command(python, audio_path, output_path, model, device, language, initial_prompt)
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, env=worker_environment(python),
            )
        except OSError:
            raise LocalWhisperError("Local transcription could not be started", "whisper_unavailable") from None

        stderr_tail = bytearray()

        async def read_stdout() -> None:
            assert process.stdout is not None
            async for line in process.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if progress and isinstance(event, dict) and event.get("type") == "progress":
                    progress(f"Transcribing audio on this computer… {int(event.get('percent', 0))}%")

        async def read_stderr() -> None:
            assert process.stderr is not None
            async for chunk in process.stderr:
                stderr_tail.extend(chunk)
                del stderr_tail[:-STDERR_TAIL_BYTES]

        try:
            await asyncio.wait_for(
                asyncio.gather(read_stdout(), read_stderr(), process.wait()), timeout=timeout_seconds)
        except asyncio.TimeoutError:
            # The worker stays in the bridge's process group (the desktop group kill is the
            # backstop); the call's own descendant tree is stopped here, bridge untouched.
            await terminate_process(process)
            raise LocalWhisperError("Local transcription timed out", "whisper_timeout") from None
        except BaseException:
            await terminate_process(process)
            raise
        if process.returncode != 0:
            # Worker diagnostics contain paths, never transcript text, but they
            # still stay in the log rather than in the user-facing message.
            logger.error("Whisper worker exited %s: %s", process.returncode,
                         stderr_tail.decode("utf-8", errors="replace")[-1000:])
            raise LocalWhisperError("Local transcription failed", "whisper_failed")
        try:
            with open(output_path, encoding="utf-8") as handle:
                raw = handle.read()
        except OSError:
            raise LocalWhisperError("Local transcription produced no output", "whisper_invalid_output") from None
        return parse_worker_output(raw)
