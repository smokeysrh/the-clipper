"""Shared fixtures for the watcher and clip-job tests. Disposable temp folders only:
no live ledger, queue, YouTube, systemd or Claude call is made by any test that uses these."""

from __future__ import annotations

import atexit
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SHORTS = TESTS.parent
sys.path.insert(0, str(SHORTS))
sys.dont_write_bytecode = True

import stream_state as state  # noqa: E402

FIXTURES = TESTS / "fixtures"
# Environment variable names that would carry a metered key or credential.
SECRET_NAME = re.compile(r"OPENROUTER|ANTHROPIC|OPENAI|API_KEY|SECRET|PASSWORD|(^|_)TOKEN$", re.I)
FAKE_KEYS = {"OPENROUTER_API_KEY": "test-only-not-a-real-key-1", "ANTHROPIC_API_KEY": "test-only-not-a-real-key-2"}


def secret_names(names) -> list[str]:
    return [name for name in names if SECRET_NAME.search(name)]


# a moment's own words for each platform, as both copy engines' replies give them (awayPremise, clipType,
# alsoBusiness and the youtube and tiktok blocks): the library's coding set on YouTube, that set and one more library
# tag on TikTok, and texts that pass every check next to the titles the tests use. no `search` (it is never
# read) and no `question` (optional; a test that wants one passes words(tiktok={"question": ...})).
CODING_TAGS = ["#AICoding", "#Debugging", "#BuildInPublic"]
TIKTOK_EXTRA_TAG = "#AIAgents"
GOOD_WORDS: dict = {
    "awayPremise": False, "clipType": "coding", "alsoBusiness": False,
    "youtube": {"description": "One bad push took the whole site down for a minute.\nThe fix was a single missing line.",
                "hashtags": CODING_TAGS},
    "tiktok": {"hook": "The whole site went dark over one missing line",
               "hashtags": [*CODING_TAGS, TIKTOK_EXTRA_TAG]},
}


def words(youtube: dict | None = None, tiktok: dict | None = None, **fields) -> dict:
    """A fresh copy of GOOD_WORDS: `fields` replace top-level fields and `youtube` / `tiktok` are merged into their
    block (a key given as None is left out of it, e.g. words(youtube={"pinnedComment": None}))."""
    built = json.loads(json.dumps(GOOD_WORDS))
    for name, changes in (("youtube", youtube), ("tiktok", tiktok)):
        for key, value in (changes or {}).items():
            if value is None:
                built[name].pop(key, None)
            else:
                built[name][key] = value
    built.update(fields)
    return built


def youtube_post(moment_words: dict) -> str:
    """The YouTube record's content code builds from a moment's words: the description, a new line, the tags."""
    return f"{moment_words['youtube']['description']}\n{' '.join(moment_words['youtube']['hashtags'])}"


def tiktok_post(moment_words: dict) -> str:
    """The TikTok record's content code builds: the hook, a new line, the tags. Never the question."""
    block = moment_words["tiktok"]
    return f"{block['hook']}\n{' '.join(block['hashtags'])}"


# Stands in for the Claude Code CLI: records its arguments and environment variable *names*
# (never values) and answers in `claude -p --output-format json` shape.
FAKE_CLAUDE = r'''#!/usr/bin/python3 -IB
import json, os, re, sys
prompt = sys.stdin.read()
system_file = sys.argv[sys.argv.index("--system-prompt-file") + 1] if "--system-prompt-file" in sys.argv else ""
with open({record!r}, "a", encoding="utf-8") as handle:
    handle.write(json.dumps({{"argv": sys.argv[1:], "env": sorted(os.environ), "cwd": os.getcwd(),
                             "files": sorted(os.listdir(".")), "prompt": prompt,
                             "system": open(system_file, encoding="utf-8").read() if system_file else ""}}) + "\n")
argv = sys.argv[1:]
schema = argv[argv.index("--json-schema") + 1] if "--json-schema" in argv else ""
if '"shorts"' in schema:
    keys = re.findall(r"^Short (\S+) \(", prompt, re.M)
    words = json.loads({words!r})  # the short's own words for each platform (GOOD_WORDS)
    out = {{"shorts": [{{"key": k, "hookSeconds": 4, **words,
                        "candidates": [{{"title": "The dodo pen finally keeps up"}}]}} for k in keys]}}
else:
    out = {{}}  # planner and layout-vision probes: only the arguments matter
print(json.dumps({{"type": "result", "subtype": "success", "is_error": False, "result": json.dumps(out),
                  "structured_output": out, "usage": {{"input_tokens": 1, "output_tokens": 1}},
                  "modelUsage": {{"claude-opus-5-5": {{"inputTokens": 1, "outputTokens": 1}}}}}}))
'''


def make_config(tmp: Path, **overrides) -> tuple[dict, Path]:
    """A checked config in `tmp`, built from config.example.json: every path is inside `tmp` (or read-only fixtures), the
    review queue is the local file unless `contentQueueUrl=<fake queue url>` is given (the HTTP adapter), and the AI
    command line is a stub in `tmp`. Other overrides replace top-level keys."""
    cfg = json.loads((SHORTS / "config.example.json").read_text(encoding="utf-8"))
    cfg.pop("ytdlp", None)  # tests never carry a browser cookie profile unless a test asks for it
    queue_url = overrides.pop("contentQueueUrl", None)
    stub = tmp / "claude"
    stub.parent.mkdir(parents=True, exist_ok=True)
    if not stub.exists():
        stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        stub.chmod(0o755)
    cfg.update(slotTimeZone="America/New_York", dataDir=str(tmp / "data"), mediaRoot=str(tmp / "media"),
               queue={"kind": "http", "url": queue_url} if queue_url else {"kind": "local", "path": str(tmp / "queue.json")},
               ai={"cli": "claude", "cliPath": str(stub), "model": "claude-opus-5-5", "effort": "max"},
               copy={"engine": "bare", "command": "", "humanizer": "", "voicePath": ""},
               hardWordsPath=str(FIXTURES / "hard-words.txt"),  # a small stand-in list
               flaggedWordsPath=str(FIXTURES / "algo-flagged-words.txt"),
               # the checkout's own tracked hashtag library (read only)
               hashtagLibraryPath=str(SHORTS / "hashtag-library.json"),
               # the sound and emoji work is off unless a test turns it on (test_effects.py), so the older
               # tests keep describing the older behaviour; the pack is a small generated stand-in, the emoji set is real
               effects={"enabled": False, "packDir": str(fx_pack()), "emojiDir": str(SHORTS / "emoji")})
    cfg.update(overrides)
    # the recordings source points at a dead local address and a temp folder, never at a real PC;
    # a test that needs the share starts tests/fake_recordings.py and passes its own `recordings` override
    recordings_cfg = {"baseUrl": "http://127.0.0.1:9/", "notBefore": "2026-01-01T00:00:00Z", "localDir": str(tmp / "recordings"),
                      "minBytes": 1, "quietSeconds": 900}
    recordings_cfg.update(overrides.get("recordings") or {})
    cfg["recordings"] = recordings_cfg
    # replayCleanup.thumbnailRoot points under tmp unless the caller passed its own
    replay = dict(cfg.get("replayCleanup") or {})
    if "thumbnailRoot" not in (overrides.get("replayCleanup") or {}):
        replay["thumbnailRoot"] = str(tmp / "thumbnails")
    cfg["replayCleanup"] = replay
    path = tmp / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return state.load_config(path), path


FX_PACK_SOUNDS = (  # name, use, tone, frequency, seconds, stated loudness (None: the plain bleep states none; "measure": ebur128)
    ("bleep", "bleep", "funny", 1000, 1.0, None), ("honk", "bleep", "funny", 1500, 0.5, "measure"),
    ("rimshot", "effect", "funny", 2000, 0.5, "measure"), ("whoosh", "effect", "neutral", 3000, 0.6, "measure"))
_FX_PACK: list[Path] = []


def fx_pack() -> Path:
    """A small effects pack of sine tones in the live pack's own format (pack.json + WAVs), built once per process.
    Stated loudness is the real one (measured), so level tests compare like with like."""
    if not _FX_PACK:
        import clip_fx

        folder = Path(tempfile.mkdtemp(prefix="shorts-fx-pack-"))
        atexit.register(shutil.rmtree, folder, True)
        ffmpeg = str(state.ENGINE_BIN / "ffmpeg")
        entries = []
        for name, use, tone, hertz, seconds, lufs in FX_PACK_SOUNDS:
            wav = folder / f"{name}.wav"
            subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency={hertz}:duration={seconds}:sample_rate=44100",
                            "-af", "volume=-12dB", "-ac", "2", str(wav)], check=True, env=state.child_env(), capture_output=True)
            if lufs == "measure":
                lufs = clip_fx.measure_lufs(Path(ffmpeg), wav, state.child_env())
            entries.append({"name": name, "file": f"{name}.wav", "duration": seconds, "tone": tone, "use": use, "lufs": lufs})
        (folder / "pack.json").write_text(json.dumps({"version": 1, "effects": entries}), encoding="utf-8")
        _FX_PACK.append(folder)
    return _FX_PACK[0]


def fake_node(tmp: Path) -> str:
    """A throwaway executable stub for ytdlp.jsRuntimeNode, so tests never depend on
    a real Node install's versioned path and stay hermetic across an upgrade."""
    stub = tmp / "fake-node"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    return str(stub)


def write_fake_claude(folder: Path) -> tuple[Path, Path]:
    record = folder / "claude-calls.jsonl"
    fake = folder / "fake-claude"
    fake.write_text(FAKE_CLAUDE.format(record=str(record), words=json.dumps(GOOD_WORDS)), encoding="utf-8")
    fake.chmod(0o755)
    return fake, record


def read_calls(record: Path) -> list[dict]:
    if not record.exists():
        return []
    return [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_video(path: Path, seconds: float, size: str = "1080x1920") -> Path:
    """A small real H.264 file (the engine's FFmpeg and its CPU encoder), cheap enough for unit tests. No B-frames, as
    OpenH264 makes none: x264's would shift every stream-copy cut by two frames."""
    import clip_job  # imported late: it reads SHORTS_ENGINE_DIR when stream_state loads
    ffmpeg = str(state.ENGINE_BIN / "ffmpeg")
    codec = clip_job.h264_encoder(clip_job.ENGINE_BIN / "ffmpeg")
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=5",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", str(seconds),
                    "-c:v", codec, *(["-bf", "0"] if codec == "libx264" else []), "-g", "5", "-c:a", "aac", "-shortest",
                    str(path)],
                   check=True, env=state.child_env(), capture_output=True)
    return path
