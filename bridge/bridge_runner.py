#!/usr/bin/env python3
"""
The Clipper Bridge Runner

Thin bridge between Electron and The Clipper clipping engine.
Accepts a JSON config on stdin, runs the pipeline in LOCAL_MODE,
and streams structured JSON-line progress to stdout for Electron to consume.

Usage:
    python bridge_runner.py < job-config.json
"""

import asyncio
import json
import logging
import os
import sys
import time
import re
from urllib.parse import urlsplit

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("bridge_runner")

# Protocol stream set by reserve_stdout_for_protocol(); tests use sys.stdout.
_protocol = None

# Mirrors DURATION_OPTIONS in src/shared/job-contract.ts.
DURATION_RANGE_IDS = ("xshort", "short", "medium", "long", "xlong", "extended", "feature")
# Mirrors ENGINE_BACKENDS in src/shared/engine-backend.ts.
LLM_BACKENDS = ("openrouter", "claude-cli", "codex-cli")
MAX_CAPTION_MASK_WORDS = 5000  # caption_mask_words: list size and word length caps
MAX_CAPTION_MASK_WORD_CHARS = 64
# Mirrors intelligence_planner.CONTENT_PRESETS (the bridge validates before it loads the engine).
CONTENT_PRESET_IDS = ("build-in-public",)
MIN_MAX_PAUSE_MS = 300  # max_pause_ms bounds: below this a cut would swallow normal speech rhythm
MAX_MAX_PAUSE_MS = 5000
MAX_CARD_SAFE_SECONDS = 30  # card_safe_seconds bound: how long the hook card can lie over a Short's top
# max_finished_seconds bounds: the cap on a finished clip leaves room above the 15 s minimum (the planner
# aims for at least 17 s) and never raises the default 90 s maximum.
MIN_MAX_FINISHED_SECONDS = 20
MAX_MAX_FINISHED_SECONDS = 90
# Mirrors jump_cuts.MAX_RECUT_PIECES (the bridge validates before it loads the engine); recut field names.
MAX_RECUT_PIECES = 6
MAX_RECUT_FOCUS_BEATS = 40
RECUT_FIELDS = frozenset({"pieces_ms", "focus", "payoff_ms", "summary", "end_ceiling_ms"})
TRANSCRIPTION_BACKENDS = ("openrouter", "local-whisper")
# CLI / Whisper model names: aliases like "opus", ids like "gpt-5.5", "large-v3-turbo".
CLI_MODEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\[\]-]{0,63}")

# Known failure classes -> (message, hint). Raw engine errors can contain
# request URLs, proxy credentials and local paths, so only these fixed strings
# reach the UI. First match wins.
FAILURES = (
    (("selected planner requires a video with speech",),
     "The selected planning model cannot analyze a video without speech.",
     "Choose a planning model that supports silent-video planning in Advanced mode, or use Quality or Economy."),
    (("unsupported twitch source",),
     "Choose a public, completed Twitch VOD.",
     "Copy the video link from a saved Twitch video. Live channels, collections and Twitch clips are not supported."),
    (("twitch vod is not completed",),
     "This Twitch video is still live or processing.",
     "Wait until the broadcast has ended and its saved video is ready, then retry."),
    (("twitch vod duration is invalid or too long",),
     "This Twitch video has no usable duration or exceeds the six hour limit.",
     "Choose a completed video under six hours, or trim a downloaded file before adding it."),
    (("twitch vod unavailable",),
     "The Twitch VOD could not be downloaded.",
     "Check that the saved video plays while signed out. Deleted, expired and subscriber-only videos are not supported. You can also use a local file."),
    (("not enough disk space to save clips",),
     "There is not enough free disk space to finish this video.",
     "Free space on your startup disk and the output drive, then retry. Source videos can use several GB while clipping."),
    (("transcription authentication failed",),
     "OpenRouter rejected the transcription request.",
     "Check the OpenRouter API key in Settings."),
    (("planning cli not found",),
     "The planning CLI was not found.",
     "Install Claude Code or Codex CLI, or choose a different engine in Settings."),
    (("planning cli is not signed in",),
     "The planning CLI is not signed in.",
     "Open the CLI once in a terminal, sign in with your subscription, then retry."),
    (("planning cli usage limit reached",),
     "Your subscription's usage limit is reached.",
     "Wait for the limit to reset, or switch the engine in Settings, then retry."),
    (("planning cli rejected the model",),
     "The planning CLI rejected the selected model.",
     "Choose a model your plan includes in Settings → AI engine, or leave it blank for the CLI default."),
    (("planning cli request failed",),
     "The planning CLI request failed.",
     "Retry the run. If it keeps failing, run the CLI once in a terminal to check it works."),
    (("local transcription is not set up",),
     "Local transcription is not set up.",
     "Run The Clipper's setup-local-whisper.sh script once to create the local Whisper environment, then retry."),
    (("local transcription failed",),
     "Local transcription failed.",
     "Check that the video has a playable audio track and the GPU driver works, then retry."),
    (("transcription providers are temporarily rate limited",),
     "Transcription providers are busy after automatic recovery attempts.",
     "Wait a few minutes, then run again. If this persists, check the OpenRouter account's rate limits."),
    (("transcription account credit limit reached",),
     "OpenRouter could not transcribe the video because the account has insufficient credit or a spending limit.",
     "Check the OpenRouter balance and API key spending limit, then run again."),
    (("transcription quota or rate limit reached",),
     "OpenRouter could not transcribe the video because its quota or rate limit was reached.",
     "Check the OpenRouter account, then retry later."),
    (("transcription service unavailable",),
     "OpenRouter could not be reached for transcription.",
     "Check your connection and retry."),
    (("transcription request rejected by provider",),
     "OpenRouter rejected the transcription audio request.",
     "The selected model may not support WAV audio and word timestamps. In Advanced mode, choose a timestamp-capable model such as Whisper Large V3 or MAI Transcribe 2."),
    (("transcription response lacked word timestamps",),
     "OpenRouter returned a transcript without word timestamps.",
     "Choose a transcription model with word timestamps in Advanced mode, such as Whisper Large V3 or MAI Transcribe 2, or retry using a preset."),
    (("transcription response was invalid", "transcription response was too large"),
     "OpenRouter returned an unusable transcription response.",
     "Retry the run. If it persists, report this run so the provider response can be investigated."),
    (("audio extraction failed", "audio duration could not be determined", "transcription audio preparation failed"),
     "The Clipper could not prepare this video's audio for transcription.",
     "Run Settings → System check. If the tools are ready, report this run with its failure code."),
    (("transcription audio chunk exceeded the size limit",),
     "The transcription audio exceeded The Clipper's size limit.",
     "Set a shorter start and end time, or report this run so the chunk size can be adjusted."),
    (("transcription failed",),
     "Audio transcription failed.",
     "Check that the video has a playable audio track, then retry."),
    (("video render failed",),
     "Clip rendering failed.",
     "Run Settings → System check. If all tools are ready, report this run so the render can be diagnosed."),
    (("http error 403", "sign in to confirm", "blocking this request"),
     "The video service refused the download.",
     "Update The Clipper and retry. If it keeps happening, download the video yourself and clip it as a local file."),
    (("video unavailable", "private video", "members-only", "has been removed", "not available in your country"),
     "This video is private, removed or unavailable in your region.",
     "Check the link opens in a signed-out browser window, or clip a local file instead."),
    (("exceeds maximum allowed duration",),
     "This video is longer than The Clipper can process.",
     "Choose a shorter source video, or trim a downloaded file before adding it."),
    (("playlist or channel",),
     "This link is a playlist or channel, not a single video.",
     "Paste the link of one video."),
    (("duration is unavailable", "video is live or upcoming"),
     "This video is live or not yet available.",
     "Wait until the stream has ended and the saved video is ready, then retry."),
    (("no clip-worthy moments",),
     "The Clipper couldn't find any clips in this video.",
     "No clear spoken or visual moment met the selected clip length. If you set a start and end time, widen it or pick a shorter clip length."),
    (("the chosen pieces can't make a short",),
     "The chosen pieces can't make a Short.",
     "Give one to six pieces in the order they happen, each at least a second long, reaching across at most fifteen minutes of the recording. The bridge log names the exact reason."),
    (("out of credits", "quota exceeded"),
     "Your OpenRouter key is out of credits.",
     "Add credits at openrouter.ai/credits or raise the key's limit at openrouter.ai/keys."),
    (("(401)", "status_code: 401", "unauthorized", "invalid api key", "invalid_api_key"),
     "An API key was rejected.",
     "Check your OpenRouter key in Settings."),
    (("timed out", "connection", "name resolution", "network is unreachable"),
     "A network request failed.",
     "Check your internet connection and retry."),
    (("video download failed",),
     "The video could not be downloaded.",
     "Check the link opens in a browser and your connection works, then retry. You can also clip a local file instead."),
)


def describe_failure(error: object) -> dict:
    """Map an engine error to a safe, actionable message and hint."""
    text = str(error or "").lower()
    for markers, message, hint in FAILURES:
        if any(marker in text for marker in markers):
            return {"message": message, "hint": hint}
    return {"message": "The clipping pipeline failed.", "hint": "Check System check and retry. If it persists, report the steps that reproduce it."}


def reserve_stdout_for_protocol() -> None:
    """Keep stdout for JSON lines and send all other output to stderr.

    yt-dlp progress bars and FFmpeg children write to stdout. A partial line
    (no newline) glues itself to the next JSON message, and Electron then
    drops that message as non-JSON.
    """
    global _protocol
    _protocol = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)


def emit(msg: dict) -> None:
    """Write a JSON line to the protocol stream for Electron to read."""
    stream = _protocol or sys.stdout
    stream.write(json.dumps(msg) + "\n")
    stream.flush()


def progress_callback(progress) -> None:
    """Forward pipeline progress as JSON-line."""
    emit({
        "type": "progress",
        "status": progress.status.value if hasattr(progress.status, 'value') else str(progress.status),
        "percent": progress.progress_percent,
        "step": progress.current_step,
        "clips_done": progress.clips_completed,
        "clips_total": progress.total_clips,
    })


async def run(config: dict) -> bool:
    """Run the clipping pipeline with the given config."""
    config = validate_config(config)
    # Configure before The Clipper imports: settings are cached by the engine.
    os.environ["LOCAL_MODE"] = "true"
    if config.get("output_dir"):
        os.environ["LOCAL_OUTPUT_DIR"] = config["output_dir"]
    # Downloads use the user's own connection. A developer's The Clipper .env can
    # hold the server's proxy pool, and environment variables beat .env values.
    os.environ["YTDLP_PROXIES"] = ""
    os.environ["YTDLP_PROXY"] = ""
    # yt-dlp otherwise imports plugin code from config folders, including
    # /etc/yt-dlp, which Windows resolves to C:\etc (creatable by any user).
    os.environ["YTDLP_NO_PLUGINS"] = "1"
    os.environ["LAYOUT_VISION_ENABLED"] = "true" if config["layout_vision_enabled"] else "false"
    os.environ["CLIPPING_MODE"] = config.get("clipping_mode", "quality")
    if config.get("clipping_mode", "quality") == "economy":
        # Each job has its own bridge process, so model choices cannot leak to
        # another queued or concurrent run. Do not fall back to higher-cost planners.
        os.environ["PLANNER_MODEL"] = "z-ai/glm-5.3-flash"
        os.environ["PLANNER_FALLBACK_MODELS"] = ""
        os.environ["LAYOUT_VISION_ENABLED"] = "false"
    elif config.get("clipping_mode") == "advanced":
        os.environ["PLANNER_MODEL"] = config["planner_model"]
        os.environ["PLANNER_FALLBACK_MODELS"] = ""
        os.environ["ADVANCED_TRANSCRIPTION_MODEL"] = config["transcription_model"]
        os.environ["PLANNER_MAX_OUTPUT_TOKENS"] = str(config.get("planner_max_output_tokens", 32000))
        os.environ["PLANNER_SUPPORTS_IMAGES"] = str(config.get("planner_supports_images", False)).lower()
        for name in ("planner_input_price", "planner_output_price"):
            if config.get(name) is not None:
                os.environ[name.upper()] = str(config[name])

    backend = config.get("llm_backend", "openrouter")
    transcription_backend = config.get("transcription_backend") or (
        "openrouter" if backend == "openrouter" else "local-whisper")
    os.environ["LLM_BACKEND"] = backend
    os.environ["TRANSCRIPTION_BACKEND"] = transcription_backend
    if backend != "openrouter":
        # Subscription run: the CLI uses its own signed-in session. Make sure
        # no OpenRouter key, inherited or configured, can be used on this path.
        os.environ["LLM_CLI_MODEL"] = config.get("llm_cli_model") or ""
        os.environ["LLM_CLI_VISION_MODEL"] = config.get("llm_cli_vision_model") or ""
        for field, variable in (("claude_cli_path", "CLAUDE_CLI_PATH"), ("codex_cli_path", "CODEX_CLI_PATH")):
            if config.get(field):
                os.environ[variable] = config[field]
        if transcription_backend != "openrouter":
            os.environ.pop("OPENROUTER_API_KEY", None)
    if transcription_backend == "local-whisper":
        for field, variable in (("whisper_python", "WHISPER_PYTHON"), ("whisper_model", "WHISPER_MODEL")):
            if config.get(field):
                os.environ[variable] = config[field]

    from network_guard import install as install_network_guard
    install_network_guard()

    from clip_engine.logging_safety import install_safe_logging
    install_safe_logging()

    from clip_engine.bridge_contract import BRIDGE_CONTRACT_VERSION
    if config["contract_version"] != BRIDGE_CONTRACT_VERSION:
        emit({"type": "error", "message": "The bundled clipping engine is incompatible with this The Clipper version."})
        return False

    from clip_engine.config import get_settings, get_caption_preset
    from clip_engine.services.ai_clipping_pipeline import (
        AIClippingPipeline,
        ClippingJobRequest,
        JobStatus,
        RecutSpec,
    )

    def recut_spec(raw):
        if raw is None:
            return None
        return RecutSpec(
            pieces_ms=[(int(start), int(end)) for start, end in raw["pieces_ms"]],
            focus=raw.get("focus"), payoff_ms=raw.get("payoff_ms"), summary=raw.get("summary"),
            end_ceiling_ms=raw.get("end_ceiling_ms"),
        )

    settings = get_settings()

    missing = []
    uses_openrouter = (
        getattr(settings, "llm_backend", "openrouter") == "openrouter"
        or getattr(settings, "transcription_backend", "openrouter") == "openrouter"
    )
    if uses_openrouter and not settings.openrouter_api_key:
        missing.append("OPENROUTER_API_KEY")
    if missing:
        emit({"type": "error", "message": f"Missing required API keys: {', '.join(missing)}"})
        return False

    caption_style = None
    preset_name = config.get("caption_preset", "pop")
    if config.get("include_captions", True):
        try:
            caption_style = get_caption_preset(preset_name)
        except ValueError:
            try:
                caption_style = get_caption_preset("pop")
            except ValueError:
                pass

    duration_ranges = config.get("duration_ranges")

    video_source = config.get("video_url", "")
    if os.path.isfile(video_source):
        video_source = os.path.abspath(video_source)

    request = ClippingJobRequest(
        video_url=video_source,
        job_id=config.get("job_id"),
        max_clips=config.get("max_clips"),
        auto_clip_count=config.get("auto_clip_count", True),
        duration_ranges=duration_ranges,
        aspect_ratio=config.get("aspect_ratio", "9:16"),
        layout_style=config.get("layout_style") or "auto",
        pacing=config.get("pacing") or "tight",
        video_speed=config.get("video_speed", 1.0),
        include_captions=config.get("include_captions", True),
        caption_style=caption_style,
        start_time_seconds=config.get("start_time_seconds"),
        end_time_seconds=config.get("end_time_seconds"),
        banner_platform=config.get("banner_platform"),
        banner_channel_url=config.get("banner_channel_url"),
        keyterms=config.get("keyterms") or None,
        title_card=config.get("title_card", True),
        caption_mask_words=config.get("caption_mask_words") or None,
        shot_styles=config.get("shot_styles", False),
        director=config.get("director", False),
        card_safe_seconds=float(config.get("card_safe_seconds") or 0.0),
        content_preset=config.get("content_preset"),
        max_pause_ms=config.get("max_pause_ms"),
        max_finished_seconds=config.get("max_finished_seconds"),
        recut=recut_spec(config.get("recut")),
    )

    emit({
        "type": "progress",
        "status": "pending",
        "percent": 0,
        "step": "Starting pipeline...",
        "clips_done": 0,
        "clips_total": 0,
    })

    pipeline = AIClippingPipeline(progress_callback=progress_callback)
    start = time.monotonic()
    result = await pipeline.process_video(request)
    elapsed = time.monotonic() - start

    if result.status == JobStatus.COMPLETED and result.output:
        from dataclasses import asdict
        output_data = asdict(result.output)
        emit({
            "type": "result",
            "status": "completed",
            "job_id": result.job_id,
            "processing_time_seconds": elapsed,
            "output": output_data,
        })
        return True
    failure_code = getattr(result, "failure_code", None)
    failure_stage = getattr(result, "failure_stage", None)
    http_status = getattr(result, "http_status", None)
    diagnostic = {}
    if isinstance(failure_code, str) and re.fullmatch(r"[a-z]+(?:[._][a-z]+)*", failure_code) and len(failure_code) <= 64:
        diagnostic["code"] = failure_code
    if failure_stage in {"setup", "download", "transcription", "planning", "rendering", "saving", "uploading"}:
        diagnostic["stage"] = failure_stage
    if type(http_status) is int and 100 <= http_status <= 599:
        diagnostic["http_status"] = http_status
    emit({"type": "error", **describe_failure(result.error), **diagnostic})
    return False


def validate_recut(config: dict) -> None:
    """The optional `recut` field: one Short cut from pieces a person chose. The planner is not asked;
    the pieces are source milliseconds in the order they play. Shape only here: the engine's own rules (order,
    length, reach) refuse a bad plan with a plain failure."""
    if "recut" not in config:
        return
    recut = config["recut"]
    if not isinstance(recut, dict) or set(recut) - RECUT_FIELDS or "pieces_ms" not in recut:
        raise ValueError("Invalid recut")
    pieces = recut["pieces_ms"]
    if (not isinstance(pieces, list) or not 1 <= len(pieces) <= MAX_RECUT_PIECES or any(
            not isinstance(piece, list) or len(piece) != 2 or any(type(value) is not int or value < 0 for value in piece)
            or piece[1] <= piece[0] for piece in pieces)):
        raise ValueError("Invalid recut pieces")
    payoff = recut.get("payoff_ms")
    if payoff is not None and (type(payoff) is not int or payoff < 0):
        raise ValueError("Invalid recut payoff")
    ceiling = recut.get("end_ceiling_ms")
    if ceiling is not None and (type(ceiling) is not int or ceiling < 0):
        raise ValueError("Invalid recut end ceiling")
    summary = recut.get("summary")
    if summary is not None and (not isinstance(summary, str) or len(summary) > 200):
        raise ValueError("Invalid recut summary")
    focus = recut.get("focus")
    if focus is not None and (not isinstance(focus, list) or len(focus) > MAX_RECUT_FOCUS_BEATS or any(
            not isinstance(beat, dict) or set(beat) - {"start_time", "end_time", "on"} for beat in focus)):
        raise ValueError("Invalid recut focus")
    if not os.path.isfile(config.get("video_url", "")):
        raise ValueError("A re-cut needs a local source file")
    if config.get("aspect_ratio", "9:16") != "9:16":
        raise ValueError("A re-cut makes a 9:16 Short")


def validate_config(config: object) -> dict:
    """Reject malformed bridge requests before loading the engine or writing files."""
    if not isinstance(config, dict):
        raise ValueError("Config must be a JSON object")
    if type(config.get("contract_version")) is not int or config["contract_version"] != 2:
        raise ValueError("Unsupported clipping engine contract version")
    if type(config.get("layout_vision_enabled")) is not bool:
        raise ValueError("layout_vision_enabled must be a boolean")
    job_id = config.get("job_id")
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
        raise ValueError("A valid job_id is required")
    source = config.get("video_url")
    if not isinstance(source, str) or not source.strip() or len(source) > 8192:
        raise ValueError("A video source is required")
    if not os.path.isfile(source):
        try:
            url = urlsplit(source)
            if url.scheme not in ("https", "http") or not url.hostname or url.username or url.password:
                raise ValueError()
        except ValueError:
            raise ValueError("Video source must be a local file or HTTP(S) URL") from None
    output = config.get("output_dir")
    if output is not None and (not isinstance(output, str) or not os.path.isabs(output) or "\0" in output):
        raise ValueError("Output directory must be an absolute path")
    for field in ("include_captions", "auto_clip_count", "layout_vision_enabled", "title_card", "shot_styles", "director"):
        if field in config and not isinstance(config[field], bool):
            raise ValueError(f"{field} must be a boolean")
    card_safe = config.get("card_safe_seconds")
    if card_safe is not None and (type(card_safe) not in (int, float) or not 0 <= card_safe <= MAX_CARD_SAFE_SECONDS):
        raise ValueError("Invalid card_safe_seconds")
    count = config.get("max_clips")
    if count is not None and (type(count) is not int or not 1 <= count <= 100):
        raise ValueError("max_clips must be between 1 and 100")
    if config.get("aspect_ratio", "9:16") not in ("9:16", "16:9"):
        raise ValueError("Invalid aspect ratio")
    if config.get("layout_style", "auto") not in ("auto", "fill", "fit"):
        raise ValueError("Invalid layout style")
    if config.get("pacing", "tight") not in ("tight", "natural"):
        raise ValueError("Invalid pacing")
    preset = config.get("content_preset")
    if preset is not None and preset not in CONTENT_PRESET_IDS:
        raise ValueError("Invalid content preset")
    max_pause = config.get("max_pause_ms")
    if max_pause is not None and (type(max_pause) is not int or not MIN_MAX_PAUSE_MS <= max_pause <= MAX_MAX_PAUSE_MS):
        raise ValueError("Invalid max pause")
    # A whole number of seconds; selected duration_ranges bring their own maximum, so not both.
    finished = config.get("max_finished_seconds")
    if finished is not None and (type(finished) is not int or config.get("duration_ranges")
                                 or not MIN_MAX_FINISHED_SECONDS <= finished <= MAX_MAX_FINISHED_SECONDS):
        raise ValueError("Invalid max finished seconds")
    validate_recut(config)
    speed = config.get("video_speed", 1.0)
    if type(speed) not in (int, float) or not 1 <= speed <= 2:
        raise ValueError("Video speed must be between 1x and 2x")
    if config.get("clipping_mode", "quality") not in ("quality", "economy", "advanced"):
        raise ValueError("Invalid clipping mode")
    for field in ("planner_model", "transcription_model"):
        if config.get("clipping_mode") == "advanced":
            value = config.get(field)
            if not isinstance(value, str) or len(value) > 120 or not re.fullmatch(r"~?[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:-]*", value):
                raise ValueError("Choose both models in Advanced mode")
        elif field in config:
            raise ValueError("Custom models require Advanced mode")
    if "planner_max_output_tokens" in config and (type(config["planner_max_output_tokens"]) is not int or not 1 <= config["planner_max_output_tokens"] <= 32000):
        raise ValueError("Invalid planner output limit")
    if "planner_supports_images" in config and type(config["planner_supports_images"]) is not bool:
        raise ValueError("Invalid planner image capability")
    for field in ("planner_input_price", "planner_output_price"):
        value = config.get(field)
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1000):
            raise ValueError("Invalid planner price")
    keyterms = config.get("keyterms")
    if keyterms is not None and (
        not isinstance(keyterms, list) or len(keyterms) > 1000 or
        any(not isinstance(term, str) or not term.strip() or len(term) > 49 for term in keyterms)
    ):
        raise ValueError("Invalid keyterms")
    mask_words = config.get("caption_mask_words")
    if mask_words is not None and (
        not isinstance(mask_words, list) or len(mask_words) > MAX_CAPTION_MASK_WORDS or
        any(not isinstance(word, str) or not word.strip() or len(word) > MAX_CAPTION_MASK_WORD_CHARS for word in mask_words)
    ):
        raise ValueError("Invalid caption_mask_words")
    backend = config.get("llm_backend", "openrouter")
    if backend not in LLM_BACKENDS:
        raise ValueError("Invalid engine backend")
    if backend != "openrouter" and config.get("clipping_mode", "quality") == "advanced":
        raise ValueError("Advanced mode requires the OpenRouter engine")
    if config.get("transcription_backend", "openrouter" if backend == "openrouter" else "local-whisper") not in TRANSCRIPTION_BACKENDS:
        raise ValueError("Invalid transcription backend")
    for field in ("llm_cli_model", "llm_cli_vision_model", "whisper_model"):
        value = config.get(field)
        if value is not None and (not isinstance(value, str) or (value and not CLI_MODEL_PATTERN.fullmatch(value))):
            raise ValueError(f"Invalid {field}")
    for field in ("claude_cli_path", "codex_cli_path", "whisper_python"):
        value = config.get(field)
        if value is not None and (not isinstance(value, str) or len(value) > 4096 or "\0" in value):
            raise ValueError(f"Invalid {field}")
    ranges = config.get("duration_ranges")
    if ranges is not None and (
        not isinstance(ranges, list) or len(ranges) > len(DURATION_RANGE_IDS) or
        any(item not in DURATION_RANGE_IDS for item in ranges)
    ):
        raise ValueError("Invalid clip duration")
    return config


def main() -> int:
    if len(sys.argv) > 2:
        emit({"type": "error", "message": "Pass JSON config on stdin."})
        return 1
    try:
        # Legacy CLI argument remains accepted; Electron uses stdin to keep
        # private source URLs out of process listings. Bound either transport.
        raw = sys.argv[1] if len(sys.argv) == 2 else sys.stdin.read(65537)
        if len(raw) > 65536:
            raise ValueError("Config too large")
        config = validate_config(json.loads(raw))
    except (ValueError, TypeError):
        emit({"type": "error", "message": "Invalid clipping configuration."})
        return 1
    try:
        return 0 if asyncio.run(run(config)) else 1
    except KeyboardInterrupt:
        emit({"type": "error", "message": "Pipeline cancelled by user"})
        return 130
    except Exception as error:
        # Provider exceptions can include request URLs, credentials and local paths.
        logger.error("Bridge runner failed (%s)", type(error).__name__)
        emit({"type": "error", "message": "The clipping engine failed. Check your setup and retry."})
        return 1


if __name__ == "__main__":
    reserve_stdout_for_protocol()
    sys.exit(main())
