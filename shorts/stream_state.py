"""Shared state for the stream Shorts watcher and clip job.

This module owns, inside the configured data directory:
  streams.json          the ledger: one entry per source (state, attempts, clips, record IDs; a clip has one
                        review-queue record per Target, `records`, see record_ids)
  pipeline-status.json  the status file (written by the watcher)
  job.lock / ledger.lock / watch.lock   flock(2) locks (released by the kernel if a process dies)

Ledger entry states: running -> retry -> ... -> queued | failed | skipped.
Writes are atomic (temp file + rename) and happen under ledger.lock.

It also loads and checks config.json (load_config): every key is explained in AGENTS.md, and a missing or wrong
one is a plain-English ConfigError naming the key.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
# The product's own folder for data that is not in the repo: the clip data, the clips, the engine's helper envs.
# SHORTS_HOME moves it.
APP_NAME = "the-clipper"
HOME_DIR = Path(os.environ.get("SHORTS_HOME") or Path.home() / ".local/share" / APP_NAME)
DEFAULT_CONFIG = Path(os.environ.get("SHORTS_CONFIG") or HERE / "config.json")
UTC = timezone.utc
# the clip job writes its own words for each of these and queues one record per Target, so config.json's
# shortTargets (the platforms to post to) may only list them. A Target without its own words would have to borrow
# another platform's.
COPY_TARGETS = ("youtube", "tiktok")
TERMINAL_STATES = ("queued", "failed", "skipped")
RECENT_LIMIT = 10
MAX_REASON_CHARS = 300
MANUAL_PATH = "Give it the recording file instead: clip_job.py --source <file>."
YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be", "www.youtu.be"}
YOUTUBE_ID = re.compile(r"[A-Za-z0-9_-]{11}")
SLOT_TIME = re.compile(r"([01]\d|2[0-3]):([0-5]\d)")

# Every child process starts from this environment (the bytecode-prefix trap: no inherited
# PYTHONPYCACHEPREFIX, and no provider keys can reach the engine or the AI CLI).
BASE_CHILD_ENV = {
    "HOME": str(Path.home()),
    "PATH": "/usr/bin:/bin",
    "LANG": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
}
# The few SHORTS_* settings a detached job needs to find the same engine, config and folders as the process that
# started it (watch.py passes these on; nothing else of the caller's environment reaches a job).
PASSED_ENV = ("SHORTS_ENGINE_DIR", "SHORTS_ENGINE_PYTHON", "SHORTS_FFMPEG_DIR", "SHORTS_HOME", "SHORTS_CONFIG",
              "SHORTS_WHISPER_PYTHON", "SHORTS_ENV_FILE")

# The engine checkout (the repo root that holds engine/ and bridge/). By default this folder's parent, which is where
# it sits in the repo; SHORTS_ENGINE_DIR points at another checkout (tests, dry runs).
ENGINE_DIR = Path(os.environ.get("SHORTS_ENGINE_DIR") or HERE.parent)
# The engine's Python: the app's install makes engine/.venv; SHORTS_ENGINE_PYTHON points at another one.
ENGINE_PYTHON = Path(os.environ.get("SHORTS_ENGINE_PYTHON") or ENGINE_DIR / "engine/.venv/bin/python")


def ffmpeg_dir() -> Path:
    """The folder holding ffmpeg and ffprobe, found the way the app finds them: SHORTS_FFMPEG_DIR when set, else the
    engine checkout's engine-bin/ when it has ffmpeg, else the folder of the ffmpeg on PATH (/usr/bin when none)."""
    if os.environ.get("SHORTS_FFMPEG_DIR"):
        return Path(os.environ["SHORTS_FFMPEG_DIR"])
    staged = ENGINE_DIR / "engine-bin"
    if (staged / "ffmpeg").is_file():
        return staged
    found = shutil.which("ffmpeg")
    return Path(found).parent if found else Path("/usr/bin")


ENGINE_BIN = ffmpeg_dir()

# What failed the copy checks for a held clip (clip["held"]["what"]), in report order.
HOLD_KINDS = ("copy", "on-video title", "audio")
# a moment that passed its copy checks but ranked past maxShortsPerStream (held with "limit").
OVER_LIMIT = "over limit"


class ConfigError(Exception):
    """config.json is missing or malformed."""


class LedgerError(Exception):
    """streams.json exists but cannot be read."""


def child_env(**extra: str) -> dict[str, str]:
    env = dict(BASE_CHILD_ENV)
    env.update({name: os.environ[name] for name in PASSED_ENV if os.environ.get(name)})
    env.update(extra)
    return env


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

KNOWN_KEYS = {
    "channelUrl", "maxShortsPerStream", "shortTargets", "slotTimes", "slotTimeZone", "retryDelaysMinutes",
    "ai", "copy", "queue", "theme", "hardWordsPath", "flaggedWordsPath", "hashtagLibraryPath", "dataDir", "mediaRoot",
    "ytdlp", "effects", "recordings", "replayCleanup", "youtubeShorts",
}
AI_KEYS = {"cli", "cliPath", "model", "effort"}
AI_CLIS = ("claude", "codex")
COPY_KEYS = {"engine", "command", "timeoutSeconds", "humanizer", "voicePath", "hookGuidePath"}
COPY_ENGINES = ("bare", "command")
DEFAULT_COPY_TIMEOUT_SECONDS = 1500
QUEUE_KEYS = {"kind", "path", "url"}
EFFECTS_KEYS = {"enabled", "packDir", "emojiDir", "whisperModel"}
QUEUE_KINDS = ("local", "http")
QUEUE_FILE = "queue.json"
PATH_TOKENS = {"${SHORTS_DIR}": str(HERE), "${SHORTS_HOME}": str(HOME_DIR)}


def expand_path(value: str) -> str:
    """A path setting with ${SHORTS_DIR} (the folder holding these scripts), ${SHORTS_HOME} (the product's data
    folder) and a leading ~ filled in."""
    for token, folder in PATH_TOKENS.items():
        value = value.replace(token, folder)
    return os.path.expanduser(value)


def _text(raw: dict, key: str, where: str, *, required: bool = False, absolute: bool = False,
          allowed: tuple[str, ...] | None = None) -> str:
    """One string setting of `raw`, trimmed. A missing optional one is "". Raises ConfigError naming the key."""
    value = raw.get(key)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise ConfigError(f'{where}{key} is missing: it must be a non-empty text value in config.json')
    value = value.strip()
    if allowed is not None and value not in allowed:
        raise ConfigError(f'{where}{key} must be one of {", ".join(allowed)}, not "{value}"')
    if absolute and value:
        value = expand_path(value)
        if not os.path.isabs(value):
            raise ConfigError(f"{where}{key} must be an absolute path (or start with ${{SHORTS_DIR}} or ~)")
    return value


def _unknown(raw: dict, known: set[str], where: str) -> None:
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ConfigError(f"{where or 'config.json '}has unknown key(s): {', '.join(unknown)}. "
                          "Check the spelling against config.example.json")


def load_config(path: str | Path | None = None) -> dict:
    """config.json, checked. Every problem is a ConfigError whose message names the key and what to do; the paths
    come back absolute (${SHORTS_DIR}, ${SHORTS_HOME} and ~ expanded), optional blocks with their defaults."""
    path = Path(path) if path else DEFAULT_CONFIG
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"there is no config file at {path} (copy config.example.json to config.json and fill it in)") from None
    except (OSError, ValueError) as error:
        raise ConfigError(f"can't read {path}: {type(error).__name__}") from None
    if not isinstance(cfg, dict):
        raise ConfigError("config must be a JSON object")
    _unknown(cfg, KNOWN_KEYS, "")
    cfg["channelUrl"] = _text(cfg, "channelUrl", "")  # informational: shown in the status file
    cfg["slotTimeZone"] = _text(cfg, "slotTimeZone", "", required=True)
    # data folders: empty means the product's own folder (HOME_DIR); the word lists are optional (empty = that check is
    # off); the hashtag library is the checkout's own unless the config points at another
    for key, default in (("dataDir", str(HOME_DIR / "data")), ("mediaRoot", str(HOME_DIR / "clips"))):
        cfg[key] = _text(cfg, key, "", absolute=True) or default
    for key in ("hardWordsPath", "flaggedWordsPath"):
        cfg[key] = _text(cfg, key, "", absolute=True)
    cfg["hashtagLibraryPath"] = _text(cfg, "hashtagLibraryPath", "", absolute=True) or str(HERE / "hashtag-library.json")
    cfg["theme"] = expand_path(_text(cfg, "theme", ""))  # a relative path is under the scripts folder (clip_job.configure_theme)
    count = cfg.get("maxShortsPerStream")
    if type(count) is not int or not 1 <= count <= 20:
        raise ConfigError("maxShortsPerStream must be a whole number from 1 to 20")
    targets = cfg.get("shortTargets")
    if (not isinstance(targets, list) or not targets or any(t not in COPY_TARGETS for t in targets)
            or len(set(targets)) != len(targets)):
        raise ConfigError(f"shortTargets must be a non-empty list drawn from {', '.join(COPY_TARGETS)} (the clip job "
                          "writes its own words for each and queues one record per Target)")
    slots = cfg.get("slotTimes")
    if not isinstance(slots, list) or not slots or any(not isinstance(s, str) or not SLOT_TIME.fullmatch(s) for s in slots):
        raise ConfigError("slotTimes must be a non-empty list of HH:MM times, for example [\"12:00\", \"18:00\"]")
    delays = cfg.get("retryDelaysMinutes")
    if not isinstance(delays, list) or any(type(d) is not int or d < 1 for d in delays):
        raise ConfigError("retryDelaysMinutes must be a list of whole minutes, for example [15, 60, 240]")
    try:
        ZoneInfo(cfg["slotTimeZone"])
    except (KeyError, ValueError):
        raise ConfigError("slotTimeZone is not a known time zone (use a name like America/New_York, or UTC)") from None

    ai = cfg.get("ai")
    if not isinstance(ai, dict):
        raise ConfigError('the "ai" block is missing: it names the AI command line the job uses '
                          '(cli, model and effort; see config.example.json)')
    _unknown(ai, AI_KEYS, "ai ")
    cfg["ai"] = {"cli": _text(ai, "cli", "ai.", allowed=AI_CLIS) or AI_CLIS[0], "cliPath": _text(ai, "cliPath", "ai.", absolute=True),
                 "model": _text(ai, "model", "ai.", required=True), "effort": _text(ai, "effort", "ai.", required=True)}

    copy = cfg.get("copy") or {}
    if not isinstance(copy, dict):
        raise ConfigError("copy must be an object")
    _unknown(copy, COPY_KEYS, "copy ")
    timeout = copy.get("timeoutSeconds", DEFAULT_COPY_TIMEOUT_SECONDS)
    if type(timeout) is not int or timeout < 1:
        raise ConfigError("copy.timeoutSeconds must be a positive whole number")
    cfg["copy"] = {"engine": _text(copy, "engine", "copy.", allowed=COPY_ENGINES) or COPY_ENGINES[0],
                   "command": _text(copy, "command", "copy."), "timeoutSeconds": timeout,
                   "humanizer": _text(copy, "humanizer", "copy."), "voicePath": _text(copy, "voicePath", "copy.", absolute=True)}
    if "hookGuidePath" in copy:
        # Passed on for the copy step to read, with ${SHORTS_DIR}, ${SHORTS_HOME} and ~ filled in like every other path:
        # absent means the guide shipped in guides/, "" means none, and a relative path is read under this folder. Only
        # the type is checked here: a null or a number must never switch it off.
        if not isinstance(copy["hookGuidePath"], str):
            raise ConfigError('copy.hookGuidePath must be the path of a text file, or "" to leave the hook guide out, '
                              f'not {copy["hookGuidePath"]!r}')
        cfg["copy"]["hookGuidePath"] = expand_path(str(copy["hookGuidePath"]).strip())
    if cfg["copy"]["engine"] == "command" and not cfg["copy"]["command"]:
        raise ConfigError('copy.engine is "command" but copy.command is empty: name the writer program to run')

    queue = cfg.get("queue") or {}
    if not isinstance(queue, dict):
        raise ConfigError("queue must be an object")
    _unknown(queue, QUEUE_KEYS, "queue ")
    kind = _text(queue, "kind", "queue.", allowed=QUEUE_KINDS) or QUEUE_KINDS[0]
    queue_url = _text(queue, "url", "queue.")
    if kind == "http" and not queue_url.startswith(("http://", "https://")):
        raise ConfigError('queue.kind is "http" but queue.url is not an http(s) address')
    cfg["queue"] = {"kind": kind, "url": queue_url,
                    "path": _text(queue, "path", "queue.", absolute=True) or str(Path(cfg["dataDir"]) / QUEUE_FILE)}

    effects = cfg.get("effects")  # optional; absent or enabled=false leaves every clip's audio untouched
    if effects is not None:
        if not isinstance(effects, dict) or not isinstance(effects.get("enabled"), bool):
            raise ConfigError("effects must be an object with a true or false enabled")
        _unknown(effects, EFFECTS_KEYS, "effects ")
        for key in ("packDir", "emojiDir"):
            if key in effects and not isinstance(effects[key], str):
                raise ConfigError(f"effects.{key} must be a path (or empty)")
            effects[key] = _text(effects, key, "effects.", absolute=True)
        effects["emojiDir"] = effects["emojiDir"] or str(HERE / "emoji")  # packDir empty = no sounds: covers are silent cuts
        if "whisperModel" in effects and (not isinstance(effects["whisperModel"], str) or not effects["whisperModel"].strip()):
            raise ConfigError("effects.whisperModel must be a non-empty string")
    ytdlp_cfg = cfg.get("ytdlp")  # optional; absent means plain yt-dlp
    if ytdlp_cfg is not None:
        if not isinstance(ytdlp_cfg, dict):
            raise ConfigError("ytdlp must be an object")
        _unknown(ytdlp_cfg, {"cookiesFromBrowser", "jsRuntimeNode"}, "ytdlp ")
        if "cookiesFromBrowser" in ytdlp_cfg:
            cookies = ytdlp_cfg["cookiesFromBrowser"]
            if not isinstance(cookies, str) or not cookies.strip():
                raise ConfigError("ytdlp.cookiesFromBrowser must be a non-empty string")
            if cookies != cookies.strip():
                raise ConfigError("ytdlp.cookiesFromBrowser must not have surrounding whitespace")
        if "jsRuntimeNode" in ytdlp_cfg:
            node = ytdlp_cfg["jsRuntimeNode"]
            if not isinstance(node, str) or not os.path.isabs(node):
                raise ConfigError("ytdlp.jsRuntimeNode must be an absolute path")  # shape only: see check_ytdlp_runtime
    return cfg


def data_dir(cfg: dict) -> Path:
    return Path(cfg["dataDir"])


def work_dir(cfg: dict, sid: str) -> Path:
    """Per-source scratch: the downloaded source, the engine output and the Claude wrapper."""
    return data_dir(cfg) / "work" / sid


def logs_dir(cfg: dict) -> Path:
    return data_dir(cfg) / "logs"


def remove_work(cfg: dict, sid: str) -> None:
    shutil.rmtree(work_dir(cfg, sid), ignore_errors=True)


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------

def now() -> datetime:
    return datetime.now(UTC)


def iso(moment: datetime) -> str:
    """UTC in the same shape as JavaScript's toISOString(), e.g. 2026-11-27T17:00:00.000Z."""
    moment = moment.astimezone(UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def local_time_text(moment: datetime, cfg: dict) -> str:
    local = moment.astimezone(ZoneInfo(cfg["slotTimeZone"]))
    return local.strftime("%-I:%M %p %Z on %a %b %-d")


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------

def is_url(source: str) -> bool:
    return urlsplit(source).scheme in ("http", "https")


def youtube_id(source: str) -> str | None:
    if not is_url(source):
        return None
    parts = urlsplit(source)
    host = (parts.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        return None
    if host.endswith("youtu.be"):
        candidate = parts.path.strip("/").split("/")[0]
    elif parts.path == "/watch":
        candidate = (parse_qs(parts.query).get("v") or [""])[0]
    else:
        segments = [s for s in parts.path.split("/") if s]
        candidate = segments[1] if len(segments) >= 2 and segments[0] in ("live", "shorts", "embed") else ""
    return candidate if YOUTUBE_ID.fullmatch(candidate) else None


def source_id(source: str) -> str:
    """Stable folder-safe identity: yt-<videoId>, url-<hash> or file-<hash of the real path>."""
    video = youtube_id(source)
    if video:
        return f"yt-{video}"
    if is_url(source):
        return "url-" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    return "file-" + hashlib.sha256(str(Path(source).resolve()).encode("utf-8")).hexdigest()[:12]


def watch_url(video: str) -> str:
    return f"https://www.youtube.com/watch?v={video}"


def check_ytdlp_runtime(cfg: dict) -> None:
    """Raises ConfigError when `ytdlp.jsRuntimeNode` is set but is not an executable file. Run only where yt-dlp is
    about to be used (clip_job.py downloading a URL), never at watcher or copy-job startup: a retired runtime path
    must not stop a pipeline that no longer calls yt-dlp."""
    node = (cfg.get("ytdlp") or {}).get("jsRuntimeNode")
    if node and not (os.path.isfile(node) and os.access(node, os.X_OK)):
        raise ConfigError(f"ytdlp.jsRuntimeNode ({node}) must be an executable file")


def ytdlp_extra_args(cfg: dict) -> list[str]:
    """`--cookies-from-browser` and `--js-runtimes` args from config.json's optional `ytdlp` block.

    YouTube's "confirm you're not a bot" check needs both a signed-in session and a
    JavaScript runtime for the signature challenge. Both watch.py's channel/video lookups and
    clip_job.py's download build their yt-dlp command through this one function, so the rig's
    cookies and Node path live in config.json, never hardcoded. Test fixtures (`stream_fixtures.
    make_config`) drop the `ytdlp` block by default, so a config built for a test gets neither
    flag (yt-dlp's own defaults) unless a test explicitly asks for the block.
    """
    settings = cfg.get("ytdlp") or {}
    args: list[str] = []
    cookies = settings.get("cookiesFromBrowser")
    if cookies:
        args += ["--cookies-from-browser", cookies]
    node = settings.get("jsRuntimeNode")
    if node:
        args += ["--js-runtimes", f"node:{node}"]
    return args


def describe_ytdlp_error(stderr: str) -> str:
    """One plain-English reason for a failed yt-dlp run."""
    lowered = stderr.lower()
    site = "YouTube" if "youtube" in lowered else "the video site"
    if "sign in to confirm" in lowered or "not a bot" in lowered:
        return "YouTube blocked the download with its \"confirm you're not a bot\" check"
    if any(m in lowered for m in ("private video", "members-only", "video unavailable", "has been removed", "not available in your country")):
        return "the video is private, removed or unavailable"
    if "live event will begin" in lowered or "premieres in" in lowered:
        return "the stream hasn't started yet"
    if "http error 429" in lowered:
        return f"{site} is rate limiting requests from this machine"
    if "http error 404" in lowered or "http error 410" in lowered:
        return "the link points to nothing (HTTP 404)"
    if any(m in lowered for m in ("unable to download webpage", "timed out", "name resolution", "connection")):
        return f"{site} couldn't be reached"
    errors = [line[len("ERROR:"):].strip() for line in stderr.splitlines() if line.startswith("ERROR:")]
    detail = errors[-1] if errors else (stderr.strip().splitlines() or ["no error message"])[-1]
    return f"yt-dlp failed ({detail[:160]})"


# ---------------------------------------------------------------------------
# Files and locks
# ---------------------------------------------------------------------------

def write_json_atomic(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp)
        raise


@contextlib.contextmanager
def flock(path: Path, blocking: bool = True):
    """Exclusive flock on `path`; yields False instead of waiting when blocking=False and it is held."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True
    finally:
        handle.close()


def job_lock_path(cfg: dict) -> Path:
    return data_dir(cfg) / "job.lock"


def job_is_running(cfg: dict) -> bool:
    with flock(job_lock_path(cfg), blocking=False) as acquired:
        return not acquired


# ---------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------

def ledger_path(cfg: dict) -> Path:
    return data_dir(cfg) / "streams.json"


def read_ledger(cfg: dict) -> dict:
    path = ledger_path(cfg)
    if not path.exists():
        return {"version": 1, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LedgerError(f"{path} is unreadable ({type(error).__name__})") from None
    if not isinstance(data, dict) or not isinstance(data.get("sources"), dict):
        raise LedgerError(f"{path} has an unexpected shape")
    return data


@contextlib.contextmanager
def ledger_update(cfg: dict):
    """Read-modify-write the ledger under ledger.lock. Nothing is written if the block raises."""
    with flock(data_dir(cfg) / "ledger.lock"):
        data = read_ledger(cfg)
        yield data
        write_json_atomic(ledger_path(cfg), data)


def get_or_create(ledger: dict, sid: str, source: str, title: str = "") -> dict:
    entry = ledger["sources"].get(sid)
    if entry is None:
        entry = {"source": source, "title": title, "state": "new", "stage": "", "attempts": 0,
                 "startedAt": None, "updatedAt": None, "nextAttemptAt": None, "finishedAt": None,
                 "error": None, "clips": [], "shorts": 0, "reported": False}
        ledger["sources"][sid] = entry
    elif title and not entry.get("title"):
        entry["title"] = title
    return entry


def begin_attempt(entry: dict, at: datetime, stage: str = "starting") -> None:
    """Count a new attempt unless one is already marked running (watcher launch, then job start).

    A job is starting, so the stream's first-launch replay check (`replayUnconfirmed`) is over."""
    if entry.get("state") != "running":
        if entry.get("state") == "failed":
            entry["attempts"] = 0  # a manual rerun of a terminal failure starts a fresh series
        entry["attempts"] = int(entry.get("attempts") or 0) + 1
        entry["startedAt"] = iso(at)
    entry.update(state="running", stage=stage, updatedAt=iso(at), nextAttemptAt=None, error=None)
    entry.pop("replayUnconfirmed", None)


def record_failure(entry: dict, reason: str, at: datetime, delays_minutes: list[int]) -> bool:
    """Schedule the next try per the backoff list; returns True when the failure is terminal."""
    reason = reason.strip().rstrip(".")[:MAX_REASON_CHARS]
    attempts = max(1, int(entry.get("attempts") or 0))
    entry.update(error=reason, updatedAt=iso(at), stage="")
    if attempts > len(delays_minutes):
        entry.update(state="failed", nextAttemptAt=None, finishedAt=iso(at), reported=False)
        return True
    entry.update(state="retry", nextAttemptAt=iso(at + timedelta(minutes=delays_minutes[attempts - 1])))
    return False


def retry_due(entry: dict, at: datetime) -> bool:
    due = parse_iso(entry.get("nextAttemptAt"))
    return entry.get("state") == "retry" and due is not None and due <= at


def records_by_target(clip: dict) -> dict[str, dict]:
    """A clip's per-Target queue records, {target: {"id", "scheduledFor"}}, in COPY_TARGETS order, only the
    entries that carry an id. Empty for a clip queued before (its one record is `recordId`) or never queued."""
    records = clip.get("records")
    if not isinstance(records, dict):
        return {}
    return {target: records[target] for target in COPY_TARGETS
            if isinstance(records.get(target), dict) and records[target].get("id")}


def record_ids(clip: dict) -> list[str]:
    """Every review-queue record a clip has, as ids. a clip queued since then has one record per Target in
    `records` ({target: {"id", "scheduledFor"}}, in COPY_TARGETS order); a clip queued before it has one record for every
    Target in `recordId`, and is never given a second. Empty for a clip that was never queued."""
    ids = [str(record["id"]) for record in records_by_target(clip).values()]
    if ids:
        return ids
    return [str(clip["recordId"])] if clip.get("recordId") else []


def queued_count(entry: dict) -> int:
    """How many of the source's clips are in the queue: clips, not records."""
    return sum(1 for clip in entry.get("clips") or [] if record_ids(clip))


def held_text(entry: dict) -> str:
    """Why clips were held back instead of queued, e.g. "2 held because their copy didn't pass the checks"."""
    held = [clip["held"]["what"] for clip in entry.get("clips") or [] if clip.get("held")]
    parts = []
    first_hold_clause = True
    for what in HOLD_KINDS:
        count = held.count(what)
        if count:
            parts.append(f"{count}{' held' if first_hold_clause else ''} because {'its' if count == 1 else 'their'} {what} "
                         "didn't pass the checks")
            first_hold_clause = False
    over = [clip["held"] for clip in entry.get("clips") or [] if clip.get("held") and clip["held"]["what"] == OVER_LIMIT]
    if over:
        parts.append(f"{len(over)} more passed but {'was' if len(over) == 1 else 'were'} over the "
                     f"{over[0].get('limit')}-per-stream limit")
    # renders over the Short length cap never became clips (clip_job.select_clips keeps their moments here).
    too_long = entry.get("tooLong") or {}
    if too_long.get("moments"):
        count = len(too_long["moments"])
        parts.append(f"{count} more ran over {too_long.get('limitSeconds'):g} seconds and "
                     f"{'was' if count == 1 else 'were'} dropped")
    missed = entry.get("missedCues") or []
    if missed:
        parts.append(missed_cues_text(missed))
    return " and ".join(parts)


def missed_cues_text(missed: list[dict]) -> str:
    """The report's clause for the cues the creator spoke that made no Short, and why (also said when the
    stream made no Short at all)."""
    return (f"{len(missed)} \"clip that\" cue{'' if len(missed) == 1 else 's'} made no Short "
            f"({'; '.join(cue['why'] for cue in missed)})")


def display_title(entry: dict) -> str:
    return (entry.get("title") or "").strip() or "your stream"


def report_line(entry: dict) -> str:
    """The one plain-English line the watcher prints for a finished source."""
    title = display_title(entry)
    state = entry.get("state")
    if state == "queued":
        count = int(entry.get("shorts") or 0)
        noun, verb = ("short", "is") if count == 1 else ("shorts", "are")
        line = f'{count} {noun} from "{title}" {verb} ready in the review queue'
        held = held_text(entry)
        return f"{line}; {held}." if held else line
    if state == "skipped":
        return f'No shorts from "{title}": {entry.get("error") or "nothing worth clipping"}.'
    tries = int(entry.get("attempts") or 0)
    line = f'Couldn\'t make shorts from "{title}" after {tries} {"try" if tries == 1 else "tries"}: {entry.get("error")}.'
    done = queued_count(entry)
    if done:
        line += f" {done} {'short is' if done == 1 else 'shorts are'} already in the review queue."
    if is_url(entry.get("source") or "") and not entry.get("clips"):
        line += f" {MANUAL_PATH}"  # nothing was made from the link: a recording file is the way around it
    return line


# ---------------------------------------------------------------------------
# Status (pipeline-status.json)
# ---------------------------------------------------------------------------

def build_status(ledger: dict, cfg: dict, at: datetime, last_error: str | None, job_running: bool) -> dict:
    sources = ledger["sources"]
    job = None
    if job_running:
        running = [(sid, e) for sid, e in sources.items() if e.get("state") == "running"]
        if running:
            sid, entry = max(running, key=lambda item: item[1].get("startedAt") or "")
            job = {"sourceId": sid, "title": display_title(entry), "stage": entry.get("stage") or "running",
                   "startedAt": entry.get("startedAt") or ""}
    if last_error is None:
        waiting = [e for e in sources.values() if e.get("state") == "retry"]
        if waiting:
            entry = max(waiting, key=lambda e: e.get("updatedAt") or "")
            due = parse_iso(entry.get("nextAttemptAt"))
            when = f" Next try at {local_time_text(due, cfg)}." if due else ""
            last_error = f'Last try on "{display_title(entry)}" failed: {entry.get("error")}.{when}'
    finished = sorted(((sid, e) for sid, e in sources.items() if e.get("state") in TERMINAL_STATES),
                      key=lambda item: item[1].get("finishedAt") or "", reverse=True)[:RECENT_LIMIT]
    recent = []
    for sid, entry in finished:
        item = {"sourceId": sid, "title": display_title(entry), "state": entry["state"],
                "shorts": queued_count(entry), "at": entry.get("finishedAt") or ""}
        if entry["state"] != "queued" and entry.get("error"):
            item["reason"] = entry["error"]
        elif entry["state"] == "queued" and held_text(entry):
            item["reason"] = held_text(entry)
        recent.append(item)
    return {"checkedAt": iso(at), "channel": cfg.get("channelUrl", ""), "lastError": last_error, "job": job, "recent": recent}


def write_status(cfg: dict, status: dict) -> None:
    write_json_atomic(data_dir(cfg) / "pipeline-status.json", status)
