#!/usr/bin/env python3
"""Replay clean-up through the YouTube Data API.

After a stream ends and its replay is ready (`was_live`), the replay gets the title, description, tags,
category, thumbnail and playlist that the creator approved in the review queue. The watcher calls
`run_step` on every run (watch.py, right after it looked at the channel), so there is no second watcher.

The approved text is a review-queue record:
    platform "youtube", postType "replay", status "approved" or "scheduled" with approvedBy set,
    slopScore <= 29, title (<= 100 chars), description (<= 5000 bytes; `content` is the fallback) and
    notes lines `videoId: <11 characters>` plus optional `tags: a, b`, `category: 28`,
    `thumbnail: <absolute path inside replayCleanup.thumbnailRoot>`.

For one replay the apply step runs thumbnails.set, videos.update and playlistItems.insert (the playlist is
asked first, so a crash between the insert and the ledger write never adds it twice), then reads the video
back with videos.list and the playlist with playlistItems.list; every field must match. Each step is saved in
the replay ledger (<dataDir>/replays.json) as soon as it succeeds, so a retry resumes where it stopped (unless the approved
record changed meanwhile: the steps are saved with a digest of their inputs, and a different digest starts over
from the first step), and a finished replay is never touched again. A failure is one plain-English line in the ledger, the status file's
`lastError` and (once) the watcher's output; the retry rules are in `fail`.

CLI (by hand, for the first live replay): replay_cleanup.py --video <id> [--dry-run] [--config PATH]
`replayCleanup.enabled` gates the watcher only; a manual --video run applies regardless (and says so).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shorts_queue  # noqa: E402
import stream_state as state  # noqa: E402  (sibling module; import after the bytecode switch)
import youtube_api as yt  # noqa: E402

MANUAL_WHILE_OFF_LINE = "watcher is off; applying because you ran it by hand"
LEDGER_NAME = "replays.json"
LOCK_NAME = "replay.lock"
ERROR_LOG = "replay-error.log"
RECORD_PLATFORM = "youtube"
RECORD_POST_TYPE = "replay"
APPROVED_STATUSES = ("approved", "scheduled")  # the Content approval's result; the publisher's "due" rule also needs approvedBy
MAX_SLOP_SCORE = 29
TITLE_MAX_CHARS = 100
DESCRIPTION_MAX_BYTES = 5000
TAGS_MAX_CHARS = 500
THUMBNAIL_SUFFIXES = (".png", ".jpg", ".jpeg")
DEFAULT_CATEGORY_ID = "28"  # Science & Technology
SETTING_KEYS = {"enabled", "playlistId", "categoryId", "thumbnailRoot"}  # config.json's replayCleanup block
MAX_REPLAYS_PER_RUN = 2
READBACK_TRIES = 3  # videos.list right after an update can lag behind it
READBACK_WAIT_S = 2.0
QUEUE_TIMEOUT_S = 30
QUOTA_RESET_ZONE = ZoneInfo("America/Los_Angeles")  # YouTube quota resets at midnight Pacific
QUOTA_RESET_GRACE = timedelta(minutes=5)
STEP_PHRASES = {"thumbnail": "thumbnail", "update": "title and description", "playlist": "playlist"}
NOT_LIVE_STATUSES = ("is_live", "is_upcoming")

Say = Callable[[str], None]


class ReplayConfigError(Exception):
    """config.json's replayCleanup block is wrong."""


class QueueError(Exception):
    """The content queue could not be read."""


class PlanError(Exception):
    """The approved record can't be applied as written; a person must change it. The message says what."""


class ReadbackMismatch(Exception):
    """YouTube's answer after the writes differs from what was approved."""


@dataclass(frozen=True)
class Settings:
    enabled: bool
    playlist_id: str
    category_id: str
    thumbnail_root: Path | None  # None: not set (only possible while the watcher's step is off)


@dataclass(frozen=True)
class Plan:
    """Exactly what gets applied to one replay."""
    video_id: str
    record_id: str
    record_hash: str
    title: str
    description: str
    tags: list[str]
    category_id: str
    thumbnail: Path | None
    playlist_id: str
    inputs_digest: str  # what the steps apply (text, tags, category, thumbnail bytes, playlist); saved with the steps


# ---------------------------------------------------------------------------
# Config, record, plan
# ---------------------------------------------------------------------------

def settings(cfg: dict) -> Settings:
    """config.json's replayCleanup block. `thumbnailRoot` is checked only when `enabled` is true (the watcher's step is
    off otherwise); while it is off, an unset or unusable root is None and a manual run applies no thumbnail."""
    block = cfg.get("replayCleanup")
    if block is None:
        return Settings(False, "", DEFAULT_CATEGORY_ID, None)
    if not isinstance(block, dict):
        raise ReplayConfigError("replayCleanup must be an object")
    unknown = sorted(set(block) - SETTING_KEYS)
    if unknown:
        raise ReplayConfigError(f"replayCleanup has unknown key(s): {', '.join(unknown)}. "
                                "Check the spelling against config.example.json")
    playlist = block.get("playlistId", "")
    category = block.get("categoryId", DEFAULT_CATEGORY_ID)
    root = block.get("thumbnailRoot")
    root = state.expand_path(root) if isinstance(root, str) else root
    if type(block.get("enabled")) is not bool:
        raise ReplayConfigError("replayCleanup.enabled must be true or false")
    if not isinstance(playlist, str) or (playlist and not looks_like_id(playlist, 10, 64)):
        raise ReplayConfigError("replayCleanup.playlistId must be a YouTube playlist ID or empty")
    if not isinstance(category, str) or not category.isdigit():
        raise ReplayConfigError("replayCleanup.categoryId must be a number in quotes")
    usable_root = isinstance(root, str) and os.path.isabs(root)
    if block["enabled"] and not usable_root:
        raise ReplayConfigError("replayCleanup.thumbnailRoot must be an absolute path (or start with ${SHORTS_HOME}, ${SHORTS_DIR} or ~)")
    return Settings(block["enabled"], playlist, category, Path(root) if usable_root else None)


def looks_like_id(value: str, low: int, high: int) -> bool:
    return low <= len(value) <= high and all(c.isalnum() or c in "_-" for c in value)


def notes_fields(notes: object) -> dict[str, str]:
    """`key: value` lines of a record's notes (first one of each key wins; keys are lower-cased)."""
    found: dict[str, str] = {}
    for line in (notes if isinstance(notes, str) else "").splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip():
            found.setdefault(key.strip().lower(), value.strip())
    return found


def record_video_id(record: dict) -> str | None:
    video = notes_fields(record.get("notes")).get("videoid")
    return video if video and state.YOUTUBE_ID.fullmatch(video) else None


def is_approved_replay(record: object) -> bool:
    return (isinstance(record, dict) and record.get("platform") == RECORD_PLATFORM
            and record.get("postType") == RECORD_POST_TYPE and record.get("status") in APPROVED_STATUSES
            and isinstance(record.get("approvedBy"), str) and bool(record["approvedBy"].strip()))


def approved_records(posts: list) -> dict[str, dict]:
    """videoId -> its approved replay record (the newest when several name the same video)."""
    found: dict[str, dict] = {}
    for record in posts:
        video = record_video_id(record) if is_approved_replay(record) else None
        if video and (video not in found or record_number(record) >= record_number(found[video])):
            found[video] = record
    return found


def record_number(record: dict) -> int:
    text = str(record.get("id") or "")
    return int(text) if text.isdigit() else -1


def record_hash(record: dict) -> str:
    keys = ("title", "description", "content", "notes", "slopScore", "status", "approvedBy")
    return hashlib.sha256(json.dumps({k: record.get(k) for k in keys}, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def contained_thumbnail(text: str, root: Path | None) -> Path:
    """The thumbnail file named in the record. It must sit inside thumbnailRoot: a record's text must never
    make this script send some other file (a credential, a key) to YouTube."""
    if root is None:
        raise PlanError("the record names a thumbnail but replayCleanup.thumbnailRoot isn't set to an absolute folder")
    if not os.path.isabs(text):
        raise PlanError("the thumbnail path in the record must be absolute")
    real, base = Path(os.path.realpath(text)), Path(os.path.realpath(root))
    if base not in real.parents:
        raise PlanError(f"the thumbnail must be a file inside {root}")
    if real.suffix.lower() not in THUMBNAIL_SUFFIXES or not real.is_file():
        raise PlanError(f"the thumbnail file {real.name} doesn't exist or isn't a .png or .jpg picture")
    return real


def tags_from(text: str) -> list[str]:
    tags = [tag.strip() for tag in text.split(",") if tag.strip()]
    total = sum(len(tag) + (2 if " " in tag else 0) for tag in tags) + max(len(tags) - 1, 0)
    if total > TAGS_MAX_CHARS or any("<" in tag or ">" in tag for tag in tags):
        raise PlanError(f"the tags are over YouTube's {TAGS_MAX_CHARS}-character limit or contain angle brackets")
    return tags


def inputs_digest(title: str, description: str, tags: list[str], category: str, thumbnail: Path | None, playlist: str) -> str:
    """A fingerprint of everything the apply steps send. A step receipt is only valid for the inputs it was made with."""
    try:
        picture = hashlib.sha256(thumbnail.read_bytes()).hexdigest() if thumbnail else None
    except OSError:
        raise PlanError(f"the thumbnail file {thumbnail.name if thumbnail else ''} can't be read") from None
    body = {"title": title, "description": description, "tags": tags, "category": category, "thumbnail": picture, "playlist": playlist}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def build_plan(record: dict, video_id: str, cfg_settings: Settings) -> Plan:
    """The record's text checked against what YouTube accepts, before any API call (and any quota) is spent."""
    slop = record.get("slopScore")
    if isinstance(slop, bool) or not isinstance(slop, (int, float)) or slop > MAX_SLOP_SCORE:
        raise PlanError(f"the record's humanizer score must be {MAX_SLOP_SCORE} or lower before it goes on YouTube "
                        f"(it is {slop if isinstance(slop, (int, float)) and not isinstance(slop, bool) else 'missing'})")
    title = " ".join(str(record.get("title") or "").split())
    description = str(record.get("description") or record.get("content") or "").replace("\r\n", "\n").strip()
    if not title or len(title) > TITLE_MAX_CHARS:
        raise PlanError(f"the title must be 1 to {TITLE_MAX_CHARS} characters")
    if not description or len(description.encode("utf-8")) > DESCRIPTION_MAX_BYTES:
        raise PlanError(f"the description must be present and at most {DESCRIPTION_MAX_BYTES} bytes")
    if any(mark in title + description for mark in "<>"):
        raise PlanError("YouTube doesn't allow angle brackets in a title or description")
    fields = notes_fields(record.get("notes"))
    category = fields.get("category") or cfg_settings.category_id
    if not category.isdigit():
        raise PlanError("the record's category must be a number")
    thumbnail = contained_thumbnail(fields["thumbnail"], cfg_settings.thumbnail_root) if fields.get("thumbnail") else None
    tags = tags_from(fields.get("tags", ""))
    return Plan(video_id, str(record.get("id") or ""), record_hash(record), title, description, tags, category, thumbnail,
                cfg_settings.playlist_id, inputs_digest(title, description, tags, category, thumbnail, cfg_settings.playlist_id))


def read_queue(cfg: dict) -> list:
    """The review queue's posts."""
    try:
        return shorts_queue.read_posts(cfg)
    except shorts_queue.QueueError:
        raise QueueError("the review queue couldn't be read") from None


# ---------------------------------------------------------------------------
# Ledger (<dataDir>/replays.json, one entry per replay videoId)
# ---------------------------------------------------------------------------

def ledger_path(cfg: dict) -> Path:
    return state.data_dir(cfg) / LEDGER_NAME


def read_ledger(cfg: dict) -> dict:
    path = ledger_path(cfg)
    empty = {"version": 1, "replays": {}, "auth": {}, "reported": {}}
    if not path.exists():
        return empty
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise state.LedgerError(f"{path} is unreadable ({type(error).__name__})") from None
    if not isinstance(data, dict) or not isinstance(data.get("replays"), dict):
        raise state.LedgerError(f"{path} has an unexpected shape")
    return {**empty, **data}


@contextlib.contextmanager
def locked_ledger(cfg: dict, blocking: bool = False) -> Iterator[tuple[dict, Callable[[], None]] | None]:
    """Hold replay.lock while a run works, yielding (ledger, save); None when another run holds it."""
    with state.flock(state.data_dir(cfg) / LOCK_NAME, blocking=blocking) as acquired:
        if not acquired:
            yield None
            return
        data = read_ledger(cfg)
        yield data, lambda: state.write_json_atomic(ledger_path(cfg), data)


def token_hash(creds: yt.Credentials) -> str:
    return hashlib.sha256(creds.refresh_token.encode("utf-8")).hexdigest()[:16]


def next_quota_reset(at: datetime) -> datetime:
    local = at.astimezone(QUOTA_RESET_ZONE)
    midnight = (local + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc) + QUOTA_RESET_GRACE


def due(entry: dict | None, plan_hash: str, at: datetime) -> bool:
    """Should this replay be tried now? Done never; stuck (blocked or out of tries) only after its record changed."""
    if entry is None:
        return True
    if entry.get("state") == "done":
        return False
    if entry.get("state") in ("blocked", "failed"):
        return entry.get("blockedOnHash") != plan_hash
    next_try = state.parse_iso(entry.get("nextAttemptAt"))
    return next_try is None or next_try <= at


# ---------------------------------------------------------------------------
# Apply one replay
# ---------------------------------------------------------------------------

def normal(text: object) -> str:
    return str(text or "").replace("\r\n", "\n").strip()


def expected_snippet(plan: Plan, current: dict) -> dict:
    """The full snippet to send: videos.update deletes every mutable field it isn't given."""
    snippet: dict = {"title": plan.title, "description": plan.description, "categoryId": plan.category_id}
    tags = plan.tags or [t for t in current.get("tags") or [] if isinstance(t, str)]
    if tags:
        snippet["tags"] = tags
    if isinstance(current.get("defaultLanguage"), str):
        snippet["defaultLanguage"] = current["defaultLanguage"]
    return snippet


def short(value: object) -> str:
    text = normal(value)
    return text if len(text) <= 60 else text[:59] + "…"


def snippet_of(item: dict | None) -> dict:
    snippet = item.get("snippet") if isinstance(item, dict) else None
    return snippet if isinstance(snippet, dict) else {}


def check_readback(plan: Plan, want: dict, client: yt.Client, sleep: Callable[[float], None]) -> list[str]:
    """Differences between what was approved and what YouTube now shows; empty when every field matches."""
    problems: list[str] = []
    for attempt in range(READBACK_TRIES):
        if attempt:
            sleep(READBACK_WAIT_S)
        got = snippet_of(client.video(plan.video_id))
        problems = []
        for field in ("title", "description", "categoryId"):
            if normal(got.get(field)) != normal(want.get(field)):
                problems.append(f"the {field} on YouTube is \"{short(got.get(field))}\" instead of \"{short(want.get(field))}\"")
        if [normal(t) for t in got.get("tags") or []] != [normal(t) for t in want.get("tags") or []]:
            problems.append("the tags on YouTube differ from the approved tags")
        if plan.thumbnail and not got.get("thumbnails"):
            problems.append("YouTube shows no thumbnail for the video")
        if plan.playlist_id and not client.in_playlist(plan.playlist_id, plan.video_id):
            problems.append("the video isn't in the playlist")
        if not problems:
            return []
    return problems


def apply_plan(plan: Plan, client: yt.Client, entry: dict, save: Callable[[], None],
               sleep: Callable[[float], None] = time.sleep) -> None:
    """Run the steps not yet done (saving each), then read back. Raises YouTubeError or ReadbackMismatch."""
    steps = entry.setdefault("steps", {})
    current = client.video(plan.video_id)
    if current is None:
        raise yt.YouTubeError(yt.REJECTED, "YouTube shows no video with this ID on the signed-in channel")
    want = expected_snippet(plan, snippet_of(current))
    if plan.thumbnail and steps.get("thumbnail") != "done":  # first: a missing phone verification fails before any text changes
        client.set_thumbnail(plan.video_id, plan.thumbnail)
        steps["thumbnail"] = "done"
        save()
    if steps.get("update") != "done":
        client.update_snippet(plan.video_id, want)
        steps["update"] = "done"
        save()
    if plan.playlist_id and steps.get("playlist") != "done":
        if not client.in_playlist(plan.playlist_id, plan.video_id):  # insert isn't idempotent: never add twice
            client.add_to_playlist(plan.playlist_id, plan.video_id)
        steps["playlist"] = "done"
        save()
    problems = check_readback(plan, want, client, sleep)
    if problems:
        steps.pop("update", None)  # the next try writes the text again; the thumbnail and playlist are kept
        if any("playlist" in p for p in problems):
            steps.pop("playlist", None)
        save()
        raise ReadbackMismatch("; ".join(problems))


def applied_text(plan: Plan, entry: dict) -> str:
    done = [STEP_PHRASES[s] for s in ("update", "thumbnail", "playlist") if entry.get("steps", {}).get(s) == "done"]
    parts = ", ".join(done[:-1]) + (" and " if len(done) > 1 else "") + done[-1] if done else "nothing"
    skipped = [STEP_PHRASES[s] for s, wanted in (("thumbnail", plan.thumbnail), ("playlist", plan.playlist_id)) if not wanted]
    note = f" (no {' or '.join(skipped)} was approved)" if skipped else ""
    return f'Replay "{plan.title}" is cleaned up on YouTube: {parts} set and checked{note}.'


def fail(entry: dict, ledger: dict, plan: Plan, error: Exception, creds: yt.Credentials, at: datetime,
         delays: list[int]) -> None:
    """Record why a replay stopped and when it is tried again.

    signin: wait until the saved token changes (a retry with the same token fails the same way);
    quota: after the next midnight Pacific; wait (thumbnail refused or rate limited): hours later;
    rejected (YouTube or the record is wrong): wait until the record changes; transient and readback
    mismatch: the usual backoff, then stuck until the record changes. Only transient and mismatch use up tries."""
    kind = error.kind if isinstance(error, yt.YouTubeError) else "mismatch"
    message = error.message if isinstance(error, yt.YouTubeError) else f"YouTube's copy doesn't match what was approved: {error}"
    entry.update(error=message[: state.MAX_REASON_CHARS], errorKind=kind, updatedAt=state.iso(at), nextAttemptAt=None)
    if kind in (yt.SIGNIN, yt.QUOTA, yt.WAIT):
        entry["attempts"] = max(int(entry.get("attempts") or 1) - 1, 0)  # not the replay's fault: no try used
        entry["state"] = "retry"
        if kind == yt.SIGNIN:
            ledger["auth"] = {"status": "blocked", "tokenHash": token_hash(creds), "message": message}
        elif kind == yt.QUOTA:
            entry["nextAttemptAt"] = state.iso(next_quota_reset(at))
        else:
            entry["nextAttemptAt"] = state.iso(at + timedelta(minutes=yt.THUMBNAIL_WAIT_MINUTES))
    elif kind == yt.REJECTED:
        entry.update(state="blocked", blockedOnHash=plan.record_hash)
    else:
        entry["error"] = message
        if state.record_failure(entry, message, at, delays):
            entry["blockedOnHash"] = plan.record_hash
        entry["errorKind"] = kind


def error_line(plan_title: str, entry: dict, cfg: dict) -> str:
    text = f'Replay clean-up for "{plan_title}" stopped: {entry["error"].rstrip(".")}.'
    due_at = state.parse_iso(entry.get("nextAttemptAt"))
    if entry.get("state") == "failed":
        return text + " It tried several times and gave up; change the record in Content and it starts again."
    if entry.get("state") == "blocked":
        return text + " Change the record in Content (or fix the cause on YouTube) and it starts again."
    if due_at:
        return text + f" Next try at {state.local_time_text(due_at, cfg)}."
    return text


def process(cfg: dict, cfg_settings: Settings, video_id: str, record: dict, client_for: Callable[[yt.Credentials], yt.Client],
            creds: yt.Credentials, ledger: dict, save: Callable[[], None], at: datetime, say: Say,
            sleep: Callable[[float], None] = time.sleep) -> None:
    """Bring one replay up to date: plan the record, apply what is missing, record the outcome, say it once."""
    try:
        plan = build_plan(record, video_id, cfg_settings)
    except PlanError as problem:
        entry = ledger["replays"].setdefault(video_id, {"state": "new", "attempts": 0, "steps": {}})
        entry.update(state="blocked", error=str(problem), errorKind="record", blockedOnHash=record_hash(record),
                     updatedAt=state.iso(at), nextAttemptAt=None)
        announce(entry, ledger, f"{video_id}:record:{entry['blockedOnHash']}",
                 f'Replay clean-up for "{short(record.get("title")) or video_id}" stopped: {problem}. '
                 "Change the record in Content and it starts again.", say)
        save()
        return
    entry = ledger["replays"].setdefault(video_id, {"state": "new", "attempts": 0, "steps": {}})
    if entry.get("planDigest") != plan.inputs_digest:  # the record (or thumbnail file, or playlist) changed since the saved steps:
        entry["steps"] = {}  # their receipts belong to the old inputs, so every step is redone from the start
        entry["planDigest"] = plan.inputs_digest
    entry.update(state="applying", recordId=plan.record_id, title=plan.title, updatedAt=state.iso(at),
                 attempts=int(entry.get("attempts") or 0) + 1, ready=True)
    entry.pop("blockedOnHash", None)
    save()
    try:
        apply_plan(plan, client_for(creds), entry, save, sleep)
    except (yt.YouTubeError, ReadbackMismatch) as error:
        fail(entry, ledger, plan, error, creds, at, cfg["retryDelaysMinutes"])
        cause = entry.get("blockedOnHash") or (entry.get("nextAttemptAt") or "")[:10] or token_hash(creds)  # one line per cause (and day)
        announce(entry, ledger, f"{video_id}:{entry['errorKind']}:{cause}", error_line(plan.title, entry, cfg), say)
        save()
        return
    entry.update(state="done", doneAt=state.iso(at), error=None, errorKind=None, nextAttemptAt=None)
    ledger["auth"] = {"status": "ok"}
    say(applied_text(plan, entry))
    save()


def announce(entry: dict, ledger: dict, key: str, line: str, say: Say) -> None:
    """Say a problem once per distinct cause (the key), never again every ten minutes."""
    if key not in ledger["reported"]:
        ledger["reported"][key] = entry.get("updatedAt")
        say(line)


# ---------------------------------------------------------------------------
# Watcher hook
# ---------------------------------------------------------------------------

def problem_text(ledger: dict) -> str | None:
    """What is stuck right now, in words for the status file's lastError (None when nothing is)."""
    creds = yt.read_credentials()
    auth = ledger.get("auth") or {}
    if auth.get("status") == "missing" and creds is None:
        return f"Replay clean-up: {auth['message']}"
    if auth.get("status") == "blocked" and creds is not None and auth.get("tokenHash") == token_hash(creds):
        return f"Replay clean-up: {auth['message']}"
    stuck = [e for e in ledger["replays"].values() if e.get("state") != "done" and e.get("error")]
    if not stuck:
        return None
    newest = max(stuck, key=lambda e: e.get("updatedAt") or "")
    more = f" (and {len(stuck) - 1} more)" if len(stuck) > 1 else ""
    return f'Replay clean-up for "{newest.get("title") or "a replay"}": {newest["error"].rstrip(".")}.{more}'


def candidates(listing: list[dict], ledger: dict) -> list[str]:
    """Broadcast IDs worth a look: finished or unknown (not live, not upcoming), not done, then retries off the listing."""
    found: list[str] = []
    for item in listing:
        video = item.get("id")
        if video and item.get("live_status") not in NOT_LIVE_STATUSES and (ledger["replays"].get(video) or {}).get("state") != "done":
            found.append(video)
    found.extend(v for v, e in ledger["replays"].items() if v not in found and e.get("state") not in ("done", "blocked", "failed"))
    return found


def run_step(cfg: dict, listing: list[dict], at: datetime, video_status: Callable[[str], dict], out: Say = print,
             client_for: Callable[[yt.Credentials], yt.Client] = yt.Client, read_posts: Callable[[dict], list] = read_queue,
             sleep: Callable[[float], None] = time.sleep) -> str | None:
    """The watcher's replay step. Returns the problem text for the status file (None when all is well).

    Never raises: a bug here must not stop the watcher's own job; it is logged and shown instead."""
    try:
        return _run_step(cfg, listing, at, video_status, out, client_for, read_posts, sleep)
    except Exception as exc:  # noqa: BLE001 - last line of defence for the watcher
        try:
            log = state.logs_dir(cfg) / ERROR_LOG
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"--- {state.iso(at)}\n{traceback.format_exc()}")
        except OSError as log_error:
            print(f"(could not write the replay error log: {type(log_error).__name__})", file=sys.stderr)
        return f"Replay clean-up failed unexpectedly ({type(exc).__name__}). Details are in <dataDir>/logs/{ERROR_LOG}."


def _run_step(cfg, listing, at, video_status, out, client_for, read_posts, sleep) -> str | None:
    try:
        cfg_settings = settings(cfg)
    except ReplayConfigError as problem:
        return f"Replay clean-up isn't set up right: {problem}."
    if not cfg_settings.enabled:
        return None
    with locked_ledger(cfg) as held:
        if held is None:
            return None  # another run (the CLI) is applying a replay right now
        ledger, save = held
        wanted = candidates(listing, ledger)
        if not wanted:
            return problem_text(ledger)
        try:
            records = approved_records(read_posts(cfg))
        except QueueError as problem:
            return f"Replay clean-up: {problem}."
        todo = [(v, records[v]) for v in wanted if v in records and due(ledger["replays"].get(v), record_hash(records[v]), at)]
        if not todo:
            return problem_text(ledger)
        creds = yt.read_credentials()
        if creds is None:
            ledger["auth"] = {"status": "missing", "message": "One Google sign-in is needed: YouTube isn't connected yet. "
                                                              "Run youtube_connect.py to sign in."}
            announce({"updatedAt": state.iso(at)}, ledger, "signin:none", f"Replay clean-up is waiting: {ledger['auth']['message']}", out)
            save()
            return problem_text(ledger)
        auth = ledger["auth"]
        if auth.get("status") == "blocked" and auth.get("tokenHash") == token_hash(creds):
            return problem_text(ledger)  # the same token failed before: wait for a new sign-in
        done_now = 0
        for video, record in todo:
            if done_now >= MAX_REPLAYS_PER_RUN:
                break
            if not (ledger["replays"].get(video) or {}).get("ready"):
                if video_status(video).get("live_status") != "was_live":
                    continue  # still live, or ended but the replay is processing, or the lookup failed: a later run
            process(cfg, cfg_settings, video, record, client_for, creds, ledger, save, at, out, sleep)
            done_now += 1
            if ledger["auth"].get("status") == "blocked":
                break  # a failed sign-in will fail for every replay
        if ledger["auth"].get("status") == "missing":
            ledger["auth"] = {}
        save()
        return problem_text(ledger)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Apply the approved title, description, thumbnail and playlist to one replay.",
        epilog="replayCleanup.enabled gates the watcher; a manual --video run applies regardless.")
    parser.add_argument("--video", required=True, help="the replay's YouTube video ID")
    parser.add_argument("--dry-run", action="store_true", help="check the approved record and show the plan; call nothing")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    if not state.YOUTUBE_ID.fullmatch(args.video):
        print("--video must be an 11-character YouTube video ID.")
        return 2
    try:
        cfg = state.load_config(args.config)
        cfg_settings = settings(cfg)
        records = approved_records(read_queue(cfg))
    except (state.ConfigError, ReplayConfigError, QueueError) as problem:
        print(f"Replay clean-up can't start: {problem}.")
        return 1
    record = records.get(args.video)
    if record is None:
        print(f"No approved replay record for {args.video} in the content queue "
              f"(platform {RECORD_PLATFORM}, postType {RECORD_POST_TYPE}, approved, notes line `videoId: {args.video}`).")
        return 1
    try:
        plan = build_plan(record, args.video, cfg_settings)
    except PlanError as problem:
        print(f"The approved record can't be applied: {problem}.")
        return 1
    print(f'Plan for {plan.video_id} (record {plan.record_id}): title "{plan.title}"; description {len(plan.description)} characters; '
          f"tags {', '.join(plan.tags) or 'none (current kept)'}; category {plan.category_id}; "
          f"thumbnail {plan.thumbnail or 'none'}; playlist {plan.playlist_id or 'none'}; about 150 quota units.")
    if args.dry_run:
        return 0
    if not cfg_settings.enabled:
        print(MANUAL_WHILE_OFF_LINE)
    creds = yt.read_credentials()
    if creds is None:
        print("One Google sign-in is needed: YouTube isn't connected yet. Run youtube_connect.py.")
        return 1
    lines: list[str] = []
    with locked_ledger(cfg, blocking=True) as held:
        if held is None:
            print("Another replay clean-up run holds the ledger; try again in a minute.")
            return 1
        ledger, save = held
        at = state.now()
        entry = ledger["replays"].get(args.video)
        if entry and entry.get("state") == "done":
            print(f"Already applied (done at {entry.get('doneAt')}); nothing changed.")
            return 0
        process(cfg, cfg_settings, args.video, record, yt.Client, creds, ledger, save, at, lines.append)
        finished = ledger["replays"][args.video]
    print("\n".join(lines) or finished.get("error") or "nothing to report")
    return 0 if finished.get("state") == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
