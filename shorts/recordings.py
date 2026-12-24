"""Stream recordings from the recording PC: the Shorts pipeline's source.

OBS saves each stream's recording on the creator's Windows PC. A read-only file share on that PC (rclone's
WebDAV server, bound to the PC's Tailscale or private LAN address, reachable only from this host; setup in
`shorts/windows/`) lets this host PULL a recording once it has stopped growing. Nothing is
pushed, so the upload the live stream needs is never taken by a sync.

This module owns, inside the configured data directory:
  recordings.json    one entry per recording (state, size, when it last changed, local copy, hash)
  recordings.lock    flock(2) lock around every read-modify-write of that file
  pull.lock          held by the one running copy job (kernel releases it if the job dies)
  recordings/        the local copy (`<name>.part` while copying, `<name>` once verified)

Entry states: watching -> (pulling -> pulled | retry | failed) -> clipping -> done. `watching` also
covers "ready to copy": a recording is ready once its size and modified time have not changed for
`quietSeconds` as seen by this host. `done` is never removed, so a recording that was clipped stays
skipped after its local copy is deleted. Observations are written by the watcher (watch.py, once a day) and by the
copy job itself (`pull` and `settle` look at the PC's folder before and while they wait). The watcher launches the
copy job; `pull_recording.py` copies one recording, verifies it and starts its clip job.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote, urlsplit
from xml.etree import ElementTree

sys.dont_write_bytecode = True
import stream_state as state  # noqa: E402  (sibling module; import after the bytecode switch)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SETTING_KEYS = {"baseUrl", "notBefore", "quietSeconds", "extensions", "minBytes", "localDir", "unreachableAlertHours",
                "requestTimeoutSeconds", "freeSpaceMarginBytes", "ffprobe"}
DEFAULT_QUIET_SECONDS = 900  # 15 min: see AGENTS.md "Recordings" for why
MIN_QUIET_SECONDS = 60
DEFAULT_EXTENSIONS = (".mp4", ".mkv")  # order is the preference when OBS left both of one recording
DEFAULT_MIN_BYTES = 1024 * 1024
DEFAULT_ALERT_HOURS = 20  # the PC sleeps about 10 h a night; the watcher runs once a day, so 20 h alerts on the 2nd missed daily run
DEFAULT_REQUEST_TIMEOUT = 60
DEFAULT_FREE_MARGIN = 5 * 1024 ** 3
TAILSCALE_NETWORK = ipaddress.ip_network("100.64.0.0/10")
# Where the recording share may live: this machine, a Tailscale address, or a private home/office network. A public
# address is refused, so a recording never travels over the open internet. Names: `localhost`, Tailscale's MagicDNS
# (*.ts.net) and a LAN's mDNS names (*.local); any other name is refused because it could point anywhere.
PRIVATE_SHARE_NETWORKS = (TAILSCALE_NETWORK, ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("172.16.0.0/12"),
                          ipaddress.ip_network("192.168.0.0/16"))
PRIVATE_SHARE_NAME = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:ts\.net|local)")
SHARE_PLACES = ("this machine, a Tailscale address (100.64.0.0/10 or a name ending in .ts.net) or a private home or "
                "office network address (10.x.x.x, 172.16.x.x to 172.31.x.x, 192.168.x.x or a name ending in .local)")
CHUNK = 1024 * 1024
FSYNC_EVERY = 64 * 1024 * 1024
RESUME_OVERLAP = 4 * 1024 * 1024  # a resumed copy re-fetches the last bytes of its partial file: the tail may not have reached the disk
SAMPLE_BYTES = 1024 * 1024  # head, middle and tail of the finished copy are compared with the PC's file
MAX_STALLS = 8  # dropped copies in a row that got no further
IDLE_CHECK_SECONDS = 60  # while copying or waiting for a recording to settle, how often the PC's folder is looked at again
SETTLE_MAX_SECONDS = 20 * 3600  # the longest one copy job waits for a recording to stop growing (its unit is limited to 24 h)
MAX_LISTING_BYTES = 8 * 1024 * 1024
MAX_NAME_CHARS = 200
FFPROBE_TIMEOUT_SECONDS = 600
RESETTABLE_STATES = ("watching", "retry", "failed")  # a changed file starts over; later states are never touched by a listing
DAV_NS = "{DAV:}"
PART_SUFFIX = ".part"
SIDECAR_SUFFIX = ".part.json"
ERROR_LOG = "pull-error.log"

OUTCOME_PULLED = "pulled"
OUTCOME_OFFLINE = "offline"  # the PC stopped answering: quiet, resumes later
OUTCOME_PAUSED = "paused"  # another recording started: quiet, resumes later
OUTCOME_CHANGED = "changed"  # the file on the PC changed while it was copied: starts over when quiet again
OUTCOME_GONE = "gone"
OUTCOME_FAILED = "failed"  # counted, backoff
OUTCOME_BUSY = "busy"
OUTCOME_NOT_READY = "not ready"


class Unreachable(Exception):
    """The PC (or the share on it) did not answer: asleep, offline, link dropped. Quiet and retried."""


class RemoteError(Exception):
    """The share answered, but not with something usable (an HTTP error, an unreadable listing)."""


class Gone(RemoteError):
    """The recording is no longer on the PC."""


class Changed(Exception):
    """The recording on the PC changed while it was being copied."""


class Paused(Exception):
    """Another recording started growing; copying waits for it (its upload is the stream's)."""


class LocalToolError(Exception):
    """A tool on this host (ffprobe) could not run. Not the PC's fault: a counted failure with the real message."""


class VerifyError(Exception):
    """A finished copy did not match the file on the PC or is not a readable video."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    base_url: str
    host: str
    port: int
    base_path: str
    not_before: datetime
    quiet_seconds: int
    extensions: tuple[str, ...]
    min_bytes: int
    local_dir: Path
    unreachable_alert: timedelta
    request_timeout: int
    free_margin: int
    ffprobe: Path


def share_host_allowed(host: str) -> bool:
    """True for a share host on this machine, on Tailscale or on a private LAN (SHARE_PLACES); False for anything else."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or PRIVATE_SHARE_NAME.fullmatch(host) is not None
    return address.is_loopback or any(address in network for network in PRIVATE_SHARE_NETWORKS
                                       if network.version == address.version)


def settings(cfg: dict) -> Settings:
    """Validated `recordings` block with a share. Raises state.ConfigError (the copy job stops on it)."""
    s = share_settings(cfg)
    if s is None:
        raise state.ConfigError("recordings.baseUrl is empty: the copy job collects recordings from another PC's share "
                                "(windows/SETUP-STEPS.md). Set it, or clip a file by hand with clip_job.py --source <file>")
    return s


def share_settings(cfg: dict) -> Settings | None:
    """Validated `recordings` block, or None when its `baseUrl` is empty: there is no recording share (the recordings
    are on this machine and clipped with `clip_job.py --source <file>`), and the watcher skips the share but keeps its
    other work. Raises state.ConfigError for anything else that is wrong."""
    raw = cfg.get("recordings")
    if not isinstance(raw, dict):
        raise state.ConfigError("recordings must be an object (its baseUrl is the recording PC's share, or empty for none)")
    unknown = sorted(set(raw) - SETTING_KEYS)
    if unknown:
        raise state.ConfigError(f"recordings has unknown key(s): {', '.join(unknown)}")
    base = raw.get("baseUrl")
    if base is None or (isinstance(base, str) and not base.strip()):
        return None
    if not isinstance(base, str):
        raise state.ConfigError("recordings.baseUrl must be http://<address>:<port>/, or empty when there is no share")
    parts = urlsplit(base)
    try:
        port = parts.port
    except ValueError:
        raise state.ConfigError("recordings.baseUrl must be http://<address>:<port>/") from None
    if parts.scheme != "http" or port is None or parts.username or parts.password or parts.query or parts.fragment:
        raise state.ConfigError("recordings.baseUrl must be http://<address>:<port>/ (no login, query or fragment)")
    if not share_host_allowed(parts.hostname or ""):
        raise state.ConfigError(f"recordings.baseUrl must point at {SHARE_PLACES}; public addresses are refused")
    not_before = state.parse_iso(raw.get("notBefore"))
    if not_before is None:
        raise state.ConfigError("recordings.notBefore must be an ISO time, for example 2026-12-12T00:00:00Z")
    quiet = raw.get("quietSeconds", DEFAULT_QUIET_SECONDS)
    if type(quiet) is not int or quiet < MIN_QUIET_SECONDS:
        raise state.ConfigError(f"recordings.quietSeconds must be a whole number of at least {MIN_QUIET_SECONDS}")
    extensions = raw.get("extensions", list(DEFAULT_EXTENSIONS))
    if (not isinstance(extensions, list) or not extensions or len(set(extensions)) != len(extensions)
            or any(not isinstance(e, str) or not re.fullmatch(r"\.[a-z0-9]{1,8}", e) for e in extensions)):
        raise state.ConfigError("recordings.extensions must be a list of lowercase extensions such as .mp4")
    for key, default in (("minBytes", DEFAULT_MIN_BYTES), ("unreachableAlertHours", DEFAULT_ALERT_HOURS),
                         ("requestTimeoutSeconds", DEFAULT_REQUEST_TIMEOUT), ("freeSpaceMarginBytes", DEFAULT_FREE_MARGIN)):
        value = raw.get(key, default)
        if type(value) is not int or value < (0 if key in ("minBytes", "freeSpaceMarginBytes") else 1):
            raise state.ConfigError(f"recordings.{key} must be a whole number")
    local = raw.get("localDir") or str(state.data_dir(cfg) / "recordings")
    local = state.expand_path(local) if isinstance(local, str) else local
    if not isinstance(local, str) or not os.path.isabs(local):
        raise state.ConfigError("recordings.localDir must be an absolute path (or start with ${SHORTS_HOME}, ${SHORTS_DIR} or ~)")
    ffprobe = raw.get("ffprobe") or str(state.ENGINE_BIN / "ffprobe")
    ffprobe = state.expand_path(ffprobe) if isinstance(ffprobe, str) else ffprobe
    if not isinstance(ffprobe, str) or not os.path.isabs(ffprobe):
        raise state.ConfigError("recordings.ffprobe must be an absolute path (or start with ${SHORTS_HOME}, ${SHORTS_DIR} or ~)")
    return Settings(
        base_url=base, host=str(parts.hostname), port=port, base_path="/" + (parts.path or "/").strip("/") + ("/" if parts.path.strip("/") else ""),
        not_before=not_before, quiet_seconds=quiet, extensions=tuple(extensions),
        min_bytes=raw.get("minBytes", DEFAULT_MIN_BYTES), local_dir=Path(local),
        unreachable_alert=timedelta(hours=raw.get("unreachableAlertHours", DEFAULT_ALERT_HOURS)),
        request_timeout=raw.get("requestTimeoutSeconds", DEFAULT_REQUEST_TIMEOUT),
        free_margin=raw.get("freeSpaceMarginBytes", DEFAULT_FREE_MARGIN), ffprobe=Path(ffprobe))


# ---------------------------------------------------------------------------
# The share on the PC (WebDAV: PROPFIND to list, ranged GET to copy)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Remote:
    name: str
    size: int
    mtime: datetime

    def identity(self) -> dict:
        return {"name": self.name, "size": self.size, "mtime": state.iso(self.mtime)}


PROPFIND_BODY = (b'<?xml version="1.0"?><d:propfind xmlns:d="DAV:"><d:prop><d:getcontentlength/><d:getlastmodified/>'
                 b"<d:resourcetype/></d:prop></d:propfind>")


def safe_name(name: str) -> bool:
    """A name the share lists that is safe to use as a local file name (no path, no dot files, no control characters)."""
    return (bool(name) and len(name) <= MAX_NAME_CHARS and not name.startswith(".") and name == name.strip()
            and not re.search(r"[\x00-\x1f\x7f/\\]", name) and name not in (".", ".."))


def recording_key(name: str) -> str:
    """One recording = one name without its extension (case-insensitive, as Windows is), so an .mkv that OBS
    remuxed to .mp4 later is still the same recording."""
    return Path(name).stem.casefold()


def describe_network_error(exc: BaseException) -> str:
    if isinstance(exc, ConnectionRefusedError):
        return "the recording share isn't answering (connection refused)"
    if isinstance(exc, (socket.timeout, TimeoutError)):
        return "the PC didn't answer in time"
    if isinstance(exc, socket.gaierror):
        return "the PC's address couldn't be found"
    if isinstance(exc, (ConnectionError, http.client.HTTPException)):
        return f"the connection to the PC dropped ({type(exc).__name__})"
    return f"the PC couldn't be reached ({type(exc).__name__}: {getattr(exc, 'strerror', None) or exc})"[:200]


def _open(s: Settings, method: str, path: str, headers: dict | None = None, body: bytes | None = None):
    conn = http.client.HTTPConnection(s.host, s.port, timeout=s.request_timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()
    except (OSError, http.client.HTTPException) as exc:
        conn.close()
        raise Unreachable(describe_network_error(exc)) from None


def _file_path(s: Settings, name: str) -> str:
    return s.base_path + quote(name)


def parse_listing(body: bytes) -> list[Remote]:
    """Files in a WebDAV multistatus answer (folders and anything without a size and a date are skipped)."""
    if b"<!DOCTYPE" in body or b"<!ENTITY" in body:
        raise RemoteError("the recording share sent an unsafe listing")
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError:
        raise RemoteError("the recording share sent an unreadable listing") from None
    found = []
    for response in root.iter(f"{DAV_NS}response"):
        href = response.findtext(f"{DAV_NS}href") or ""
        name = unquote(urlsplit(href).path).rstrip("/").rsplit("/", 1)[-1]
        for propstat in response.findall(f"{DAV_NS}propstat"):
            if " 200 " not in f" {propstat.findtext(f'{DAV_NS}status') or ''} ":
                continue
            prop = propstat.find(f"{DAV_NS}prop")
            if prop is None or prop.find(f"{DAV_NS}resourcetype/{DAV_NS}collection") is not None:
                continue
            length, modified = prop.findtext(f"{DAV_NS}getcontentlength"), prop.findtext(f"{DAV_NS}getlastmodified")
            if not (length and length.strip().isdigit() and modified):
                continue
            try:
                when = parsedate_to_datetime(modified)
            except (TypeError, ValueError):
                continue
            if when.tzinfo is None or not safe_name(name):
                continue
            found.append(Remote(name=name, size=int(length), mtime=when.astimezone(state.UTC).replace(microsecond=0)))
    return found


def list_remote(s: Settings) -> list[Remote]:
    conn, resp = _open(s, "PROPFIND", s.base_path, {"Depth": "1", "Content-Type": "text/xml"}, PROPFIND_BODY)
    try:
        if resp.status != 207:
            raise RemoteError(f"the recording share answered {resp.status} to the folder listing")
        body = resp.read(MAX_LISTING_BYTES + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise Unreachable(describe_network_error(exc)) from None
    finally:
        conn.close()
    if len(body) > MAX_LISTING_BYTES:
        raise RemoteError("the recording share's listing is too large")
    return parse_listing(body)


def select(remotes: list[Remote], s: Settings) -> dict[str, Remote]:
    """The recordings worth tracking: wanted extension, safe name, modified since `notBefore`; one per recording
    (an .mp4 beats an .mkv of the same name)."""
    chosen: dict[str, Remote] = {}
    for item in remotes:
        extension = Path(item.name).suffix.lower()
        if extension not in s.extensions or item.mtime < s.not_before or not safe_name(item.name):
            continue
        key = recording_key(item.name)
        best = chosen.get(key)
        if best is None or s.extensions.index(extension) < s.extensions.index(Path(best.name).suffix.lower()):
            chosen[key] = item
    return chosen


# ---------------------------------------------------------------------------
# Ledger (<dataDir>/recordings.json)
# ---------------------------------------------------------------------------

def ledger_path(cfg: dict) -> Path:
    return state.data_dir(cfg) / "recordings.json"


def pull_lock_path(cfg: dict) -> Path:
    return state.data_dir(cfg) / "pull.lock"


def pull_is_running(cfg: dict) -> bool:
    with state.flock(pull_lock_path(cfg), blocking=False) as acquired:
        return not acquired


def read_ledger(cfg: dict) -> dict:
    path = ledger_path(cfg)
    if not path.exists():
        return {"version": 1, "files": {}, "watch": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise state.LedgerError(f"{path} is unreadable ({type(error).__name__})") from None
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise state.LedgerError(f"{path} has an unexpected shape")
    data.setdefault("watch", {})
    return data


@contextlib.contextmanager
def update(cfg: dict):
    """Read-modify-write recordings.json under recordings.lock. Nothing is written if the block raises."""
    with state.flock(state.data_dir(cfg) / "recordings.lock"):
        data = read_ledger(cfg)
        yield data
        state.write_json_atomic(ledger_path(cfg), data)


def new_entry(remote: Remote, at: datetime) -> dict:
    stamp = state.iso(at)
    return {**remote.identity(), "state": "watching", "firstSeenAt": stamp, "stableSince": stamp, "lastSeenAt": stamp,
            "attempts": 0, "error": None, "nextAttemptAt": None, "reported": False}


def observe(ledger: dict, selected: dict[str, Remote], at: datetime) -> list[str]:
    """Record one successful listing. Returns the names of recordings that vanished from the PC before they were
    copied (their partial copies go too). A changed file restarts its quiet period."""
    files, vanished = ledger["files"], []
    for key, remote in selected.items():
        entry = files.get(key)
        if entry is None:
            files[key] = new_entry(remote, at)
            continue
        entry["lastSeenAt"] = state.iso(at)
        if entry["state"] in RESETTABLE_STATES and any(entry.get(k) != v for k, v in remote.identity().items()):
            entry.update(remote.identity(), state="watching", stableSince=state.iso(at), attempts=0, error=None,
                         nextAttemptAt=None, reported=False)
    for key in [k for k, e in files.items() if k not in selected and e["state"] in RESETTABLE_STATES]:
        vanished.append(files.pop(key)["name"])
    return vanished


def is_quiet(entry: dict, at: datetime, s: Settings) -> bool:
    since = state.parse_iso(entry.get("stableSince"))
    return since is not None and at - since >= timedelta(seconds=s.quiet_seconds)


def growing(ledger: dict, at: datetime, s: Settings) -> list[str]:
    """Recordings still being written (changed less than `quietSeconds` ago as far as we have seen), including
    ones too small to copy: while one exists, nothing is copied, because its upload is the live stream's."""
    return [entry["name"] for entry in ledger["files"].values()
            if entry["state"] in ("watching", "retry") and not is_quiet(entry, at, s)]


def next_pull(ledger: dict, at: datetime, s: Settings) -> str | None:
    """Dry-run helper (watch.py --dry-run, via `describe`): the recording the copy job would copy right now, newest
    first, only when it has been unchanged for `quietSeconds`, nothing else is being written, one copy at a time,
    none while a verified copy still waits for its clip job. It lets the dry run say "copies at once", not "waits"."""
    files = ledger["files"]
    if any(e["state"] in ("pulling", "pulled") for e in files.values()) or growing(ledger, at, s):
        return None
    ready = [(entry["mtime"], key) for key, entry in files.items()
             if entry["size"] >= s.min_bytes and is_quiet(entry, at, s)
             and (entry["state"] == "watching" or (entry["state"] == "retry" and state.retry_due(entry, at)))]
    return max(ready)[1] if ready else None


def next_candidate(ledger: dict, at: datetime, s: Settings) -> str | None:
    """The recording the copy job should be started for: the NEWEST one not copied yet (the creator's rule is "find
    the most recent recording"), quiet yet or not. One recording per daily run; an older uncopied one is picked on
    a day with nothing newer. With one watcher run a day there is no later run to start it, so the copy job itself
    waits until the recording has stopped growing (`settle`). Same exclusions as `next_pull`: one copy at a time,
    none while a verified copy awaits its clip job."""
    files = ledger["files"]
    if any(e["state"] in ("pulling", "pulled") for e in files.values()):
        return None
    waiting = [(entry["mtime"], key) for key, entry in files.items()
               if entry["size"] >= s.min_bytes
               and (entry["state"] == "watching" or (entry["state"] == "retry" and state.retry_due(entry, at)))]
    return max(waiting)[1] if waiting else None


def next_clip(ledger: dict) -> str | None:
    pulled = [(entry.get("pulledAt") or "", key) for key, entry in ledger["files"].items() if entry["state"] == "pulled"]
    return min(pulled)[1] if pulled else None


def local_path(s: Settings, name: str) -> Path:
    return s.local_dir / name


def minutes_text(seconds: float) -> str:
    return f"{int(seconds // 60)} min"


def describe(ledger: dict, at: datetime, s: Settings, copy_running: bool = False) -> tuple[list[str], str | None, str | None]:
    """What a run would do with this ledger (already updated by `observe`): one line per recording, then the key it
    would copy and the key it would start a clip job for. `copy_running` (a copy job holds pull.lock, perhaps still
    waiting for a recording to settle) means no new copy job is started. Pure: the dry run prints it, nothing is written."""
    pull_key = None if copy_running else next_candidate(ledger, at, s)
    clip_key, now_key = next_clip(ledger), next_pull(ledger, at, s)
    busy = [e["name"] for e in ledger["files"].values() if e["state"] in ("pulling", "pulled")]
    lines = []
    for key, entry in sorted(ledger["files"].items(), key=lambda item: item[1]["mtime"]):
        size = f"{entry['size'] / 1024 ** 2:.0f} MiB"
        stable = state.parse_iso(entry.get("stableSince"))
        age = minutes_text((at - stable).total_seconds()) if stable else "?"
        st = entry["state"]
        if st == "done":
            verdict = f"skip: already clipped ({entry.get('result') or 'finished'}); never copied again"
        elif st == "clipping":
            verdict = "skip: its clip job was started"
        elif st == "pulled":
            verdict = "START CLIP JOB: the copy is verified" if key == clip_key else "waits for the clip job"
        elif st == "pulling":
            verdict = "copying now"
        elif st == "failed":
            verdict = f"skip: copying failed for good ({entry.get('error')})"
        elif entry["size"] < s.min_bytes:
            verdict = f"skip: under {s.min_bytes} bytes"
        elif copy_running and st in ("watching", "retry"):
            verdict = "wait: a copy job is already running (it may be waiting for a recording to settle)"
        elif key == pull_key and key == now_key:
            verdict = "START COPY JOB: unchanged for " + age
        elif key == pull_key:
            verdict = (f"START COPY JOB: it waits until the recording has been unchanged for {minutes_text(s.quiet_seconds)} "
                       f"(now {age}) and nothing else is being written, then copies")
        elif st == "retry" and not state.retry_due(entry, at):
            verdict = f"wait: retry at {entry.get('nextAttemptAt')} ({entry.get('error')})"
        elif busy:
            verdict = f"wait: {busy[0]} is still being copied or clipped"
        else:
            verdict = "later: one copy at a time"
        lines.append(f'  {entry["name"]}  ({size})  {verdict}')
    return lines, pull_key, clip_key


def remove_local(s: Settings, name: str) -> None:
    final = local_path(s, name)
    for path in (final, final.with_name(final.name + PART_SUFFIX), final.with_name(final.name + SIDECAR_SUFFIX)):
        with contextlib.suppress(FileNotFoundError):
            path.unlink()


def fail_entry(entry: dict, reason: str, at: datetime, delays_minutes: list[int]) -> bool:
    """A counted failure (the share answered wrongly, the copy did not verify, no disk space): backoff, then
    terminal. Returns True when terminal. Losing the connection is never counted."""
    entry["attempts"] = int(entry.get("attempts") or 0) + 1
    return state.record_failure(entry, reason, at, delays_minutes)


def report_line(entry: dict) -> str:
    tries = int(entry.get("attempts") or 0)
    return (f'Couldn\'t copy the stream recording "{entry["name"]}" from the recording PC after {tries} '
            f'{"try" if tries == 1 else "tries"}: {entry.get("error")}.')


def collect_reports(ledger: dict) -> list[str]:
    lines = []
    for entry in ledger["files"].values():
        if entry["state"] == "failed" and not entry.get("reported"):
            lines.append(report_line(entry))
            entry["reported"] = True
    return lines


def reset_dead_pulls(ledger: dict) -> int:
    """Entries marked `pulling` while no copy job holds pull.lock: the job died. Not a failure: it resumes."""
    dead = [e for e in ledger["files"].values() if e["state"] == "pulling"]
    for entry in dead:
        entry["state"] = "watching"
    return len(dead)


def finish_clipped(ledger: dict, streams: dict, s: Settings, at: datetime) -> list[str]:
    """`clipping` entries whose clip job reached a terminal state become `done` (never copied again). The local
    copy is deleted once its shorts were queued or the source was skipped; after a terminal failure it stays
    for a manual `clip_job.py --source`. Returns the deleted names."""
    removed = []
    for entry in ledger["files"].values():
        if entry["state"] != "clipping":
            continue
        result = (streams.get(entry.get("sourceId") or "") or {}).get("state")
        if result not in state.TERMINAL_STATES:
            continue
        entry.update(state="done", result=result, doneAt=state.iso(at))
        if result in ("queued", "skipped"):
            remove_local(s, entry["name"])
            removed.append(entry["name"])
    return removed


def unreachable(cfg: dict, at: datetime, reason: str, s: Settings) -> tuple[str | None, str | None]:
    """Remember when the PC stopped answering. Returns (line to print now, text for the status file): the line
    comes once, after `unreachableAlertHours` of continuous outage; the status text shows from then until it works again."""
    with update(cfg) as ledger:
        watch = ledger.setdefault("watch", {})
        since = state.parse_iso(watch.get("unreachableSince"))
        if since is None:
            watch.update(unreachableSince=state.iso(at), reported=False)
            return None, None
        if not watch.get("reported") and at - since < s.unreachable_alert:
            return None, None
        first = not watch.get("reported")
        watch["reported"] = True
    text = (f"Can't reach the recording PC ({s.host}) to collect stream recordings since {state.local_time_text(since, cfg)}: "
            f"{reason}. Recordings are picked up once it is back on and awake.")
    return (text if first else None), text


def reachable(cfg: dict) -> str | None:
    """Clears an outage; one line if it had been reported."""
    if not (read_ledger(cfg).get("watch") or {}).get("unreachableSince"):
        return None
    with update(cfg) as ledger:
        reported = (ledger.get("watch") or {}).get("reported")
        ledger["watch"] = {}
    return "the recording PC is reachable again; stream recordings are being collected." if reported else None


# ---------------------------------------------------------------------------
# Copying
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_range(s: Settings, name: str, start: int, end: int) -> bytes:
    """Bytes start..end (inclusive) of the file on the PC, for the verification samples."""
    conn, resp = _open(s, "GET", _file_path(s, name), {"Range": f"bytes={start}-{end}"})
    try:
        if resp.status == 404:
            raise Gone("the recording is no longer on the PC")
        if resp.status != 206:
            raise RemoteError(f"the recording share answered {resp.status} to a sample read")
        data = resp.read(end - start + 1)
    except (OSError, http.client.HTTPException) as exc:
        raise Unreachable(describe_network_error(exc)) from None
    finally:
        conn.close()
    if len(data) != end - start + 1:
        raise Unreachable("the connection to the PC dropped during a sample read")
    return data


def sample_spans(size: int) -> list[tuple[int, int]]:
    """Head, middle and tail spans compared during verification (fewer, overlapping nothing, for small files)."""
    if size <= 3 * SAMPLE_BYTES:
        return [(0, size - 1)] if size else []
    middle = size // 2 - SAMPLE_BYTES // 2
    return [(0, SAMPLE_BYTES - 1), (middle, middle + SAMPLE_BYTES - 1), (size - SAMPLE_BYTES, size - 1)]


def probe_video(s: Settings, path: Path) -> None:
    """ffprobe must read a duration and a video stream; a truncated or non-video file is a VerifyError."""
    try:
        done = subprocess.run([str(s.ffprobe), "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                               "-of", "json", str(path)], env=state.child_env(), capture_output=True, text=True,
                              timeout=FFPROBE_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LocalToolError(f"the video check couldn't run ({type(exc).__name__}: {exc})"[:300]) from None
    if done.returncode != 0:
        raise VerifyError("the copy is not a readable video (ffprobe refused it)")
    try:
        info = json.loads(done.stdout or "{}")
        duration = float((info.get("format") or {}).get("duration") or 0)
    except (ValueError, TypeError):
        raise VerifyError("the copy is not a readable video (ffprobe's answer was unreadable)") from None
    if duration <= 0 or not any(st.get("codec_type") == "video" for st in info.get("streams") or []):
        raise VerifyError("the copy is not a readable video (no duration or no picture)")


def verify_copy(s: Settings, remote: Remote, copy: Path, relist: Callable[[], list[Remote]]) -> str:
    """The checks a finished copy passes before anything may clip it. Returns its SHA-256.

    1. same size as the file on the PC;  2. the file on the PC is still the same one (size and modified time);
    3. head, middle and tail bytes equal the PC's (fresh ranged reads);  4. ffprobe reads a duration and a
    picture. The PC offers no checksum, so this is not a full-file hash comparison."""
    size = copy.stat().st_size
    if size != remote.size:
        raise VerifyError(f"the copy is {size} bytes but the file on the PC is {remote.size}")
    now_remote = next((r for r in relist() if r.name == remote.name), None)
    if now_remote is None:
        raise Gone("the recording is no longer on the PC")
    if now_remote.identity() != remote.identity():
        raise Changed("the recording changed on the PC while it was copied")
    with open(copy, "rb") as handle:
        for start, end in sample_spans(size):
            handle.seek(start)
            if handle.read(end - start + 1) != fetch_range(s, remote.name, start, end):
                raise VerifyError(f"the copy doesn't match the file on the PC near byte {start}")
    probe_video(s, copy)
    return sha256_file(copy)


def read_sidecar(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def kept_part_bytes(s: Settings, remote: Remote) -> int:
    """Bytes of this exact file already on the disk as a partial copy (its sidecar matches), at most its size."""
    final = local_path(s, remote.name)
    part, side = final.with_name(final.name + PART_SUFFIX), final.with_name(final.name + SIDECAR_SUFFIX)
    if not part.is_file() or read_sidecar(side) != remote.identity():
        return 0
    return min(part.stat().st_size, remote.size)


def prepare_part(s: Settings, remote: Remote) -> tuple[Path, int]:
    """The partial file to continue and the byte to continue from. A partial copy of a file that has since
    changed is thrown away. A resumed copy steps back RESUME_OVERLAP bytes (the last write may not have reached the disk)."""
    final = local_path(s, remote.name)
    part, side = final.with_name(final.name + PART_SUFFIX), final.with_name(final.name + SIDECAR_SUFFIX)
    s.local_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if part.exists() and read_sidecar(side) != remote.identity():
        part.unlink()
    if not part.exists():
        state.write_json_atomic(side, remote.identity())
        part.touch(mode=0o600)
    size = part.stat().st_size
    offset = 0 if size > remote.size else max(0, size - RESUME_OVERLAP)
    return part, offset  # copy_remote truncates to `offset` only once the share has answered: a failed connect loses nothing


def copy_remote(s: Settings, remote: Remote, part: Path, offset: int, check: Callable[[], None],
                idle_check_seconds: float, clock: Callable[[], float]) -> None:
    """Append the file's bytes from `offset` to `part`. Returns when the connection ends (the caller compares the
    size). `check` runs every `idle_check_seconds` and may raise Changed or Paused."""
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    conn, resp = _open(s, "GET", _file_path(s, remote.name), headers)
    try:
        if resp.status == 404:
            raise Gone("the recording is no longer on the PC")
        if resp.status == 416:
            raise Changed("the PC no longer has the bytes we asked for")
        if offset and resp.status == 200:  # the share ignored the range: start from the top
            offset = 0
        elif offset and resp.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.getheader("Content-Range") or "")
            if not match or int(match.group(1)) != offset:
                raise RemoteError("the recording share answered a range read with the wrong range")
            if int(match.group(3)) != remote.size:
                raise Changed("the recording changed on the PC while it was copied")
        elif resp.status not in (200, 206):
            raise RemoteError(f"the recording share answered {resp.status} to the copy")
        last_check, since_sync = clock(), 0
        with open(part, "r+b") as handle:
            handle.seek(offset)
            handle.truncate(offset)
            try:
                while True:
                    try:
                        block = resp.read(CHUNK)
                    except (OSError, http.client.HTTPException) as exc:
                        raise Unreachable(describe_network_error(exc)) from None
                    if not block:
                        return
                    handle.write(block)
                    since_sync += len(block)
                    if since_sync >= FSYNC_EVERY:
                        handle.flush()
                        os.fsync(handle.fileno())
                        since_sync = 0
                    if clock() - last_check >= idle_check_seconds:
                        last_check = clock()
                        handle.flush()
                        check()
            finally:
                handle.flush()
                os.fsync(handle.fileno())
    finally:
        conn.close()


def pull(cfg: dict, key: str, at: datetime | None = None, idle_check_seconds: float = IDLE_CHECK_SECONDS,
         clock: Callable[[], float] | None = None, sleep: Callable[[float], None] | None = None,
         max_wait: float | None = None) -> str:
    """Copy one recording from the PC, verify it, and mark it `pulled`. Returns an OUTCOME_* string.

    Under pull.lock it first lists the PC's folder afresh and records what it sees, so a recording that is new or
    changed since the ledger was last written (a stream started while this job slept) is never taken for quiet:
    it is waited for first (`settle`, at most `max_wait` seconds, default SETTLE_MAX_SECONDS) before a byte is
    fetched. The same wait applies to a recording that has not been quiet for `quietSeconds` yet, or while another
    one is still being written: the watcher runs once a day, so this job, not a later watcher run, sees it settle.
    Quiet outcomes (offline, paused, changed) change no counters and print nothing; `pull_recording.pull_until_done`
    asks again. A wrong answer from the share, a copy that doesn't verify and a full disk are counted failures with
    the normal backoff; the watcher prints the one report when one becomes terminal."""
    s = settings(cfg)
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    started = at or state.now()
    state.data_dir(cfg).mkdir(parents=True, exist_ok=True)
    with state.flock(pull_lock_path(cfg), blocking=False) as acquired:
        if not acquired:
            return OUTCOME_BUSY
        try:
            remotes = list_remote(s)
        except (Unreachable, RemoteError):
            return OUTCOME_OFFLINE  # the PC is away: nothing is fetched or counted; the caller waits for it
        with update(cfg) as ledger:
            vanished = observe(ledger, select(remotes, s), started)
            entry = ledger["files"].get(key)
            if entry is not None and entry["state"] not in ("watching", "retry"):
                return OUTCOME_NOT_READY
            wait = entry is not None and not (is_quiet(entry, started, s) and not growing(ledger, started, s))
        for name in vanished:
            remove_local(s, name)
        if entry is None:
            return OUTCOME_GONE if key in {recording_key(name) for name in vanished} else OUTCOME_NOT_READY
        if wait:
            settled = settle(cfg, s, key, started, idle_check_seconds, clock, sleep,
                             SETTLE_MAX_SECONDS if max_wait is None else max_wait)
            if settled is not None:
                return settled
        with update(cfg) as ledger:
            entry = ledger["files"].get(key)
            if entry is None or entry["state"] not in ("watching", "retry"):
                return OUTCOME_NOT_READY
            entry.update(state="pulling", startedAt=state.iso(at or state.now()))
            remote = Remote(entry["name"], entry["size"], state.parse_iso(entry["mtime"]))
        outcome, detail, sha = _pull_locked(cfg, s, key, remote, idle_check_seconds, clock)
        with update(cfg) as ledger:
            entry = ledger["files"].get(key)
            if entry is None:
                return outcome
            now = at or state.now()
            if outcome == OUTCOME_PULLED:
                entry.update(state="pulled", pulledAt=state.iso(now), localPath=str(local_path(s, remote.name)), sha256=sha,
                             bytes=remote.size, error=None, nextAttemptAt=None)
            elif outcome in (OUTCOME_OFFLINE, OUTCOME_PAUSED):
                entry["state"] = "watching"
                if outcome == OUTCOME_OFFLINE and note_stall(entry, s):
                    fail_entry(entry, "the copy keeps dropping without getting any further", now, cfg["retryDelaysMinutes"])
            elif outcome == OUTCOME_CHANGED:
                entry.update(detail if isinstance(detail, dict) else {}, state="watching", stableSince=state.iso(now),
                             attempts=0, error=None, stalls=0, partBytes=0)
            elif outcome == OUTCOME_GONE:
                del ledger["files"][key]
            elif outcome == OUTCOME_FAILED:  # the watcher prints the one terminal report (this job's output goes to the journal)
                fail_entry(entry, str(detail), now, cfg["retryDelaysMinutes"])
        return outcome


def settle(cfg: dict, s: Settings, key: str, started: datetime, poll_seconds: float, clock: Callable[[], float],
           sleep: Callable[[float], None], max_wait: float = SETTLE_MAX_SECONDS) -> str | None:
    """Wait, looking at the PC's folder every `poll_seconds`, until this recording has been unchanged for
    `quietSeconds` and no other recording is being written. Returns None when it is ready to copy, otherwise a
    quiet OUTCOME_* (the PC stayed away, the recording vanished, or it kept growing past `max_wait` seconds).

    A sleeping PC is waited out here, not given up on: a recording whose stream ended just before the PC slept is
    copied when it wakes, instead of a day later. Time is the job's own clock; the PC's clock is never compared."""
    began = clock()
    while True:
        now = started + timedelta(seconds=clock() - began)
        try:
            remotes = list_remote(s)
        except (Unreachable, RemoteError):
            remotes = None
        if remotes is not None:
            with update(cfg) as ledger:
                vanished = observe(ledger, select(remotes, s), now)
                entry = ledger["files"].get(key)
                ready = (entry is not None and entry["state"] in ("watching", "retry") and is_quiet(entry, now, s)
                         and not growing(ledger, now, s))
            for name in vanished:
                remove_local(s, name)
            if entry is None:
                return OUTCOME_GONE
            if ready:
                return None
        if clock() - began >= max_wait:
            return OUTCOME_OFFLINE if remotes is None else OUTCOME_PAUSED
        sleep(poll_seconds)


def wait_for_pc(s: Settings, poll_seconds: float, clock: Callable[[], float], sleep: Callable[[float], None],
                deadline: float) -> bool:
    """Wait (without counting anything) until the share answers a listing again. False when `deadline` (on `clock`) passes."""
    while True:
        try:
            list_remote(s)
            return True
        except (Unreachable, RemoteError):
            pass
        if clock() >= deadline:
            return False
        sleep(poll_seconds)


def note_stall(entry: dict, s: Settings) -> bool:
    """A dropped copy that got no further than the last one is a stall; MAX_STALLS in a row is a counted failure
    (a share that always cuts the connection at the same byte must not retry quietly for ever)."""
    part = local_path(s, entry["name"]).with_name(entry["name"] + PART_SUFFIX)
    size = part.stat().st_size if part.exists() else 0
    if size > int(entry.get("partBytes") or 0):
        entry.update(partBytes=size, stalls=0)
        return False
    entry["stalls"] = int(entry.get("stalls") or 0) + 1
    if entry["stalls"] < MAX_STALLS:
        return False
    entry["stalls"] = 0
    return True


def pull_crashed(cfg: dict, key: str, at: datetime) -> None:
    """An unexpected error inside a copy job: counted like any other failure, so a bug cannot retry quietly for ever."""
    with update(cfg) as ledger:
        entry = ledger["files"].get(key)
        if entry is not None and entry["state"] == "pulling":
            fail_entry(entry, "the copy job hit an unexpected error (details in <dataDir>/logs/pull-error.log)", at,
                       cfg["retryDelaysMinutes"])


def _pull_locked(cfg: dict, s: Settings, key: str, remote: Remote, idle_check_seconds: float,
                 clock: Callable[[], float]) -> tuple[str, str | dict | None, str | None]:
    """The copy itself, with pull.lock held. Returns (outcome, detail, sha256)."""
    part = local_path(s, remote.name).with_name(remote.name + PART_SUFFIX)
    try:
        snapshot = {r.name: r.identity() for r in list_remote(s)}
        now_remote = snapshot.get(remote.name)
        if now_remote is None:
            remove_local(s, remote.name)
            return OUTCOME_GONE, None, None
        if now_remote != remote.identity():
            remove_local(s, remote.name)
            return OUTCOME_CHANGED, now_remote, None
        s.local_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        free = shutil.disk_usage(s.local_dir).free
        needed = remote.size - kept_part_bytes(s, remote)  # a partial copy that will be resumed is already on the disk
        if free < needed + s.free_margin:
            return OUTCOME_FAILED, f"not enough free disk space for the recording ({remote.size // 1024 ** 2} MiB needed)", None

        def check() -> None:
            current = {r.name: r.identity() for r in list_remote(s)}
            if current.get(remote.name) != remote.identity():
                raise Changed("the recording changed on the PC while it was copied")
            if any(name != remote.name and recording_key(name) != key and ident != snapshot.get(name)
                   for name, ident in current.items() if Path(name).suffix.lower() in s.extensions):
                raise Paused("another recording started while this one was copying")

        part, offset = prepare_part(s, remote)
        if offset < remote.size:
            copy_remote(s, remote, part, offset, check, idle_check_seconds, clock)
        if part.stat().st_size < remote.size:
            return OUTCOME_OFFLINE, None, None  # the connection ended early: keep the partial file, resume later
        sha = verify_copy(s, remote, part, lambda: list_remote(s))
        os.replace(part, local_path(s, remote.name))
        local_path(s, remote.name).with_name(remote.name + SIDECAR_SUFFIX).unlink(missing_ok=True)
        return OUTCOME_PULLED, None, sha
    except Unreachable:
        return OUTCOME_OFFLINE, None, None
    except Paused:
        return OUTCOME_PAUSED, None, None
    except Gone:
        remove_local(s, remote.name)
        return OUTCOME_GONE, None, None
    except Changed:
        remove_local(s, remote.name)
        latest = next((r for r in _safe_list(s) if r.name == remote.name), None)
        return OUTCOME_CHANGED, latest.identity() if latest else None, None
    except VerifyError as exc:
        remove_local(s, remote.name)
        return OUTCOME_FAILED, str(exc), None
    except LocalToolError as exc:  # the copy itself is fine and stays: the retry only re-reads its tail and checks again
        return OUTCOME_FAILED, str(exc), None
    except RemoteError as exc:
        return OUTCOME_FAILED, str(exc), None
    except OSError as exc:
        return OUTCOME_FAILED, f"the local copy couldn't be written ({type(exc).__name__}: {exc.strerror or exc})"[:200], None


def _safe_list(s: Settings) -> list[Remote]:
    try:
        return list_remote(s)
    except (Unreachable, RemoteError):
        return []


def log_pull_error(cfg: dict, at: datetime) -> None:
    log = state.logs_dir(cfg) / ERROR_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"--- {state.iso(at)}\n{traceback.format_exc()}")
