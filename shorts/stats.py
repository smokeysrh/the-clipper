#!/usr/bin/env python3
"""First-week numbers for every posted Short.

No-agent step, run by hand or by cron once a day (the operator schedules it):

  stats.py [--config PATH]             save the snapshots that are due
  stats.py --summary [--config PATH]   print each saved Short's numbers next to the median of the last 10

For every Short the publisher posted (<dataDir>/publish-ledger.json, read only) it saves ONE snapshot per platform to
<dataDir>/stats.json, under stats.lock, and never changes it again:

  TikTok   read at day 7 after posting, through Zernio's metrics API (the numbers Zernio last synced; TikTok's are
           lifetime counts, so a snapshot read late says so in `late` and `ageDays`).
  YouTube  read at day 10 after posting, through our own Google sign-in and the YouTube Analytics API, over the 7 days
           first day .. first day + 6 (Pacific days, as YouTube keeps them), because YouTube finalizes about three days
           late. The window is fixed, so a late read gives the same numbers. A report with no numbers waits.

A Short already past its read day gets its snapshot on the first run, marked `late: true` when the run came more than
LATE_AFTER_DUE after the read day. "Stayed to watch" is Studio-only: every row keeps `stayedToWatch: null` for the operator to fill.

Output for cron delivery: nothing when nothing happened; one line when snapshots were saved; one line per problem
(Zernio rate limit, a Google sign-in that lacks the analytics permission, a ledger entry that can't be read). Those are
all "try again next run" and exit 0. Exit 1 only when the step itself could not do its job (publish ledger or stats file
unreadable, unexpected error). Nothing here posts anything or writes any file but stats.json, its lock and a log.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import traceback
import urllib.parse
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_state as state  # noqa: E402  (sibling module; import after the bytecode switch)
import youtube_api as yt  # noqa: E402
import zernio  # noqa: E402

STATS_NAME = "stats.json"
LOCK_NAME = "stats.lock"
PUBLISH_LEDGER_NAME = "publish-ledger.json"
ERROR_LOG = "stats-error.log"
PLATFORMS = ("youtube", "tiktok")  # the order output names them in
NAMES = {"youtube": "YouTube", "tiktok": "TikTok"}
WINDOW_DAYS = 6  # "first 7 days": the posting day and the 6 after it (Analytics counts both report dates)
READ_DAY = {"tiktok": 7, "youtube": 10}  # days after posting when the snapshot is read
LATE_AFTER_DUE = timedelta(hours=36)  # a daily run reads within 24 h of the read day; later means a run was missed
GIVE_UP_AFTER = timedelta(days=30)  # past the read day by this much and still no numbers: stop asking, say so once
SUMMARY_MEDIAN_OF = 10
MAX_TIKTOK_PAGES = 10
TITLE_SHOWN_CHARS = 50
PACIFIC = ZoneInfo("America/Los_Angeles")  # YouTube Analytics days are Pacific days

# The TikTok numbers saved, named as Zernio names them (averageWatchTime and totalWatchTime are milliseconds,
# completionRate is 0-1). The YouTube ones are yt.ANALYTICS_METRICS (averageViewDuration is seconds, averageViewPercentage a
# percentage that can pass 100 on a Short and is never clamped).
TIKTOK_METRICS = ("views", "likes", "comments", "shares", "saves", "follows", "averageWatchTime", "totalWatchTime",
                  "completionRate")
TIKTOK_ID = zernio.TIKTOK_VIDEO_ID  # one definition, shared with the publisher's comment step
SIGNIN_MISSING = ("One Google sign-in is needed: YouTube isn't signed in yet, so the YouTube numbers wait."
                  f"{yt.SIGNIN_TAIL}")
ZERNIO_KEY_MISSING = "There is no Zernio API key, so the TikTok numbers wait."


class StatsFailure(Exception):
    """The step could not do its own job; the message is the line cron delivers (exit 1)."""


class SetupProblem(Exception):
    """A platform can't be reached yet (no key, no sign-in). Plain English; the numbers wait for a later run."""


@dataclass(frozen=True)
class Short:
    id: str  # the review-queue record id, the key of the publish ledger
    platform: str
    post_id: str  # the platform's own id: a YouTube video id or a TikTok video id
    url: str
    title: str
    published: datetime  # the publish ledger's time; a TikTok row's own publishedAt replaces it once read


def due_at(published: datetime, platform: str) -> datetime:
    return published + timedelta(days=READ_DAY[platform])


# ---------------------------------------------------------------------------
# The publish ledger -> the Shorts that are posted
# ---------------------------------------------------------------------------

def post_id_from_url(platform: str, url: str) -> str | None:
    """The platform's own id from the post link Zernio gave back; None when the link isn't that platform's video link."""
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if platform == "tiktok":
        found = TIKTOK_ID.search(parts.path) if host == "tiktok.com" or host.endswith(".tiktok.com") else None
        return found.group(1) if found else None
    if host not in state.YOUTUBE_HOSTS:
        return None
    segments = [s for s in parts.path.split("/") if s]
    if host.endswith("youtu.be"):
        candidate = segments[0] if segments else ""
    elif segments[:1] == ["shorts"] and len(segments) > 1:
        candidate = segments[1]
    else:
        candidate = (urllib.parse.parse_qs(parts.query).get("v") or [""])[0]
    return candidate if state.YOUTUBE_ID.fullmatch(candidate) else None


def posted_shorts(records: dict, at: datetime) -> tuple[list[Short], dict[str, str]]:
    """(the posted Shorts with a usable link, {"<id>:<platform>": why an entry can't be used}).

    Only a Target the publisher recorded as `posted` counts. A posted Target whose link isn't there yet is not a problem
    until its read day (the publisher keeps polling for the link for 3 days); an entry that is the wrong shape, has no
    posting time, or never gets a usable link is."""
    found: list[Short] = []
    odd: dict[str, str] = {}
    for rid, entry in records.items():
        if not isinstance(entry, dict):
            odd[str(rid)] = "its publish-ledger entry isn't an object"
            continue
        targets = entry.get("targets")
        if targets is None:
            continue  # never started: nothing was posted
        if not isinstance(targets, dict):
            odd[str(rid)] = "its publish-ledger targets aren't an object"
            continue
        for platform in PLATFORMS:
            target = targets.get(platform)
            if target is None:
                continue
            key = f"{rid}:{platform}"
            if not isinstance(target, dict):
                odd[key] = f"its {NAMES[platform]} publish-ledger entry isn't an object"
                continue
            if target.get("status") != "posted":
                continue
            published = state.parse_iso(target.get("at")) or state.parse_iso(entry.get("postedAt"))
            if published is None:
                odd[key] = f"it is posted on {NAMES[platform]} but the publish ledger has no posting time"
                continue
            url = target.get("url")
            post_id = post_id_from_url(platform, url) if isinstance(url, str) else None
            if post_id is None:
                if at >= due_at(published, platform):
                    odd[key] = f"it is posted on {NAMES[platform]} but the ledger has no usable {NAMES[platform]} video link"
                continue
            title = " ".join(str(entry.get("title") or "").split())
            found.append(Short(str(rid), platform, post_id, url, title, published))
    return found, odd


def lengths_by_record(cfg: dict) -> dict[str, float]:
    """Seconds of each Short by queue record id, from the clip job's ledger (streams.json durationMs, the rendered clip's
    length). A clip that isn't in it has no length; the saved row says null."""
    found: dict[str, float] = {}
    for entry in state.read_ledger(cfg)["sources"].values():
        clips = entry.get("clips") if isinstance(entry, dict) else None
        for clip in clips if isinstance(clips, list) else []:
            duration = number(clip.get("durationMs")) if isinstance(clip, dict) else None
            if duration is not None and duration > 0:
                for rid in state.record_ids(clip):
                    found[rid] = round(duration / 1000, 1)
    return found


# ---------------------------------------------------------------------------
# stats.json
# ---------------------------------------------------------------------------

def load_store(path: Path) -> dict:
    """stats.json as saved, or an empty store. A file that can't be read is never treated as empty (and so never
    overwritten): every snapshot is one-shot, and the operator's `stayedToWatch` entries live in it."""
    if not path.exists():
        return {"version": 1, "rows": [], "skipped": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StatsFailure(f"The Shorts stats file {path} is unreadable ({type(error).__name__}), so no numbers were "
                           "saved. Restore or repair it; it was left as it is.") from None
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list) or not all(isinstance(r, dict) for r in data["rows"]):
        raise StatsFailure(f"The Shorts stats file {path} has an unexpected shape, so no numbers were saved. "
                           "Restore or repair it; it was left as it is.")
    if not isinstance(data.get("skipped"), dict):
        data["skipped"] = {}
    return data


def load_publish_ledger(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        raise StatsFailure(f"The Shorts publish ledger {path} is unreadable ({type(error).__name__}), so no numbers "
                           "were saved.") from None
    if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
        raise StatsFailure(f"The Shorts publish ledger {path} has an unexpected shape, so no numbers were saved.")
    return data["records"]


def number(value: object) -> float | int | None:
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def default_zernio() -> zernio.Client:
    key = zernio.read_api_key()
    if not key:
        raise SetupProblem(ZERNIO_KEY_MISSING)
    return zernio.Client(key)


def default_youtube() -> yt.Client:
    creds = yt.read_credentials()
    if creds is None:
        raise SetupProblem(SIGNIN_MISSING)
    return yt.Client(creds)


def zernio_problem(err: zernio.ZernioError) -> str:
    details = err.body.get("details") if isinstance(err.body.get("details"), dict) else {}
    if err.status == 429:
        scope = " (the team's request budget)" if details.get("scope") == "team_budget" else ""
        return f"Zernio's rate limit was reached{scope}, so the TikTok numbers wait for the next run."
    return f"{err.message[:1].upper()}{err.message[1:]}, so the TikTok numbers wait for the next run."


class Snapshots:
    """One run's work: which snapshots are due, reading them, saving each as it is read."""

    def __init__(self, cfg: dict, at: datetime, make_zernio: Callable[[], zernio.Client] = default_zernio,
                 make_youtube: Callable[[], yt.Client] = default_youtube):
        self.cfg, self.at = cfg, at
        self.make_zernio, self.make_youtube = make_zernio, make_youtube
        self.dir = state.data_dir(cfg)
        self.path = self.dir / STATS_NAME
        self.store: dict = {}
        self.lengths: dict[str, float] = {}
        self.saved: list[dict] = []
        self.notes: list[str] = []  # first sight of an unusable ledger entry, a gave-up Short
        self.problems: list[str] = []  # this run's try-again-later problems, each said once
        self.waiting: dict[str, list[str]] = {}  # platform -> Shorts whose numbers aren't ready yet

    # -- bookkeeping ---------------------------------------------------------------------------

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def label(self, short: Short) -> str:
        return f"“{short.title}”" if short.title else f"Short {short.id}"

    def save_store(self) -> None:
        state.write_json_atomic(self.path, self.store)

    def add_row(self, short: Short, published: datetime, due: datetime, metrics: dict, **extra: object) -> None:
        row = {
            "id": short.id, "platform": short.platform, "postId": short.post_id, "url": short.url, "title": short.title,
            "lengthSeconds": self.lengths.get(short.id), "publishedAt": state.iso(published),
            "snapshotAt": state.iso(self.at), "dueAt": state.iso(due),
            "ageDays": round((self.at - published).total_seconds() / 86400, 2),
            "late": self.at > due + LATE_AFTER_DUE, **extra, "metrics": metrics, "stayedToWatch": None,
        }
        self.store["rows"].append(row)
        self.store["skipped"].pop(f"{short.id}:{short.platform}", None)
        self.save_store()  # on disk before the next read, so a crash later in the run loses nothing
        self.saved.append(row)

    def wait_or_give_up(self, short: Short, due: datetime, reason: str) -> None:
        """The numbers aren't there (yet). A day-30 Short stops being asked for, with one line saying why."""
        if self.at > due + GIVE_UP_AFTER:
            self.store["skipped"][f"{short.id}:{short.platform}"] = {"reason": reason, "at": state.iso(self.at), "final": True}
            self.save_store()
            self.notes.append(f"Gave up on the {NAMES[short.platform]} numbers for {self.label(short)}: {reason}.")
        else:
            self.waiting.setdefault(short.platform, []).append(short.id)

    # -- the run -------------------------------------------------------------------------------

    def run(self) -> list[str]:
        self.dir.mkdir(parents=True, exist_ok=True)
        records = load_publish_ledger(self.dir / PUBLISH_LEDGER_NAME)
        self.store = load_store(self.path)
        shorts, odd = posted_shorts(records, self.at)
        self.report_odd(odd)
        done = {(r.get("id"), r.get("platform")) for r in self.store["rows"]}
        final = {key for key, value in self.store["skipped"].items() if isinstance(value, dict) and value.get("final")}
        due = [s for s in shorts if (s.id, s.platform) not in done and f"{s.id}:{s.platform}" not in final
               and self.at >= due_at(s.published, s.platform)]
        if due:
            try:
                self.lengths = lengths_by_record(self.cfg)
            except state.LedgerError as error:
                self.problem(f"Lengths are left empty this run: {error}.")
        self.read_tiktok([s for s in due if s.platform == "tiktok"])
        self.read_youtube([s for s in due if s.platform == "youtube"])
        return self.lines()

    def report_odd(self, odd: dict[str, str]) -> None:
        """Say each unusable entry once (stats.json remembers it), and forget it once the ledger entry is usable."""
        skipped = self.store["skipped"]
        changed = False
        for key, reason in odd.items():
            known = skipped.get(key)
            if isinstance(known, dict) and (known.get("final") or known.get("reason") == reason):
                continue
            skipped[key] = {"reason": reason, "at": state.iso(self.at), "final": False}
            self.notes.append(f"Can't save first-week numbers for Short {key.split(':')[0]}: {reason}.")
            changed = True
        for key in [k for k, v in skipped.items() if isinstance(v, dict) and not v.get("final") and k not in odd]:
            del skipped[key]
            changed = True
        if changed:
            self.save_store()

    # -- TikTok --------------------------------------------------------------------------------

    def read_tiktok(self, shorts: list[Short]) -> None:
        if not shorts:
            return
        try:
            client = self.make_zernio()
            account = client.connected().get("tiktok")
            if account is None:
                self.problem("No TikTok account is connected in Zernio, so the TikTok numbers wait.")
                return
            from_date = (min(s.published for s in shorts) - timedelta(days=1)).date().isoformat()
            rows = self.tiktok_rows(client, account["id"], from_date)
        except SetupProblem as problem:
            self.problem(str(problem))
            return
        except zernio.ZernioError as err:
            self.problem(zernio_problem(err))
            return
        for short in shorts:
            row = rows.get(short.post_id)
            published = state.parse_iso(row.get("publishedAt")) if row else None
            due = due_at(published or short.published, "tiktok")
            if row is None or not isinstance(row.get("metrics"), dict):
                self.wait_or_give_up(short, due, "its post isn't in Zernio's TikTok numbers")
                continue
            published = published or short.published
            synced = state.parse_iso(row.get("lastSyncedAt"))
            # Numbers Zernio synced before day 7 are never the first week's, however late the run is.
            if self.at < due or synced is None or synced < due:
                self.wait_or_give_up(short, due, "Zernio never synced its numbers after its day 7")
                continue
            metrics = {name: number(row["metrics"].get(name)) for name in TIKTOK_METRICS}
            self.add_row(short, published, due, metrics, sourceSyncedAt=state.iso(synced) if synced else None)

    @staticmethod
    def tiktok_rows(client: zernio.Client, account_id: str, from_date: str) -> dict[str, dict]:
        found: dict[str, dict] = {}
        cursor = None
        for _ in range(MAX_TIKTOK_PAGES):
            body = client.post_metrics(account_id, from_date, cursor)
            for item in body.get("data") if isinstance(body.get("data"), list) else []:
                if isinstance(item, dict) and isinstance(item.get("platformPostId"), str):
                    found[item["platformPostId"]] = item
            paging = body.get("pagination") if isinstance(body.get("pagination"), dict) else {}
            cursor = paging.get("nextCursor")
            if not (paging.get("hasMore") and isinstance(cursor, str) and cursor):
                break
        return found

    # -- YouTube -------------------------------------------------------------------------------

    def read_youtube(self, shorts: list[Short]) -> None:
        client = None
        for short in shorts:
            try:
                client = client or self.make_youtube()
                start = short.published.astimezone(PACIFIC).date()
                end = start + timedelta(days=WINDOW_DAYS)
                report = client.video_report(short.post_id, start.isoformat(), end.isoformat())
            except SetupProblem as problem:
                self.problem(str(problem))
                return
            except yt.YouTubeError as err:
                text = err.message if err.message.endswith(".") else err.message + "."
                self.problem(text[:1].upper() + text[1:])
                if err.kind == yt.REJECTED and err.reason not in yt.API_SWITCHED_OFF:  # this video only; the next may work
                    self.wait_or_give_up(short, due_at(short.published, "youtube"), err.message.rstrip("."))
                    continue
                # Sign-in, quota, an API switched off in the project, or a Google outage: nothing else will work this run
                # either, and none of them counts toward any Short's give-up.
                return
            if not report:  # no row for the video and those days yet: wait, never lock an all-null snapshot
                self.wait_or_give_up(short, due_at(short.published, "youtube"), "YouTube Analytics has no numbers for it")
                continue
            metrics = {name: number(report.get(name)) for name in yt.ANALYTICS_METRICS}
            self.add_row(short, short.published, due_at(short.published, "youtube"), metrics,
                         window={"startDate": start.isoformat(), "endDate": end.isoformat()})

    # -- what cron prints ----------------------------------------------------------------------

    def lines(self) -> list[str]:
        out = list(self.notes) + list(self.problems)
        for platform in PLATFORMS:
            if self.waiting.get(platform):
                out.append(f"{NAMES[platform]} numbers for Short {', '.join(self.waiting[platform])} aren't ready yet; "
                           "they will be tried again next run.")
        if self.saved:
            counts = [f"{sum(1 for r in self.saved if r['platform'] == p)} on {NAMES[p]}" for p in PLATFORMS
                      if any(r["platform"] == p for r in self.saved)]
            late = sum(1 for r in self.saved if r["late"])
            out.append("Saved first-week numbers: " + ", ".join(counts)
                       + (f" ({late} late, read after the usual day)" if late else "") + ".")
        return out


def run(cfg: dict, at: datetime, make_zernio: Callable[[], zernio.Client] = default_zernio,
        make_youtube: Callable[[], yt.Client] = default_youtube) -> list[str]:
    """One snapshot run under stats.lock; returns the lines to print. A run that finds the lock taken does nothing."""
    data = state.data_dir(cfg)
    data.mkdir(parents=True, exist_ok=True)
    with state.flock(data / LOCK_NAME, blocking=False) as acquired:
        if not acquired:
            return []
        return Snapshots(cfg, at, make_zernio, make_youtube).run()


# ---------------------------------------------------------------------------
# --summary
# ---------------------------------------------------------------------------

def comparable(row: dict) -> dict[str, float | None]:
    """The three numbers the summary compares, in the same units on both platforms: views, average % viewed (YouTube's
    averageViewPercentage as given; TikTok's completionRate x 100) and average watch time in seconds (YouTube's
    averageViewDuration; TikTok's averageWatchTime is milliseconds)."""
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    if row.get("platform") == "tiktok":
        rate, watch = number(metrics.get("completionRate")), number(metrics.get("averageWatchTime"))
        return {"views": number(metrics.get("views")), "percent": None if rate is None else round(rate * 100, 2),
                "watch": None if watch is None else round(watch / 1000, 2)}
    return {"views": number(metrics.get("views")), "percent": number(metrics.get("averageViewPercentage")),
            "watch": number(metrics.get("averageViewDuration"))}


def median_of(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.median(present) if present else None


def shown(value: float | None, unit: str = "") -> str:
    if value is None:
        return "-"
    text = f"{value:.1f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)
    return f"{text}{unit}"


COLUMNS = (("views", "views", ""), ("percent", "avg % viewed", ""), ("watch", "avg watch time", " s"))
PERCENT_NAME = {"youtube": "avg % viewed", "tiktok": "completion %"}


def column_name(platform: str, key: str, name: str) -> str:
    return PERCENT_NAME[platform] if key == "percent" else name


def summary_lines(store: dict) -> list[str]:
    out: list[str] = []
    for platform in PLATFORMS:
        rows = sorted((r for r in store["rows"] if r.get("platform") == platform),
                      key=lambda r: str(r.get("publishedAt")))
        if not rows:
            out.append(f"{NAMES[platform]}: no snapshots saved yet.")
            continue
        recent = rows[-SUMMARY_MEDIAN_OF:]
        medians = {key: median_of([comparable(r)[key] for r in recent]) for key, _, _ in COLUMNS}
        out.append(f"{NAMES[platform]}: {len(rows)} Short{'s' if len(rows) != 1 else ''} saved. Median of the last "
                   f"{len(recent)}: " + ", ".join(f"{column_name(platform, key, name)} {shown(medians[key], unit)}"
                                                 for key, name, unit in COLUMNS))
        for row in reversed(rows):
            mine = comparable(row)
            parts = [f"{column_name(platform, key, name)} {shown(mine[key], unit)} (median {shown(medians[key], unit)})"
                     for key, name, unit in COLUMNS]
            flags = (["late"] if row.get("late") else []) + (
                [f"stayed to watch {row['stayedToWatch']}"] if row.get("stayedToWatch") is not None else [])
            title = " ".join(str(row.get("title") or "").split())
            if len(title) > TITLE_SHOWN_CHARS:
                title = title[:TITLE_SHOWN_CHARS - 1].rstrip() + "…"
            length = row.get("lengthSeconds")
            out.append(f"  {row.get('id')}  {str(row.get('publishedAt'))[:10]}  "
                       + (f"{shown(length)} s long  " if length is not None else "")
                       + "  ".join(parts) + (f"  [{', '.join(flags)}]" if flags else "") + f"  “{title}”")
    return out


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def log_error(cfg: dict, where: str, text: str) -> None:
    """Best effort: a problem writing the log must not hide the failure it records."""
    try:
        logs = state.logs_dir(cfg)
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / ERROR_LOG, "a", encoding="utf-8") as handle:
            handle.write(f"{state.iso(state.now())} {where} {text}\n")
    except OSError:
        pass  # the cron line still carries the failure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Save every posted Short's first-week numbers (YouTube and TikTok), "
                                                 "or print them next to the median of the last 10.")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG), help="config file (default: config.json next to this script)")
    parser.add_argument("--summary", action="store_true", help="print the saved numbers; reads only stats.json")
    args = parser.parse_args(argv)
    try:
        cfg = state.load_config(args.config)
    except state.ConfigError as error:
        print(f"Shorts stats can't start: {error}")
        return 2
    try:
        if args.summary:
            path = state.data_dir(cfg) / STATS_NAME
            print("\n".join(summary_lines(load_store(path))))
            return 0
        lines = run(cfg, state.now())
    except StatsFailure as failure:
        print(str(failure))
        return 1
    except Exception as exc:  # noqa: BLE001 - cron gets one safe line instead of a traceback
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.lineno}"
        text = zernio.sanitize(f"{type(exc).__name__}: {exc}", limit=300)
        log_error(cfg, where, text)
        print(f"The Shorts stats step failed unexpectedly at {where}: {text}")
        return 1
    if lines:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
