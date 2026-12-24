#!/usr/bin/env python3
"""First-week numbers for every posted Short: stats.py against a fake Zernio metrics API and the fake Google.

Every read goes to a local stand-in (tests/test_zernio.py's FakeZernio plus the metrics route below, tests/fake_youtube.py
for the token endpoint and YouTube Analytics `reports`). The data folders are throwaway temp folders; nothing here touches
the live <dataDir>/, a real key or a real account.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -B -m unittest discover -s shorts/tests -p 'test_stats.py' -v
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from fake_youtube import (ACCESS_TOKEN, CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN, SCOPE, FakeGoogle, api_disabled_error)
from stream_fixtures import SHORTS, make_config
from test_zernio import KEY, FakeZernio

import stream_state as state
import stats
import youtube_api as yt
import zernio

STATS = SHORTS / "stats.py"
UTC = timezone.utc
RUN_TIMEOUT_S = 60
# 03:30 UTC is the evening before in Pacific time: the YouTube window must start on the Pacific day.
PUBLISHED = datetime(2026, 12, 20, 3, 30, 0, tzinfo=UTC)
DAY = timedelta(days=1)
METRICS_PATH = "/api/v1/metrics/posts"
SECRETS = (KEY, ACCESS_TOKEN, REFRESH_TOKEN, CLIENT_SECRET)

YOUTUBE_NUMBERS = {"views": 321, "engagedViews": 250, "averageViewDuration": 14.2, "averageViewPercentage": 143.7, "likes": 12,
                   "comments": 1, "shares": 3, "subscribersGained": 2}


def yt_id(n: int) -> str:
    return f"vid{n:08d}"  # 11 characters, a YouTube video id's shape


def tt_id(n: int) -> str:
    return f"77200000000000{n:05d}"  # 19 digits, a TikTok video id's shape


def posted_entry(title: str, published: datetime, n: int | None = None, youtube: bool = True, tiktok: bool = True) -> dict:
    """A publish-ledger entry as publish.py leaves it for a Short posted to both Targets."""
    n = n if n is not None else 1
    targets: dict = {}
    if youtube:
        targets["youtube"] = {"status": "posted", "at": state.iso(published), "accountId": "a1", "postId": f"z{n}y",
                              "url": f"https://www.youtube.com/watch?v={yt_id(n)}"}
    if tiktok:
        targets["tiktok"] = {"status": "posted", "at": state.iso(published), "accountId": "a2", "postId": f"z{n}t",
                             "url": f"https://www.tiktok.com/@exampletok/video/{tt_id(n)}"}
    return {"title": title, "content": "words", "postedAt": state.iso(published), "startedAt": state.iso(published),
            "synced": True, "targets": targets}


def tiktok_row(n: int, published: datetime, synced: datetime, views: int = 100, **metrics: object) -> dict:
    """One item of GET /v1/metrics/posts as Zernio answers it for a TikTok post (read live on 2026-12-18/19)."""
    numbers = {"impressions": None, "reach": 0, "likes": 3, "comments": 1, "shares": 0, "saves": 2, "clicks": 0, "views": views,
               "engagement": 0, "engagementRate": 0, "follows": 1, "profileViews": 0, "websiteClicks": 0, "sends": None,
               "replays": None, "reposts": None, "averageWatchTime": 8960, "totalWatchTime": 411000, "skipRate": None,
               "completionRate": 0.1522, "viewsIncludingPaid": None}
    numbers.update(metrics)
    return {"postId": f"z{n}t", "externalPostId": f"e{n}", "accountId": "a2", "platform": "tiktok", "platformPostId": tt_id(n),
            "platformPostUrl": f"https://www.tiktok.com/@exampletok/video/{tt_id(n)}", "publishedAt": state.iso(published),
            "lastSyncedAt": state.iso(synced).replace(".000Z", "Z"), "syncStatus": "synced", "syncError": None,
            "metrics": numbers}


class FakeZernioMetrics(FakeZernio):
    """FakeZernio plus GET /v1/metrics/posts: one account's rows from `fromDate`, paged with a cursor, with scripted
    failures (a 429 `team_budget` for instance)."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.metrics_requests: list[dict] = []
        self.metrics_failures: list[tuple[int, dict]] = []
        self.page_size = 500
        super().__init__()

    def _dispatch(self, h, method: str) -> None:
        split = urllib.parse.urlsplit(h.path)
        if method != "GET" or split.path != METRICS_PATH:
            return super()._dispatch(h, method)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(split.query).items()}
        authorized = h.headers.get("Authorization") == f"Bearer {self.api_key}"
        with self._lock:
            self.metrics_requests.append({"query": query, "authorized": authorized})
        if not authorized:
            return self._send(h, 401, {"error": "Unauthorized"})
        if self.metrics_failures:
            return self._send(h, *self.metrics_failures.pop(0))
        tiktok = next(a for a in self.accounts if a["platform"] == "tiktok")
        if query.get("accountId") != tiktok["_id"]:
            return self._send(h, 400, {"error": "unknown accountId", "code": "invalid_field_value"})
        rows = [r for r in self.rows if r["publishedAt"][:10] >= query.get("fromDate", "")]
        start = int(query.get("cursor") or 0)
        more = start + self.page_size < len(rows)
        return self._send(h, 200, {"data": rows[start:start + self.page_size],
                                   "pagination": {"nextCursor": str(start + self.page_size) if more else None, "hasMore": more},
                                   "meta": {"entity": "posts", "granularity": "total", "fromDate": query.get("fromDate"),
                                            "missingIds": [], "syncRequestedAccountIds": [], "stale": False}})


def team_budget() -> tuple[int, dict]:
    return 429, {"error": "Rate limit exceeded", "details": {"scope": "team_budget"}}


class StatsTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="stats-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cfg, self.cfg_path = make_config(self.tmp)
        self.data = Path(self.cfg["dataDir"])
        self.data.mkdir(parents=True)
        self.zernio = FakeZernioMetrics()
        self.addCleanup(self.zernio.close)
        self.google = FakeGoogle()
        self.addCleanup(self.google.close)
        patcher = mock.patch.object(yt, "TOKEN_URL", self.google.url + "/token")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.records: dict = {}

    # -- seeding ---------------------------------------------------------------------------------

    def short(self, rid: str, n: int, published: datetime = PUBLISHED, title: str | None = None, youtube: bool = True,
              tiktok: bool = True, synced: datetime | None = None, views: int = 100, **youtube_numbers: float) -> None:
        """Post a Short in the publish ledger and give both fakes its numbers (TikTok synced after its day 7 by default)."""
        self.records[rid] = posted_entry(title or f"Short number {n}", published, n, youtube, tiktok)
        if tiktok:
            sync = synced or published + timedelta(days=8)
            self.zernio.rows.append(tiktok_row(n, published - timedelta(seconds=30), sync, views))
        if youtube:
            self.google.analytics[yt_id(n)] = {**YOUTUBE_NUMBERS, "views": views, **youtube_numbers}
        self.write_ledger()

    def write_ledger(self) -> None:
        (self.data / "publish-ledger.json").write_text(json.dumps({"version": 1, "records": self.records}), encoding="utf-8")

    def write_streams(self, clips: list[dict]) -> None:
        (self.data / "streams.json").write_text(json.dumps({"version": 1, "sources": {"yt-abc": {"clips": clips}}}),
                                                encoding="utf-8")

    # -- running ---------------------------------------------------------------------------------

    def zernio_client(self) -> zernio.Client:
        return zernio.Client(KEY, origin=self.zernio.url)

    def youtube_client(self) -> yt.Client:
        return yt.Client(yt.Credentials(CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN), api_origin=self.google.url,
                         analytics_origin=self.google.url)

    def run_at(self, at: datetime) -> list[str]:
        lines = stats.run(self.cfg, at, make_zernio=self.zernio_client, make_youtube=self.youtube_client)
        for line in lines:
            for secret in SECRETS:
                self.assertNotIn(secret, line)
        return lines

    def store(self) -> dict:
        return json.loads((self.data / "stats.json").read_text(encoding="utf-8"))

    def rows(self, platform: str | None = None) -> list[dict]:
        found = self.store()["rows"] if (self.data / "stats.json").exists() else []
        return [r for r in found if platform in (None, r["platform"])]

    def reports(self) -> list[dict]:
        return self.google.calls("GET", "/v2/reports")

    def env(self, **extra: str) -> dict:
        """A cron-like child environment pointing every origin at the fakes (the real key goes in only by the test)."""
        env = {"HOME": str(self.tmp), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": str(self.tmp),
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "SHORTS_ENV_FILE": str(self.tmp / "settings.env"),
               "SHORTS_ZERNIO_ORIGIN": self.zernio.url, "SHORTS_YT_API_ORIGIN": self.google.url,
               "SHORTS_YT_ANALYTICS_ORIGIN": self.google.url, "SHORTS_YT_TOKEN_ORIGIN": self.google.url}
        env.update(extra)
        return env

    def sign_in_file(self, with_youtube: bool = True) -> None:
        lines = [f"ZERNIO_API_KEY={KEY}"]
        if with_youtube:
            lines += [f"YOUTUBE_CLIENT_ID={CLIENT_ID}", f"YOUTUBE_CLIENT_SECRET={CLIENT_SECRET}",
                      f"YOUTUBE_REFRESH_TOKEN={REFRESH_TOKEN}"]
        (self.tmp / "settings.env").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def cli(self, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", str(STATS), "--config", str(self.cfg_path), *args],
                              env=env or self.env(), capture_output=True, text=True, timeout=RUN_TIMEOUT_S)


class WindowTimingTest(StatsTestBase):
    def test_tiktok_is_read_at_day_7_and_not_before(self) -> None:
        self.short("1001", 1)
        self.assertEqual(self.run_at(PUBLISHED + 7 * DAY - timedelta(minutes=1)), [])
        self.assertEqual(self.zernio.metrics_requests, [], "nothing is asked of Zernio before the Short's day 7")
        self.assertEqual(self.rows(), [])
        lines = self.run_at(PUBLISHED + 7 * DAY)
        self.assertEqual(lines, ["Saved first-week numbers: 1 on TikTok."])
        (row,) = self.rows("tiktok")
        self.assertIs(row["late"], False)
        self.assertEqual(row["ageDays"], 7.0)

    def test_a_tiktok_row_holds_everything_the_card_names(self) -> None:
        self.short("1001", 1, title="One bad push took the site down", views=123)
        at = PUBLISHED + 7 * DAY + timedelta(hours=3)
        self.run_at(at)
        (row,) = self.rows("tiktok")
        self.assertEqual(row, {
            "id": "1001", "platform": "tiktok", "postId": tt_id(1), "url": f"https://www.tiktok.com/@exampletok/video/{tt_id(1)}",
            "title": "One bad push took the site down", "lengthSeconds": None,
            "publishedAt": state.iso(PUBLISHED - timedelta(seconds=30)), "snapshotAt": state.iso(at),
            "dueAt": state.iso(PUBLISHED - timedelta(seconds=30) + 7 * DAY), "ageDays": 7.13, "late": False,
            "sourceSyncedAt": state.iso(PUBLISHED + 8 * DAY),
            "metrics": {"views": 123, "likes": 3, "comments": 1, "shares": 0, "saves": 2, "follows": 1, "averageWatchTime": 8960,
                        "totalWatchTime": 411000, "completionRate": 0.1522},
            "stayedToWatch": None})

    def test_the_length_of_a_short_is_the_clip_jobs_duration_for_its_record_id(self) -> None:
        self.write_streams([{"key": "c1", "durationMs": 21300, "records": {"youtube": {"id": "1001"}, "tiktok": {"id": "1002"}}},
                            {"key": "c2", "durationMs": 14900, "recordId": "1003"}])
        self.short("1001", 1)
        self.short("1003", 2, youtube=False)
        self.short("1999", 3, youtube=False)  # not in the clip job's ledger: no length, still saved
        self.run_at(PUBLISHED + 9 * DAY)
        self.assertEqual({r["id"]: r["lengthSeconds"] for r in self.rows()}, {"1001": 21.3, "1003": 14.9, "1999": None})

    def test_tiktok_waits_for_a_sync_after_day_7(self) -> None:
        self.short("1001", 1, synced=PUBLISHED + 6 * DAY)  # Zernio's last sync is from before day 7
        lines = self.run_at(PUBLISHED + 7 * DAY + timedelta(hours=1))
        self.assertEqual(lines, ["TikTok numbers for Short 1001 aren't ready yet; they will be tried again next run."])
        self.assertEqual(self.rows(), [])
        self.zernio.rows[0]["lastSyncedAt"] = state.iso(PUBLISHED + 7 * DAY + timedelta(minutes=30))
        self.assertEqual(self.run_at(PUBLISHED + 7 * DAY + timedelta(hours=2)), ["Saved first-week numbers: 1 on TikTok."])

    def test_a_late_first_read_never_saves_numbers_zernio_synced_before_day_7(self) -> None:
        # Cron missed a day or two (or this is the first run after the deploy) and Zernio last synced the post on its day 1.
        self.short("1001", 1, youtube=False, synced=PUBLISHED + 1 * DAY, views=40)
        lines = self.run_at(PUBLISHED + 9 * DAY)
        self.assertEqual(lines, ["TikTok numbers for Short 1001 aren't ready yet; they will be tried again next run."])
        self.assertEqual(self.rows(), [], "day-1 numbers are never the locked first-week snapshot, however late the read")
        fresh = PUBLISHED + 9 * DAY + timedelta(hours=1)  # the read itself queues a Zernio sync
        self.zernio.rows[0]["lastSyncedAt"] = state.iso(fresh)
        self.zernio.rows[0]["metrics"]["views"] = 900
        self.assertEqual(self.run_at(PUBLISHED + 10 * DAY),
                         ["Saved first-week numbers: 1 on TikTok (1 late, read after the usual day)."])
        (row,) = self.rows("tiktok")
        self.assertEqual((row["metrics"]["views"], row["late"], state.parse_iso(row["sourceSyncedAt"])), (900, True, fresh))

    def test_a_tiktok_row_without_a_sync_time_waits(self) -> None:
        self.short("1001", 1, youtube=False)
        self.zernio.rows[0]["lastSyncedAt"] = None
        self.assertEqual(self.run_at(PUBLISHED + 9 * DAY),
                         ["TikTok numbers for Short 1001 aren't ready yet; they will be tried again next run."])
        self.assertEqual(self.rows(), [])

    def test_a_post_zernio_never_syncs_after_day_7_is_given_up_on_once(self) -> None:
        self.short("1001", 1, youtube=False, synced=PUBLISHED + 1 * DAY)
        late = PUBLISHED + 38 * DAY  # more than 30 days past its day 7
        self.assertEqual(self.run_at(late), ["Gave up on the TikTok numbers for “Short number 1”: Zernio never synced its "
                                             "numbers after its day 7."])
        self.assertEqual(self.rows(), [])
        self.assertIs(self.store()["skipped"]["1001:tiktok"]["final"], True)
        calls = len(self.zernio.metrics_requests)
        self.assertEqual(self.run_at(late + DAY), [])
        self.assertEqual(len(self.zernio.metrics_requests), calls, "a Short given up on is not asked about again")

    def test_youtube_is_read_at_day_10_over_the_7_pacific_days_from_the_posting_day(self) -> None:
        self.short("1001", 1, tiktok=False, averageViewPercentage=143.7)
        for early in (PUBLISHED + 7 * DAY, PUBLISHED + 10 * DAY - timedelta(minutes=1)):
            self.assertEqual(self.run_at(early), [])
        self.assertEqual(self.reports(), [], "no Google call before day 10")
        self.assertEqual(self.google.token_calls(), [], "not even a token refresh")
        self.assertEqual(self.run_at(PUBLISHED + 10 * DAY), ["Saved first-week numbers: 1 on YouTube."])
        (report,) = self.reports()
        self.assertEqual((report["query"]["startDate"], report["query"]["endDate"]), ("2026-12-19", "2026-12-25"),
                         "03:30 UTC on the 20th is the 19th in Pacific time; endDate is that day + 6: 7 days, both counted")
        self.assertEqual((report["query"]["ids"], report["query"]["filters"]), ("channel==MINE", f"video=={yt_id(1)}"))
        self.assertEqual(report["query"]["metrics"], ",".join(yt.ANALYTICS_METRICS))
        (row,) = self.rows("youtube")
        self.assertEqual(row["window"], {"startDate": "2026-12-19", "endDate": "2026-12-25"})
        self.assertEqual(row["metrics"], {**YOUTUBE_NUMBERS, "views": 100, "averageViewPercentage": 143.7},
                         "averageViewPercentage above 100 is kept as Google gave it")
        self.assertEqual((row["late"], row["ageDays"], row["stayedToWatch"], row["url"]),
                         (False, 10.0, None, f"https://www.youtube.com/watch?v={yt_id(1)}"))
        self.assertEqual(row["dueAt"], state.iso(PUBLISHED + 10 * DAY))

    def test_a_snapshot_is_late_only_when_the_run_came_well_after_the_read_day(self) -> None:
        self.short("1001", 1, synced=PUBLISHED + 30 * DAY)
        self.run_at(PUBLISHED + 7 * DAY + timedelta(hours=35))  # a daily run is never later than 24 h; 35 h is still on time
        (row,) = self.rows("tiktok")
        self.assertIs(row["late"], False)
        self.run_at(PUBLISHED + 10 * DAY + timedelta(hours=37))  # YouTube: 37 h past its day 10
        (youtube,) = self.rows("youtube")
        self.assertIs(youtube["late"], True)
        self.assertEqual(youtube["window"]["endDate"], "2026-12-25", "a late read asks for the same days, so the same numbers")

    def test_a_short_already_past_its_window_gets_a_late_snapshot_on_the_first_run(self) -> None:
        self.short("1001", 1)
        lines = self.run_at(PUBLISHED + 40 * DAY)
        self.assertEqual(lines, ["Saved first-week numbers: 1 on YouTube, 1 on TikTok (2 late, read after the usual day)."])
        self.assertEqual({(r["platform"], r["late"]) for r in self.rows()}, {("youtube", True), ("tiktok", True)})

    def test_the_tiktok_read_starts_the_day_before_the_oldest_due_short(self) -> None:
        self.short("1001", 1, published=PUBLISHED)
        self.short("1002", 2, published=PUBLISHED + 3 * DAY)
        self.run_at(PUBLISHED + 12 * DAY)
        (request,) = self.zernio.metrics_requests
        self.assertEqual(request["query"]["fromDate"], "2026-12-19")
        self.assertEqual({r["id"] for r in self.rows("tiktok")}, {"1001", "1002"})

    def test_more_than_one_page_of_zernio_rows_is_read(self) -> None:
        self.zernio.page_size = 2
        for n in range(1, 6):
            self.short(f"100{n}", n, published=PUBLISHED + n * timedelta(minutes=5), youtube=False)
        self.run_at(PUBLISHED + 9 * DAY)
        self.assertEqual(len(self.rows("tiktok")), 5)
        self.assertEqual(len(self.zernio.metrics_requests), 3)
        self.assertEqual([r["query"].get("cursor") for r in self.zernio.metrics_requests], [None, "2", "4"])


class IdempotencyTest(StatsTestBase):
    def test_a_second_run_adds_nothing_and_asks_nobody(self) -> None:
        self.short("1001", 1)
        self.run_at(PUBLISHED + 12 * DAY)
        saved = (self.data / "stats.json").read_bytes()
        zernio_calls, google_calls = len(self.zernio.requests), len(self.google.requests)
        self.assertEqual(self.run_at(PUBLISHED + 13 * DAY), [])
        self.assertEqual((self.data / "stats.json").read_bytes(), saved)
        self.assertEqual((len(self.zernio.requests), len(self.google.requests)), (zernio_calls, google_calls),
                         "a Short with both snapshots saved costs no call")
        self.assertEqual(len(self.rows()), 2)

    def test_a_snapshot_is_never_taken_again_even_when_the_numbers_have_moved(self) -> None:
        self.short("1001", 1, views=100)
        self.run_at(PUBLISHED + 12 * DAY)
        self.zernio.rows[0]["metrics"]["views"] = 999
        self.google.analytics[yt_id(1)]["views"] = 999
        self.run_at(PUBLISHED + 20 * DAY)
        self.assertEqual({r["platform"]: r["metrics"]["views"] for r in self.rows()}, {"youtube": 100, "tiktok": 100})

    def test_a_new_short_is_added_and_the_fill_ins_already_in_the_file_survive(self) -> None:
        self.short("1001", 1)
        self.run_at(PUBLISHED + 12 * DAY)
        saved = self.store()
        saved["rows"][0]["stayedToWatch"] = 61.5  # the operator fills this in from the creator's Studio screenshots
        saved["ownNote"] = "kept"
        (self.data / "stats.json").write_text(json.dumps(saved), encoding="utf-8")
        later = PUBLISHED + 2 * DAY
        self.short("1002", 2, published=later)
        self.run_at(later + 12 * DAY)
        after = self.store()
        self.assertEqual({(r["id"], r["platform"]) for r in after["rows"]},
                         {("1001", "youtube"), ("1001", "tiktok"), ("1002", "youtube"), ("1002", "tiktok")})
        self.assertEqual(after["rows"][0]["stayedToWatch"], 61.5)
        self.assertEqual([r["stayedToWatch"] for r in after["rows"][1:]], [None, None, None])
        self.assertEqual(after["ownNote"], "kept")

    def test_a_run_that_finds_the_lock_taken_does_nothing(self) -> None:
        self.short("1001", 1)
        with state.flock(self.data / "stats.lock", blocking=False) as held:
            self.assertTrue(held)
            self.assertEqual(self.run_at(PUBLISHED + 12 * DAY), [])
            self.assertEqual(self.zernio.metrics_requests, [])
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.run_at(PUBLISHED + 12 * DAY), ["Saved first-week numbers: 1 on YouTube, 1 on TikTok (2 late, read after the usual day)."])


class MissingAnalyticsScopeTest(StatsTestBase):
    def test_a_sign_in_without_analytics_is_one_plain_message_and_tiktok_is_still_saved(self) -> None:
        self.google.api_scopes = {SCOPE}  # the saved sign-in is one made before analytics was added
        self.short("1001", 1)
        self.short("1002", 2, published=PUBLISHED + timedelta(hours=1))
        lines = self.run_at(PUBLISHED + 12 * DAY)
        self.assertEqual([r["platform"] for r in self.rows()], ["tiktok", "tiktok"])
        self.assertEqual(len(self.reports()), 1, "the first refusal stops the YouTube reads: the second Short isn't asked")
        self.assertEqual(len([line for line in lines if "sign-in" in line]), 1)
        message = next(line for line in lines if "sign-in" in line)
        self.assertTrue(message.startswith("One Google sign-in is needed: "), message)
        self.assertIn("permission to read analytics", message)
        self.assertIn("youtube_connect.py", message)
        self.assertEqual(lines[-1], "Saved first-week numbers: 2 on TikTok (2 late, read after the usual day).")

    def test_after_the_sign_in_the_youtube_numbers_are_saved_and_tiktok_is_not_doubled(self) -> None:
        self.google.api_scopes = {SCOPE}
        self.short("1001", 1)
        self.run_at(PUBLISHED + 12 * DAY)
        self.google.api_scopes = {SCOPE, "https://www.googleapis.com/auth/yt-analytics.readonly"}
        lines = self.run_at(PUBLISHED + 13 * DAY)
        self.assertEqual(lines, ["Saved first-week numbers: 1 on YouTube (1 late, read after the usual day)."])
        self.assertEqual(sorted(r["platform"] for r in self.rows()), ["tiktok", "youtube"])

    def test_the_cron_step_says_it_in_a_line_and_exits_0(self) -> None:
        self.google.api_scopes = {SCOPE}
        self.sign_in_file()
        now = datetime.now(UTC)
        self.short("1001", 1, published=now - 12 * DAY)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("One Google sign-in is needed", result.stdout)
        self.assertIn("Saved first-week numbers: 1 on TikTok", result.stdout)
        self.assertEqual(result.stderr, "")
        self.assertEqual([r["platform"] for r in self.rows()], ["tiktok"])
        for secret in SECRETS:
            self.assertNotIn(secret, result.stdout + (self.data / "stats.json").read_text())

    def test_no_google_sign_in_at_all_is_the_same_kind_of_message(self) -> None:
        self.sign_in_file(with_youtube=False)
        self.short("1001", 1, published=datetime.now(UTC) - 12 * DAY)
        result = self.cli(env=self.env(ZERNIO_API_KEY=KEY))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("YouTube isn't signed in yet", result.stdout)
        self.assertEqual(self.reports(), [])
        self.assertEqual([r["platform"] for r in self.rows()], ["tiktok"])

    def test_an_analytics_api_that_is_switched_off_in_the_google_project_is_named(self) -> None:
        self.short("1001", 1, tiktok=False)
        self.google.fail_next("GET", "/v2/reports", api_disabled_error())
        lines = self.run_at(PUBLISHED + 12 * DAY)
        self.assertTrue(any("switched off in our Google Cloud project" in line for line in lines), lines)
        self.assertEqual(self.rows(), [])

    def test_an_api_switched_off_stops_youtube_for_the_run_and_never_gives_a_short_up(self) -> None:
        self.short("1001", 1, tiktok=False)
        self.short("1002", 2, tiktok=False, published=PUBLISHED + timedelta(hours=1))
        self.google.fail_next("GET", "/v2/reports", api_disabled_error())
        lines = self.run_at(PUBLISHED + 45 * DAY)  # past both Shorts' give-up day; only a console switch is missing
        self.assertEqual(len(lines), 1, lines)
        self.assertTrue(lines[0].startswith("A Google API we need is switched off in our Google Cloud project"), lines[0])
        self.assertEqual(len(self.reports()), 1, "the first refusal stops the YouTube reads: the second Short isn't asked")
        self.assertFalse((self.data / "stats.json").exists(), "nothing saved and nothing given up")
        lines = self.run_at(PUBLISHED + 46 * DAY)  # the operator has switched the API on
        self.assertEqual(lines, ["Saved first-week numbers: 2 on YouTube (2 late, read after the usual day)."])
        self.assertEqual(self.store()["skipped"], {})


class EmptyYouTubeReportTest(StatsTestBase):
    def test_an_empty_report_at_day_10_waits_and_a_later_run_saves_the_numbers(self) -> None:
        self.short("1001", 1, tiktok=False)
        del self.google.analytics[yt_id(1)]  # the report answers with no row this run
        lines = self.run_at(PUBLISHED + 10 * DAY)
        self.assertEqual(lines, ["YouTube numbers for Short 1001 aren't ready yet; they will be tried again next run."])
        self.assertEqual(self.rows(), [], "an empty report never locks an all-null snapshot")
        self.google.analytics[yt_id(1)] = {"views": 500}
        self.assertEqual(self.run_at(PUBLISHED + 11 * DAY), ["Saved first-week numbers: 1 on YouTube."])
        (row,) = self.rows("youtube")
        self.assertEqual((row["metrics"]["views"], row["metrics"]["likes"]), (500, None), "a metric Google left out is null")
        self.assertNotIn("noData", row)

    def test_a_report_still_empty_30_days_after_day_10_is_given_up_on_once(self) -> None:
        self.short("1001", 1, tiktok=False)
        del self.google.analytics[yt_id(1)]
        late = PUBLISHED + 41 * DAY
        self.assertEqual(self.run_at(late), ["Gave up on the YouTube numbers for “Short number 1”: YouTube Analytics has no "
                                             "numbers for it."])
        self.assertEqual(self.rows(), [])
        reports = len(self.reports())
        self.assertEqual(self.run_at(late + DAY), [])
        self.assertEqual(len(self.reports()), reports, "a Short given up on is not asked about again")


class ZernioProblemsTest(StatsTestBase):
    def test_a_zernio_429_is_a_plain_line_nothing_is_saved_for_tiktok_and_youtube_still_is(self) -> None:
        self.short("1001", 1)
        self.zernio.metrics_failures.append(team_budget())
        lines = self.run_at(PUBLISHED + 12 * DAY)
        self.assertEqual(lines[0], "Zernio's rate limit was reached (the team's request budget), so the TikTok numbers wait "
                                   "for the next run.")
        self.assertEqual([r["platform"] for r in self.rows()], ["youtube"])
        self.assertEqual(lines[-1], "Saved first-week numbers: 1 on YouTube (1 late, read after the usual day).")
        again = self.run_at(PUBLISHED + 13 * DAY)  # the next run finds Zernio ready
        self.assertEqual(again, ["Saved first-week numbers: 1 on TikTok (1 late, read after the usual day)."])
        self.assertEqual(sorted(r["platform"] for r in self.rows()), ["tiktok", "youtube"])

    def test_a_429_through_the_cron_step_exits_0_and_prints_no_secret(self) -> None:
        self.sign_in_file()
        self.short("1001", 1, youtube=False, published=datetime.now(UTC) - 8 * DAY)
        self.zernio.metrics_failures.append(team_budget())
        result = self.cli()
        self.assertEqual((result.returncode, result.stderr), (0, ""), result.stdout)
        self.assertIn("rate limit", result.stdout)
        self.assertEqual(self.rows(), [])
        self.assertNotIn(KEY, result.stdout)

    def test_a_zernio_that_cannot_be_reached_or_rejects_the_key_is_a_line_not_a_crash(self) -> None:
        self.short("1001", 1, youtube=False)
        self.zernio.metrics_failures.append((500, {"error": "boom"}))
        self.assertEqual(self.run_at(PUBLISHED + 12 * DAY),
                         ["Zernio had a problem on its side (HTTP 500), so the TikTok numbers wait for the next run."])
        wrong = lambda: zernio.Client("sk_" + "00" * 32, origin=self.zernio.url)  # noqa: E731
        lines = stats.run(self.cfg, PUBLISHED + 12 * DAY, make_zernio=wrong, make_youtube=self.youtube_client)
        self.assertEqual(lines, ["Zernio rejected the API key, so the TikTok numbers wait for the next run."])

    def test_no_zernio_key_is_a_line(self) -> None:
        self.short("1001", 1, youtube=False, published=datetime.now(UTC) - 8 * DAY)
        (self.tmp / "settings.env").write_text("OTHER=1\n", encoding="utf-8")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stdout.strip(), stats.ZERNIO_KEY_MISSING)

    def test_a_short_that_never_shows_up_in_zernio_is_waited_for_then_given_up_on_once(self) -> None:
        self.short("1001", 1, youtube=False)
        self.zernio.rows.clear()
        lines = self.run_at(PUBLISHED + 8 * DAY)
        self.assertEqual(lines, ["TikTok numbers for Short 1001 aren't ready yet; they will be tried again next run."])
        late = PUBLISHED + 38 * DAY
        gave_up = self.run_at(late)
        self.assertEqual(gave_up, ["Gave up on the TikTok numbers for “Short number 1”: its post isn't in Zernio's TikTok numbers."])
        calls = len(self.zernio.metrics_requests)
        self.assertEqual(self.run_at(late + DAY), [])
        self.assertEqual(len(self.zernio.metrics_requests), calls, "a Short given up on is not asked about again")

    def test_a_tiktok_account_that_is_not_connected_is_a_line(self) -> None:
        self.zernio.accounts = [a for a in self.zernio.accounts if a["platform"] != "tiktok"]
        self.records["1001"] = posted_entry("t", PUBLISHED, 1, youtube=False)
        self.write_ledger()
        self.assertEqual(self.run_at(PUBLISHED + 8 * DAY), ["No TikTok account is connected in Zernio, so the TikTok numbers wait."])


class OddLedgerEntriesTest(StatsTestBase):
    def test_odd_entries_are_said_once_and_never_stop_the_good_ones(self) -> None:
        self.short("1001", 1)
        due = PUBLISHED - 30 * DAY
        self.records["2001"] = "not an object"
        self.records["2002"] = {"title": "x", "targets": "none"}
        self.records["2003"] = posted_entry("no link", due, 3, tiktok=False)
        del self.records["2003"]["targets"]["youtube"]["url"]
        self.records["2004"] = posted_entry("wrong link", due, 4, tiktok=False)
        self.records["2004"]["targets"]["youtube"]["url"] = "https://www.youtube.com/@example"
        self.records["2005"] = posted_entry("no time", due, 5, tiktok=False)
        del self.records["2005"]["targets"]["youtube"]["at"], self.records["2005"]["postedAt"]
        self.records["2006"] = posted_entry("not an object either", due, 6, tiktok=False)
        self.records["2006"]["targets"]["youtube"] = ["posted"]
        self.records["2007"] = {"title": "never started", "synced": False}
        self.records["2008"] = posted_entry("failed", due, 8)
        self.records["2008"]["targets"]["tiktok"]["status"] = "failed"
        self.records["2008"]["targets"]["youtube"]["status"] = "pending"
        self.records["2009"] = posted_entry("link not here yet", PUBLISHED + 12 * DAY - timedelta(days=2), 9, tiktok=False)
        del self.records["2009"]["targets"]["youtube"]["url"]
        self.write_ledger()
        at = PUBLISHED + 12 * DAY
        lines = self.run_at(at)
        said = [line for line in lines if line.startswith("Can't save")]
        for rid in ("2001", "2002", "2003", "2004", "2005", "2006"):
            self.assertEqual(sum(1 for line in said if line.startswith(f"Can't save first-week numbers for Short {rid}:")), 1, rid)
        self.assertEqual(len(said), 6, lines)
        self.assertEqual(lines[-1], "Saved first-week numbers: 1 on YouTube, 1 on TikTok (2 late, read after the usual day).")
        self.assertEqual({r["id"] for r in self.rows()}, {"1001"})
        self.assertEqual(self.run_at(at + DAY), [], "each odd entry is said once")

    def test_an_entry_that_gets_its_link_later_is_saved_and_forgotten(self) -> None:
        self.records["3001"] = posted_entry("late link", PUBLISHED, 7, tiktok=False)
        del self.records["3001"]["targets"]["youtube"]["url"]
        self.google.analytics[yt_id(7)] = dict(YOUTUBE_NUMBERS)
        self.write_ledger()
        lines = self.run_at(PUBLISHED + 12 * DAY)
        self.assertEqual(len(lines), 1)
        self.assertIn("no usable YouTube video link", lines[0])
        self.assertIn("3001:youtube", self.store()["skipped"])
        self.records["3001"]["targets"]["youtube"]["url"] = f"https://www.youtube.com/shorts/{yt_id(7)}"
        self.write_ledger()
        self.assertEqual(self.run_at(PUBLISHED + 13 * DAY), ["Saved first-week numbers: 1 on YouTube (1 late, read after the usual day)."])
        self.assertEqual(self.store()["skipped"], {})

    def test_post_ids_come_from_each_platforms_own_links_only(self) -> None:
        good = "dQw4w9WgXcQ"
        for url, expected in ((f"https://www.youtube.com/watch?v={good}", good), (f"https://youtube.com/watch?v={good}&t=3", good),
                              (f"https://www.youtube.com/shorts/{good}", good), (f"https://youtu.be/{good}", good),
                              ("https://www.youtube.com/watch?v=short", None), ("https://www.youtube.com/@example", None),
                              (f"https://evil.example/watch?v={good}", None), (f"https://youtube.com.evil.example/watch?v={good}", None),
                              ("", None)):
            with self.subTest(url):
                self.assertEqual(stats.post_id_from_url("youtube", url), expected)
        tt = "7719189003613818125"
        for url, expected in ((f"https://www.tiktok.com/@exampletok/video/{tt}", tt), (f"https://tiktok.com/@a/video/{tt}/", tt),
                              ("https://vm.tiktok.com/ZMabc123/", None), (f"https://www.tiktok.com/@a/photo/{tt}", None),
                              (f"https://eviltiktok.com/@a/video/{tt}", None), (f"https://www.youtube.com/watch?v={good}", None)):
            with self.subTest(url):
                self.assertEqual(stats.post_id_from_url("tiktok", url), expected)

    def test_a_missing_publish_ledger_is_a_quiet_no_op(self) -> None:
        self.assertEqual(self.run_at(PUBLISHED + 12 * DAY), [])
        self.assertFalse((self.data / "stats.json").exists())

    def test_an_unreadable_publish_ledger_stops_the_step_with_exit_1_and_changes_nothing(self) -> None:
        (self.data / "publish-ledger.json").write_text("{not json", encoding="utf-8")
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("publish ledger", result.stdout)
        self.assertIn("unreadable", result.stdout)
        self.assertFalse((self.data / "stats.json").exists())
        (self.data / "publish-ledger.json").write_text(json.dumps({"version": 1, "records": []}), encoding="utf-8")
        self.assertEqual(self.cli().returncode, 1, "a ledger of the wrong shape is a failure too, never an empty ledger")

    def test_an_unreadable_stats_file_is_never_overwritten(self) -> None:
        self.short("1001", 1, published=datetime.now(UTC) - 12 * DAY)
        self.sign_in_file()
        (self.data / "stats.json").write_text('{"rows": [broken', encoding="utf-8")
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("stats file", result.stdout)
        self.assertEqual((self.data / "stats.json").read_text(), '{"rows": [broken')
        self.assertEqual((self.zernio.metrics_requests, self.reports()), ([], []), "nothing was read either")


class CronStepTest(StatsTestBase):
    def test_the_step_end_to_end_saves_both_platforms_prints_one_line_and_is_quiet_the_next_time(self) -> None:
        self.sign_in_file()
        now = datetime.now(UTC)
        self.short("1001", 1, published=now - 11 * DAY)
        self.short("1002", 2, published=now - 2 * DAY, synced=now)  # not due: neither platform is asked about it
        first = self.cli()
        self.assertEqual((first.returncode, first.stderr), (0, ""))
        self.assertTrue(first.stdout.startswith("Saved first-week numbers: 1 on YouTube, 1 on TikTok"), first.stdout)
        self.assertEqual({(r["id"], r["platform"]) for r in self.rows()}, {("1001", "youtube"), ("1001", "tiktok")})
        calls = (len(self.zernio.metrics_requests), len(self.reports()))
        second = self.cli()
        self.assertEqual((second.returncode, second.stdout, second.stderr), (0, "", ""))
        self.assertEqual((len(self.zernio.metrics_requests), len(self.reports())), calls)
        for secret in SECRETS:
            self.assertNotIn(secret, (self.data / "stats.json").read_text())
        self.assertFalse((self.data / "logs" / "stats-error.log").exists())

    def test_an_unexpected_failure_is_one_safe_line_and_exit_1(self) -> None:
        boom = RuntimeError(f"it broke near {KEY}")
        out = io.StringIO()
        with mock.patch.object(stats, "run", side_effect=boom), contextlib.redirect_stdout(out):
            code = stats.main(["--config", str(self.cfg_path)])
        self.assertEqual(code, 1)
        self.assertRegex(out.getvalue(), r"^The Shorts stats step failed unexpectedly at \w+\.py:\d+: RuntimeError: it broke near \[redacted\]\n$")
        self.assertNotIn(KEY, out.getvalue())
        self.assertNotIn(KEY, (self.data / "logs" / "stats-error.log").read_text())

    def test_a_bad_config_is_exit_2(self) -> None:
        bad = self.tmp / "bad.json"
        bad.write_text("{", encoding="utf-8")
        result = subprocess.run([sys.executable, "-B", str(STATS), "--config", str(bad)], env=self.env(), capture_output=True,
                                text=True, timeout=RUN_TIMEOUT_S)
        self.assertEqual(result.returncode, 2)
        self.assertIn("can't start", result.stdout)


class SummaryTest(StatsTestBase):
    def seeded(self, count: int = 3) -> None:
        for n in range(1, count + 1):
            self.short(f"{1000 + n}", n, published=PUBLISHED + n * DAY, views=n * 10, averageViewPercentage=50 + n,
                       averageViewDuration=float(n), title=f"Short number {n}")
            self.zernio.rows[-1]["metrics"].update(completionRate=n / 100, averageWatchTime=n * 1000)
        self.run_at(PUBLISHED + (count + 20) * DAY)

    def test_each_short_is_printed_next_to_the_median_of_the_last_10_in_plain_numbers(self) -> None:
        self.seeded(3)
        lines = stats.summary_lines(self.store())
        self.assertEqual(lines[0], "YouTube: 3 Shorts saved. Median of the last 3: views 20, avg % viewed 52, avg watch time 2 s")
        self.assertEqual(lines[1], "  1003  2026-12-23  views 30 (median 20)  avg % viewed 53 (median 52)  "
                                   "avg watch time 3 s (median 2 s)  [late]  “Short number 3”")
        self.assertEqual([line.split()[0] for line in lines[1:4]], ["1003", "1002", "1001"], "newest first")
        tiktok = next(i for i, line in enumerate(lines) if line.startswith("TikTok:"))
        self.assertEqual(lines[tiktok], "TikTok: 3 Shorts saved. Median of the last 3: views 20, completion % 2, avg watch time 2 s")
        self.assertIn("completion % 3 (median 2)  avg watch time 3 s (median 2 s)", lines[tiktok + 1],
                      "completionRate 0.03 is shown as 3 %, averageWatchTime 3000 ms as 3 s")
        for line in lines:
            for judgment in ("above", "below", "better", "worse", "good", "bad", "winner"):
                self.assertNotIn(judgment, line)

    def test_the_median_covers_the_last_10_only(self) -> None:
        for n in range(1, 13):
            self.short(f"{1000 + n}", n, published=PUBLISHED + n * timedelta(hours=1), views=n)
        self.run_at(PUBLISHED + 40 * DAY)
        first = stats.summary_lines(self.store())[0]
        self.assertEqual(first, "YouTube: 12 Shorts saved. Median of the last 10: views 7.5, avg % viewed 143.7, avg watch time 14.2 s",
                         "views 3..12 -> 7.5; the two oldest (1 and 2) are left out")

    def test_nothing_saved_yet_and_missing_numbers_are_said_plainly(self) -> None:
        self.assertEqual(stats.summary_lines({"rows": []}), ["YouTube: no snapshots saved yet.", "TikTok: no snapshots saved yet."])
        row = {"id": "9", "platform": "youtube", "publishedAt": "2026-12-20T00:00:00.000Z", "title": "T", "late": False,
               "metrics": {"views": 5, "averageViewPercentage": None}, "stayedToWatch": 61.5, "lengthSeconds": 18.4}
        lines = stats.summary_lines({"rows": [row]})
        self.assertEqual(lines[1], "  9  2026-12-20  18.4 s long  views 5 (median 5)  avg % viewed - (median -)  "
                                   "avg watch time - (median -)  [stayed to watch 61.5]  “T”")

    def test_summary_through_the_cron_entry_reads_only_the_file(self) -> None:
        self.seeded(2)
        before = (self.data / "stats.json").read_bytes()
        dead = {"SHORTS_ZERNIO_ORIGIN": "http://127.0.0.1:9", "SHORTS_YT_ANALYTICS_ORIGIN": "http://127.0.0.1:9",
                "SHORTS_YT_API_ORIGIN": "http://127.0.0.1:9", "SHORTS_YT_TOKEN_ORIGIN": "http://127.0.0.1:9"}
        calls = (len(self.zernio.requests), len(self.google.requests))
        result = self.cli("--summary", env=self.env(**dead))
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertTrue(result.stdout.startswith("YouTube: 2 Shorts saved."), result.stdout)
        self.assertEqual((self.data / "stats.json").read_bytes(), before)
        self.assertEqual((len(self.zernio.requests), len(self.google.requests)), calls)

    def test_summary_with_no_file_says_so_and_a_damaged_file_is_exit_1(self) -> None:
        self.assertEqual(self.cli("--summary").stdout.splitlines(), ["YouTube: no snapshots saved yet.", "TikTok: no snapshots saved yet."])
        (self.data / "stats.json").write_text("[1]", encoding="utf-8")
        self.assertEqual(self.cli("--summary").returncode, 1)


if __name__ == "__main__":
    unittest.main()
