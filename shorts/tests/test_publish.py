#!/usr/bin/env python3
"""Publisher behaviour: publish.py runs as a real subprocess against FakeZernio and a fake http review
queue on 127.0.0.1, with throwaway data, media and env-file folders. Nothing here
can reach zernio.com, a real review queue or the real env file.

every run reads its own config.json in the temp folder (SHORTS_CONFIG). The publisher reads only the
youtubeShorts block, so a test config holds nothing else and no live path; by default it has no block at all, so
every older test here still describes a config without tags or a playlist. YouTubeSettingsTest reads the shipped
config.json, read only.

Run (bytecode-prefix safe):
  env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    python3 -B -m unittest discover -s shorts/tests -p 'test_publish*.py'
"""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

TESTS = Path(__file__).resolve().parent
PUBLISH = TESTS.parent / "publish.py"
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TESTS.parent))
import publish  # noqa: E402  (in-process only for the youtubeShorts rules; every run is a subprocess)
import zernio  # noqa: E402
from stream_fixtures import make_config  # noqa: E402
from test_zernio import EXAMPLE_TAGS, KEY, EXAMPLE_PLAYLIST, FakeZernio, default_accounts  # noqa: E402

NOW = datetime.now(timezone.utc)
TITLE = "The bot rewrote the whole menu"
POSTED_ALL = f"Posted “{TITLE}” to YouTube, TikTok, Instagram and X"
NOT_IN_FOLDER = "the clip file is missing or outside the Shorts folder"


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def post_results_problem(results: object, record: dict) -> str | None:
    """postResults as validates it: target -> {status, url?, error?, at}."""
    if not isinstance(results, dict):
        return "postResults must be an object"
    for target, item in results.items():
        if target not in record.get("shortTargets", []):
            return f"postResults.{target} is not one of the Short's targets"
        if not isinstance(item, dict) or set(item) - {"status", "url", "error", "at"}:
            return f"postResults.{target} has unexpected fields"
        if item.get("status") not in ("pending", "posted", "failed") or not isinstance(item.get("at"), str):
            return f"postResults.{target} needs a status and at"
        if "url" in item and not (isinstance(item["url"], str) and item["url"].startswith("https://")):
            return f"postResults.{target}.url must be https"
        if "error" in item and not (isinstance(item["error"], str) and len(item["error"]) <= 500):
            return f"postResults.{target}.error is too long"
    return None


class FakeReviewQueue:
    """GET/PUT /api/review-queue as a queue service answers these calls: PUT needs Content-Type
    application/json (local write boundary: 415), honours expectedStatus (409) and 404s unknown ids."""

    def __init__(self, posts: list[dict]):
        self.posts = {p["id"]: p for p in posts}
        self.requests: list[dict] = []
        self.put_errors: list[int] = []  # answer the next PUTs with these statuses
        self.status_after_get: str | None = None  # the creator changes the Short right after a read
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                fake.dispatch(self, "GET")

            def do_PUT(self) -> None:  # noqa: N802
                fake.dispatch(self, "PUT")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def puts(self) -> list[dict]:
        return [r for r in self.requests if r["method"] == "PUT"]

    @staticmethod
    def send(h, status: int, payload: dict) -> None:
        data = json.dumps(payload).encode("utf-8")
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def dispatch(self, h, method: str) -> None:
        raw = h.rfile.read(int(h.headers.get("Content-Length") or 0))
        headers = {k.lower(): v for k, v in h.headers.items()}
        body = json.loads(raw) if raw and "json" in headers.get("content-type", "") else None
        self.requests.append({"method": method, "path": h.path, "headers": headers, "body": body})
        if h.path != "/api/review-queue":
            return self.send(h, 404, {"error": "not found"})
        if method == "GET":
            self.send(h, 200, {"posts": list(self.posts.values()), "postsDigest": "fake"})
            if self.status_after_get:
                for post in self.posts.values():
                    post["status"] = self.status_after_get
                self.status_after_get = None
            return None
        if not headers.get("content-type", "").startswith("application/json"):
            return self.send(h, 415, {"error": "invalid_content_type"})
        if self.put_errors:
            return self.send(h, self.put_errors.pop(0), {"error": "Failed to update post"})
        record = self.posts.get((body or {}).get("id"))
        if record is None:
            return self.send(h, 404, {"error": "Post not found"})
        if "expectedStatus" in body and body["expectedStatus"] != record["status"]:
            return self.send(h, 409, {"error": "Post status changed", "expectedStatus": body["expectedStatus"],
                                      "currentStatus": record["status"]})
        problem = post_results_problem(body.get("postResults"), record) if "postResults" in body else None
        if problem:
            return self.send(h, 400, {"error": problem})
        for field in ("status", "postedAt", "postResults"):
            if field in body:
                record[field] = body[field]
        return self.send(h, 200, {"post": record})


class PublisherTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="publish-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = self.tmp / "data" / "shorts"
        self.media = self.tmp / "content-library" / "shorts"
        self.clip = self.media / "yt-abc123" / "clip_01.mp4"
        self.clip.parent.mkdir(parents=True)
        self.clip.write_bytes(os.urandom(120_000))
        self.env_file = self.tmp / "settings.env"
        self.config = self.tmp / "config.json"
        self.rq: FakeReviewQueue | None = None
        self.youtube: object = None
        self.write_config(None)
        self.use_zernio()

    def write_config(self, youtube: object) -> None:
        """The run's config.json: a full config (the queue is the fake queue once one is serving), with the
        youtubeShorts block when given (None: a config without one)."""
        self.youtube = youtube
        url = self.rq.url + "/api/review-queue" if self.rq else "http://127.0.0.1:9/api/review-queue"
        make_config(self.tmp, contentQueueUrl=url, dataDir=str(self.data), mediaRoot=str(self.media))
        raw = json.loads(self.config.read_text(encoding="utf-8"))
        raw.pop("youtubeShorts", None)
        if youtube is not None:
            raw["youtubeShorts"] = youtube
        self.config.write_text(json.dumps(raw), encoding="utf-8")

    def use_zernio(self, **options) -> FakeZernio:
        self.zernio = FakeZernio(**options)
        self.addCleanup(self.zernio.close)
        return self.zernio

    def serve(self, *records: dict) -> FakeReviewQueue:
        self.rq = FakeReviewQueue(list(records))
        self.addCleanup(self.rq.close)
        self.write_config(self.youtube)  # the config now names the fake queue
        return self.rq

    def short(self, rid: str = "cq-101", **fields) -> dict:
        record = {"id": rid, "platform": "shorts", "postType": "short", "title": TITLE,
                  "content": "I asked the bot for one tweak and it rewrote the whole menu #buildinpublic",
                  "status": "scheduled", "approvedBy": "Human", "approvedAt": iso(NOW - timedelta(hours=1)),
                  "scheduledFor": iso(NOW - timedelta(minutes=5)), "createdBy": "shorts-pipeline", "slopScore": 18,
                  "videoPath": str(self.clip), "shortTargets": ["youtube", "tiktok", "instagram", "x"],
                  "sourceUrl": "https://www.youtube.com/watch?v=abc123&t=2472s", "postedAt": None}
        record.update(fields)
        return record

    def publisher_env(self, key: str | None = KEY, key_in_file: bool = False) -> dict:
        env = {"HOME": str(self.tmp), "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "TMPDIR": str(self.tmp),
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1",
               "SHORTS_DATA_DIR": str(self.data), "SHORTS_MEDIA_ROOT": str(self.media),
               "SHORTS_ENV_FILE": str(self.env_file), "SHORTS_ZERNIO_ORIGIN": self.zernio.url,
               "SHORTS_CONFIG": str(self.config)}
        if key and key_in_file:
            self.env_file.write_text(f"OTHER_SETTING=1\nZERNIO_API_KEY={key}\n")
        elif key:
            env["ZERNIO_API_KEY"] = key
        return env

    def run_publisher(self, key: str | None = KEY, key_in_file: bool = False) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-B", str(PUBLISH)], env=self.publisher_env(key, key_in_file),
                              capture_output=True, text=True, timeout=120)

    def lines(self, result: subprocess.CompletedProcess) -> list[str]:
        return result.stdout.strip().splitlines()

    def ledger(self) -> dict:
        return json.loads((self.data / "publish-ledger.json").read_text())

    def status(self) -> dict:
        return json.loads((self.data / "accounts-status.json").read_text())

    def seed_ledger(self, entry: dict, rid: str = "cq-101") -> None:
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "publish-ledger.json").write_text(json.dumps({"version": 1, "records": {rid: entry}}))

    def assertQuiet(self, result: subprocess.CompletedProcess) -> None:  # noqa: N802
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))


class Publishing(PublisherTest):
    def test_posts_a_due_short_to_every_connected_target(self) -> None:
        rq = self.serve(self.short())
        result = self.run_publisher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.lines(result), [POSTED_ALL])
        self.assertEqual(result.stderr, "")
        self.assertEqual(len(self.zernio.calls("POST", "/api/v1/media/presign")), 1)
        self.assertEqual(len(self.zernio.uploads), 1)  # one upload serves every Target
        creates = self.zernio.creates()
        self.assertEqual([c["body"]["platforms"][0]["platform"] for c in creates],
                         ["youtube", "tiktok", "instagram", "twitter"])
        media = creates[0]["body"]["mediaItems"]
        self.assertTrue(all(c["body"]["mediaItems"] == media for c in creates))
        self.assertTrue(media[0]["url"].startswith(self.zernio.url + "/media/"))
        keys = [c["headers"]["idempotency-key"] for c in creates]
        self.assertEqual(len(set(keys)), 4)
        self.assertTrue(all(c["headers"]["x-request-id"] == c["headers"]["idempotency-key"] for c in creates))
        [put] = rq.puts()
        self.assertEqual(put["headers"]["content-type"], "application/json")
        self.assertEqual(put["body"]["expectedStatus"], "scheduled")
        self.assertEqual(put["body"]["status"], "posted")
        self.assertRegex(put["body"]["postedAt"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        results = put["body"]["postResults"]
        self.assertEqual(list(results), ["youtube", "tiktok", "instagram", "x"])
        for item in results.values():
            self.assertEqual(item["status"], "posted")
            self.assertTrue(item["url"].startswith("https://"))
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")
        status = self.status()
        self.assertEqual((status["zernioConnected"], status["lastError"]), (True, None))
        self.assertEqual(status["accounts"], [{"target": "youtube", "handle": "examplechannel"},
                                              {"target": "tiktok", "handle": "exampletok"},
                                              {"target": "instagram", "handle": "example.reels"},
                                              {"target": "x", "handle": "examplex"}])
        self.assertQuiet(self.run_publisher())  # a second run has nothing to do
        self.assertEqual(len(self.zernio.creates()), 4)
        self.assertEqual(len(rq.puts()), 1)

    def test_r5_a_short_with_its_own_description_posts_the_content_everywhere_and_the_title_only_to_youtube(self) -> None:
        """the post text is the record's `content` (description, a new
        line, the hashtag line; ), the title is YouTube's title only, and nothing rebuilds the text from the title."""
        content = ("Caught my AI about to redo 40 minutes of work every night. Do you check your AI's logic?\n"
                   "#AIAgents #AgenticAI #BuildInPublic")
        self.serve(self.short(content=content))
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [POSTED_ALL])
        bodies = {c["body"]["platforms"][0]["platform"]: c["body"] for c in self.zernio.creates()}
        self.assertEqual({platform: body["content"] for platform, body in bodies.items()},
                         {"youtube": content, "tiktok": content, "instagram": content, "twitter": content})
        self.assertEqual(bodies["youtube"]["platforms"][0]["platformSpecificData"]["title"], TITLE)
        for platform in ("tiktok", "instagram", "twitter"):
            self.assertNotIn(TITLE, json.dumps(bodies[platform]))

    def test_targets_without_an_account_are_marked_not_connected(self) -> None:
        self.use_zernio(accounts=[default_accounts()[0]])  # only YouTube is connected
        rq = self.serve(self.short())
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [f"Posted “{TITLE}” to YouTube",
                                              f"Couldn't post “{TITLE}” to TikTok, Instagram and X: not connected"])
        self.assertEqual([c["body"]["platforms"][0]["platform"] for c in self.zernio.creates()], ["youtube"])
        results = rq.puts()[0]["body"]["postResults"]
        for target in ("tiktok", "instagram", "x"):
            self.assertEqual((results[target]["status"], results[target]["error"]), ("failed", "not connected"))
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")

    def test_one_target_failing_leaves_the_others_posted(self) -> None:
        self.zernio.outcomes["instagram"] = ("failed", "Media processing failed: video too short for Reels")
        self.zernio.create_script.append(("twitter", "respond", 402, {
            "error": "Insufficient balance", "code": "insufficient_balance",
            "funding_url": "https://zernio.com/dashboard/billing"}))
        rq = self.serve(self.short())
        result = self.run_publisher()
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertEqual(self.lines(result), [
            f"Posted “{TITLE}” to YouTube and TikTok",
            f"Couldn't post “{TITLE}” to Instagram: Media processing failed: video too short for Reels",
            f"Couldn't post “{TITLE}” to X: Insufficient balance"])
        body = rq.puts()[0]["body"]
        self.assertEqual(body["status"], "posted")
        self.assertEqual(body["postResults"]["instagram"]["status"], "failed")
        self.assertEqual(body["postResults"]["x"]["error"], "Insufficient balance")
        self.assertQuiet(self.run_publisher())
        self.assertEqual(len(self.zernio.creates()), 4)

    def test_pending_post_is_polled_until_it_finishes(self) -> None:
        self.zernio.outcomes["tiktok"] = "uploading"  # TikTok processes for a while (docs: up to 48 h)
        rq = self.serve(self.short())
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Posted “{TITLE}” to YouTube, Instagram and X"])
        body = rq.puts()[0]["body"]
        self.assertEqual((body["status"], body["postResults"]["tiktok"]["status"]), ("posted", "pending"))
        tiktok_id = self.ledger()["records"]["cq-101"]["targets"]["tiktok"]["postId"]
        polls = lambda: len(self.zernio.calls("GET", f"/api/v1/posts/{tiktok_id}"))  # noqa: E731

        self.assertQuiet(self.run_publisher())  # still uploading: one poll, nothing to say or save
        self.assertEqual((polls(), len(rq.puts())), (1, 1))

        self.zernio.set_entry(tiktok_id, status="published")  # live, but TikTok's link comes later
        third = self.run_publisher()
        self.assertEqual(self.lines(third), [f"Posted “{TITLE}” to TikTok"])
        tiktok = rq.puts()[-1]["body"]["postResults"]["tiktok"]
        self.assertEqual(tiktok["status"], "posted")
        self.assertNotIn("url", tiktok)
        self.assertEqual(rq.puts()[-1]["body"]["expectedStatus"], "posted")

        self.zernio.set_entry(tiktok_id, platformPostUrl="https://www.tiktok.com/@exampletok/video/99")
        self.assertQuiet(self.run_publisher())  # the link is saved without another announcement
        self.assertEqual(rq.puts()[-1]["body"]["postResults"]["tiktok"]["url"],
                         "https://www.tiktok.com/@exampletok/video/99")
        before = (polls(), len(rq.puts()))
        self.assertQuiet(self.run_publisher())
        self.assertEqual((polls(), len(rq.puts())), before)  # finished: no more polling

    def test_accepted_202_is_polled_until_published(self) -> None:
        # Zernio idempotency guide, layer 2: 202 with only postId while the post is still saving.
        saving = "65f1c0a9e2b5af0012ab3999"
        self.zernio.posts[saving] = {"_id": saving, "status": "publishing",
                                     "platforms": [{"platform": "youtube", "status": "processing"}]}
        self.zernio.create_script.append(("youtube", "respond", 202, {"postId": saving}))
        rq = self.serve(self.short(shortTargets=["youtube"]))
        self.assertQuiet(self.run_publisher())
        self.assertEqual(rq.puts()[0]["body"]["postResults"]["youtube"]["status"], "pending")
        self.assertNotIn("status", rq.puts()[0]["body"])  # nothing posted yet
        self.assertEqual(self.ledger()["records"]["cq-101"]["targets"]["youtube"]["postId"], saving)
        self.zernio.set_entry(saving, status="published", platformPostUrl="https://www.youtube.com/shorts/yt202")
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to YouTube"])
        last = rq.puts()[-1]["body"]
        self.assertEqual((last["status"], last["postResults"]["youtube"]["url"]),
                         ("posted", "https://www.youtube.com/shorts/yt202"))
        self.assertEqual(len(self.zernio.creates()), 1)

    def test_duplicate_409_adopts_zernio_existing_post(self) -> None:
        existing = "65f1c0a9e2b5af0012ab34cd"
        self.zernio.posts[existing] = {"_id": existing, "status": "published", "platforms": [
            {"platform": "youtube", "status": "published", "platformPostUrl": "https://www.youtube.com/shorts/old1"}]}
        self.zernio.create_script.append(("youtube", "respond", 409, {
            "error": "This exact content is already scheduled, publishing, or posted on this account.",
            "details": {"accountId": "66b2e19d8c3f5a7e9d0b1c01", "platform": "youtube", "existingPostId": existing}}))
        rq = self.serve(self.short(shortTargets=["youtube"]))
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [f"Posted “{TITLE}” to YouTube"])
        self.assertEqual(rq.puts()[0]["body"]["postResults"]["youtube"]["url"], "https://www.youtube.com/shorts/old1")
        self.assertEqual(self.ledger()["records"]["cq-101"]["targets"]["youtube"]["postId"], existing)
        self.assertEqual(len(self.zernio.posts), 1)

    def test_still_processing_409_is_retried_with_the_same_key(self) -> None:
        self.zernio.create_script.append(("youtube", "respond", 409, {
            "error": "A request with this key is still being processed", "code": "idempotency_conflict"}))
        self.serve(self.short(shortTargets=["youtube"]))
        self.assertEqual(self.lines(self.run_publisher()), [
            f"Couldn't post “{TITLE}” to YouTube yet, will try again: A request with this key is still being processed"])
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to YouTube"])
        first, second = self.zernio.creates()
        self.assertEqual(first["headers"]["idempotency-key"], second["headers"]["idempotency-key"])

    def test_a_backlog_posts_two_shorts_per_run_oldest_first(self) -> None:
        self.serve(self.short("cq-3", title="Third", scheduledFor=iso(NOW - timedelta(hours=1)), shortTargets=["youtube"]),
                   self.short("cq-1", title="First", scheduledFor=iso(NOW - timedelta(hours=3)), shortTargets=["youtube"]),
                   self.short("cq-2", title="Second", scheduledFor=iso(NOW - timedelta(hours=2)), shortTargets=["youtube"]))
        self.assertEqual(self.lines(self.run_publisher()), ["Posted “First” to YouTube", "Posted “Second” to YouTube"])
        self.assertEqual(self.lines(self.run_publisher()), ["Posted “Third” to YouTube"])


class PerTargetRecords(PublisherTest):
    """the clip job queues a Short as one record per Target (YouTube at the slot, TikTok 10 minutes later),
    each with its own words and both pointing at the one clip file. Each record is posted to its own Target only, with
    its own text, and nothing the publisher does removes, moves or rewrites the file the other record still needs."""

    YOUTUBE_TEXT = "One bad push took the whole site down for a minute.\nThe fix was a single missing line.\n" \
                   "#AICoding #Debugging #BuildInPublic"
    TIKTOK_TEXT = "The whole site went dark over one missing line\nhow to find the one line that broke a deploy\n" \
                  "#AICoding #Debugging #BuildInPublic #AIAgents"

    def records(self) -> tuple[dict, dict]:
        return (self.short("cq-201", content=self.YOUTUBE_TEXT, shortTargets=["youtube"],
                           scheduledFor=iso(NOW - timedelta(minutes=15))),
                self.short("cq-202", content=self.TIKTOK_TEXT, shortTargets=["tiktok"],
                           scheduledFor=iso(NOW - timedelta(minutes=5))))

    def test_each_record_posts_its_own_words_to_its_own_target_and_the_shared_clip_stays(self) -> None:
        before = (self.clip.read_bytes(), self.clip.stat().st_ino)
        rq = self.serve(*self.records())
        result = self.run_publisher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.lines(result), [f"Posted “{TITLE}” to YouTube", f"Posted “{TITLE}” to TikTok"])
        bodies = {c["body"]["platforms"][0]["platform"]: c["body"] for c in self.zernio.creates()}
        self.assertEqual({platform: body["content"] for platform, body in bodies.items()},
                         {"youtube": self.YOUTUBE_TEXT, "tiktok": self.TIKTOK_TEXT})
        self.assertEqual(bodies["youtube"]["platforms"][0]["platformSpecificData"]["title"], TITLE)
        self.assertNotIn(TITLE, json.dumps(bodies["tiktok"]))
        self.assertEqual(len(self.zernio.uploads), 2, "each record uploads the clip it points to")
        self.assertEqual((self.clip.read_bytes(), self.clip.stat().st_ino), before, "the shared clip file is untouched")
        self.assertEqual({put["body"]["id"]: list(put["body"]["postResults"]) for put in rq.puts()},
                         {"cq-201": ["youtube"], "cq-202": ["tiktok"]})
        self.assertEqual((rq.posts["cq-201"]["status"], rq.posts["cq-202"]["status"]), ("posted", "posted"))

    def test_a_record_posted_first_never_takes_the_file_from_the_one_still_waiting(self) -> None:
        youtube, tiktok = self.records()
        now = datetime.now(timezone.utc)  # when this test runs: the import-time NOW can be minutes old by now
        tiktok["scheduledFor"] = iso(now + timedelta(minutes=10))  # not due yet: the next run's
        rq = self.serve(youtube, tiktok)
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to YouTube"])
        self.assertTrue(self.clip.is_file(), "the TikTok record's clip is still there after YouTube's was posted")
        rq.posts["cq-202"]["scheduledFor"] = iso(now - timedelta(minutes=1))
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to TikTok"])
        self.assertEqual([c["body"]["platforms"][0]["platform"] for c in self.zernio.creates()], ["youtube", "tiktok"])
        self.assertTrue(self.clip.is_file())


class Guards(PublisherTest):
    """Negative controls: each test fails when its guard is removed (evidence/negative-controls.log)."""

    def test_without_a_key_nothing_is_requested_or_printed(self) -> None:
        rq = self.serve(self.short())
        self.env_file.write_text("OTHER_SETTING=1\n")
        self.assertQuiet(self.run_publisher(key=None))
        self.assertEqual(self.zernio.requests, [])
        self.assertEqual(rq.requests, [])
        status = self.status()
        self.assertEqual((status["zernioConnected"], status["lastError"], status["accounts"]), (False, None, []))

    def test_unapproved_short_is_never_posted(self) -> None:
        rq = self.serve(self.short("cq-1", approvedBy=None), self.short("cq-2", approvedBy="  "))
        self.assertQuiet(self.run_publisher())
        self.assertEqual(self.zernio.calls("POST", "/api/v1/media/presign"), [])
        self.assertEqual(self.zernio.creates(), [])
        self.assertEqual(rq.puts(), [])

    def test_withdrawn_approval_stops_a_resend(self) -> None:
        self.serve(self.short("cq-1", shortTargets=["youtube"], approvedBy=""),
                   self.short("cq-2", shortTargets=["youtube"], approvedBy=None, status="posted"))
        sent = iso(NOW - timedelta(hours=1))
        self.data.mkdir(parents=True)
        (self.data / "publish-ledger.json").write_text(json.dumps({"version": 1, "records": {
            rid: {"startedAt": sent, "title": TITLE, "content": "caption", "synced": True,
                  "mediaUrl": f"{self.zernio.url}/media/temp/9_clip_01.mp4",
                  "targets": {"youtube": {"status": "new", "accountId": "66b2e19d8c3f5a7e9d0b1c01",
                                          "requestId": f"0f9b7c52-1111-4000-8000-00000000000{n}",
                                          "sentAt": sent, "at": sent}}}
            for n, rid in enumerate(("cq-1", "cq-2"))}}))
        self.assertQuiet(self.run_publisher())
        self.assertEqual(self.zernio.creates(), [])

    def test_unsent_target_is_resent_after_another_target_posted(self) -> None:
        self.zernio.create_script.append(("tiktok", "drop"))  # YouTube posts; TikTok's answer is lost
        rq = self.serve(self.short(shortTargets=["youtube", "tiktok"]))
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Posted “{TITLE}” to YouTube", f"Couldn't post “{TITLE}” to TikTok yet, "
                                             "will try again: couldn't reach Zernio"])
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")  # still owes TikTok its retry
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [f"Posted “{TITLE}” to TikTok"])
        tiktok = [c for c in self.zernio.creates() if c["body"]["platforms"][0]["platform"] == "tiktok"]
        self.assertEqual([c["headers"]["idempotency-key"] for c in tiktok], [tiktok[0]["headers"]["idempotency-key"]] * 2)
        self.assertEqual(len(self.zernio.posts), 2)  # one post per Target, none twice
        self.assertEqual(rq.posts["cq-101"]["postResults"]["tiktok"]["status"], "posted")

    def test_poll_after_a_conflict_keeps_the_creators_draft(self) -> None:
        # The creator moves the Short back to draft while TikTok is still processing.
        self.zernio.outcomes["tiktok"] = "uploading"
        rq = self.serve(self.short(shortTargets=["tiktok"]))
        rq.status_after_get = "draft"
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Couldn't save the result for “{TITLE}” in the review queue: "
                                             "the Short changed there while it was posting"])
        self.assertEqual(rq.posts["cq-101"]["status"], "draft")
        tiktok_id = self.ledger()["records"]["cq-101"]["targets"]["tiktok"]["postId"]
        self.zernio.set_entry(tiktok_id, status="published", platformPostUrl="https://www.tiktok.com/@exampletok/video/7")
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [f"Posted “{TITLE}” to TikTok"])
        last = rq.puts()[-1]["body"]
        self.assertEqual(last["expectedStatus"], "draft")
        self.assertNotIn("status", last)
        self.assertNotIn("postedAt", last)
        self.assertEqual(rq.posts["cq-101"]["status"], "draft")  # the creator's change stands
        self.assertEqual(rq.posts["cq-101"]["postResults"]["tiktok"]["url"], "https://www.tiktok.com/@exampletok/video/7")
        self.assertQuiet(self.run_publisher())
        self.assertEqual(len(self.zernio.creates()), 1)

    def test_poll_after_approval_was_withdrawn_keeps_the_status(self) -> None:
        self.zernio.outcomes["tiktok"] = "uploading"
        rq = self.serve(self.short(shortTargets=["tiktok"]))
        self.assertQuiet(self.run_publisher())  # TikTok is still processing: the record stays scheduled
        rq.posts["cq-101"]["approvedBy"] = ""  # approval withdrawn while the post is in flight
        tiktok_id = self.ledger()["records"]["cq-101"]["targets"]["tiktok"]["postId"]
        self.zernio.set_entry(tiktok_id, status="published")
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to TikTok"])
        self.assertNotIn("status", rq.puts()[-1]["body"])
        self.assertEqual(rq.posts["cq-101"]["status"], "scheduled")
        self.assertEqual(rq.posts["cq-101"]["postResults"]["tiktok"]["status"], "posted")

    def test_upload_failure_is_said_once_retried_and_stopped_after_three_tries(self) -> None:
        rq = self.serve(self.short(shortTargets=["youtube", "x"]))
        self.zernio.presign_error = (503, {"error": "Upstream unavailable"})  # try 1: presign fails
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Couldn't post “{TITLE}” to YouTube and X yet, will try again: "
                                             "Zernio had a problem on its side (HTTP 503)"])
        self.zernio.presign_error = None
        self.zernio.upload_error = (403, {"error": "AccessDenied"})  # tries 2 and 3: storage refuses the clip
        self.assertQuiet(self.run_publisher())  # already said
        third = self.run_publisher()
        final = "uploading the clip to Zernio failed (HTTP 403); stopped after 3 tries"
        self.assertEqual(self.lines(third), [f"Couldn't post “{TITLE}” to YouTube and X: {final}"])
        self.assertQuiet(self.run_publisher())  # stopped: no fourth try
        self.assertEqual(len(self.zernio.calls("POST", "/api/v1/media/presign")), 3)
        self.assertEqual(len(self.zernio.uploads), 2)
        self.assertEqual(self.zernio.creates(), [])
        for target in ("youtube", "x"):
            result = rq.posts["cq-101"]["postResults"][target]
            self.assertEqual((result["status"], result["error"]), ("failed", final))
        self.assertEqual(rq.posts["cq-101"]["status"], "scheduled")

    def test_send_failure_is_said_once_retried_and_stopped_after_three_tries(self) -> None:
        for _ in range(3):  # Zernio answers 503 and makes no TikTok post, three times
            self.zernio.create_script.append(("tiktok", "respond", 503, {"error": "Service unavailable"}))
        rq = self.serve(self.short(shortTargets=["youtube", "tiktok"]))
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Posted “{TITLE}” to YouTube",
                                             f"Couldn't post “{TITLE}” to TikTok yet, will try again: "
                                             "Zernio had a problem on its side (HTTP 503)"])
        self.assertQuiet(self.run_publisher())  # already said
        third = self.run_publisher()
        final = "Zernio had a problem on its side (HTTP 503); stopped after 3 tries"
        self.assertEqual(self.lines(third), [f"Couldn't post “{TITLE}” to TikTok: {final}"])
        self.assertQuiet(self.run_publisher())  # stopped: no fourth try
        tiktok = [c for c in self.zernio.creates() if c["body"]["platforms"][0]["platform"] == "tiktok"]
        self.assertEqual(len(tiktok), 3)
        self.assertEqual(len({c["headers"]["idempotency-key"] for c in tiktok}), 1)  # one request id for every try
        self.assertEqual((len(self.zernio.posts), len(self.zernio.uploads)), (1, 1))
        result = rq.posts["cq-101"]["postResults"]["tiktok"]
        self.assertEqual((result["status"], result["error"]), ("failed", final))
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")  # YouTube's post stands

    def test_failure_is_reported_once_even_when_saving_it_failed(self) -> None:
        rq = self.serve(self.short(videoPath=str(self.tmp / "missing.mp4"), shortTargets=["youtube"]))
        rq.put_errors.append(503)
        first = self.run_publisher()
        self.assertEqual((first.returncode, self.lines(first)), (1, [
            f"Couldn't post “{TITLE}” to YouTube: {NOT_IN_FOLDER}",
            f"Couldn't save the result for “{TITLE}” in the review queue (the review queue at {rq.url}/api/review-queue "
            "answered HTTP 503: Failed to update post)"]))
        self.assertQuiet(self.run_publisher())  # the save is retried quietly; nothing is said twice
        self.assertEqual(rq.posts["cq-101"]["postResults"]["youtube"]["error"], NOT_IN_FOLDER)

    def test_short_not_yet_due_is_never_posted(self) -> None:
        rq = self.serve(self.short("cq-1", scheduledFor=iso(NOW + timedelta(hours=2))),
                        self.short("cq-2", status="draft"), self.short("cq-3", status="approved"),
                        self.short("cq-4", scheduledFor="not a date"))
        self.assertQuiet(self.run_publisher())
        self.assertEqual(self.zernio.calls("POST", "/api/v1/media/presign"), [])
        self.assertEqual(self.zernio.creates(), [])
        self.assertEqual(rq.puts(), [])

    def test_uncertain_result_never_posts_the_same_short_twice(self) -> None:
        self.use_zernio(dedup=False)  # take Zernio's own 24-hour dedup out: the ledger alone must hold
        self.zernio.create_script.append(("youtube", "drop"))  # Zernio makes the post, the answer is lost
        self.serve(self.short(shortTargets=["youtube"]))
        first = self.run_publisher()
        self.assertEqual((first.returncode, self.lines(first)), (0, [
            f"Couldn't post “{TITLE}” to YouTube yet, will try again: couldn't reach Zernio"]))
        self.assertEqual(len(self.zernio.posts), 1)
        sent = self.ledger()["records"]["cq-101"]["targets"]["youtube"]
        self.assertIn("requestId", sent)
        self.assertNotIn("postId", sent)
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [f"Posted “{TITLE}” to YouTube"])
        self.assertEqual(len(self.zernio.posts), 1)  # the retry got the original post back
        first_call, second_call = self.zernio.creates()
        self.assertEqual(first_call["headers"]["idempotency-key"], second_call["headers"]["idempotency-key"])
        self.assertEqual(first_call["headers"]["x-request-id"], second_call["headers"]["x-request-id"])
        self.assertEqual(len(self.zernio.uploads), 1)

    def test_crash_mid_request_never_posts_twice(self) -> None:
        self.use_zernio(dedup=False)  # the ledger alone must hold
        self.zernio.create_script.append(("youtube", "hang"))  # Zernio makes the post and holds the answer
        self.serve(self.short(shortTargets=["youtube"]))
        proc = subprocess.Popen([sys.executable, "-B", str(PUBLISH)], env=self.publisher_env(),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        deadline = time.monotonic() + 60
        while not self.zernio.posts and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(len(self.zernio.posts), 1)
        proc.kill()  # the publisher dies while its request is in flight
        proc.wait(timeout=30)
        self.zernio.release.set()
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [f"Posted “{TITLE}” to YouTube"])
        self.assertEqual(len(self.zernio.posts), 1)
        first_call, second_call = self.zernio.creates()
        self.assertEqual(first_call["headers"]["idempotency-key"], second_call["headers"]["idempotency-key"])

    def test_post_is_not_repeated_when_saving_the_result_failed(self) -> None:
        rq = self.serve(self.short(shortTargets=["youtube", "x"]))
        rq.put_errors.append(500)
        first = self.run_publisher()
        self.assertEqual(first.returncode, 1)
        self.assertEqual(self.lines(first), [f"Posted “{TITLE}” to YouTube and X",
                                             f"Couldn't save the result for “{TITLE}” in the review queue (the review queue at {rq.url}/api/review-queue "
                                             "answered HTTP 500: Failed to update post)"])
        self.assertQuiet(self.run_publisher())
        self.assertEqual(len(self.zernio.creates()), 2)  # the posts were not made again
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")

    def test_damaged_ledger_stops_all_posting(self) -> None:
        self.serve(self.short())
        self.data.mkdir(parents=True)
        (self.data / "publish-ledger.json").write_text("{not json")
        result = self.run_publisher()
        self.assertEqual(result.returncode, 1)
        self.assertIn("publish ledger is unreadable", result.stdout)
        self.assertEqual(self.zernio.calls("POST", "/api/v1/media/presign"), [])
        self.assertEqual(self.zernio.creates(), [])

    def test_unconfirmed_post_is_not_resent_after_the_safe_window(self) -> None:
        rq = self.serve(self.short(shortTargets=["youtube"]))
        long_ago = iso(NOW - timedelta(hours=21))
        self.seed_ledger({"startedAt": long_ago, "title": TITLE, "content": "caption", "synced": True,
                          "mediaUrl": f"{self.zernio.url}/media/temp/9_clip_01.mp4",
                          "targets": {"youtube": {"status": "new", "accountId": "66b2e19d8c3f5a7e9d0b1c01",
                                                  "requestId": "0f9b7c52-2222-4000-8000-000000000002",
                                                  "sentAt": long_ago, "at": long_ago}}})
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [f"Couldn't post “{TITLE}” to YouTube: Zernio never confirmed this "
                                              "post; check Zernio before posting it again"])
        self.assertEqual(self.zernio.creates(), [])
        self.assertEqual(rq.puts()[0]["body"]["postResults"]["youtube"]["status"], "failed")

    def test_clip_outside_the_media_root_is_never_uploaded(self) -> None:
        outside = self.tmp / "outside.mp4"
        outside.write_bytes(b"not a clip")
        secret = self.tmp / "secret.txt"
        secret.write_text("private")
        self.env_file.write_text("OTHER_SETTING=1\n")  # an existing file that is not a clip
        (self.media / "evil.mp4").symlink_to(secret)
        self.serve(self.short("cq-1", videoPath=str(outside), shortTargets=["youtube"]),
                   self.short("cq-2", videoPath=str(self.media / "evil.mp4"), shortTargets=["youtube"],
                              scheduledFor=iso(NOW - timedelta(minutes=4))))
        first = self.run_publisher()
        self.serve(self.short("cq-3", videoPath=str(self.media / ".." / ".." / "outside.mp4"), shortTargets=["youtube"]),
                   self.short("cq-4", videoPath=str(self.env_file), shortTargets=["youtube"],
                              scheduledFor=iso(NOW - timedelta(minutes=4))))
        second = self.run_publisher()
        self.assertEqual(self.lines(first) + self.lines(second),
                         [f"Couldn't post “{TITLE}” to YouTube: {NOT_IN_FOLDER}"] * 4)
        self.assertEqual(self.zernio.calls("POST", "/api/v1/media/presign"), [])
        self.assertEqual(self.zernio.uploads, [])

    def test_a_second_run_waits_for_the_first(self) -> None:
        rq = self.serve(self.short())
        self.data.mkdir(parents=True)
        lock = os.open(self.data / "publish.lock", os.O_RDWR | os.O_CREAT, 0o600)
        self.addCleanup(os.close, lock)
        fcntl.flock(lock, fcntl.LOCK_EX)
        self.assertQuiet(self.run_publisher())
        self.assertEqual(self.zernio.requests, [])
        self.assertEqual(rq.requests, [])

    def test_key_never_appears_in_output_status_ledger_or_queue(self) -> None:
        rq = self.serve(self.short(shortTargets=["youtube", "x"]))
        self.zernio.create_script.append(("twitter", "respond", 400, {"error": f"Invalid credentials for {KEY}"}))
        posted = self.run_publisher(key_in_file=True)
        self.assertEqual(self.lines(posted), [f"Posted “{TITLE}” to YouTube",
                                              f"Couldn't post “{TITLE}” to X: Invalid credentials for [redacted]"])
        self.zernio.accounts_error = (403, {"error": f"Key {KEY} has no access to this profile"})
        refused = self.run_publisher(key_in_file=True)
        self.assertEqual(self.lines(refused),
                         ["Couldn't check the Zernio accounts: Key [redacted] has no access to this profile."])
        written = [p.read_text() for p in self.data.iterdir() if p.is_file()]
        for text in [posted.stdout, posted.stderr, refused.stdout, refused.stderr, json.dumps(rq.requests),
                     json.dumps(self.zernio.requests), *written]:
            self.assertNotIn(KEY, text)
        self.assertTrue(all(r["auth"] == "ok" for r in self.zernio.requests if r["path"].startswith("/api/v1/")))
        self.assertFalse(any(u["authorization"] for u in self.zernio.uploads))


class Reporting(PublisherTest):
    def test_no_connected_accounts_posts_nothing_silently(self) -> None:
        self.use_zernio(accounts=[])
        rq = self.serve(self.short())
        self.assertQuiet(self.run_publisher())
        self.assertEqual(rq.requests, [])
        self.assertEqual(self.zernio.creates(), [])
        status = self.status()
        self.assertEqual((status["zernioConnected"], status["accounts"], status["lastError"]), (True, [], None))

    def test_zernio_outage_is_reported_once_and_posts_nothing(self) -> None:
        rq = self.serve(self.short())
        self.zernio.accounts_error = (503, {"error": "Upstream unavailable"})
        first = self.run_publisher()
        self.assertEqual((first.returncode, self.lines(first)),
                         (0, ["Couldn't check the Zernio accounts: Zernio had a problem on its side (HTTP 503)."]))
        self.assertEqual(self.status()["lastError"], "Zernio had a problem on its side (HTTP 503)")
        self.assertQuiet(self.run_publisher())  # same problem, already reported
        self.assertEqual(rq.requests, [])
        self.zernio.accounts_error = None
        self.assertEqual(self.lines(self.run_publisher()), [POSTED_ALL])
        self.assertIsNone(self.status()["lastError"])

    def test_rejected_key_says_to_connect_again(self) -> None:
        self.serve(self.short())
        self.zernio.accounts_error = (401, {"error": "Unauthorized"})
        result = self.run_publisher()
        self.assertEqual(self.lines(result), ["Couldn't check the Zernio accounts: Zernio rejected the API key. "
                                              "Run the Zernio connect step again."])
        status = self.status()
        self.assertEqual((status["zernioConnected"], status["accounts"]), (False, []))

    def test_queue_change_while_posting_is_reported_once(self) -> None:
        rq = self.serve(self.short(shortTargets=["youtube"]))
        rq.status_after_get = "draft"  # the creator moves it back to draft mid-run
        first = self.run_publisher()
        self.assertEqual((first.returncode, self.lines(first)), (0, [
            f"Posted “{TITLE}” to YouTube",
            f"Couldn't save the result for “{TITLE}” in the review queue: the Short changed there while it was posting"]))
        self.assertQuiet(self.run_publisher())
        self.assertEqual(len(self.zernio.creates()), 1)

    def test_unreachable_review_queue_is_a_real_failure(self) -> None:
        result = self.run_publisher()  # nothing listens on the queue address
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.lines(result), [
            "Couldn't read the review queue: the review queue at http://127.0.0.1:9/api/review-queue couldn't be reached"])
        self.assertEqual(self.zernio.creates(), [])


class YouTubeTagsAndPlaylist(PublisherTest):
    """the YouTube request carries config.json's youtubeShorts tags and playlistId, every other Target's
    request does not, and a config without them posts as before."""

    def test_the_youtube_request_carries_the_configured_tags_and_playlist_and_no_other_target_does(self) -> None:
        self.write_config({"tags": EXAMPLE_TAGS, "playlistId": EXAMPLE_PLAYLIST})
        rq = self.serve(self.short())
        result = self.run_publisher()
        self.assertEqual((result.returncode, self.lines(result), result.stderr), (0, [POSTED_ALL], ""))
        bodies = {c["body"]["platforms"][0]["platform"]: c["body"] for c in self.zernio.creates()}
        self.assertEqual(list(bodies), ["youtube", "tiktok", "instagram", "twitter"])
        youtube = bodies["youtube"]
        self.assertEqual(youtube.get("tags"), EXAMPLE_TAGS)  # all 23, in the configured order
        self.assertEqual(youtube["platforms"][0]["platformSpecificData"],
                         {"title": TITLE, "visibility": "public", "madeForKids": False, "playlistId": EXAMPLE_PLAYLIST})
        for platform in ("tiktok", "instagram", "twitter"):
            with self.subTest(platform=platform):
                self.assertNotIn("tags", bodies[platform])
                text = json.dumps(bodies[platform])
                self.assertNotIn("playlistId", text)
                self.assertNotIn(EXAMPLE_PLAYLIST, text)
                self.assertNotIn(EXAMPLE_TAGS[0], text)
        targets = self.ledger()["records"]["cq-101"]["targets"]
        self.assertEqual((targets["youtube"].get("tags"), targets["youtube"].get("playlistId")),
                         (EXAMPLE_TAGS, EXAMPLE_PLAYLIST))
        for target in ("tiktok", "instagram", "x"):
            self.assertFalse({"tags", "playlistId"} & set(targets[target]), target)
        self.assertNotIn(EXAMPLE_PLAYLIST, json.dumps(rq.puts()))  # the review queue gets results only

    def test_a_config_without_them_posts_as_before(self) -> None:
        for n, block in enumerate((None, {}, {"tags": [], "playlistId": ""}), 1):
            with self.subTest(block=block):
                self.write_config(block)
                self.serve(self.short(f"cq-{n}", shortTargets=["youtube", "tiktok"]))
                result = self.run_publisher()
                self.assertEqual((result.returncode, self.lines(result)),
                                 (0, [f"Posted “{TITLE}” to YouTube and TikTok"]))
                youtube, tiktok = (c["body"] for c in self.zernio.creates()[-2:])
                self.assertEqual(set(youtube), {"content", "mediaItems", "platforms", "publishNow"})
                self.assertEqual(youtube["platforms"][0]["platformSpecificData"],
                                 {"title": TITLE, "visibility": "public", "madeForKids": False})
                self.assertEqual(set(tiktok), {"content", "mediaItems", "platforms", "publishNow", "tiktokSettings"})
                sent = self.ledger()["records"][f"cq-{n}"]["targets"]["youtube"]
                self.assertFalse({"tags", "playlistId"} & set(sent))

    def test_a_short_keeps_the_tags_and_playlist_it_started_with(self) -> None:
        """A retry resends the first try's request under the same idempotency key, whatever config.json says by
        then; a config change reaches the Shorts that start after it."""
        self.use_zernio(dedup=False)
        self.zernio.create_script.append(("youtube", "drop"))  # Zernio makes the post, the answer is lost
        self.write_config({"tags": ["ai agents", "build in public"], "playlistId": EXAMPLE_PLAYLIST})
        rq = self.serve(self.short(shortTargets=["youtube"]))
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [f"Couldn't post “{TITLE}” to YouTube yet, will try again: couldn't reach Zernio"])
        changed = "PLchangedPlaylist01"
        self.write_config({"tags": EXAMPLE_TAGS, "playlistId": changed})
        rq.posts["cq-102"] = self.short("cq-102", shortTargets=["youtube"], scheduledFor=iso(NOW - timedelta(minutes=1)))
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [f"Posted “{TITLE}” to YouTube"] * 2)
        first_try, retry, newer = (c for c in self.zernio.creates())
        self.assertEqual(retry["headers"]["idempotency-key"], first_try["headers"]["idempotency-key"])
        for call in (first_try, retry):
            self.assertEqual(call["body"].get("tags"), ["ai agents", "build in public"])
            self.assertEqual(call["body"]["platforms"][0]["platformSpecificData"].get("playlistId"), EXAMPLE_PLAYLIST)
        self.assertEqual(newer["body"].get("tags"), EXAMPLE_TAGS)
        self.assertEqual(newer["body"]["platforms"][0]["platformSpecificData"].get("playlistId"), changed)
        self.assertEqual(len(self.zernio.posts), 2)

    def test_a_short_started_without_them_is_resent_without_them(self) -> None:
        """A Short the publisher started before config.json had the block (as on the day an update adds it) keeps
        its original request on a retry."""
        self.use_zernio(dedup=False)
        self.zernio.create_script.append(("youtube", "drop"))
        self.serve(self.short(shortTargets=["youtube"]))
        self.assertEqual(self.run_publisher().returncode, 0)
        self.write_config({"tags": EXAMPLE_TAGS, "playlistId": EXAMPLE_PLAYLIST})
        self.assertEqual(self.lines(self.run_publisher()), [f"Posted “{TITLE}” to YouTube"])
        first_try, retry = self.zernio.creates()
        self.assertEqual(retry["headers"]["idempotency-key"], first_try["headers"]["idempotency-key"])
        self.assertEqual(retry["body"], first_try["body"])
        self.assertNotIn("tags", retry["body"])

    def test_a_wrong_setting_stops_the_run_before_anything_is_read_or_sent(self) -> None:
        too_long = EXAMPLE_TAGS + ["a" * 90]  # 414 + a comma + 90 = 505
        self.write_config({"tags": too_long, "playlistId": EXAMPLE_PLAYLIST})
        rq = self.serve(self.short())
        result = self.run_publisher()
        self.assertEqual((result.returncode, result.stderr), (1, ""))
        self.assertEqual(self.lines(result), [
            f"The Shorts publisher's YouTube settings in {self.config} are wrong: the tags come to 505 of YouTube's "
            "500 characters (a tag with a space counts 2 more for its quotes, and each comma between tags counts 1). "
            "Nothing was posted."])
        self.assertEqual(rq.requests, [])  # the queue was never read
        self.assertEqual(self.zernio.calls("POST", "/api/v1/media/presign"), [])
        self.assertEqual(self.zernio.creates(), [])
        self.assertFalse((self.data / "publish-ledger.json").exists())
        self.write_config({"tags": EXAMPLE_TAGS, "playlistId": EXAMPLE_PLAYLIST})  # fixed: the next run posts
        self.assertEqual(self.lines(self.run_publisher()), [POSTED_ALL])
        self.assertEqual(self.zernio.creates()[0]["body"].get("tags"), EXAMPLE_TAGS)

    def test_a_config_that_cannot_be_read_stops_the_run(self) -> None:
        rq = self.serve(self.short())
        for text, reason in (("{not json", "JSONDecodeError"), ("[]", "not a JSON object"), (None, "FileNotFoundError")):
            with self.subTest(reason=reason):
                if text is None:
                    self.config.unlink()
                else:
                    self.config.write_text(text, encoding="utf-8")
                result = self.run_publisher()
                lines = self.lines(result)
                self.assertEqual((result.returncode, len(lines)), (1, 1))
                self.assertTrue(lines[0].startswith(f"The Shorts publisher can't use {self.config}: "), lines)
                self.assertTrue(lines[0].endswith("Nothing was posted."), lines)
        self.assertEqual(rq.requests, [])
        self.assertEqual(self.zernio.creates(), [])


class YouTubeSettingsTest(unittest.TestCase):
    """the youtubeShorts rules, in process, and the shipped config.json (read only)."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="publish-settings-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def settings(self, cfg: object) -> dict:
        path = self.tmp / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return publish.youtube_settings(path)

    def test_the_shipped_example_config_sends_no_tags_and_no_playlist(self) -> None:
        self.assertEqual(publish.youtube_settings(PUBLISH.parent / "config.example.json"), {})
        self.assertEqual(zernio.youtube_tags_length(EXAMPLE_TAGS), 414)  # the test set the limit cases are built on

    def test_a_settings_file_that_cannot_be_read_stops_the_run(self) -> None:
        """The run loads the config first, but youtube_settings reads the file again itself: its own read must refuse
        a file that is gone or not JSON by then, never carry on with no tags."""
        path = self.tmp / "config.json"
        for text, reason in (("{not json", "JSONDecodeError"), (None, "FileNotFoundError")):
            with self.subTest(reason=reason):
                path.unlink(missing_ok=True)
                if text is not None:
                    path.write_text(text, encoding="utf-8")
                with self.assertRaises(publish.PublishFailure) as caught:
                    publish.youtube_settings(path)
                self.assertIn(f"couldn't read {path} ({reason})", str(caught.exception))

    def test_absent_or_empty_settings_send_nothing(self) -> None:
        for cfg in ({}, {"youtubeShorts": {}}, {"youtubeShorts": {"tags": [], "playlistId": ""}}, {"other": 1}):
            with self.subTest(cfg=cfg):
                self.assertEqual(self.settings(cfg), {})
        self.assertEqual(self.settings({"youtubeShorts": {"tags": ["ai agents"]}}), {"tags": ["ai agents"]})
        self.assertEqual(self.settings({"youtubeShorts": {"playlistId": EXAMPLE_PLAYLIST}}),
                         {"playlistId": EXAMPLE_PLAYLIST})

    def test_the_limits_themselves_pass(self) -> None:
        self.assertEqual(zernio.youtube_tags_length(EXAMPLE_TAGS + ["a" * 85]), 500)
        for block in ({"tags": EXAMPLE_TAGS + ["a" * 85]}, {"tags": ["x" * 100]}, {"playlistId": "P" * 10},
                      {"playlistId": "PL" + "a1_-" * 15 + "xy"}):
            with self.subTest(block=block):
                self.assertIsNone(publish.youtube_settings_problem(block))

    def test_each_rule_says_what_is_wrong(self) -> None:
        cases = [
            (["ai"], "youtubeShorts must be an object"),
            ({"tag": ["ai"]}, "youtubeShorts has unknown key(s): tag"),
            ({"tags": "ai, agents"}, "youtubeShorts.tags must be a list of tags in quotes"),
            ({"tags": ["ai", 7]}, "youtubeShorts.tags must be a list of tags in quotes"),
            ({"tags": ["ai", " "]}, "youtubeShorts.tags has an empty tag"),
            ({"tags": [" ai"]}, 'the tag " ai" starts or ends with a space'),
            ({"tags": ["ai\nagents"]}, 'the tag "ai\\nagents" has a line break or a control character'),
            ({"tags": ["ai agents\n"]}, 'the tag "ai agents\\n" has a line break or a control character'),
            ({"tags": ["ai, agents"]}, 'the tag "ai, agents" has a comma (Zernio would split it into two tags)'),
            ({"tags": ["<ai>"]}, 'the tag "<ai>" has an angle bracket (YouTube refuses those)'),
            ({"tags": ["x" * 101]}, f'the tag "{"x" * 101}" is 101 characters, over the 100 a tag may have'),
            ({"tags": EXAMPLE_TAGS + ["a" * 86]}, "the tags come to 501 of YouTube's 500 characters"),
            ({"playlistId": 5}, "youtubeShorts.playlistId must be a YouTube playlist ID"),
            ({"playlistId": "PL123"}, "youtubeShorts.playlistId must be a YouTube playlist ID"),
            ({"playlistId": "PLexampleplaylist01&index=2"}, "youtubeShorts.playlistId must be a YouTube playlist ID"),
        ]
        for block, expected in cases:
            with self.subTest(expected=expected):
                problem = publish.youtube_settings_problem(block) or ""
                self.assertTrue(problem.startswith(expected), problem)
                with self.assertRaises(publish.PublishFailure) as caught:
                    self.settings({"youtubeShorts": block})
                self.assertIn(problem, str(caught.exception))
                self.assertTrue(str(caught.exception).endswith("Nothing was posted."))


class TikTokQuestionComment(PublisherTest):
    """after the TikTok post is confirmed published, the publisher posts the Short's TikTok question as a
    top-level comment under the TikTok video, pins it and reads it back. One attempt plus one retry; a failure never
    unpublishes, retries the video or blocks another post; an empty question means no call at all; a rerun never posts a
    second comment. The question lives in the clip job's ledger (streams.json) and is copied onto the publish ledger when
    the Short starts."""

    QUESTION = "Would you let an AI deploy for you on a Friday?"
    POSTED = f"Posted “{TITLE}” to TikTok"
    COMMENT_ROOT = "/api/v1/inbox/comments/"

    def clip_ledger(self, question: object = QUESTION, rid: str = "cq-101", more: tuple = ()) -> None:
        """The clip job's ledger (streams.json): one clip whose TikTok record is `rid`, and one more per
        (record id, question) in `more`."""
        self.data.mkdir(parents=True, exist_ok=True)
        clips = []
        for clip_rid, clip_question in ((rid, question), *more):
            clip = {"key": f"k-{len(clips) + 1:02d}", "records": {"youtube": {"id": "cq-100"}, "tiktok": {"id": clip_rid}}}
            if clip_question is not None:
                clip["tiktokQuestion"] = clip_question
            clips.append(clip)
        (self.data / "streams.json").write_text(json.dumps({"version": 1, "sources": {"yt-abc123": {"clips": clips}}}))

    def tiktok_short(self, rid: str = "cq-101", **fields) -> dict:
        return self.short(rid, shortTargets=["tiktok"], **fields)

    def comment_calls(self, kind: str) -> list[dict]:
        """The requests the fake saw for one comment route: post, pin or list."""
        found = []
        for request in self.zernio.requests:
            if not request["path"].startswith(self.COMMENT_ROOT):
                continue
            rest = request["path"][len(self.COMMENT_ROOT):].split("/")
            route = ("list" if request["method"] == "GET" else "pin" if len(rest) == 3 else "post")
            if route == kind:
                found.append(request)
        return found

    def target(self, rid: str = "cq-101") -> dict:
        return self.ledger()["records"][rid]["targets"]["tiktok"]

    def video_id(self) -> str:
        return zernio.tiktok_video_id(self.target()["url"]) or ""

    def test_the_comment_is_posted_pinned_and_read_back_in_that_order_after_the_post(self) -> None:
        self.clip_ledger()
        rq = self.serve(self.tiktok_short())
        result = self.run_publisher()
        self.assertEqual((result.returncode, self.lines(result), result.stderr), (0, [self.POSTED], ""))
        video = self.video_id()
        order = [(r["method"], r["path"]) for r in self.zernio.requests
                 if r["path"].startswith(("/api/v1/posts", self.COMMENT_ROOT))]
        self.assertEqual(order, [("POST", "/api/v1/posts"),
                                 ("POST", f"{self.COMMENT_ROOT}{video}"),
                                 ("POST", f"{self.COMMENT_ROOT}{video}/{self.target().get('comment', {}).get('commentId')}/pin"),
                                 ("GET", f"{self.COMMENT_ROOT}{video}")])
        [post] = self.comment_calls("post")
        self.assertEqual(post["body"], {"accountId": self.target()["accountId"], "message": self.QUESTION})
        self.assertRegex(post["headers"]["idempotency-key"], r"^[0-9a-f-]{36}$")
        self.assertEqual(post["headers"]["idempotency-key"], self.target()["comment"]["requestId"])
        [pin] = self.comment_calls("pin")
        self.assertEqual(pin["body"], {"accountId": self.target()["accountId"]})
        [listing] = self.comment_calls("list")
        self.assertEqual(listing["query"]["accountId"], [self.target()["accountId"]])
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["pinned"], comment["hidden"], comment["attempts"]),
                         ("done", True, False, 1))
        self.assertEqual(comment["commentId"], self.zernio.comments[video][0]["id"])
        self.assertEqual([c["message"] for c in self.zernio.comments[video]], [self.QUESTION])
        self.assertEqual(self.target()["question"], self.QUESTION)
        self.assertEqual(len(rq.puts()), 1, "the comment adds nothing to the review queue")
        self.assertNotIn(self.QUESTION, json.dumps(rq.puts()))

    def test_the_comment_uses_the_tiktok_video_id_never_zernios_post_id(self) -> None:
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        zernio_post_id = self.target()["postId"]
        self.assertTrue(all(zernio_post_id not in r["path"] for r in self.zernio.requests
                            if r["path"].startswith(self.COMMENT_ROOT)))
        self.assertEqual(self.target()["comment"]["state"], "done", "the fake answers 404 to any other id")

    def test_no_comment_before_the_post_is_confirmed_published_with_its_link(self) -> None:
        self.zernio.outcomes["tiktok"] = "uploading"
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.assertQuiet(self.run_publisher())  # still uploading: nothing posted, nothing commented
        self.assertEqual(self.comment_calls("post") + self.comment_calls("pin") + self.comment_calls("list"), [])
        post_id = self.target()["postId"]
        self.zernio.set_entry(post_id, status="published")  # live, but TikTok's link comes later
        self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
        self.assertEqual(self.comment_calls("post"), [], "published without a video link: nothing to comment under")
        self.zernio.set_entry(post_id, platformPostUrl="https://www.tiktok.com/@exampletok/video/7123456789012345678")
        self.assertQuiet(self.run_publisher())
        [post] = self.comment_calls("post")
        self.assertIn("/7123456789012345678", post["path"])
        self.assertEqual(self.target()["comment"]["state"], "done")

    def test_a_hidden_comment_is_recorded_and_said_on_the_posted_line(self) -> None:
        self.zernio.hide_comments = True  # TikTok silently hides what we post
        self.clip_ledger()
        self.serve(self.tiktok_short())
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [
            f"{self.POSTED}; TikTok hid the pinned comment (check the account's comment filters in the TikTok app)"])
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["pinned"], comment["hidden"]), ("done", True, True))
        self.assertQuiet(self.run_publisher())  # said once: no retry, no second comment
        self.assertEqual(len(self.comment_calls("post")), 1)

    def test_a_failed_comment_is_retried_once_on_the_next_run_and_then_said_while_the_video_stays_posted(self) -> None:
        for _ in range(2):  # a refusal that posted nothing (429), so the retry may post again
            self.zernio.comment_script.append(("post", "respond", 429, {"error": "Too many requests"}))
        self.clip_ledger()
        rq = self.serve(self.tiktok_short())
        first = self.run_publisher()
        self.assertEqual(self.lines(first), [self.POSTED], "the first failure is silent: its retry is next")
        self.assertEqual((self.target()["comment"]["state"], self.target()["comment"]["attempts"]), ("pending", 1))
        second = self.run_publisher()
        self.assertEqual(self.lines(second), [
            f"On “{TITLE}”: the TikTok comment wasn't posted: Zernio's rate limit was reached"])
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["attempts"], "commentId" in comment, comment["postUncertain"]),
                         ("failed", 2, False, False))
        self.assertEqual(len(self.comment_calls("post")), 2, "one attempt plus one retry, with the same key")
        keys = {r["headers"]["idempotency-key"] for r in self.comment_calls("post")}
        self.assertEqual(len(keys), 1)
        self.assertEqual((self.target()["status"], rq.posts["cq-101"]["status"]), ("posted", "posted"))
        self.assertEqual(len(self.zernio.creates()), 1, "the video was never sent again")
        self.assertQuiet(self.run_publisher())  # never a third try
        self.assertEqual(len(self.comment_calls("post")), 2)

    def test_a_comment_that_works_on_the_retry_is_quiet_and_posted_once(self) -> None:
        self.zernio.comment_script.append(("post", "respond", 400, {"error": "Comments are turned off"}))  # none made
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
        self.assertQuiet(self.run_publisher())
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["attempts"], comment["pinned"]), ("done", 2, True))
        self.assertEqual([c["message"] for c in self.zernio.comments[self.video_id()]], [self.QUESTION])

    def test_a_failed_pin_keeps_the_posted_comment_and_never_posts_it_again(self) -> None:
        for _ in range(2):
            self.zernio.comment_script.append(("pin", "respond", 400, {"error": "TikTok refused the pin"}))
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
        self.assertEqual(self.lines(self.run_publisher()), [
            f"On “{TITLE}”: the TikTok comment was posted but not pinned: TikTok refused the pin"])
        self.assertEqual(len(self.comment_calls("post")), 1, "the comment id is in the ledger: only the pin is retried")
        self.assertEqual(len(self.comment_calls("pin")), 2)
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment.get("pinned"), "commentId" in comment), ("failed", None, True))
        self.assertEqual(len(self.zernio.comments[self.video_id()]), 1)

    def test_a_pin_that_zernio_answers_without_pinned_true_is_a_failed_pin(self) -> None:
        for _ in range(2):
            self.zernio.comment_script.append(("pin", "respond", 200, {"status": "success", "pinned": False}))
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        self.assertEqual(self.lines(self.run_publisher()), [
            f"On “{TITLE}”: the TikTok comment was posted but not pinned: TikTok didn't confirm the pin"])

    def test_a_readback_that_fails_is_retried_and_then_said_with_what_did_work(self) -> None:
        for _ in range(2):
            self.zernio.comment_script.append(("list", "respond", 500, {"error": "boom"}))
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        self.assertEqual(self.lines(self.run_publisher()), [
            f"On “{TITLE}”: the TikTok comment was posted and pinned, but couldn't be read back to check it: "
            "Zernio had a problem on its side (HTTP 500)"])
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["pinned"], comment.get("hidden")), ("failed", True, None))
        self.assertEqual((len(self.comment_calls("post")), len(self.comment_calls("pin"))), (1, 1))

    def test_an_empty_or_missing_question_means_no_comment_call_at_all(self) -> None:
        for question in (None, "", "   "):
            with self.subTest(question=question):
                self.zernio.requests.clear()
                shutil.rmtree(self.data, ignore_errors=True)
                self.clip_ledger(question)
                self.serve(self.tiktok_short(content=f"A caption for the {question!r} run"))  # no duplicate-content 409
                result = self.run_publisher()
                self.assertEqual(self.lines(result), [self.POSTED])
                self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])
                self.assertNotIn("comment", self.target())
                self.assertNotIn("question", self.target())

    def test_a_short_without_a_clip_ledger_or_a_clip_in_it_posts_with_no_comment(self) -> None:
        self.serve(self.tiktok_short())  # no streams.json at all
        self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
        self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])

    def test_only_the_tiktok_record_of_the_clip_gets_the_question(self) -> None:
        self.clip_ledger()
        self.serve(self.short("cq-100", shortTargets=["youtube"]), self.tiktok_short("cq-101", content="Another caption"))
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [f"Posted “{TITLE}” to YouTube", self.POSTED])
        self.assertEqual(len(self.comment_calls("post")), 1)
        youtube = self.ledger()["records"]["cq-100"]["targets"]["youtube"]
        self.assertNotIn("question", youtube)

    def test_a_rerun_never_posts_a_second_comment(self) -> None:
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        for _ in range(3):
            self.assertQuiet(self.run_publisher())
        self.assertEqual(len(self.comment_calls("post")), 1)
        self.assertEqual(len(self.zernio.comments[self.video_id()]), 1)

    def test_a_crash_after_zernio_posted_the_comment_adopts_it_instead_of_posting_again(self) -> None:
        """Zernio made the comment and the answer never arrived: the next try looks at the video's comments first."""
        self.zernio.comment_script.append(("post", "drop"))
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
        self.assertEqual("commentId" in self.target()["comment"], False)
        self.assertEqual(len(self.zernio.comments[self.video_id()]), 1, "Zernio did post it")
        self.assertQuiet(self.run_publisher())
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["pinned"], comment["hidden"]), ("done", True, False))
        self.assertEqual(len(self.zernio.comments[self.video_id()]), 1, "never a second one")
        self.assertEqual(comment["commentId"], self.zernio.comments[self.video_id()][0]["id"])
        self.assertEqual(len(self.comment_calls("post")), 1)

    def test_a_comment_failing_never_blocks_the_next_short_in_the_same_run(self) -> None:
        self.zernio.comment_script.append(("post", "respond", 500, {"error": "boom"}))
        second = "Does your AI ask before it deletes things?"
        self.clip_ledger(more=(("cq-102", second),))
        self.serve(self.tiktok_short("cq-101"), self.tiktok_short("cq-102", content="Another caption",
                                                                    scheduledFor=iso(NOW - timedelta(minutes=4))))
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [self.POSTED, self.POSTED])
        self.assertEqual(self.ledger()["records"]["cq-102"]["targets"]["tiktok"]["status"], "posted")
        self.assertEqual(self.target("cq-101")["status"], "posted")
        self.assertEqual((self.target("cq-101")["comment"]["state"], self.target("cq-102")["comment"]["state"]),
                         ("pending", "done"), "the first Short's comment retries; the second's is already up")
        self.assertEqual(self.zernio.comment_script, [])

    def test_the_question_is_frozen_when_the_short_starts(self) -> None:
        self.zernio.comment_script.append(("post", "respond", 429, {"error": "Too many requests"}))  # none made
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        self.clip_ledger("Edited after the post went out, so never sent?")
        self.assertQuiet(self.run_publisher())
        self.assertEqual([c["message"] for c in self.zernio.comments.get(self.video_id(), [])], [self.QUESTION])

    def test_a_target_that_is_not_posted_is_never_commented_even_with_a_link_and_a_question(self) -> None:
        class Untouchable:
            def __getattr__(self, name: str) -> Any:
                raise AssertionError(f"Zernio was asked ({name}) for a target that is not posted")
        client: Any = Untouchable()
        for status in ("new", "pending", "failed", "retrying"):
            with self.subTest(status=status):
                st: dict = {"status": status, "accountId": "acc", "question": "Why so slow?",
                            "url": "https://www.tiktok.com/@a/video/7123456789012345678"}
                self.assertEqual(publish.comment_step(client, st, NOW, lambda: None), [])
                self.assertNotIn("comment", st)
        self.assertFalse(publish.comment_due({"targets": {"tiktok": {"status": "failed", "question": "Why so slow?"}}}))

    def test_a_posted_target_whose_record_is_done_is_still_visited_while_its_comment_has_steps_left(self) -> None:
        self.clip_ledger()
        self.zernio.comment_script.append(("post", "respond", 429, {"error": "Too many requests"}))  # none made
        self.serve(self.tiktok_short())
        self.run_publisher()  # first attempt failed; the record is already posted in the review queue
        self.assertEqual(self.target()["comment"]["state"], "pending")
        self.assertQuiet(self.run_publisher())  # ...and the next run still comes back for the retry
        self.assertEqual(self.target()["comment"]["state"], "done")

    def test_a_clip_ledger_that_cannot_be_read_still_posts_the_video_and_says_why_once(self) -> None:
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "streams.json").write_text("{not json")
        self.serve(self.tiktok_short())
        result = self.run_publisher()
        self.assertEqual((result.returncode, self.lines(result)), (0, [
            f"{self.POSTED}; the TikTok comment wasn't posted: the clip ledger couldn't be read (JSONDecodeError)"]))
        self.assertEqual(self.target()["comment"]["state"], "failed")
        self.assertQuiet(self.run_publisher())

    def test_a_question_that_is_too_long_is_refused_before_anything_is_sent(self) -> None:
        self.clip_ledger("Why " + "so long " * 30 + "?")
        self.serve(self.tiktok_short())
        result = self.run_publisher()
        self.assertTrue(self.lines(result)[0].startswith(f"{self.POSTED}; the TikTok comment wasn't posted: the question "
                                                         "is over 150 characters"))
        self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])

    def test_a_short_started_before_the_question_existed_never_gets_a_comment(self) -> None:
        """A publish-ledger entry without `question` (started by an older publisher) posts nothing, whatever the clip
        ledger says today."""
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        self.zernio.requests.clear()
        ledger = self.ledger()
        for key in ("question", "comment"):
            ledger["records"]["cq-101"]["targets"]["tiktok"].pop(key, None)
        (self.data / "publish-ledger.json").write_text(json.dumps(ledger))
        self.assertQuiet(self.run_publisher())
        self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])

    def test_a_link_that_is_not_a_tiktok_video_link_fails_the_comment_without_a_call(self) -> None:
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.zernio.outcomes["tiktok"] = "uploading"
        self.run_publisher()
        post_id = self.target()["postId"]
        self.zernio.set_entry(post_id, status="published", platformPostUrl="https://vm.tiktok.com/ZMabc123/")
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [
            f"{self.POSTED}; the TikTok comment wasn't posted: TikTok gave no video link to comment under"])
        self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])

    def test_a_comment_that_was_never_confirmed_is_not_sent_past_zernios_idempotency_window(self) -> None:
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        ledger = self.ledger()
        st = ledger["records"]["cq-101"]["targets"]["tiktok"]
        st["comment"] = {"state": "pending", "attempts": 1, "requestId": "old-key", "startedAt": iso(NOW - timedelta(hours=21))}
        (self.data / "publish-ledger.json").write_text(json.dumps(ledger))
        self.zernio.requests.clear()
        result = self.run_publisher()
        self.assertEqual(self.lines(result), [
            f"On “{TITLE}”: the TikTok comment may already be on the video but Zernio never confirmed it "
            f"({publish.COMMENT_NOT_CONFIRMED}); {publish.COMMENT_CHECK_TIKTOK}"])
        self.assertEqual([r for r in self.zernio.requests if r["path"].startswith(self.COMMENT_ROOT)], [])
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["postUncertain"]), ("failed", True))

    def kept_comment(self) -> None:
        """The comment TikTok kept although Zernio's answer was a failure (Zernio releases the key on a non-2xx)."""
        self.zernio.comments.setdefault(self.video_id(), []).append(
            {"id": "cm-kept", "message": self.QUESTION, "from": {"id": self.target()["accountId"], "isOwner": True},
             "likeCount": 0, "replyCount": 0, "isHidden": False, "pinned": False})

    def test_an_uncertain_post_whose_comment_is_not_listed_yet_is_never_sent_again(self) -> None:
        """A POST that may have landed (no answer, 5xx, 409 idempotency_conflict), then a retry whose
        list doesn't show the comment yet (cached up to 10 minutes): an empty list is not proof nothing was posted, so
        the retry posts nothing and says to check TikTok. A missing comment the creator can type; a duplicate is worse."""
        empty = ("list", "respond", 200, {"status": "success", "comments": [], "pagination": {"hasMore": False}})
        failures = {"502": ("post", "respond", 502, {"error": "upstream timeout"}),
                    "409 idempotency_conflict": ("post", "respond", 409, {"error": "A request with this key is in "
                                                                          "progress", "code": "idempotency_conflict"}),
                    "no answer": ("post", "drop")}
        for name, failure in failures.items():
            with self.subTest(failure=name):
                self.zernio.requests.clear()
                shutil.rmtree(self.data, ignore_errors=True)
                self.zernio.comment_script[:] = [failure]
                self.clip_ledger()
                self.serve(self.tiktok_short(content=f"A caption for the {name} run"))  # no duplicate-content 409
                self.assertEqual(self.lines(self.run_publisher()), [self.POSTED])
                comment = self.target()["comment"]
                self.assertEqual((comment["state"], comment["attempts"], "commentId" in comment,
                                  comment["postUncertain"]), ("pending", 1, False, True))
                if failure[1] == "respond":
                    self.kept_comment()
                self.zernio.comment_script.append(empty)
                result = self.run_publisher()
                self.assertEqual(self.lines(result), [
                    f"On “{TITLE}”: the TikTok comment may already be on the video but Zernio never confirmed it "
                    "(it isn't in the video's comment list yet); it won't be sent again, so check the video in the "
                    "TikTok app and post and pin the question yourself if it isn't there"])
                ours = [c for c in self.zernio.comments[self.video_id()] if c["message"] == self.QUESTION]
                self.assertEqual(len(ours), 1, "at most one comment per video")
                self.assertEqual(len(self.comment_calls("post")), 1, "the retry never sends the comment again")
                comment = self.target()["comment"]
                self.assertEqual((comment["state"], comment["attempts"], "commentId" in comment,
                                  comment["postUncertain"]), ("failed", 2, False, True))
                self.assertQuiet(self.run_publisher())  # failed is final
                self.assertEqual(len(self.comment_calls("post")), 1)

    def test_a_retry_after_a_refusal_that_posted_nothing_posts_once_more_with_the_same_key(self) -> None:
        """The other side: a 4xx or 429 refusal posted nothing, so a retry whose list is empty posts again."""
        self.zernio.comment_script.append(("post", "respond", 429, {"error": "Too many requests"}))
        self.clip_ledger()
        self.serve(self.tiktok_short())
        self.run_publisher()
        self.assertIs(self.target()["comment"]["postUncertain"], False)
        self.assertQuiet(self.run_publisher())
        self.assertEqual([c["message"] for c in self.zernio.comments[self.video_id()]], [self.QUESTION])
        first, second = self.comment_calls("post")
        self.assertEqual(first["headers"]["idempotency-key"], second["headers"]["idempotency-key"])
        self.assertEqual(len(self.comment_calls("list")), 2, "the retry looked first, then read the comment back")

    def start_and_kill_publisher(self, in_flight) -> dict | None:
        """Run the publisher until `in_flight()` (the fake holds a comment answer open), read the TikTok target's
        comment record on disk at that moment, then kill the publisher there. Returns that record."""
        proc = subprocess.Popen([sys.executable, "-B", str(PUBLISH)], env=self.publisher_env(),
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        deadline = time.monotonic() + 60
        while not in_flight() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(in_flight(), "the publisher never reached the held request")
        self.assertIsNone(proc.poll(), "the publisher must still be waiting on Zernio")
        held = self.target().get("comment")
        proc.kill()  # the publisher dies while its comment request is in flight
        proc.wait(timeout=30)
        self.zernio.release.set()
        return held

    def test_a_publisher_killed_while_the_comment_post_is_in_flight_adopts_it_on_the_next_run(self) -> None:
        """The key and the attempt are on disk before the POST leaves, so a run killed mid-POST leaves a
        retry that finds the comment and adopts it instead of posting a second one."""
        self.zernio.comment_script.append(("post", "hang"))  # Zernio makes the comment and holds the answer
        self.clip_ledger()
        rq = self.serve(self.tiktok_short())
        held = self.start_and_kill_publisher(lambda: any(self.zernio.comments.values()))
        [post] = self.comment_calls("post")
        self.assertIsInstance(held, dict, "the comment record is on disk before the POST")
        assert isinstance(held, dict)
        self.assertEqual((held["state"], held["attempts"], held["requestId"], "commentId" in held),
                         ("pending", 1, post["headers"]["idempotency-key"], False))
        result = self.run_publisher()
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual([line for line in self.lines(result) if "comment" in line], [], "adopted: nothing to say")
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["attempts"], comment["pinned"]), ("done", 2, True))
        self.assertEqual(len(self.comment_calls("post")), 1, "adopted, never posted again")
        self.assertEqual([c["id"] for c in self.zernio.comments[self.video_id()]], [comment["commentId"]])

    def test_a_publisher_killed_while_the_pin_is_in_flight_has_the_comment_id_on_disk(self) -> None:
        """The comment id is saved before the pin is asked, so a run killed mid-pin retries only the pin."""
        self.zernio.comment_script.append(("pin", "hang"))  # TikTok pins it and the answer is held
        self.clip_ledger()
        rq = self.serve(self.tiktok_short())
        held = self.start_and_kill_publisher(
            lambda: any(c["pinned"] for found in self.zernio.comments.values() for c in found))
        [made] = [c for found in self.zernio.comments.values() for c in found]
        self.assertIsInstance(held, dict)
        assert isinstance(held, dict)
        self.assertEqual((held["attempts"], held.get("commentId"), "pinned" in held), (1, made["id"], False))
        result = self.run_publisher()
        self.assertEqual((result.returncode, result.stderr), (0, ""))
        self.assertEqual([line for line in self.lines(result) if "comment" in line], [], "pinned on the retry")
        self.assertEqual(rq.posts["cq-101"]["status"], "posted")
        comment = self.target()["comment"]
        self.assertEqual((comment["state"], comment["commentId"], comment["pinned"]), ("done", made["id"], True))
        self.assertEqual((len(self.comment_calls("post")), len(self.comment_calls("pin"))), (1, 2))


class CommentStepUnits(unittest.TestCase):
    """The comment step's own seams, in process (no network: the client is a stub)."""

    def stub(self, pages: list[dict]) -> Any:  # a stand-in for zernio.Client with only post_comments
        class Stub:
            def __init__(self):
                self.cursors = []

            def post_comments(self, account_id, video_id, cursor=None):
                self.cursors.append(cursor)
                return pages[min(len(self.cursors) - 1, len(pages) - 1)]
        return Stub()

    def test_the_readback_follows_the_cursor_and_stops_at_the_page_cap(self) -> None:
        pages = [{"comments": [{"id": f"c{n}"}], "pagination": {"hasMore": True, "cursor": f"p{n + 1}"}}
                 for n in range(10)]
        client = self.stub(pages)
        self.assertEqual(publish.find_comment(client, "acc", "123", lambda c: c["id"] == "c2"), {"id": "c2"})
        self.assertEqual(client.cursors, [None, "p1", "p2"])
        client = self.stub(pages)
        self.assertIsNone(publish.find_comment(client, "acc", "123", lambda c: c["id"] == "c9"))
        self.assertEqual(len(client.cursors), publish.COMMENT_READBACK_PAGES)

    def test_the_readback_ends_when_the_list_does(self) -> None:
        client = self.stub([{"comments": [{"id": "a"}], "pagination": {"hasMore": False}}])
        self.assertIsNone(publish.find_comment(client, "acc", "123", lambda c: False))
        self.assertEqual(client.cursors, [None])

    def test_only_our_own_comment_with_the_same_words_is_adopted(self) -> None:
        mine = {"message": "Q?", "from": {"isOwner": True}}
        self.assertTrue(publish.is_ours(mine, "Q?"))
        self.assertFalse(publish.is_ours({**mine, "from": {"isOwner": False}}, "Q?"))
        self.assertFalse(publish.is_ours({**mine, "message": "Q? "}, "Q?"))
        self.assertFalse(publish.is_ours({"message": "Q?"}, "Q?"))

    def test_only_no_answer_a_5xx_or_an_idempotency_conflict_may_have_posted_the_comment(self) -> None:
        uncertain = [(0, None), (500, None), (502, None), (503, None), (409, "idempotency_conflict")]
        refused = [(400, None), (401, None), (403, None), (404, None), (409, None), (409, "duplicate"), (422, None),
                   (429, None)]
        for status, code in uncertain + refused:
            with self.subTest(status=status, code=code):
                self.assertEqual(publish.post_may_have_landed(zernio.ZernioError(status, "x", code)),
                                 (status, code) in uncertain)

    def test_a_bug_in_the_comment_step_becomes_a_failed_comment_and_a_note_never_an_exception(self) -> None:
        saved: list[int] = []
        st: dict = {"status": "posted", "url": "https://www.tiktok.com/@a/video/7123456789012345678", "question": "Why so slow?"}
        no_client: Any = None  # no accountId in `st` either: the step hits a KeyError before any call
        try:
            notes = publish.run_comment(no_client, st, NOW, lambda: saved.append(1))
        except Exception as error:  # the very thing under test: nothing may escape
            self.fail(f"run_comment let {type(error).__name__} out and would have stopped the run")
        self.assertEqual(st["comment"]["state"], "failed")
        self.assertEqual(len(notes), 1)
        self.assertRegex(notes[0], r"^the TikTok comment wasn't posted: unexpected error \(KeyError at publish\.py:\d+\)$")
        self.assertEqual(publish.run_comment(no_client, st, NOW, lambda: None), [], "failed is final")


class Defaults(unittest.TestCase):
    def test_default_paths_follow_the_config_beside_publish_py_whatever_home_is(self) -> None:
        code = ("import publish, zernio; "
                "print(publish.CONFIG, zernio.ORIGIN, zernio.ENV_FILE, publish.DATA_DIR)")
        done = subprocess.run([sys.executable, "-B", "-c", code], cwd=PUBLISH.parent, capture_output=True, text=True,
                              env={"HOME": "/nonexistent-home", "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
                                   "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"},
                              timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        config, origin, env_file, data_dir = done.stdout.split()
        self.assertEqual((config, origin), (str(PUBLISH.parent / "config.json"), "https://zernio.com"))
        self.assertEqual(env_file, str(PUBLISH.parent / ".env"))  # beside config.json unless SHORTS_ENV_FILE says otherwise
        self.assertEqual(data_dir, "/nonexistent-home/.local/share/the-clipper/data")  # under HOME until config.json names one


if __name__ == "__main__":
    unittest.main()
