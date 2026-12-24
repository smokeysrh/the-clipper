#!/usr/bin/env python3
"""Replay clean-up tests: the apply step against a fake YouTube + fake content queue, the
ledger (applied once, resumable, never doubled), the readback, the plain-English failures (revoked sign-in,
quota, thumbnail refused, mismatch) and the watcher hook.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -B -m unittest discover -s shorts/tests -p 'test_replay_cleanup.py' -v

Nothing here talks to Google or YouTube: every call goes to FakeGoogle on 127.0.0.1, and the credentials are
dummy values in a throwaway env file.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from fake_queue import FakeQueue
from fake_youtube import (ACCESS_TOKEN, CLIENT_ID, CLIENT_SECRET, PLAYLIST, PNG_1X1, REFRESH_TOKEN, SECRETS, VIDEO,
                          FakeGoogle, forbidden_error, quota_error)
from stream_fixtures import make_config, state

import env_store
import replay_cleanup
import watch
import youtube_api as yt

T0 = datetime(2026, 11, 28, 15, 0, tzinfo=timezone.utc)  # 07:00 in Pacific time
TITLE = "Building a support desk live with my AI team"
DESCRIPTION = "We wired up a support desk from scratch.\n\nWhat broke, what we fixed, and what comes next."
PNG_1X1_OTHER = base64.b64decode(  # a second, different valid picture
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/nfoAAAAASUVORK5CYII=")


def replay_record(thumbnail: Path | None, **over) -> dict:
    notes = f"videoId: {VIDEO}\ntags: build in public, ai agents\n" + (f"thumbnail: {thumbnail}\n" if thumbnail else "")
    record = {"id": "501", "platform": "youtube", "postType": "replay", "status": "approved", "approvedBy": "owner",
              "slopScore": 12, "title": TITLE, "description": DESCRIPTION, "content": DESCRIPTION, "notes": notes,
              "scheduledFor": "2026-11-28T16:00:00.000Z"}
    record.update(over)
    return record


class ReplayTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="replay-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.google = FakeGoogle()
        self.addCleanup(self.google.close)
        self.queue = FakeQueue().start()
        self.addCleanup(self.queue.stop)
        self.thumbs = self.tmp / "thumbs"
        self.thumbs.mkdir()
        self.thumb = self.thumbs / "replay.png"
        self.thumb.write_bytes(PNG_1X1)
        self.cfg, self.config_path = make_config(self.tmp, contentQueueUrl=self.queue.url, replayCleanup={
            "enabled": True, "playlistId": PLAYLIST, "categoryId": "28", "thumbnailRoot": str(self.thumbs)})
        self.env_file = self.tmp / "settings.env"
        self.write_credentials()
        for patcher in (mock.patch.object(env_store, "ENV_FILE", self.env_file),
                        mock.patch.object(yt, "TOKEN_URL", self.google.url + "/token"),
                        mock.patch.object(yt, "API_ORIGIN", self.google.url)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.out: list[str] = []
        self.live = {VIDEO: "was_live"}
        self.status_calls: list[str] = []
        self.sleeps: list[float] = []

    def write_credentials(self, refresh: str = REFRESH_TOKEN, secret: str | None = CLIENT_SECRET) -> None:
        values = {yt.CLIENT_ID_NAME: CLIENT_ID, yt.REFRESH_TOKEN_NAME: refresh}
        if secret:
            values[yt.CLIENT_SECRET_NAME] = secret
        self.env_file.write_text("# other settings\nOTHER=keep-me\n", encoding="utf-8")
        env_store.write_env_values(self.env_file, values)

    def approve(self, **over) -> dict:
        record = replay_record(self.thumb, **over)
        self.queue.posts[:] = [p for p in self.queue.posts if p.get("id") != record["id"]] + [record]
        return record

    def video_status(self, video: str) -> dict:
        self.status_calls.append(video)
        return {"live_status": self.live.get(video, "was_live")}

    def step(self, at: datetime = T0, listing: list[dict] | None = None) -> str | None:
        listing = [{"id": VIDEO, "title": "Stream", "live_status": "was_live", "duration": None}] if listing is None else listing
        return replay_cleanup.run_step(self.cfg, listing, at, self.video_status, self.out.append,
                                       sleep=self.sleeps.append)

    def ledger(self) -> dict:
        return json.loads((Path(self.cfg["dataDir"]) / "replays.json").read_text(encoding="utf-8"))

    def entry(self) -> dict:
        return self.entry_for(VIDEO)

    def entry_for(self, video: str) -> dict:
        return self.ledger()["replays"][video]

    def snippet(self) -> dict:
        return self.google.videos[VIDEO]["snippet"]

    def assert_no_secrets(self, *texts: str) -> None:
        for text in texts:
            for secret in SECRETS:
                self.assertNotIn(secret, text)


class ApplyTest(ReplayTestBase):
    def test_applies_everything_in_order_and_reads_it_back(self) -> None:
        self.approve()
        problem = self.step()
        self.assertIsNone(problem)
        snippet = self.snippet()
        self.assertEqual((snippet["title"], snippet["description"], snippet["categoryId"]), (TITLE, DESCRIPTION, "28"))
        self.assertEqual(snippet["tags"], ["build in public", "ai agents"])
        self.assertEqual(snippet["defaultLanguage"], "en", "a field the approval didn't name is carried over, not deleted")
        self.assertEqual(self.google.thumbnails[VIDEO][0], "image/png")
        self.assertEqual(self.google.thumbnails[VIDEO][1], hashlib.sha256(PNG_1X1).hexdigest())
        self.assertEqual(self.google.playlists[PLAYLIST], [VIDEO])
        order = [(r["method"], r["path"]) for r in self.google.writes()]
        self.assertEqual(order, [("POST", "/upload/youtube/v3/thumbnails/set"), ("PUT", "/youtube/v3/videos"),
                                 ("POST", "/youtube/v3/playlistItems")], "thumbnail first, so a missing phone check fails before any text changes")
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(self.entry()["steps"], {"thumbnail": "done", "update": "done", "playlist": "done"})
        self.assertEqual(self.out, [f'Replay "{TITLE}" is cleaned up on YouTube: title and description, thumbnail and playlist set and checked.'])
        ledger_text = (Path(self.cfg["dataDir"]) / "replays.json").read_text(encoding="utf-8")
        self.assert_no_secrets(ledger_text, "\n".join(self.out))

    def test_a_second_run_changes_nothing_and_asks_nobody(self) -> None:
        self.approve()
        self.step()
        requests, lines, lookups = len(self.google.requests), list(self.out), list(self.status_calls)
        self.assertIsNone(self.step(T0 + timedelta(hours=1)))
        self.assertIsNone(self.step(T0 + timedelta(days=2)))
        self.assertEqual(len(self.google.requests), requests, "no token refresh, no read, no write")
        self.assertEqual((self.out, self.status_calls), (lines, lookups))

    def test_a_changed_record_after_done_is_not_applied_again(self) -> None:
        self.approve()
        self.step()
        writes = len(self.google.writes())
        self.approve(title="A different title, edited later")
        self.step(T0 + timedelta(hours=1))
        self.assertEqual(len(self.google.writes()), writes)
        self.assertEqual(self.snippet()["title"], TITLE)

    def test_an_edited_record_after_a_partial_failure_redoes_every_step_with_the_new_inputs(self) -> None:
        """Step receipts belong to the inputs they were made with (digest saved in the ledger)."""
        self.approve()
        self.google.fail_next("PUT", "/youtube/v3/videos", quota_error())
        self.step()
        self.assertEqual(self.entry()["steps"], {"thumbnail": "done"})
        old_digest = self.entry()["planDigest"]
        replacement = self.thumbs / "replacement.png"
        replacement.write_bytes(PNG_1X1_OTHER)
        self.approve(notes=f"videoId: {VIDEO}\ntags: build in public, ai agents\nthumbnail: {replacement}")
        self.assertIsNone(self.step(T0 + timedelta(days=1)))
        self.assertEqual(self.entry()["state"], "done")
        self.assertNotEqual(self.entry()["planDigest"], old_digest)
        self.assertEqual(self.google.thumbnails[VIDEO][1], hashlib.sha256(replacement.read_bytes()).hexdigest(),
                         "the changed thumbnail is uploaded, not skipped on the old receipt")
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 2)
        self.assertEqual(self.google.playlists[PLAYLIST], [VIDEO])

    def test_an_edited_title_after_a_partial_failure_also_starts_from_the_first_step(self) -> None:
        self.approve()
        self.google.lose_response.add(("POST", "/youtube/v3/playlistItems"))
        self.step()
        self.assertEqual(self.entry()["steps"], {"thumbnail": "done", "update": "done"})
        self.approve(title="A better title, edited after the failure")
        self.step(T0 + timedelta(hours=1))
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(self.snippet()["title"], "A better title, edited after the failure")
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 2)
        self.assertEqual(len(self.google.calls("PUT", "/youtube/v3/videos")), 2)

    def test_an_unchanged_record_keeps_its_receipts_after_a_partial_failure(self) -> None:
        self.approve()
        self.google.fail_next("PUT", "/youtube/v3/videos", quota_error())
        self.step()
        digest = self.entry()["planDigest"]
        self.step(T0 + timedelta(days=1))
        self.assertEqual((self.entry()["state"], self.entry()["planDigest"]), ("done", digest))
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 1, "same inputs: not uploaded again")

    def test_without_a_thumbnail_or_playlist_those_steps_are_skipped_and_said(self) -> None:
        self.cfg["replayCleanup"]["playlistId"] = ""
        self.approve(notes=f"videoId: {VIDEO}")
        self.step()
        self.assertEqual([r["path"] for r in self.google.writes()], ["/youtube/v3/videos"])
        self.assertEqual(self.snippet()["tags"], ["old tag"], "no approved tags: the video keeps its own")
        self.assertIn("(no thumbnail or playlist was approved)", self.out[0])

    def test_a_lost_reply_never_adds_the_video_to_the_playlist_twice_and_a_retry_resumes(self) -> None:
        self.approve()
        self.google.lose_response.add(("POST", "/youtube/v3/playlistItems"))  # the insert happened, the answer was lost
        self.step()
        entry = self.entry()
        self.assertEqual((entry["state"], entry["errorKind"]), ("retry", "transient"))
        self.assertEqual(entry["steps"], {"thumbnail": "done", "update": "done"})
        self.assertEqual(entry["nextAttemptAt"], state.iso(T0 + timedelta(minutes=15)))
        self.assertIn("temporary problem", self.out[0])
        self.step(T0 + timedelta(minutes=5))
        self.assertEqual(len(self.out), 1, "not before its retry time")
        self.step(T0 + timedelta(minutes=15))
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(self.google.playlists[PLAYLIST], [VIDEO], "found by the playlist check, not inserted again")
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 1)
        self.assertEqual(len(self.google.calls("PUT", "/youtube/v3/videos")), 1, "finished steps are not repeated")

    def test_the_replay_waits_for_was_live_and_skips_live_and_upcoming_broadcasts(self) -> None:
        self.approve()
        self.live[VIDEO] = "post_live"
        self.assertIsNone(self.step())
        self.assertEqual(self.google.requests, [], "still processing: nothing is sent")
        self.assertNotIn(VIDEO, self.ledger()["replays"])
        for status in ("is_live", "is_upcoming"):
            self.step(listing=[{"id": VIDEO, "title": "x", "live_status": status, "duration": None}])
        self.assertEqual(len(self.status_calls), 1, "a live or upcoming broadcast isn't even looked up")
        self.live[VIDEO] = "was_live"
        self.step(T0 + timedelta(minutes=10))
        self.assertEqual(self.entry()["state"], "done")

    def test_a_replay_with_no_approved_record_costs_nothing(self) -> None:
        for override in ({"status": "draft"}, {"status": "pending_review"}, {"approvedBy": None}, {"approvedBy": "  "},
                         {"platform": "twitter"}, {"postType": "post"}, {"notes": "no video here"}, {"notes": "videoId: short"}):
            with self.subTest(override=override):
                self.approve(**override)
                self.assertIsNone(self.step())
        self.assertEqual((self.google.requests, self.status_calls, self.out), ([], [], []))

    def test_disabled_does_nothing_and_does_not_even_read_the_queue(self) -> None:
        self.cfg["replayCleanup"]["enabled"] = False
        self.approve()
        self.assertIsNone(self.step())
        self.assertEqual((self.queue.requests, self.google.requests, self.status_calls), ([], [], []))


class RecordRulesTest(ReplayTestBase):
    def test_a_record_that_breaks_a_rule_is_stopped_before_any_call_and_restarts_when_edited(self) -> None:
        cases = {
            "humanizer": {"slopScore": 40},
            "missing score": {"slopScore": None},
            "title": {"title": "x" * 101},
            "no title": {"title": " "},
            "angle brackets": {"description": "Watch <this>"},
            "huge description": {"description": "é" * 3000},
        }
        for name, override in cases.items():
            with self.subTest(name):
                self.out.clear()
                self.approve(**override)
                self.step()
                self.assertEqual(self.google.requests, [], "no quota is spent on a record YouTube would refuse")
                self.assertEqual(len(self.out), 1, self.out)
                self.assertIn("Change the record in Content", self.out[0])
                self.step(T0 + timedelta(hours=1))
                self.assertEqual(len(self.out), 1, "said once, not every ten minutes")
        self.approve()  # a corrected record starts again
        self.step(T0 + timedelta(hours=2))
        self.assertEqual(self.entry()["state"], "done")

    def test_a_thumbnail_outside_the_thumbnail_folder_is_never_sent(self) -> None:
        outside = self.tmp / "secrets.png"
        outside.write_bytes(PNG_1X1)
        link = self.thumbs / "innocent.png"
        link.symlink_to(self.env_file)
        for path in (outside, self.env_file, link, self.thumbs / ".." / "secrets.png"):
            with self.subTest(path=str(path)):
                self.out.clear()
                self.approve(notes=f"videoId: {VIDEO}\nthumbnail: {path}")
                self.step()
                self.assertEqual(self.google.requests, [])
                self.assertIn("thumbnail", self.out[0])
        self.assertEqual(self.google.thumbnails, {})

    def test_a_file_that_is_not_a_picture_is_refused_before_the_text_changes(self) -> None:
        fake = self.thumbs / "notes.png"
        fake.write_text("not a picture", encoding="utf-8")
        self.approve(notes=f"videoId: {VIDEO}\nthumbnail: {fake}")
        self.step()
        self.assertEqual(self.google.calls("PUT", "/youtube/v3/videos"), [])
        self.assertIn("isn't a PNG or JPEG", self.out[0])
        self.assertEqual(self.entry()["state"], "blocked")


class FailureMessagesTest(ReplayTestBase):
    def test_a_revoked_or_expired_token_says_one_sign_in_is_needed_then_waits_for_a_new_one(self) -> None:
        self.approve()
        self.google.refresh_tokens.clear()  # Google no longer honours the saved token
        problem = self.step()
        self.assertEqual(len(self.out), 1)
        self.assertIn("One Google sign-in is needed", self.out[0])
        self.assertIn("expired or was revoked", self.out[0])
        self.assertTrue(problem and problem.startswith("Replay clean-up: One Google sign-in is needed"), problem)
        self.assertNotIn("Traceback", self.out[0] + (problem or ""))
        self.assertEqual(self.google.writes(), [])
        tries = len(self.google.token_calls())
        again = self.step(T0 + timedelta(hours=1))
        self.assertEqual(len(self.google.token_calls()), tries, "the same token isn't tried again every ten minutes")
        self.assertEqual((len(self.out), again), (1, problem), "said once; the status keeps saying it")
        self.assertEqual(self.entry()["attempts"], 0, "a sign-in problem isn't the replay's failed try")
        new_token = "1//0gSecondSignIn-0123456789"
        self.google.refresh_tokens.add(new_token)
        self.write_credentials(refresh=new_token)  # youtube_connect.py ran
        self.assertIsNone(self.step(T0 + timedelta(hours=2)))
        self.assertEqual(self.entry()["state"], "done")
        self.assertIsNone(self.ledger()["auth"].get("message"))

    def test_a_rejected_access_token_mid_run_is_the_same_message(self) -> None:
        self.approve()
        self.google.fail_next("GET", "/youtube/v3/videos", (401, {"error": {"code": 401, "message": "Invalid Credentials",
                                                                            "errors": [{"reason": "authError"}]}}))
        problem = self.step()
        self.assertIn("One Google sign-in is needed", self.out[0])
        self.assertTrue(problem and "sign-in is needed" in problem)

    def test_no_saved_sign_in_says_so_once(self) -> None:
        self.env_file.write_text("OTHER=1\n", encoding="utf-8")
        self.approve()
        problem = self.step()
        self.assertEqual(len(self.out), 1)
        self.assertIn("YouTube isn't connected yet", self.out[0])
        self.assertTrue(problem and "One Google sign-in is needed" in problem)
        self.step(T0 + timedelta(hours=1))
        self.assertEqual((len(self.out), self.google.requests), (1, []))
        self.write_credentials()
        self.assertIsNone(self.step(T0 + timedelta(hours=2)))
        self.assertEqual(self.entry()["state"], "done")

    def test_quota_says_retry_tomorrow_and_tries_again_after_the_midnight_reset(self) -> None:
        self.approve()
        self.google.fail_next("PUT", "/youtube/v3/videos", quota_error())
        problem = self.step()
        self.assertIn("daily limit", self.out[0])
        self.assertIn("Next try at 3:05 AM EST on Sun Nov 29", self.out[0])  # 00:05 Pacific, shown in the pipeline's own time zone
        self.assertTrue(problem and "daily limit" in problem)
        entry = self.entry()
        self.assertEqual(entry["nextAttemptAt"], "2026-11-29T08:05:00.000Z")
        self.assertEqual((entry["state"], entry["attempts"], entry["steps"]), ("retry", 0, {"thumbnail": "done"}))
        calls = len(self.google.requests)
        self.step(T0 + timedelta(hours=16))  # 11 PM Pacific: still the same quota day
        self.assertEqual(len(self.google.requests), calls)
        self.step(T0 + timedelta(hours=17, minutes=6))
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 1, "the finished thumbnail isn't resent")

    def test_the_quota_reset_follows_pacific_time_across_daylight_saving(self) -> None:
        self.assertEqual(replay_cleanup.next_quota_reset(datetime(2026, 7, 1, 20, 0, tzinfo=timezone.utc)),
                         datetime(2026, 7, 2, 7, 5, tzinfo=timezone.utc))  # PDT: midnight is 07:00 UTC
        self.assertEqual(replay_cleanup.next_quota_reset(datetime(2026, 12, 1, 20, 0, tzinfo=timezone.utc)),
                         datetime(2026, 12, 2, 8, 5, tzinfo=timezone.utc))  # PST: 08:00 UTC

    def test_a_refused_thumbnail_names_phone_verification_and_changes_no_text(self) -> None:
        self.approve()
        self.google.fail_next("POST", "/upload/youtube/v3/thumbnails/set", forbidden_error())
        problem = self.step()
        self.assertIn("phone-verified", self.out[0])
        self.assertIn("youtube.com/verify", self.out[0])
        self.assertTrue(problem and "phone-verified" in problem)
        self.assertEqual(self.google.calls("PUT", "/youtube/v3/videos"), [], "title and description wait for the thumbnail")
        self.assertEqual(self.snippet()["title"], "Stream 2026-11-27")
        self.assertEqual(self.entry()["nextAttemptAt"], state.iso(T0 + timedelta(hours=6)))
        calls = len(self.google.requests)
        self.step(T0 + timedelta(hours=1))
        self.assertEqual(len(self.google.requests), calls, "50 units a try: asked again hours later, not every ten minutes")
        self.step(T0 + timedelta(hours=6))
        self.assertEqual(self.entry()["state"], "done")

    def test_a_refusal_that_repeats_is_announced_once_a_day_not_every_try(self) -> None:
        self.approve()
        self.google.fail_next("POST", "/upload/youtube/v3/thumbnails/set", forbidden_error(), times=4)
        for hours in (0, 6, 12, 18):
            self.step(T0 + timedelta(hours=hours))
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 4, "it keeps trying every 6 hours")
        self.assertEqual(len(self.out), 2, self.out)  # one line for 28 Nov's try, one for 29 Nov's tries
        self.assertTrue(all("phone-verified" in line for line in self.out))

    def test_an_unknown_video_is_a_plain_message_and_waits_for_the_record_to_change(self) -> None:
        self.approve(notes="videoId: ZZZZZZZZZZZ")
        listing = [{"id": "ZZZZZZZZZZZ", "title": "x", "live_status": "was_live", "duration": None}]
        self.step(listing=listing)
        self.assertIn("shows no video with this ID", self.out[0])
        self.assertEqual(self.entry_for("ZZZZZZZZZZZ")["state"], "blocked")
        self.step(T0 + timedelta(hours=1), listing=listing)
        self.assertEqual(len(self.out), 1)

    def test_youtube_refusing_the_text_is_one_line_naming_its_reason(self) -> None:
        self.approve()
        self.google.fail_next("PUT", "/youtube/v3/videos", (400, {"error": {"code": 400, "message": "The request metadata specifies an invalid video title.",
                                                                          "errors": [{"reason": "invalidTitle"}]}}))
        self.step()
        self.assertIn("invalidTitle", self.out[0])
        self.assertEqual(self.entry()["state"], "blocked")


class ReadbackTest(ReplayTestBase):
    def test_a_mismatch_is_not_done_and_names_the_field(self) -> None:
        self.approve()
        self.google.drop_on_update.add("description")  # YouTube answers 200 but keeps the old description
        problem = self.step()
        entry = self.entry()
        self.assertEqual((entry["state"], entry["errorKind"]), ("retry", "mismatch"))
        self.assertIn("description", self.out[0])
        self.assertIn("doesn't match what was approved", self.out[0])
        self.assertTrue(problem and "description" in problem)
        self.assertEqual(self.sleeps, [replay_cleanup.READBACK_WAIT_S] * (replay_cleanup.READBACK_TRIES - 1), "the readback waits for a lagging copy")
        self.assertNotIn("update", entry["steps"], "the text is written again on the retry")
        self.google.drop_on_update.clear()
        self.step(T0 + timedelta(minutes=15))
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(self.snippet()["description"], DESCRIPTION)
        self.assertEqual(len(self.google.calls("POST", "/upload/youtube/v3/thumbnails/set")), 1)
        self.assertEqual(self.google.playlists[PLAYLIST], [VIDEO])

    def test_a_lagging_copy_that_catches_up_within_the_readback_is_fine(self) -> None:
        self.approve()
        real = self.google._api
        reads = {"n": 0}

        def lagging(method: str, path: str, query: dict, raw: bytes):
            status, body = real(method, path, query, raw)
            if (method, path) == ("GET", "/youtube/v3/videos") and len(self.google.calls("PUT", "/youtube/v3/videos")):
                reads["n"] += 1
                if reads["n"] == 1:  # the first readback still shows the old title
                    body["items"][0]["snippet"]["title"] = "Stream 2026-11-27"
            return status, body

        with mock.patch.object(self.google, "_api", lagging):
            self.assertIsNone(self.step())
        self.assertEqual(self.entry()["state"], "done")
        self.assertEqual(self.sleeps, [replay_cleanup.READBACK_WAIT_S])

    def test_after_the_last_try_a_mismatch_stops_until_the_record_changes(self) -> None:
        self.approve()
        self.google.drop_on_update.add("title")
        for minutes in (0, 15, 75, 315):  # backoff 15, 60, 240 min, then terminal
            self.step(T0 + timedelta(minutes=minutes))
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("failed", 4))
        self.assertIn("gave up", self.out[-1])
        sent = len(self.google.requests)
        self.step(T0 + timedelta(days=3))
        self.assertEqual(len(self.google.requests), sent, "stuck replays are not retried forever")
        self.google.drop_on_update.clear()
        self.approve(description=DESCRIPTION + "\n\nEdited.")  # a person changed the record
        self.step(T0 + timedelta(days=3, hours=1))
        self.assertEqual(self.entry()["state"], "done")


class WatcherHookTest(ReplayTestBase):
    """The watcher still runs the replay step every pass, but since it has no YouTube listing and no
    yt-dlp lookup (the PC's recordings are its source), so a replay is never discovered there. A replay whose
    `was_live` was confirmed before (the ledger's `ready`) is still retried."""

    def setUp(self) -> None:
        super().setUp()
        self.launches: list = []
        patcher = mock.patch.object(watch, "systemd_run", side_effect=lambda cmd: self.launches.append(cmd) or (0, ""))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_watch(self, at: datetime = T0) -> int:
        return watch.run(self.cfg, self.config_path, at=at, out=self.out.append)  # the share is a dead address: the PC is "asleep"

    def status(self) -> dict:
        return json.loads((Path(self.cfg["dataDir"]) / "pipeline-status.json").read_text(encoding="utf-8"))

    def test_the_watcher_no_longer_discovers_replays_so_the_cleanup_stays_dormant(self) -> None:
        self.approve()
        self.assertEqual(self.run_watch(), 0)
        self.assertEqual((self.google.requests, self.queue.requests, self.out), ([], [], []))
        self.assertIsNone(self.status()["lastError"])
        self.assertEqual(set(self.status()), {"checkedAt", "channel", "lastError", "job", "recent"}, "the status file keeps its fields")

    def test_a_replay_confirmed_earlier_is_still_retried_by_the_watcher(self) -> None:
        self.approve()
        self.google.fail_next("PUT", "/youtube/v3/videos", (503, {"error": {"code": 503, "message": "x", "errors": [{"reason": "backendError"}]}}))
        self.step()  # discovered by hand (a listing and was_live), as the manual path does
        self.assertEqual((self.entry()["state"], self.entry()["ready"]), ("retry", True))
        self.assertEqual(self.run_watch(T0 + timedelta(minutes=20)), 0)
        self.assertEqual(self.entry()["state"], "done", "no was_live lookup was needed for a replay already confirmed")
        self.assertEqual(self.out[-1], f'Replay "{TITLE}" is cleaned up on YouTube: title and description, thumbnail and playlist set and checked.')

    def test_the_status_file_carries_the_plain_english_problem(self) -> None:
        self.approve()
        self.google.refresh_tokens.clear()
        self.step()
        self.assertEqual(sum("sign-in is needed" in line for line in self.out), 1)
        self.run_watch(T0 + timedelta(minutes=10))
        self.assertIn("One Google sign-in is needed", self.status()["lastError"], "the status keeps showing it")
        self.assertEqual(sum("sign-in is needed" in line for line in self.out), 1, "announced once")

    def test_disabled_the_watcher_behaves_exactly_as_before(self) -> None:
        self.cfg["replayCleanup"]["enabled"] = False
        self.approve()
        self.run_watch()
        self.assertEqual((self.queue.requests, self.google.requests), ([], []))

    def test_a_bug_in_the_replay_step_is_contained_logged_and_shown(self) -> None:
        self.approve()
        with mock.patch.object(replay_cleanup, "_run_step", side_effect=RuntimeError("boom")):
            self.assertEqual(self.run_watch(), 0, "the watcher itself still succeeds")
        self.assertIn("Replay clean-up failed unexpectedly (RuntimeError)", self.status()["lastError"])
        log = (Path(self.cfg["dataDir"]) / "logs" / replay_cleanup.ERROR_LOG).read_text(encoding="utf-8")
        self.assertIn("RuntimeError: boom", log)


class CommandLineTest(ReplayTestBase):
    def run_cli(self, *args: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = replay_cleanup.main([*args, "--config", str(self.config_path)])
        return code, buffer.getvalue()

    def test_dry_run_shows_the_plan_and_calls_nothing(self) -> None:
        self.approve()
        code, text = self.run_cli("--video", VIDEO, "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn(f'title "{TITLE}"', text)
        self.assertIn("about 150 quota units", text)
        self.assertEqual(self.google.requests, [])

    def test_apply_then_repeat_is_a_no_op(self) -> None:
        self.approve()
        code, text = self.run_cli("--video", VIDEO)
        self.assertEqual((code, self.entry()["state"]), (0, "done"))
        self.assertIn("is cleaned up on YouTube", text)
        writes = len(self.google.writes())
        code, text = self.run_cli("--video", VIDEO)
        self.assertEqual(code, 0)
        self.assertIn("Already applied", text)
        self.assertEqual(len(self.google.writes()), writes)
        self.assert_no_secrets(text)

    def test_no_record_and_bad_arguments_are_plain_messages(self) -> None:
        code, text = self.run_cli("--video", VIDEO)
        self.assertEqual(code, 1)
        self.assertIn("No approved replay record", text)
        code, text = self.run_cli("--video", "nope")
        self.assertEqual(code, 2)
        self.assertNotIn("Traceback", text)

    def test_the_cli_needs_no_was_live_gate_and_reports_a_sign_in_problem(self) -> None:
        self.approve()
        self.google.refresh_tokens.clear()
        code, text = self.run_cli("--video", VIDEO)
        self.assertEqual(code, 1)
        self.assertIn("One Google sign-in is needed", text)
        self.assertNotIn("Traceback", text)

    def test_a_manual_run_applies_while_the_watcher_is_off_and_says_so(self) -> None:
        """`enabled` gates the watcher; a run by hand is an explicit act."""
        self.approve()
        self.cfg["replayCleanup"]["enabled"] = False
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        code, text = self.run_cli("--video", VIDEO)
        self.assertEqual((code, self.entry()["state"]), (0, "done"))
        self.assertEqual(text.splitlines()[1], "watcher is off; applying because you ran it by hand", "right after the plan line")
        self.assertIn("is cleaned up on YouTube", text)
        self.assertEqual(len(self.google.writes()), 3)

    def test_the_off_line_is_only_for_a_manual_run_that_applies_while_disabled(self) -> None:
        self.approve()
        code, text = self.run_cli("--video", VIDEO)  # enabled in the base config
        self.assertNotIn("watcher is off", text)
        self.cfg["replayCleanup"]["enabled"] = False
        self.config_path.write_text(json.dumps(self.cfg), encoding="utf-8")
        before = len(self.google.requests)
        code, text = self.run_cli("--video", VIDEO, "--dry-run")
        self.assertEqual(code, 0)
        self.assertNotIn("watcher is off", text, "a dry run applies nothing, so it doesn't claim to")
        self.assertEqual(len(self.google.requests), before)

    def test_help_says_enabled_gates_the_watcher_and_a_manual_run_applies_regardless(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer), self.assertRaises(SystemExit):
            replay_cleanup.main(["--help"])
        self.assertIn("replayCleanup.enabled gates the watcher; a manual --video run applies regardless",
                      " ".join(buffer.getvalue().split()))

    def test_the_watcher_path_makes_zero_google_requests_while_disabled(self) -> None:
        """Same fixture as the manual run above (record approved, sign-in saved, replay was_live): only the entry differs."""
        self.approve()
        self.cfg["replayCleanup"]["enabled"] = False
        self.assertIsNone(self.step())
        self.assertEqual((self.google.requests, self.queue.requests, self.status_calls, self.out), ([], [], [], []))
        self.assertFalse((Path(self.cfg["dataDir"]) / "replays.json").exists())


class PerTargetShortRecordsTest(unittest.TestCase):
    """the clip job queues a Short's YouTube words as a record of its own (platform "shorts",
    shortTargets ["youtube"]). Replay clean-up reads only replay records (platform "youtube", postType "replay"), so
    such a record is never taken for a replay's approved text, even with a videoId line, and nothing here touches it."""

    def test_a_shorts_record_for_youtube_alone_is_never_a_replays_approved_text(self) -> None:
        short = {"id": "1230", "platform": "shorts", "postType": "short", "status": "approved", "approvedBy": "the creator",
                 "shortTargets": ["youtube"], "title": "The fix was one line",
                 "content": "One bad push took the site down.\n#AICoding #Debugging #BuildInPublic",
                 "videoPath": "/media/clip.mp4", "notes": f"videoId: {VIDEO}"}
        replay = dict(short, id="1229", platform="youtube", postType="replay")
        self.assertEqual(replay_cleanup.approved_records([short]), {})
        self.assertEqual(replay_cleanup.approved_records([short, replay]), {VIDEO: replay})


class ConfigTest(unittest.TestCase):
    def test_settings_are_validated_with_plain_messages(self) -> None:
        root = "/home/user/thumbs"
        good = {"enabled": True, "playlistId": "PLtestplaylist0001", "categoryId": "28", "thumbnailRoot": root}
        self.assertTrue(replay_cleanup.settings({"replayCleanup": good}).enabled)
        self.assertFalse(replay_cleanup.settings({}).enabled, "no block means off")
        for name, change in {"enabled": {"enabled": "yes"}, "playlist": {"playlistId": "bad id!"}, "category": {"categoryId": 28},
                             "root": {"thumbnailRoot": "relative/path"}, "no root": {"thumbnailRoot": ""}}.items():
            with self.subTest(name), self.assertRaises(replay_cleanup.ReplayConfigError):
                replay_cleanup.settings({"replayCleanup": {**good, **change}})

    def test_an_unknown_key_is_refused_so_a_typo_never_passes_silently(self) -> None:
        example = json.loads((Path(replay_cleanup.__file__).parent / "config.example.json").read_text(encoding="utf-8"))
        self.assertFalse(replay_cleanup.settings(example).enabled, "every shipped key is known")
        typo = {**example["replayCleanup"], "thumbnailroot": "/srv/thumbs"}
        with self.assertRaisesRegex(replay_cleanup.ReplayConfigError, r"replayCleanup has unknown key\(s\): thumbnailroot"):
            replay_cleanup.settings({"replayCleanup": typo})
        self.assertEqual(replay_cleanup.run_step({"replayCleanup": typo}, [], T0, lambda _video: {}, lambda _line: None),
                         "Replay clean-up isn't set up right: replayCleanup has unknown key(s): thumbnailroot. "
                         "Check the spelling against config.example.json.", "the watcher shows it in the status file")

    def test_the_thumbnail_folder_is_checked_only_when_the_step_is_on(self) -> None:
        example = json.loads((Path(replay_cleanup.__file__).parent / "config.example.json").read_text(encoding="utf-8"))
        self.assertEqual((example["replayCleanup"]["enabled"], example["replayCleanup"]["thumbnailRoot"]), (False, ""))
        with tempfile.TemporaryDirectory(prefix="replay-example-") as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps({**example, "dataDir": f"{tmp}/data", "mediaRoot": f"{tmp}/media"}), encoding="utf-8")
            cfg = state.load_config(path)
            self.assertIsNone(replay_cleanup.run_step(cfg, [], T0, lambda _video: {}, lambda _line: None),
                              "the shipped example's switched-off step reports no problem")
        self.assertIsNone(replay_cleanup.settings(cfg).thumbnail_root)
        off = replay_cleanup.settings({"replayCleanup": {**example["replayCleanup"], "thumbnailRoot": "/srv/thumbs"}})
        self.assertEqual(off.thumbnail_root, Path("/srv/thumbs"), "a set folder is still used by a run by hand")
        with self.assertRaisesRegex(replay_cleanup.PlanError, "replayCleanup.thumbnailRoot isn't set"):
            replay_cleanup.build_plan(replay_record(Path("/srv/thumbs/a.png")), VIDEO, replay_cleanup.settings(cfg))


if __name__ == "__main__":
    unittest.main()
