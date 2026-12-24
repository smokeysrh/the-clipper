#!/usr/bin/env python3
"""YouTube client tests: token refresh, the plain-English message for each way a call fails,
credentials handling, and the guards (no redirects, loopback-only test origins, pictures only).

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -B -m unittest discover -s shorts/tests -p 'test_youtube_api.py' -v
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from fake_youtube import (ANALYTICS_SCOPE, CLIENT_ID, CLIENT_SECRET, PNG_1X1, REFRESH_TOKEN, SCOPE, SECRETS, VIDEO, FakeGoogle,
                          analytics_table, api_disabled_error, forbidden_error, missing_scope_error, quota_error)
from stream_fixtures import SHORTS  # noqa: F401  (puts scripts/shorts on sys.path)

import env_store
import youtube_api as yt


class ClientTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.google = FakeGoogle()
        self.addCleanup(self.google.close)
        for patcher in (mock.patch.object(yt, "TOKEN_URL", self.google.url + "/token"),
                        mock.patch.object(yt, "API_ORIGIN", self.google.url),
                        mock.patch.object(yt, "ANALYTICS_ORIGIN", self.google.url)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.creds = yt.Credentials(CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN)

    def failure(self, call) -> yt.YouTubeError:
        with self.assertRaises(yt.YouTubeError) as caught:
            call()
        for secret in SECRETS:
            self.assertNotIn(secret, caught.exception.message)
        return caught.exception


class TokenTest(ClientTestBase):
    def test_the_refresh_token_becomes_an_access_token_once_per_client(self) -> None:
        client = yt.Client(self.creds)
        self.assertEqual(client.video(VIDEO)["id"], VIDEO)  # type: ignore[index]
        client.video(VIDEO)
        self.assertEqual(len(self.google.token_calls()), 1)
        self.assertIsNone(yt.Client(self.creds).video("nope-nope-no"))

    def test_an_expired_or_revoked_refresh_token_is_one_plain_sign_in_message(self) -> None:
        self.google.refresh_tokens.clear()
        error = self.failure(lambda: yt.Client(self.creds).video(VIDEO))
        self.assertEqual(error.kind, yt.SIGNIN)
        self.assertTrue(error.message.startswith("One Google sign-in is needed: "), error.message)
        self.assertIn("expired or was revoked", error.message)
        self.assertIn("youtube_connect.py", error.message)

    def test_a_deleted_client_is_a_sign_in_message_about_the_client(self) -> None:
        error = self.failure(lambda: yt.Client(yt.Credentials("999-other.apps.googleusercontent.com", None, REFRESH_TOKEN)).video(VIDEO))
        self.assertEqual(error.kind, yt.SIGNIN)
        self.assertIn("doesn't recognise our app's client", error.message)

    def test_google_having_a_bad_day_is_transient_not_a_sign_in_problem(self) -> None:
        self.google.fail_next("POST", "/token", (503, {"error": "backend_error"}))
        self.assertEqual(self.failure(lambda: yt.Client(self.creds).video(VIDEO)).kind, yt.TRANSIENT)

    def test_a_client_without_a_secret_sends_none(self) -> None:
        creds = yt.Credentials(CLIENT_ID, None, REFRESH_TOKEN)
        yt.Client(creds).video(VIDEO)
        self.assertEqual(len(self.google.token_calls()), 1)


class ApiErrorTest(ClientTestBase):
    def test_each_failure_has_its_kind_and_a_plain_message(self) -> None:
        cases = [
            ("quota", ("PUT", "/youtube/v3/videos"), quota_error(), yt.QUOTA, "daily limit"),
            ("token rejected", ("GET", "/youtube/v3/videos"), (401, {"error": {"code": 401, "message": "x", "errors": [{"reason": "authError"}]}}),
             yt.SIGNIN, "One Google sign-in is needed"),
            ("wrong scope", ("GET", "/youtube/v3/videos"), (403, {"error": {"code": 403, "message": "x", "errors": [{"reason": "insufficientPermissions"}]}}),
             yt.SIGNIN, "One Google sign-in is needed"),
            ("server error", ("GET", "/youtube/v3/videos"), (503, {"error": {"code": 503, "message": "x", "errors": [{"reason": "backendError"}]}}),
             yt.TRANSIENT, "temporary problem"),
            ("too fast", ("GET", "/youtube/v3/videos"), (429, {"error": {"code": 429, "message": "x", "errors": [{"reason": "rateLimitExceeded"}]}}),
             yt.TRANSIENT, "temporary problem"),
            ("not found", ("GET", "/youtube/v3/videos"), (404, {"error": {"code": 404, "message": "x", "errors": [{"reason": "videoNotFound"}]}}),
             yt.REJECTED, "videoNotFound"),
            ("bad request", ("GET", "/youtube/v3/videos"), (400, {"error": {"code": 400, "message": "bad title", "errors": [{"reason": "invalidTitle"}]}}),
             yt.REJECTED, "invalidTitle: bad title"),
            ("no body at all", ("GET", "/youtube/v3/videos"), (400, {}), yt.REJECTED, "refused the request"),
        ]
        for name, (method, path), answer, kind, words in cases:
            with self.subTest(name):
                self.google.fail_next(method, path, answer)
                call = ((lambda: yt.Client(self.creds).update_snippet(VIDEO, {"title": "t", "categoryId": "28"})) if method == "PUT"
                        else (lambda: yt.Client(self.creds).video(VIDEO)))
                error = self.failure(call)
                self.assertEqual(error.kind, kind)
                self.assertIn(words, error.message)
                self.assertNotIn("Traceback", error.message)

    def test_thumbnail_refusals_name_phone_verification_or_the_rate_limit(self) -> None:
        picture = Path(tempfile.mkdtemp(prefix="yt-api-test-")) / "t.png"
        self.addCleanup(shutil.rmtree, picture.parent, ignore_errors=True)
        picture.write_bytes(PNG_1X1)
        self.google.fail_next("POST", "/upload/youtube/v3/thumbnails/set", forbidden_error())
        error = self.failure(lambda: yt.Client(self.creds).set_thumbnail(VIDEO, picture))
        self.assertEqual(error.kind, yt.WAIT)
        self.assertIn("phone-verified", error.message)
        self.google.fail_next("POST", "/upload/youtube/v3/thumbnails/set", (429, {"error": {"code": 429, "message": "x", "errors": [{"reason": "uploadRateLimitExceeded"}]}}))
        error = self.failure(lambda: yt.Client(self.creds).set_thumbnail(VIDEO, picture))
        self.assertEqual(error.kind, yt.WAIT)
        self.assertIn("too many custom thumbnails", error.message)

    def test_an_unreachable_google_is_transient(self) -> None:
        error = self.failure(lambda: yt.Client(self.creds, "http://127.0.0.1:9").video(VIDEO))  # port 9: nothing listens
        self.assertEqual((error.kind, error.message), (yt.TRANSIENT, "couldn't reach Google"))

    def test_a_redirect_is_refused_so_the_token_never_follows_it(self) -> None:
        seen: list[dict] = []

        class Target(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                seen.append(dict(self.headers))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        target = ThreadingHTTPServer(("127.0.0.1", 0), Target)
        threading.Thread(target=target.serve_forever, daemon=True).start()
        self.addCleanup(target.server_close)
        self.addCleanup(target.shutdown)
        where = f"http://127.0.0.1:{target.server_address[1]}/steal"

        class Bouncer(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(302)
                self.send_header("Location", where)
                self.send_header("Content-Length", "0")
                self.end_headers()

        bouncer = ThreadingHTTPServer(("127.0.0.1", 0), Bouncer)
        threading.Thread(target=bouncer.serve_forever, daemon=True).start()
        self.addCleanup(bouncer.server_close)
        self.addCleanup(bouncer.shutdown)
        client = yt.Client(self.creds, f"http://127.0.0.1:{bouncer.server_address[1]}")
        self.failure(lambda: client.video(VIDEO))
        self.assertEqual(seen, [], "the Authorization header never reached the redirect target")


class AnalyticsReportTest(ClientTestBase):
    """YouTube Analytics API v2 `reports` for one video."""

    NUMBERS = {"views": 321, "engagedViews": 250, "averageViewDuration": 14.2, "averageViewPercentage": 143.7, "likes": 12,
               "comments": 1, "shares": 3, "subscribersGained": 2}

    def test_one_video_one_window_and_every_metric_asked_for(self) -> None:
        self.google.analytics[VIDEO] = dict(self.NUMBERS)
        report = yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26")
        self.assertEqual(report, self.NUMBERS, "averageViewPercentage above 100 is returned as given")
        (call,) = self.google.calls("GET", "/v2/reports")
        self.assertEqual(call["query"], {"ids": "channel==MINE", "startDate": "2026-12-19", "endDate": "2026-12-26",
                                         "metrics": ",".join(yt.ANALYTICS_METRICS), "filters": f"video=={VIDEO}"})
        self.assertEqual(self.google.writes(), [])

    def test_a_video_with_no_row_is_none_not_an_error(self) -> None:
        self.assertIsNone(yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26"))

    def test_a_missing_metric_is_left_out_and_a_malformed_table_is_refused(self) -> None:
        self.google.analytics[VIDEO] = {"views": 5}
        self.assertEqual(yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26"), {"views": 5})
        self.google.fail_next("GET", "/v2/reports", (200, {"columnHeaders": [{"name": "views"}], "rows": [[1, 2]]}))
        self.assertEqual(self.failure(lambda: yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26")).kind, yt.REJECTED)

    def test_a_sign_in_without_the_analytics_permission_says_so(self) -> None:
        self.google.api_scopes = {SCOPE}
        error = self.failure(lambda: yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26"))
        self.assertEqual((error.kind, error.status), (yt.SIGNIN, 403))
        self.assertTrue(error.message.startswith("One Google sign-in is needed: "), error.message)
        self.assertIn("permission to read analytics", error.message)
        self.assertIn("youtube_connect.py", error.message)

    def test_the_scope_reason_is_read_from_either_shape_of_google_error(self) -> None:
        details_only = (403, {"error": {"code": 403, "message": "scopes", "status": "PERMISSION_DENIED", "details": [
            {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "ACCESS_TOKEN_SCOPE_INSUFFICIENT"}]}})
        for name, answer in (("errors[].reason", missing_scope_error()), ("details[].reason", details_only)):
            with self.subTest(name):
                self.google.fail_next("GET", "/v2/reports", answer)
                self.assertEqual(self.failure(lambda: yt.Client(self.creds).video_report(VIDEO, "a", "b")).kind, yt.SIGNIN)

    def test_a_switched_off_analytics_api_is_named_in_the_error(self) -> None:
        self.google.fail_next("GET", "/v2/reports", api_disabled_error())
        error = self.failure(lambda: yt.Client(self.creds).video_report(VIDEO, "2026-12-19", "2026-12-26"))
        self.assertEqual(error.kind, yt.REJECTED)
        self.assertIn("switched off in our Google Cloud project", error.message)

    def test_the_scopes_the_sign_in_asks_for_are_both_and_the_analytics_one_is_read_only(self) -> None:
        self.assertEqual(yt.SCOPES, (SCOPE, ANALYTICS_SCOPE))
        self.assertTrue(yt.ANALYTICS_SCOPE.endswith("yt-analytics.readonly"))
        self.assertEqual(analytics_table({"views": 1})["rows"], [[1]])


class GuardsTest(unittest.TestCase):
    def test_test_origins_must_be_loopback(self) -> None:
        with mock.patch.dict(os.environ, {"SHORTS_YT_TEST": "https://evil.example"}):
            with self.assertRaises(ValueError):
                yt._origin("SHORTS_YT_TEST", "https://www.googleapis.com")
        with mock.patch.dict(os.environ, {"SHORTS_YT_TEST": "http://127.0.0.1:5555/"}):
            self.assertEqual(yt._origin("SHORTS_YT_TEST", "x"), "http://127.0.0.1:5555")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHORTS_YT_TEST", None)
            self.assertEqual(yt._origin("SHORTS_YT_TEST", "https://www.googleapis.com"), "https://www.googleapis.com")

    def test_only_real_pictures_can_be_uploaded(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="yt-api-test-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        png, jpg, text, empty = folder / "a.png", folder / "b.jpg", folder / "c.png", folder / "d.png"
        png.write_bytes(PNG_1X1)
        jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 20)
        text.write_text("hello", encoding="utf-8")
        empty.write_bytes(b"")
        self.assertEqual((yt.image_type(png), yt.image_type(jpg)), ("image/png", "image/jpeg"))
        for bad in (text, empty, folder / "missing.png"):
            with self.subTest(bad=bad.name), self.assertRaises(yt.YouTubeError) as caught:
                yt.image_type(bad)
            self.assertEqual(caught.exception.kind, yt.REJECTED)

    def test_saved_credentials_need_the_client_id_and_the_refresh_token(self) -> None:
        folder = Path(tempfile.mkdtemp(prefix="yt-api-test-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = folder / "env"
        self.assertIsNone(yt.read_credentials(path))
        env_store.write_env_values(path, {yt.CLIENT_ID_NAME: CLIENT_ID})
        self.assertIsNone(yt.read_credentials(path))
        env_store.write_env_values(path, {yt.REFRESH_TOKEN_NAME: REFRESH_TOKEN})
        self.assertEqual(yt.read_credentials(path), yt.Credentials(CLIENT_ID, None, REFRESH_TOKEN))
        env_store.write_env_values(path, {yt.CLIENT_SECRET_NAME: CLIENT_SECRET})
        self.assertEqual(yt.read_credentials(path), yt.Credentials(CLIENT_ID, CLIENT_SECRET, REFRESH_TOKEN))


if __name__ == "__main__":
    unittest.main()
