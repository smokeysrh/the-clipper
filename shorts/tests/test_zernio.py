#!/usr/bin/env python3
"""Zernio client contract tests against recorded request shapes, and the fake Zernio that the
publisher and connect tests share.

Run (bytecode-prefix safe):
  env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    python3 -B -m unittest discover -s shorts/tests -p 'test_zernio*.py'

Recorded shapes: The engine's reference client tests ($SHORTS_ENGINE_DIR/tests/zernio/posts.e2e.cjs and
tests/zernio/support/mock-posts.cjs, written against Zernio API 1.62) and docs.zernio.com as read on 2026-11-26
(create post, media uploads, post lifecycle, the YouTube, TikTok, Instagram and X pages). Nothing
here talks to zernio.com: every call goes to FakeZernio on 127.0.0.1.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import unittest
import urllib.parse
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SHORTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SHORTS))
import zernio  # noqa: E402

KEY = "sk_" + "5e" * 32  # a dummy key in Zernio's documented shape: sk_ + 64 hex characters
PRESIGN_TYPES = {"video/mp4", "video/quicktime", "video/webm", "video/x-m4v", "image/jpeg", "image/png"}
POST_URLS = {
    "youtube": "https://www.youtube.com/shorts/yt{n}",
    "tiktok": "https://www.tiktok.com/@exampletok/video/70000000000{n:08d}",  # 19 digits, like TikTok's own ids
    "instagram": "https://www.instagram.com/reel/ig{n}/",
    "twitter": "https://x.com/examplex/status/{n}",
}
TIKTOK_PRIVACY = {"PUBLIC_TO_EVERYONE", "MUTUAL_FOLLOW_FRIENDS", "SELF_ONLY"}
# a 23-tag set of the length (414 of YouTube's 500) the limit tests are built around, and a playlist id
EXAMPLE_TAGS = [
    "example channel",
    "example agents",
    "ai agents",
    "ai tools",
    "ai team",
    "ai automation",
    "automation tips",
    "running a project with ai",
    "ai workflow",
    "build in public",
    "building in public",
    "coding with ai",
    "coding tutorial",
    "debugging",
    "developer life",
    "software engineering",
    "tech humor",
    "live coding",
    "how to use ai",
    "ai for beginners",
    "ai news",
    "side projects",
    "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"]
EXAMPLE_PLAYLIST = "PLexampleplaylist01"


def default_accounts() -> list[dict]:
    """GET /v1/accounts items in Zernio's shape (docs quickstart; the engine mock-zernio.cjs)."""
    def account(n: int, platform: str, username: str) -> dict:
        return {"_id": f"66b2e19d8c3f5a7e9d0b1c0{n}", "platform": platform, "username": username,
                "displayName": f"example account on {platform}", "isActive": True, "needsReconnection": False,
                "profileId": {"_id": "65f1c0a9e2b5af0012ab3400", "name": "Default"}}
    return [account(1, "youtube", "examplechannel"), account(2, "tiktok", "@exampletok"),
            account(3, "instagram", "example.reels"), account(4, "twitter", "examplex")]


class FakeZernio:
    """A local stand-in for zernio.com: accounts, presign + storage PUT, posts with Idempotency-Key /
    x-request-id replay and the 24-hour content dedup (409), per-platform publish outcomes, and
    the CLI device sign-in. Requests are recorded without the Authorization value."""

    def __init__(self, api_key: str = KEY, accounts: list[dict] | None = None, dedup: bool = True):
        self.api_key = api_key
        self.accounts = default_accounts() if accounts is None else accounts
        self.dedup = dedup
        self.requests: list[dict] = []
        self.posts: dict[str, dict] = {}
        self.by_key: dict[str, str] = {}
        self.fingerprints: dict[tuple, str] = {}
        self.uploads: list[dict] = []
        self.presigned: dict[str, str] = {}
        self.outcomes: dict[str, object] = {}  # platform -> "published" | "uploading" | ("failed", text)
        # (platform | None, action): ("respond", status, body), ("drop",) or ("hang",): the last two
        # make the post and never answer; "hang" holds the request open until `release` is set.
        self.create_script: list[tuple] = []
        self.release = threading.Event()
        self.accounts_error: tuple | None = None  # (status, body) for GET /v1/accounts
        # the inbox comment routes of TikTok's Business-app lane. Comments by TikTok video id (the link's id,
        # never Zernio's post id: those answer 404 here). comment_script: (route, "respond", status, body) or
        # (route, "drop") with route post, pin or list; "drop" makes the comment and never answers; (post | pin,
        # "hang") does the step and holds the answer open until `release` is set.
        self.comments: dict[str, list[dict]] = {}
        self.comment_keys: dict[str, dict] = {}
        self.comment_script: list[tuple] = []
        self.hide_comments = False  # TikTok silently hides every comment it is sent (isHidden true on readback)
        self.comments_per_page: int | None = None
        self.presign_error: tuple | None = None
        self.upload_error: tuple | None = None  # (status, body) for every storage PUT
        self.redirect_to: str | None = None  # answer API calls with a 302 to this URL
        self.device_code = "dc_" + "7f" * 20
        self.user_code = "WXYZ-2345"
        self.login_polls: list[tuple] = [(200, {"status": "pending"}),
                                         (200, {"status": "authorized", "apiKey": api_key})]
        self._n = 0
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self.release.set()
        self.server.shutdown()
        self.server.server_close()

    def calls(self, method: str, path_prefix: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == method and r["path"].startswith(path_prefix)]

    def creates(self) -> list[dict]:
        return self.calls("POST", "/api/v1/posts")

    def set_entry(self, post_id: str, **fields) -> None:
        """Move a stored post along, as Zernio does while a platform finishes."""
        post = self.posts[post_id]
        post["platforms"][0].update(fields)
        post["status"] = self._aggregate(post["platforms"])

    # -- HTTP plumbing -------------------------------------------------------------------------

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                fake._dispatch(self, "GET")

            def do_POST(self) -> None:  # noqa: N802
                fake._dispatch(self, "POST")

            def do_PUT(self) -> None:  # noqa: N802
                fake._dispatch(self, "PUT")

        return Handler

    @staticmethod
    def _read(h) -> bytes:
        length = int(h.headers.get("Content-Length") or 0)
        return h.rfile.read(length) if length else b""

    @staticmethod
    def _send(h, status: int, payload=None, headers: dict | None = None) -> None:
        data = b"" if payload is None else json.dumps(payload).encode("utf-8")
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            h.send_header(name, value)
        h.end_headers()
        h.wfile.write(data)

    def _dispatch(self, h, method: str) -> None:
        split = urllib.parse.urlsplit(h.path)
        path = split.path
        raw = self._read(h)
        auth = h.headers.get("Authorization")
        auth_state = ("missing" if auth is None else "ok" if auth == f"Bearer {self.api_key}"
                      else "device" if auth == f"Bearer {self.device_code}" else "wrong")
        headers = {k.lower(): v for k, v in h.headers.items() if k.lower() != "authorization"}
        body = None
        if raw and "json" in headers.get("content-type", ""):
            try:
                body = json.loads(raw)
            except ValueError:
                body = None
        record = {"method": method, "path": path, "query": urllib.parse.parse_qs(split.query),
                  "auth": auth_state, "headers": headers, "body": body, "size": len(raw)}
        with self._lock:
            self.requests.append(record)
        if method == "POST" and path == "/api/auth/cli/initiate":
            expires = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat().replace("+00:00", "Z")
            return self._send(h, 200, {"deviceCode": self.device_code, "userCode": self.user_code,
                                       "browserUrl": f"{self.url}/cli/authorize?code={self.user_code}",
                                       "expiresAt": expires, "interval": 1})
        if method == "GET" and path == "/api/auth/cli/poll":
            if auth_state != "device":
                return self._send(h, 401, {"error": "Unauthorized"})
            with self._lock:
                status, answer = self.login_polls.pop(0) if len(self.login_polls) > 1 else self.login_polls[0]
            return self._send(h, status, answer)
        if method == "PUT" and path.startswith("/upload/"):
            return self._upload(h, path[len("/upload/"):], split.query, raw, auth_state)
        if not path.startswith("/api/v1/"):
            return self._send(h, 404, {"error": "Not found"})
        if self.redirect_to:
            return self._send(h, 302, None, {"Location": self.redirect_to})
        if auth_state != "ok":  # Zernio's body for any bad or missing key (the engine mock, observed)
            return self._send(h, 401, {"error": "Unauthorized"})
        if method == "GET" and path == "/api/v1/accounts":
            if self.accounts_error:
                return self._send(h, *self.accounts_error)
            return self._send(h, 200, {"accounts": self.accounts, "hasAnalyticsAccess": False})
        if method == "POST" and path == "/api/v1/media/presign":
            return self._presign(h, body or {})
        if path.startswith("/api/v1/inbox/comments/"):
            return self._comments(h, method, path[len("/api/v1/inbox/comments/"):], split.query, body or {}, headers)
        if method == "POST" and path == "/api/v1/posts":
            return self._create(h, body or {}, headers)
        if method == "GET" and path.startswith("/api/v1/posts/"):
            post = self.posts.get(urllib.parse.unquote(path[len("/api/v1/posts/"):]))
            if post is None:
                return self._send(h, 404, {"error": "Post not found", "type": "not_found", "code": "post_not_found"})
            return self._send(h, 200, {"post": post})
        return self._send(h, 404, {"error": "Not found"})

    def _tiktok_videos(self) -> dict[str, str]:
        """TikTok video id (from the published post's link) -> the account it was posted on."""
        found: dict[str, str] = {}
        for post in self.posts.values():
            for entry in post.get("platforms", []):
                url = entry.get("platformPostUrl")
                if entry.get("platform") == "tiktok" and isinstance(url, str) and "/video/" in url:
                    found[url.rsplit("/video/", 1)[1].strip("/")] = entry["accountId"]["_id"]
        return found

    def _comments(self, h, method: str, rest: str, query: str, body: dict, headers: dict) -> None:
        """/api/v1/inbox/comments/{postId}[/{commentId}/pin] as docs.zernio.com describes them for TikTok: post a
        top-level comment (200 {success, data: {commentId, isReply}}), pin it ({status, commentId, pinned, platform})
        and list a video's comments ({comments: [{id, message, from: {isOwner}, isHidden}], pagination}). A scripted
        ("post" | "pin", "hang") does the step, then holds the answer open (outside the lock, so other requests
        still get answers) until `release` is set, and never sends it."""
        if self._comment_step(h, method, rest, query, body, headers):
            self.release.wait(60)
            h.close_connection = True
            try:
                h.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # the publisher was killed and its end is already gone

    def _comment_step(self, h, method: str, rest: str, query: str, body: dict, headers: dict) -> bool | None:
        """_comments' work under the lock; True when the answer is to be held open ("hang")."""
        parts = [urllib.parse.unquote(p) for p in rest.split("/")]
        route = ("list" if method == "GET" and len(parts) == 1 else "post" if method == "POST" and len(parts) == 1
                 else "pin" if method == "POST" and len(parts) == 3 and parts[2] == "pin" else None)
        if route is None:
            return self._send(h, 404, {"error": "Not found"})
        params = urllib.parse.parse_qs(query)
        account = body.get("accountId") if method == "POST" else (params.get("accountId") or [None])[0]
        with self._lock:
            action = next((a for a in self.comment_script if a[0] == route), None)
            if action:
                self.comment_script.remove(action)
            if action and action[1] == "respond":
                return self._send(h, action[2], action[3])
            video = parts[0]
            if self._tiktok_videos().get(video) != account:  # a Zernio post id, a wrong account or an unknown video
                return self._send(h, 404, {"error": "Post not found", "type": "not_found"})
            comments = self.comments.setdefault(video, [])
            if route == "post":
                key = headers.get("idempotency-key")
                message = body.get("message")
                if not isinstance(message, str) or not message.strip() or len(message) > 150:
                    return self._send(h, 400, {"error": "message must be 1 to 150 characters",
                                               "code": "invalid_field_value"})
                if key and key in self.comment_keys:  # a retry with the same key replays the first answer
                    return self._send(h, 200, self.comment_keys[key], {"Idempotent-Replayed": "true"})
                self._n += 1
                comment = {"id": f"cm{self._n}", "message": message, "from": {"id": account, "isOwner": True},
                           "likeCount": 0, "replyCount": 0, "isHidden": self.hide_comments, "pinned": False}
                comments.append(comment)
                answer = {"success": True, "data": {"commentId": comment["id"], "isReply": False}}
                if key:
                    self.comment_keys[key] = answer
                if action and action[1] == "hang":
                    return True
                if action and action[1] == "drop":  # the comment exists, but the answer never arrives
                    h.close_connection = True
                    try:
                        h.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass  # the publisher was killed and its end is already gone
                    return None
                return self._send(h, 200, answer)
            if route == "pin":
                comment = next((c for c in comments if c["id"] == parts[1]), None)
                if comment is None:
                    return self._send(h, 404, {"error": "Comment not found", "type": "not_found"})
                for other in comments:
                    other["pinned"] = other is comment
                if action and action[1] == "hang":
                    return True
                return self._send(h, 200, {"status": "success", "commentId": comment["id"], "pinned": True,
                                           "platform": "tiktok"})
            ordered = sorted(comments, key=lambda c: not c["pinned"])  # a pinned comment leads the list
            size = self.comments_per_page or len(ordered) or 1
            start = int((params.get("cursor") or ["0"])[0])
            page = ordered[start:start + size]
            more = start + size < len(ordered)
            paging = {"hasMore": more, **({"cursor": str(start + size)} if more else {})}
            return self._send(h, 200, {"status": "success", "comments": page, "pagination": paging,
                                       "meta": {"platform": "tiktok", "postId": video, "accountId": account}})

    def _presign(self, h, body: dict) -> None:
        if self.presign_error:
            return self._send(h, *self.presign_error)
        filename, content_type, size = body.get("filename"), body.get("contentType"), body.get("size")
        if not isinstance(filename, str) or not filename:
            return self._send(h, 400, {"error": "filename is required", "code": "missing_required_field"})
        if content_type not in PRESIGN_TYPES:
            return self._send(h, 400, {"error": "Invalid contentType", "code": "invalid_field_value"})
        if size is not None and (not isinstance(size, int) or size <= 0):
            return self._send(h, 400, {"error": "size out of range", "code": "invalid_field_value"})
        with self._lock:
            self._n += 1
            key = f"temp/{self._n}_{filename}"
            self.presigned[key] = f"{self.url}/media/{key}"
        return self._send(h, 200, {"uploadUrl": f"{self.url}/upload/{key}?X-Amz-Signature=fake-signature",
                                   "publicUrl": self.presigned[key], "key": key, "expiresIn": 3600})

    def _upload(self, h, key: str, query: str, raw: bytes, auth_state: str) -> None:
        key = urllib.parse.unquote(key)
        self.uploads.append({"key": key, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                             "content_type": h.headers.get("Content-Type"),
                             "content_length": h.headers.get("Content-Length"),
                             "transfer_encoding": h.headers.get("Transfer-Encoding"),
                             "authorization": auth_state != "missing"})
        if self.upload_error:
            return self._send(h, *self.upload_error)
        signed = urllib.parse.parse_qs(query).get("X-Amz-Signature") == ["fake-signature"]
        if key not in self.presigned or not signed or h.headers.get("Content-Type") != "video/mp4":
            return self._send(h, 403, None)
        return self._send(h, 200, None, {"ETag": '"fake-etag"'})

    @staticmethod
    def _aggregate(platforms: list[dict]) -> str:
        states = [p.get("status") for p in platforms]
        if all(s == "published" for s in states):
            return "published"
        if any(s in ("pending", "processing", "uploading") for s in states):
            return "publishing"
        return "partial" if "published" in states else "failed"

    def _create(self, h, body: dict, headers: dict) -> None:
        key = headers.get("idempotency-key")
        targets = body.get("platforms") if isinstance(body.get("platforms"), list) else []
        platform = targets[0].get("platform") if targets and isinstance(targets[0], dict) else None
        with self._lock:
            if key and key in self.by_key:  # Idempotency-Key replay: 200 with the original post
                return self._send(h, 200, {"post": self.posts[self.by_key[key]],
                                           "message": "Post already exists (idempotent retry)"})
            action = next((a for a in self.create_script if a[0] in (None, platform)), None)
            if action:
                self.create_script.remove(action)
                if action[1] == "respond":
                    return self._send(h, action[2], action[3])
            problem = self._invalid(body, targets)
            if problem:
                return self._send(h, problem[0], {"error": problem[1], "code": "invalid_field_value"})
            media = tuple(m.get("url") for m in body.get("mediaItems", []))
            fingerprint = (platform, targets[0]["accountId"], body.get("content", ""), media)
            existing = self.fingerprints.get(fingerprint)
            if self.dedup and existing and self.posts[existing]["status"] != "failed":
                return self._send(h, 409, {
                    "error": "This exact content is already scheduled, publishing, or posted on this account "
                             "within 24 hours of this post.",
                    "details": {"accountId": targets[0]["accountId"], "platform": platform,
                                "existingPostId": existing}})
            self._n += 1
            post_id = f"65f1c0a9e2b5af00{self._n:08x}"
            entry = {"platform": platform, "accountId": {"_id": targets[0]["accountId"], "platform": platform},
                     "platformSpecificData": targets[0].get("platformSpecificData")}
            outcome = self.outcomes.get(platform, "published")
            if outcome == "published":
                entry.update(status="published", platformPostId=str(self._n),
                             platformPostUrl=POST_URLS[platform].format(n=self._n))
            elif outcome == "uploading":
                entry.update(status="uploading")
            else:
                entry.update(status="failed", errorMessage=outcome[1], errorCategory="user_content",
                             errorSource="user")
            post = {"_id": post_id, "content": body.get("content"), "mediaItems": body.get("mediaItems"),
                    "platforms": [entry], "tiktokSettings": body.get("tiktokSettings"),
                    "status": self._aggregate([entry])}
            self.posts[post_id] = post
            if key:
                self.by_key[key] = post_id
            self.fingerprints[fingerprint] = post_id
        if action and action[1] in ("drop", "hang"):  # the post exists, but the answer never arrives
            if action[1] == "hang":
                self.release.wait(60)
            h.close_connection = True
            try:
                h.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # the publisher was killed and its end is already gone
            return None
        status = 207 if post["status"] in ("partial", "failed") else 201
        return self._send(h, status, {"post": post, "message": "Post published successfully"})

    def _invalid(self, body: dict, targets: list) -> tuple[int, str] | None:
        if not targets:
            return 400, "platforms is required for non-draft posts"
        for target in targets:
            account = next((a for a in self.accounts if a["_id"] == target.get("accountId")), None)
            if account is None:
                return 403, "Account does not belong to you"
            if account["platform"] != target.get("platform"):
                return 400, "platform does not match the account"
            if target.get("platform") == "youtube":
                title = (target.get("platformSpecificData") or {}).get("title", "")
                if len(title) > 100:
                    return 400, "YouTube title must be 100 characters or fewer"
            if target.get("platform") == "tiktok":
                settings = {**(body.get("tiktokSettings") or {}),
                            **((target.get("platformSpecificData") or {}).get("tiktokSettings") or {})}
                if settings.get("privacy_level") not in TIKTOK_PRIVACY:
                    return 400, "tiktokSettings.privacy_level must be one of the creator's privacy levels"
                if not all(isinstance(settings.get(k), bool) for k in ("allow_comment", "allow_duet", "allow_stitch")):
                    return 400, "tiktokSettings interaction choices are required"
                if settings.get("content_preview_confirmed") is not True or settings.get("express_consent_given") is not True:
                    return 400, "TikTok requires content_preview_confirmed and express_consent_given"
        media = body.get("mediaItems") or []
        if not media or any(m.get("url") not in self.presigned.values() for m in media):
            return 400, "mediaItems url was never uploaded"
        if body.get("publishNow") is not True and not body.get("scheduledFor"):
            return 400, "scheduledFor is required"
        return None


class ZernioClientContract(unittest.TestCase):
    def setUp(self) -> None:
        self.fake = FakeZernio()
        self.addCleanup(self.fake.close)
        self.client = zernio.Client(KEY, origin=self.fake.url)
        self.tmp = Path(tempfile.mkdtemp(prefix="zernio-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.clip = self.tmp / "clip_01.mp4"
        self.clip.write_bytes(os.urandom(70_000))

    def test_presign_request_shape(self) -> None:
        # The engine client.ts presignMedia + docs media-uploads: {filename, contentType, size}.
        upload_url, public_url = self.client.presign("clip_01.mp4", 70_000)
        [call] = self.fake.calls("POST", "/api/v1/media/presign")
        self.assertEqual(call["body"], {"filename": "clip_01.mp4", "contentType": "video/mp4", "size": 70_000})
        self.assertEqual(call["auth"], "ok")
        self.assertEqual(call["headers"]["content-type"], "application/json")
        self.assertTrue(upload_url.startswith(self.fake.url + "/upload/"))
        self.assertTrue(public_url.startswith(self.fake.url + "/media/"))

    def test_upload_sends_exact_bytes_without_authorization(self) -> None:
        # posts.e2e.cjs L183-188: same bytes and sha256, video/mp4, no Authorization, no chunking.
        upload_url, _ = self.client.presign(self.clip.name, self.clip.stat().st_size)
        self.client.upload(upload_url, self.clip, self.clip.stat().st_size)
        [upload] = self.fake.uploads
        data = self.clip.read_bytes()
        self.assertEqual(upload["bytes"], len(data))
        self.assertEqual(upload["sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(upload["content_type"], "video/mp4")
        self.assertEqual(upload["content_length"], str(len(data)))
        self.assertIsNone(upload["transfer_encoding"])
        self.assertFalse(upload["authorization"])

    def test_post_body_per_target_matches_recorded_shapes(self) -> None:
        media = "https://media.zernio.com/temp/1_clip_01.mp4"
        caption = "I asked the bot for one tweak and it rewrote the whole menu #buildinpublic"
        title = "The bot rewrote the whole menu"
        media_items = [{"type": "video", "url": media}]  # posts.e2e.cjs L198
        self.assertEqual(zernio.build_post("youtube", "yt1", caption, title, media), {
            "content": caption, "mediaItems": media_items, "publishNow": True,
            # posts.e2e.cjs L200: { title, visibility: 'public', madeForKids: false }
            "platforms": [{"platform": "youtube", "accountId": "yt1",
                           "platformSpecificData": {"title": title, "visibility": "public", "madeForKids": False}}]})
        self.assertEqual(zernio.build_post("instagram", "ig1", caption, title, media), {
            "content": caption, "mediaItems": media_items, "publishNow": True,
            # posts.e2e.cjs L230: [{ platform: 'instagram', accountId, platformSpecificData: { shareToFeed: true } }]
            "platforms": [{"platform": "instagram", "accountId": "ig1", "platformSpecificData": {"shareToFeed": True}}]})
        self.assertEqual(zernio.build_post("x", "x1", caption, title, media), {
            "content": caption, "mediaItems": media_items, "publishNow": True,
            # docs platforms/twitter "Publish": platform value "twitter", the caption is the text
            "platforms": [{"platform": "twitter", "accountId": "x1"}]})
        self.assertEqual(zernio.build_post("tiktok", "tt1", caption, title, media), {
            "content": caption, "mediaItems": media_items, "publishNow": True,
            "platforms": [{"platform": "tiktok", "accountId": "tt1"}],
            # docs platforms/tiktok "Publish a post": root tiktokSettings; zernio.TIKTOK_SETTINGS values
            "tiktokSettings": {"privacy_level": "PUBLIC_TO_EVERYONE", "allow_comment": True, "allow_duet": False,
                               "allow_stitch": False, "content_preview_confirmed": True,
                               "express_consent_given": True}})

    def test_r5_the_title_is_only_the_youtube_title_and_the_content_is_the_description_and_the_caption(self) -> None:
        """YouTube title = title, YouTube description = content, TikTok caption = content only, Instagram
        caption = content. The title is the hook card on the video, so it is in no other Target's text."""
        media = "https://media.zernio.com/temp/1_clip_01.mp4"
        title = "My AI made me the intern"
        content = "Roasted by my own AI. What would your out-of-office say if it told the truth?\n#BuildInPublic #AIAgents"
        youtube = zernio.build_post("youtube", "yt1", content, title, media)
        self.assertEqual((youtube["content"], youtube["platforms"][0]["platformSpecificData"]["title"]), (content, title))
        for target in ("tiktok", "instagram", "x"):
            with self.subTest(target=target):
                body = zernio.build_post(target, "a1", content, title, media)
                self.assertEqual(body["content"], content)
                self.assertNotIn(title, json.dumps(body))

    def test_2800_the_youtube_request_alone_carries_the_tags_and_the_playlist(self) -> None:
        """the tags are the request's top-level `tags` and the playlist is the YouTube entry's
        platformSpecificData.playlistId (docs.zernio.com platforms/youtube/posts and posts/create-post, read
        2026-12-14). Every other Target's body is exactly the one built without them."""
        media = "https://media.zernio.com/temp/1_clip_01.mp4"
        title = "My AI made me the intern"
        content = "Roasted by my own AI. What would your out-of-office say if it told the truth?\n#BuildInPublic #AIAgents"
        youtube = zernio.build_post("youtube", "yt1", content, title, media, tags=EXAMPLE_TAGS,
                                    playlist_id=EXAMPLE_PLAYLIST)
        self.assertEqual(youtube, {
            "content": content, "mediaItems": [{"type": "video", "url": media}], "publishNow": True,
            "tags": EXAMPLE_TAGS,
            "platforms": [{"platform": "youtube", "accountId": "yt1", "platformSpecificData": {
                "title": title, "visibility": "public", "madeForKids": False, "playlistId": EXAMPLE_PLAYLIST}}]})
        self.assertIsNot(youtube["tags"], EXAMPLE_TAGS)  # a copy: the body never shares the caller's list
        for target, account in (("tiktok", "tt1"), ("instagram", "ig1"), ("x", "x1")):
            with self.subTest(target=target):
                given = zernio.build_post(target, account, content, title, media, tags=EXAMPLE_TAGS,
                                          playlist_id=EXAMPLE_PLAYLIST)
                self.assertEqual(given, zernio.build_post(target, account, content, title, media))
                self.assertNotIn("tags", given)
                self.assertNotIn(EXAMPLE_PLAYLIST, json.dumps(given))

    def test_2800_without_tags_or_a_playlist_the_youtube_request_is_as_before(self) -> None:
        media = "https://media.zernio.com/temp/1_clip_01.mp4"
        before = zernio.build_post("youtube", "yt1", "caption", "title", media)
        self.assertEqual(set(before), {"content", "mediaItems", "platforms", "publishNow"})
        self.assertEqual(before["platforms"][0]["platformSpecificData"],
                         {"title": "title", "visibility": "public", "madeForKids": False})
        for tags, playlist in ((None, None), ([], ""), ([], None), (None, "")):
            with self.subTest(tags=tags, playlist=playlist):
                self.assertEqual(zernio.build_post("youtube", "yt1", "caption", "title", media, tags=tags,
                                                   playlist_id=playlist), before)
        only_tags = zernio.build_post("youtube", "yt1", "caption", "title", media, tags=["ai agents"])
        self.assertEqual(only_tags.get("tags"), ["ai agents"])
        self.assertNotIn("playlistId", only_tags["platforms"][0]["platformSpecificData"])
        only_playlist = zernio.build_post("youtube", "yt1", "caption", "title", media, playlist_id=EXAMPLE_PLAYLIST)
        self.assertNotIn("tags", only_playlist)
        self.assertEqual(only_playlist["platforms"][0]["platformSpecificData"].get("playlistId"), EXAMPLE_PLAYLIST)

    def test_2800_tags_are_counted_as_youtube_counts_them(self) -> None:
        self.assertEqual(zernio.youtube_tags_length([]), 0)
        self.assertEqual(zernio.youtube_tags_length(["ai"]), 2)
        self.assertEqual(zernio.youtube_tags_length(["ai agents", "ai"]), 9 + 2 + 1 + 2)  # quotes, one comma
        self.assertEqual(len(EXAMPLE_TAGS), 23)
        self.assertEqual(zernio.youtube_tags_length(EXAMPLE_TAGS), 414)  # the brief: 414 of YouTube's 500

    def test_youtube_title_is_cleaned(self) -> None:
        self.assertEqual(zernio.youtube_title("  a <b>  c  "), "a b c")
        long = zernio.youtube_title("x" * 150)
        self.assertEqual(len(long), 100)
        self.assertTrue(long.endswith("…"))
        body = zernio.build_post("youtube", "yt1", "caption", " <> ", "https://m/1.mp4")
        self.assertNotIn("title", body["platforms"][0]["platformSpecificData"])

    def test_create_post_sends_one_stable_id_in_both_idempotency_headers(self) -> None:
        upload_url, public_url = self.client.presign(self.clip.name, 70_000)
        self.client.upload(upload_url, self.clip, 70_000)
        body = zernio.build_post("youtube", "66b2e19d8c3f5a7e9d0b1c01", "caption", "title", public_url)
        status, answer = self.client.create_post(body, "8b3f2c1e-0000-4000-8000-000000000001")
        status2, answer2 = self.client.create_post(body, "8b3f2c1e-0000-4000-8000-000000000001")
        self.assertEqual((status, status2), (201, 200))  # the retry is a replay, not a second post
        self.assertEqual(zernio.post_id_of(answer), zernio.post_id_of(answer2))
        self.assertEqual(len(self.fake.posts), 1)
        for call in self.fake.creates():
            self.assertEqual(call["headers"]["idempotency-key"], "8b3f2c1e-0000-4000-8000-000000000001")
            self.assertEqual(call["headers"]["x-request-id"], "8b3f2c1e-0000-4000-8000-000000000001")
            self.assertEqual(call["headers"]["content-type"], "application/json")
            self.assertEqual(call["auth"], "ok")

    def test_replay_and_accepted_answer_shapes(self) -> None:
        post = {"_id": "65f1c0a9e2b5af0012ab34cd", "status": "published", "platforms": []}
        self.assertEqual(zernio.post_id_of({"post": post}), post["_id"])  # docs: 200 replay in `post`
        self.assertEqual(zernio.post_id_of({"existingPost": post}), post["_id"])  # API 1.62 replay
        self.assertEqual(zernio.post_id_of({"postId": "65f1c0a9e2b5af0012ab34ce"}), "65f1c0a9e2b5af0012ab34ce")  # 202
        self.assertIsNone(zernio.post_id_of({"message": "ok"}))

    def test_duplicate_409_names_the_existing_post(self) -> None:
        # docs quickstart "If it fails": the 409 body for the same content within 24 hours.
        self.fake.create_script.append((None, "respond", 409, {
            "error": "This exact content is already scheduled, publishing, or posted on this account.",
            "details": {"accountId": "66b2e19d8c3f5a7e9d0b1c01", "platform": "youtube",
                        "existingPostId": "65f1c0a9e2b5af0012ab34cd"}}))
        with self.assertRaises(zernio.ZernioError) as caught:
            self.client.create_post({"platforms": [{"platform": "youtube"}]}, "id-1")
        self.assertEqual(caught.exception.existing_post_id, "65f1c0a9e2b5af0012ab34cd")
        self.assertFalse(caught.exception.uncertain)

    def test_idempotency_conflict_and_server_errors_are_uncertain(self) -> None:
        self.fake.create_script.append((None, "respond", 409, {"error": "Still processing",
                                                                 "code": "idempotency_conflict"}))
        self.fake.create_script.append((None, "respond", 503, {"error": "Upstream unavailable"}))
        for _ in range(2):
            with self.assertRaises(zernio.ZernioError) as caught:
                self.client.create_post({"platforms": [{"platform": "youtube"}]}, "id-2")
            self.assertTrue(caught.exception.uncertain)
            self.assertIsNone(caught.exception.existing_post_id)

    def test_platform_result_mapping(self) -> None:
        def post(**entry) -> dict:
            return {"status": "publishing", "platforms": [{"platform": "tiktok", **entry}]}
        self.assertEqual(zernio.platform_result(post(status="published", platformPostUrl="https://www.tiktok.com/@a/video/1"),
                                                "tiktok"), ("posted", "https://www.tiktok.com/@a/video/1", None))
        self.assertEqual(zernio.platform_result(post(status="published"), "tiktok"), ("posted", None, None))
        self.assertEqual(zernio.platform_result(post(status="published", platformPostUrl="http://plain/1"), "tiktok"),
                         ("posted", None, None))
        self.assertEqual(zernio.platform_result(post(status="uploading"), "tiktok"), ("pending", None, None))
        self.assertEqual(zernio.platform_result(post(status="cancelled"), "tiktok")[0], "failed")
        failed = zernio.platform_result(post(status="failed", errorMessage=f"Bad token {KEY} see https://x.example/y"),
                                        "tiktok", KEY)
        self.assertEqual(failed[0], "failed")
        self.assertNotIn(KEY, failed[2])
        self.assertNotIn("https://", failed[2])

    def test_connected_accounts_map_targets_and_skip_unpostable(self) -> None:
        self.fake.accounts = default_accounts() + [
            {"_id": "66b2e19d8c3f5a7e9d0b1c09", "platform": "youtube", "username": "second", "isActive": True},
            {"_id": "66b2e19d8c3f5a7e9d0b1c0a", "platform": "facebook", "username": "fb", "isActive": True}]
        self.fake.accounts[2]["needsReconnection"] = True  # Instagram must sign in again
        found = self.client.connected()
        self.assertEqual(sorted(found), ["tiktok", "x", "youtube"])
        self.assertEqual(found["youtube"], {"id": "66b2e19d8c3f5a7e9d0b1c01", "handle": "examplechannel"})
        self.assertEqual(found["tiktok"]["handle"], "exampletok")
        self.assertEqual(found["x"]["id"], "66b2e19d8c3f5a7e9d0b1c04")

    def test_redirect_is_refused_so_the_key_never_leaves(self) -> None:
        elsewhere = FakeZernio(api_key="sk_" + "00" * 32)
        self.addCleanup(elsewhere.close)
        self.fake.redirect_to = elsewhere.url + "/api/v1/accounts"
        with self.assertRaises(zernio.ZernioError) as caught:
            self.client.connected()
        self.assertEqual(caught.exception.status, 302)
        self.assertEqual(elsewhere.requests, [])

    def test_error_text_is_sanitized(self) -> None:
        self.fake.presign_error = (400, {"error": f"Key {KEY} cannot upload here, see https://zernio.com/help\x07"})
        with self.assertRaises(zernio.ZernioError) as caught:
            self.client.presign("clip.mp4", 10)
        message = caught.exception.message
        self.assertNotIn(KEY, message)
        self.assertNotIn("https://", message)
        self.assertNotIn("\x07", message)
        self.assertIn("cannot upload here", message)

    def test_unreachable_zernio_is_uncertain(self) -> None:
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()  # nothing listens here now
        with self.assertRaises(zernio.ZernioError) as caught:
            zernio.Client(KEY, origin=f"http://127.0.0.1:{port}").connected()
        self.assertEqual(caught.exception.status, 0)
        self.assertTrue(caught.exception.uncertain)


class TikTokCommentsContract(unittest.TestCase):
    """the inbox comment routes as docs.zernio.com describes them (read 2026-12-18: reply-to-inbox-post,
    pin-inbox-comment, get-inbox-post-comments, platforms/tiktok/inbox), against the fake."""

    VIDEO = "7123456789012345678"

    def setUp(self) -> None:
        self.fake = FakeZernio()
        self.addCleanup(self.fake.close)
        self.client = zernio.Client(KEY, origin=self.fake.url)
        self.account = self.fake.accounts[1]["_id"]
        self.fake.posts["p1"] = {"_id": "p1", "status": "published", "platforms": [{
            "platform": "tiktok", "status": "published", "accountId": {"_id": self.account},
            "platformPostUrl": f"https://www.tiktok.com/@exampletok/video/{self.VIDEO}"}]}

    def test_the_video_id_comes_only_from_a_tiktok_video_link(self) -> None:
        for url, expected in ((f"https://www.tiktok.com/@exampletok/video/{self.VIDEO}", self.VIDEO),
                              (f"https://tiktok.com/@a/video/{self.VIDEO}/", self.VIDEO),
                              (f"https://www.tiktok.com/@a/video/{self.VIDEO}?lang=en", self.VIDEO),
                              ("https://www.tiktok.com/@a/video/123", None),  # too short to be a video id
                              (f"https://eviltiktok.com/@a/video/{self.VIDEO}", None),
                              (f"https://www.youtube.com/watch?v={self.VIDEO}", None),
                              ("https://vm.tiktok.com/ZMabc123/", None), (None, None), (7, None)):
            with self.subTest(url=url):
                self.assertEqual(zernio.tiktok_video_id(url), expected)

    def test_post_pin_and_list_request_shapes(self) -> None:
        data = self.client.post_comment(self.account, self.VIDEO, "Would you ship it?", "key-1")
        self.assertEqual(set(data), {"commentId", "isReply"})
        answer = self.client.pin_comment(self.account, self.VIDEO, data["commentId"])
        self.assertEqual((answer["pinned"], answer["commentId"]), (True, data["commentId"]))
        page = self.client.post_comments(self.account, self.VIDEO)
        self.assertEqual([(c["id"], c["message"], c["isHidden"], c["from"]["isOwner"]) for c in page["comments"]],
                         [(data["commentId"], "Would you ship it?", False, True)])
        post, pin, listing = (r for r in self.fake.requests if r["path"].startswith("/api/v1/inbox/comments/"))
        self.assertEqual((post["method"], post["path"], post["body"]),
                         ("POST", f"/api/v1/inbox/comments/{self.VIDEO}",
                          {"accountId": self.account, "message": "Would you ship it?"}))
        self.assertEqual((post["headers"]["idempotency-key"], post["headers"]["x-request-id"]), ("key-1", "key-1"))
        self.assertEqual((pin["method"], pin["path"], pin["body"]),
                         ("POST", f"/api/v1/inbox/comments/{self.VIDEO}/{data['commentId']}/pin", {"accountId": self.account}))
        self.assertEqual((listing["method"], listing["path"], listing["query"]["accountId"], listing["query"]["limit"]),
                         ("GET", f"/api/v1/inbox/comments/{self.VIDEO}", [self.account], [str(zernio.COMMENTS_PAGE_LIMIT)]))
        for call in (post, pin, listing):
            self.assertEqual(call["auth"], "ok")

    def test_the_same_key_replays_the_comment_instead_of_posting_a_second(self) -> None:
        first = self.client.post_comment(self.account, self.VIDEO, "Would you ship it?", "key-1")
        again = self.client.post_comment(self.account, self.VIDEO, "Would you ship it?", "key-1")
        self.assertEqual(first, again)
        self.assertEqual(len(self.fake.comments[self.VIDEO]), 1)

    def test_a_list_page_carries_its_cursor_while_there_are_more(self) -> None:
        self.fake.comments_per_page = 1
        for index in range(3):
            self.client.post_comment(self.account, self.VIDEO, f"Question number {index}?", f"key-{index}")
        first = self.client.post_comments(self.account, self.VIDEO)
        second = self.client.post_comments(self.account, self.VIDEO, first["pagination"]["cursor"])
        self.assertEqual((first["pagination"]["hasMore"], len(first["comments"]), len(second["comments"])), (True, 1, 1))
        self.assertNotEqual(first["comments"][0]["id"], second["comments"][0]["id"])

    def test_a_zernio_post_id_or_the_wrong_account_is_not_a_video(self) -> None:
        for post_id, account in (("p1", self.account), (self.VIDEO, self.fake.accounts[0]["_id"])):
            with self.subTest(post_id=post_id), self.assertRaises(zernio.ZernioError) as caught:
                self.client.post_comment(account, post_id, "Would you ship it?", "key-x")
            self.assertEqual(caught.exception.status, 404)

    def test_errors_carry_zernios_plain_words_and_a_5xx_is_uncertain(self) -> None:
        self.fake.comment_script.append(("pin", "respond", 400, {"error": "PLATFORM_LIMITATION: not a Business account",
                                                                   "code": "PLATFORM_LIMITATION"}))
        with self.assertRaises(zernio.ZernioError) as caught:
            self.client.pin_comment(self.account, self.VIDEO, "cm1")
        self.assertEqual((caught.exception.status, caught.exception.code, caught.exception.uncertain),
                         (400, "PLATFORM_LIMITATION", False))
        self.fake.comment_script.append(("post", "respond", 503, {"error": "down"}))
        with self.assertRaises(zernio.ZernioError) as caught:
            self.client.post_comment(self.account, self.VIDEO, "Would you ship it?", "key-2")
        self.assertTrue(caught.exception.uncertain)


class ReadApiKey(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = os.environ.pop("ZERNIO_API_KEY", None)
        self.addCleanup(self.restore)
        folder = Path(tempfile.mkdtemp(prefix="zernio-env-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        self.env = folder / ".env"

    def restore(self) -> None:
        os.environ.pop("ZERNIO_API_KEY", None)
        if self.saved is not None:
            os.environ["ZERNIO_API_KEY"] = self.saved

    def test_env_file_first_then_environment(self) -> None:
        os.environ["ZERNIO_API_KEY"] = "sk_stale_environment_copy"
        self.assertEqual(zernio.read_api_key(self.env), "sk_stale_environment_copy")  # no file yet
        self.env.write_text("OTHER=1\nexport ZERNIO_API_KEY=\"sk_old\"\nZERNIO_API_KEY=sk_file_value\n")
        self.assertEqual(zernio.read_api_key(self.env), "sk_file_value")  # last assignment, and the file wins
        self.assertEqual(zernio.read_env_file_key(self.env), "sk_file_value")

    def test_quotes_and_inline_comments(self) -> None:
        for line, expected in (("ZERNIO_API_KEY='sk_single'", "sk_single"),
                               ('ZERNIO_API_KEY="sk_double # kept"', "sk_double # kept"),
                               ("ZERNIO_API_KEY=sk_plain # rotated 2026-11-26", "sk_plain"),
                               ("  export ZERNIO_API_KEY = sk_spaced  ", "sk_spaced"),
                               ("# ZERNIO_API_KEY=sk_commented_out", None)):
            with self.subTest(line=line):
                self.env.write_text(line + "\n")
                self.assertEqual(zernio.read_env_file_key(self.env), expected)

    def test_missing_file_or_line_means_no_key(self) -> None:
        self.assertIsNone(zernio.read_api_key(self.env))
        self.env.write_text("# nothing here\nOTHER=1\nZERNIO_API_KEY=\n")
        self.assertIsNone(zernio.read_api_key(self.env))


if __name__ == "__main__":
    unittest.main()
