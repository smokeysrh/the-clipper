"""A local stand-in for Google's token endpoint and the YouTube Data API v3 calls the replay clean-up makes. Shapes follow the docs read on 2026-11-28: videos.list / videos.update (mutable snippet fields
are deleted when not sent, categoryId and title are required), thumbnails.set (raw image body, PNG or JPEG),
playlistItems.list / insert (insert is not idempotent: a repeat adds a duplicate), channels.list mine=true, the
OAuth token endpoint (refresh_token and authorization_code with PKCE) and Google's error bodies (quotaExceeded,
forbidden, invalid_grant).

Every request is kept (method, path, query, content type, body hash) without any Authorization value.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCOPE = "https://www.googleapis.com/auth/youtube"
ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"
MUTABLE_SNIPPET = ("title", "description", "tags", "categoryId", "defaultLanguage")
VIDEO = "AAAAAAAAAAA"
PLAYLIST = "PLtestplaylist0001"
CLIENT_ID = "1234567890-fakeclient.apps.googleusercontent.com"
CLIENT_SECRET = "GOCSPX-fakeClientSecret0123"
REFRESH_TOKEN = "1//0gFakeRefreshToken-0123456789"
ACCESS_TOKEN = "ya29.fakeAccessToken0123456789"
SECRETS = (CLIENT_SECRET, REFRESH_TOKEN, ACCESS_TOKEN)
ANALYTICS_COLUMNS = ("views", "engagedViews", "averageViewDuration", "averageViewPercentage", "likes", "comments", "shares",
                     "subscribersGained", "estimatedMinutesWatched")
PNG_1X1 = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def quota_error() -> tuple[int, dict]:
    return 403, {"error": {"code": 403, "message": "The request cannot be completed because you have exceeded your quota.",
                           "errors": [{"message": "quota", "domain": "youtube.quota", "reason": "quotaExceeded"}]}}


def forbidden_error(message: str = "forbidden") -> tuple[int, dict]:
    return 403, {"error": {"code": 403, "message": message, "errors": [{"message": message, "domain": "youtube.thumbnail",
                                                                         "reason": "forbidden"}]}}


def missing_scope_error() -> tuple[int, dict]:
    """What Google answers an API call whose token lacks the scope (both shapes: errors[].reason and details[].reason)."""
    return 403, {"error": {"code": 403, "message": "Request had insufficient authentication scopes.",
                           "errors": [{"message": "Insufficient Permission", "domain": "global", "reason": "insufficientPermissions"}],
                           "status": "PERMISSION_DENIED"}}


def api_disabled_error() -> tuple[int, dict]:
    return 403, {"error": {"code": 403, "message": "YouTube Analytics API has not been used in project 1234567890 before or it "
                                                   "is disabled.", "errors": [{"message": "disabled", "domain": "usageLimits",
                                                                              "reason": "accessNotConfigured"}]}}


def analytics_table(values: dict) -> dict:
    """A YouTube Analytics API v2 `reports` answer: one row, one column per metric asked for, in the order asked."""
    return {"kind": "youtubeAnalytics#resultTable",
            "columnHeaders": [{"name": name, "columnType": "METRIC", "dataType": "INTEGER"} for name in values],
            "rows": [list(values.values())]}


def invalid_grant() -> tuple[int, dict]:
    return 400, {"error": "invalid_grant", "error_description": "Token has been expired or revoked."}


class FakeGoogle:
    def __init__(self) -> None:
        self.client_id, self.client_secret = CLIENT_ID, CLIENT_SECRET
        self.refresh_tokens = {REFRESH_TOKEN}  # tokens the token endpoint still honours
        self.videos = {VIDEO: {"id": VIDEO, "snippet": {
            "title": "Stream 2026-11-27", "description": "", "categoryId": "22", "tags": ["old tag"],
            "defaultLanguage": "en", "channelId": "UCfake", "thumbnails": {"default": {"url": "https://i.ytimg.com/vi/x/default.jpg"}}}}}
        self.playlists: dict[str, list[str]] = {PLAYLIST: []}  # playlistId -> video ids (duplicates kept)
        self.thumbnails: dict[str, tuple[str, str]] = {}  # videoId -> (content type, sha256)
        self.requests: list[dict] = []
        self.failures: dict[tuple[str, str], list[tuple[int, dict]]] = {}  # (method, path) -> answers to give next
        self.lose_response: set[tuple[str, str]] = set()  # apply the call, then answer 500 (the reply was lost)
        self.drop_on_update: set[str] = set()  # snippet fields an update silently doesn't change
        self.codes: dict[str, dict] = {}  # authorization codes -> {challenge, redirect_uri}
        self.omit_refresh_token = False
        self.granted_scope = f"{SCOPE} {ANALYTICS_SCOPE}"  # what the sign-in hands out (the two permissions we ask for)
        self.api_scopes = {SCOPE, ANALYTICS_SCOPE}  # what the saved token can use: drop one to play a sign-in made before
        self.analytics: dict[str, dict] = {}  # video id -> {metric: value}; no entry: the report has no row
        self.channel_title = "the creator's Build Log"
        self._lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def calls(self, method: str, path: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == method and r["path"] == path]

    def writes(self) -> list[dict]:
        """Every request that changes something on YouTube."""
        return [r for r in self.requests if r["method"] in ("PUT", "POST") and r["path"] != "/token"]

    def token_calls(self) -> list[dict]:
        return self.calls("POST", "/token")

    def fail_next(self, method: str, path: str, answer: tuple[int, dict], times: int = 1) -> None:
        self.failures.setdefault((method, path), []).extend([answer] * times)

    # -- HTTP plumbing --------------------------------------------------------------------------

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _go(self, method: str) -> None:
                parts = urllib.parse.urlsplit(self.path)
                query = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with fake._lock:
                    fake.requests.append({"method": method, "path": parts.path, "query": query,
                                          "contentType": self.headers.get("Content-Type"),
                                          "bodySha": hashlib.sha256(raw).hexdigest(), "body": raw if parts.path != "/token" else b""})
                    status, body = fake._dispatch(method, parts.path, query, raw, self.headers.get("Authorization") or "")
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._go("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._go("POST")

            def do_PUT(self) -> None:  # noqa: N802
                self._go("PUT")

        return Handler

    def _dispatch(self, method: str, path: str, query: dict, raw: bytes, auth: str) -> tuple[int, dict]:
        if path == "/token":
            return self._token(raw)
        if auth != f"Bearer {ACCESS_TOKEN}":
            return 401, {"error": {"code": 401, "message": "Invalid Credentials", "errors": [{"reason": "authError"}]}}
        key = (method, path)
        if self.failures.get(key):
            return self.failures[key].pop(0)
        status, body = self._api(method, path, query, raw)
        if key in self.lose_response and status < 300:
            self.lose_response.discard(key)
            return 500, {"error": {"code": 500, "message": "Backend Error", "errors": [{"reason": "backendError"}]}}
        return status, body

    def _token(self, raw: bytes) -> tuple[int, dict]:
        key = (("POST"), "/token")
        if self.failures.get(key):
            return self.failures[key].pop(0)
        form = {k: v[0] for k, v in urllib.parse.parse_qs(raw.decode("utf-8")).items()}
        if form.get("client_id") != self.client_id or (form.get("client_secret") not in (None, self.client_secret)):
            return 401, {"error": "invalid_client", "error_description": "The OAuth client was not found."}
        if form.get("grant_type") == "refresh_token":
            if form.get("refresh_token") not in self.refresh_tokens:
                return invalid_grant()
            return 200, {"access_token": ACCESS_TOKEN, "expires_in": 3599, "scope": " ".join(sorted(self.api_scopes)),
                         "token_type": "Bearer"}
        if form.get("grant_type") == "authorization_code":
            issued = self.codes.pop(form.get("code", ""), None)
            challenge = base64.urlsafe_b64encode(hashlib.sha256(form.get("code_verifier", "").encode()).digest()).rstrip(b"=").decode()
            if not issued or issued["challenge"] != challenge or issued["redirect_uri"] != form.get("redirect_uri"):
                return invalid_grant()
            body = {"access_token": ACCESS_TOKEN, "expires_in": 3599, "scope": self.granted_scope, "token_type": "Bearer"}
            if not self.omit_refresh_token:
                token = "1//0gIssued" + hashlib.sha256(form["code"].encode()).hexdigest()[:24]
                self.refresh_tokens.add(token)
                body["refresh_token"] = token
            return 200, body
        return 400, {"error": "unsupported_grant_type"}

    def _api(self, method: str, path: str, query: dict, raw: bytes) -> tuple[int, dict]:
        if (method, path) == ("GET", "/youtube/v3/videos"):
            video = self.videos.get(query.get("id", ""))
            return 200, {"items": [json.loads(json.dumps(video))] if video else []}
        if (method, path) == ("PUT", "/youtube/v3/videos"):
            sent = json.loads(raw or b"{}")
            snippet = sent.get("snippet") or {}
            video = self.videos.get(sent.get("id", ""))
            if not video:
                return 404, {"error": {"code": 404, "message": "not found", "errors": [{"reason": "videoNotFound"}]}}
            if not snippet.get("title") or not snippet.get("categoryId"):
                return 400, {"error": {"code": 400, "message": "title and categoryId are required",
                                       "errors": [{"reason": "invalidVideoMetadata"}]}}
            for field in MUTABLE_SNIPPET:  # unsent mutable fields are deleted, as the docs say
                if field in self.drop_on_update:
                    continue
                if field in snippet:
                    video["snippet"][field] = snippet[field]
                else:
                    video["snippet"].pop(field, None)
            return 200, json.loads(json.dumps(video))
        if (method, path) == ("POST", "/upload/youtube/v3/thumbnails/set"):
            mime = (self.requests[-1]["contentType"] or "").split(";")[0]
            if query.get("videoId") not in self.videos:
                return 404, {"error": {"code": 404, "message": "not found", "errors": [{"reason": "videoNotFound"}]}}
            if mime not in ("image/png", "image/jpeg") or not raw:
                return 400, {"error": {"code": 400, "message": "bad image", "errors": [{"reason": "invalidImage"}]}}
            self.thumbnails[query["videoId"]] = (mime, hashlib.sha256(raw).hexdigest())
            return 200, {"kind": "youtube#thumbnailSetResponse", "items": [{"default": {"url": "https://i.ytimg.com/vi/x/default.jpg"}}]}
        if (method, path) == ("GET", "/youtube/v3/playlistItems"):
            members = [v for v in self.playlists.get(query.get("playlistId", ""), []) if v == query.get("videoId")]
            return 200, {"items": [{"id": f"item{i}"} for i, _ in enumerate(members)][: int(query.get("maxResults", 5))]}
        if (method, path) == ("POST", "/youtube/v3/playlistItems"):
            snippet = (json.loads(raw or b"{}").get("snippet") or {})
            playlist, video = snippet.get("playlistId"), (snippet.get("resourceId") or {}).get("videoId")
            if playlist not in self.playlists or not video:
                return 404, {"error": {"code": 404, "message": "no playlist", "errors": [{"reason": "playlistNotFound"}]}}
            self.playlists[playlist].append(video)
            return 200, {"id": "newitem", "snippet": snippet}
        if (method, path) == ("GET", "/v2/reports"):  # YouTube Analytics API v2 (the client's analytics origin is this server)
            if ANALYTICS_SCOPE not in self.api_scopes:
                return missing_scope_error()
            metrics = query.get("metrics", "").split(",")
            video = (query.get("filters") or "").removeprefix("video==")
            if query.get("ids") != "channel==MINE" or not (query.get("filters") or "").startswith("video==") or not video:
                return 400, {"error": {"code": 400, "message": "ids and a video filter are required", "errors": [{"reason": "badRequest"}]}}
            if not query.get("startDate") or not query.get("endDate") or query["startDate"] > query["endDate"]:
                return 400, {"error": {"code": 400, "message": "bad dates", "errors": [{"reason": "badRequest"}]}}
            if any(m not in ANALYTICS_COLUMNS for m in metrics):
                return 400, {"error": {"code": 400, "message": "unknown metric", "errors": [{"reason": "badRequest"}]}}
            found = self.analytics.get(video)
            return 200, analytics_table({m: found[m] for m in metrics if m in found}) if found else {
                "kind": "youtubeAnalytics#resultTable", "columnHeaders": [{"name": m} for m in metrics]}
        if (method, path) == ("GET", "/youtube/v3/channels"):
            return 200, {"items": [{"id": "UCfake", "snippet": {"title": self.channel_title}}]}
        return 404, {"error": {"code": 404, "message": f"unknown {method} {path}", "errors": [{"reason": "notFound"}]}}
