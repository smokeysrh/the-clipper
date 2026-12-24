"""Zernio client for the Stream Shorts publisher (Python standard library only).

Built against the engine's reference client ($SHORTS_ENGINE_DIR/src/main/zernio/client.ts,
posts.ts, posts-payload.ts, posts-upload.ts) and docs.zernio.com as read on 2026-11-26:
POST /v1/media/presign -> PUT the file to uploadUrl (storage, no Authorization header) ->
POST /v1/posts with publishNow -> GET /v1/posts/{id} for each platform's state.
The browser sign-in is the device flow used by Zernio's official CLI (`zernio auth:login`,
github.com/zernio-dev/zernio-cli src/commands/auth.ts): POST /api/auth/cli/initiate, then
poll GET /api/auth/cli/poll until Zernio hands over a newly created API key.

The API key is only ever sent in the Authorization header to the Zernio origin. Redirects
are refused so the header cannot follow a redirect to another host. Provider text is
sanitized before anyone sees it, and this module never prints, logs or stores the key.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_store  # noqa: E402  (this folder's module)

ORIGIN = os.environ.get("SHORTS_ZERNIO_ORIGIN", "https://zernio.com").rstrip("/")
ENV_FILE = env_store.ENV_FILE
KEY_NAME = "ZERNIO_API_KEY"

REQUEST_TIMEOUT_S = 30
PUBLISH_TIMEOUT_S = 300  # publishNow uploads to the platform inside the request (reference: 5 min)
UPLOAD_TIMEOUT_S = 120  # per socket operation while the clip streams to storage
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
USER_AGENT = "the-clipper-publisher/1"
COMMENTS_PAGE_LIMIT = 100  # comments per page when the publisher reads a TikTok video's comments back
VIDEO_TYPE = "video/mp4"

# Our Target names -> Zernio platform names, and the names people read.
PLATFORMS = {"youtube": "youtube", "tiktok": "tiktok", "instagram": "instagram", "x": "twitter"}
TARGET_NAMES = {"youtube": "YouTube", "tiktok": "TikTok", "instagram": "Instagram", "x": "X"}

YOUTUBE_TITLE_MAX = 100
# YouTube tags. Zernio skips a tag over 100 characters and silently drops the tags past 500 combined,
# so the publisher refuses such a list in config.json instead (publish.youtube_settings).
YOUTUBE_TAG_MAX = 100
YOUTUBE_TAGS_MAX = 500  # YouTube's own count, youtube_tags_length
# Fixed default: the review queue approval is the creator's TikTok posting consent.
TIKTOK_SETTINGS = {
    "privacy_level": "PUBLIC_TO_EVERYONE",
    "allow_comment": True,
    "allow_duet": False,
    "allow_stitch": False,
    "content_preview_confirmed": True,
    "express_consent_given": True,
}

# A value safe to write as one KEY=value line: no whitespace, quotes or line breaks.
_KEY_RE = re.compile(r"[A-Za-z0-9_.\-]{8,256}")


class ZernioError(Exception):
    """A failed Zernio call. `message` is plain English and safe to show."""

    def __init__(self, status: int, message: str, code: str | None = None, body: dict | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.body: dict = body or {}

    @property
    def uncertain(self) -> bool:
        """True when the request may have been processed: retry it with the same idempotency key."""
        return (self.status in (0, 429) or self.status >= 500
                or (self.status == 409 and self.code == "idempotency_conflict"))

    @property
    def existing_post_id(self) -> str | None:
        """The post Zernio already has for this content (409 duplicate), if it said so."""
        if self.status != 409:
            return None
        details = self.body.get("details") if isinstance(self.body.get("details"), dict) else {}
        found = details.get("existingPostId") or self.body.get("existingPostId")
        return found if isinstance(found, str) and found else None


def valid_key(value: object) -> bool:
    return isinstance(value, str) and _KEY_RE.fullmatch(value) is not None


def read_env_file_key(env_file: Path = ENV_FILE) -> str | None:
    """The last ZERNIO_API_KEY assignment in the env file; None without the file or the line."""
    return env_store.read_env_value(KEY_NAME, env_file)


def read_api_key(env_file: Path = ENV_FILE) -> str | None:
    """The env file's key (what connect.py last saved), else ZERNIO_API_KEY from the environment.

    The file wins because a parent process copies the env file into its environment only when it
    loads or reloads it, and cron scripts inherit that copy: after a key rotation the environment
    can still hold the old key.
    """
    return read_env_file_key(env_file) or os.environ.get(KEY_NAME, "").strip() or None


def sanitize(text: object, secret: str | None = None, limit: int = 200) -> str:
    """Provider text made safe to show: no control characters, links or credential-like strings."""
    if not isinstance(text, str):
        return ""
    if secret:
        text = text.replace(secret, "[redacted]")
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", text)
    text = re.sub(r"\b[a-z][a-z0-9+.-]*://\S+", "[link]", text, flags=re.I)
    text = re.sub(r"\b(?:bearer|basic)\s+\S+", "[redacted]", text, flags=re.I)
    text = re.sub(r"\b(?:sk|pk|rk|key|token|secret)[_-][A-Za-z0-9_-]{6,}", "[redacted]", text, flags=re.I)
    text = re.sub(r"[A-Za-z0-9+/_=-]{24,}", "[redacted]", text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def youtube_title(title: str) -> str:
    """YouTube titles: at most 100 characters and no angle brackets (reference youtubeTitleFor)."""
    cleaned = " ".join(title.replace("<", "").replace(">", "").split())
    if len(cleaned) <= YOUTUBE_TITLE_MAX:
        return cleaned
    return cleaned[: YOUTUBE_TITLE_MAX - 1].rstrip() + "…"


def youtube_tags_length(tags: list[str]) -> int:
    """A tag list's length as YouTube counts it against its 500: every tag, 2 more for the quotes around a tag that
    has a space, and a comma between tags (the same count replay_cleanup.tags_from uses)."""
    return sum(len(tag) + (2 if " " in tag else 0) for tag in tags) + max(len(tags) - 1, 0)


TIKTOK_VIDEO_ID = re.compile(r"/video/(\d{10,25})(?:/|$)")  # a TikTok video link's id (the id the inbox comments routes take)


def tiktok_video_id(url: object) -> str | None:
    """The TikTok video id in a link Zernio gave back (https://www.tiktok.com/@name/video/<id>); None for any other
    link. The comments routes take this id as `postId` (docs.zernio.com/platforms/tiktok/inbox), not Zernio's."""
    if not isinstance(url, str):
        return None
    parts = urllib.parse.urlsplit(url)
    host = (parts.hostname or "").lower()
    if host != "tiktok.com" and not host.endswith(".tiktok.com"):
        return None
    found = TIKTOK_VIDEO_ID.search(parts.path)
    return found.group(1) if found else None


def build_post(target: str, account_id: str, caption: str, title: str, media_url: str,
               tags: list[str] | None = None, playlist_id: str | None = None) -> dict:
    """POST /v1/posts body for one Target, published now (the fixed defaults).

    YouTube: `title` is the YouTube title and the caption (the record's `content`: the description, a new line and the
    hashtag line) is its description; a vertical clip of 3 minutes or less is a Short on its own.
    Instagram: a single video is always a Reel. X: the caption is the text. TikTok: the caption, public, comments on,
    duet and stitch off, consent given. The title is on the video as the hook card, so no Target but YouTube is given
    it, and nothing here rebuilds the caption from the title. the clip job queues a record per Target, each
    with that Target's own words, so a TikTok record's caption is its hook, search line and tag line, never the YouTube
    description; this body is the same for either shape.

    `tags` (top-level `tags`, YouTube's keywords) and `playlist_id` (`platformSpecificData.playlistId`,
    the playlist Zernio adds the video to after the upload) go on the YouTube request only; every other Target's
    body is the same with or without them. Empty or None leaves the YouTube body as it was before.
    """
    entry: dict = {"platform": PLATFORMS[target], "accountId": account_id}
    body: dict = {
        "content": caption,
        "mediaItems": [{"type": "video", "url": media_url}],
        "platforms": [entry],
        "publishNow": True,
    }
    if target == "youtube":
        data: dict = {"visibility": "public", "madeForKids": False}
        name = youtube_title(title)
        if name:  # Zernio falls back to the caption's first line without one
            data = {"title": name, **data}
        if playlist_id:
            data["playlistId"] = playlist_id
        entry["platformSpecificData"] = data
        if tags:
            body["tags"] = list(tags)
    elif target == "instagram":
        entry["platformSpecificData"] = {"shareToFeed": True}
    elif target == "tiktok":
        body["tiktokSettings"] = dict(TIKTOK_SETTINGS)
    return body


def post_of(body: object) -> dict:
    """The post in a create/get/replay answer: `post`, or `existingPost` from the 1.62-era replay."""
    if not isinstance(body, dict):
        return {}
    for field in ("post", "existingPost"):
        if isinstance(body.get(field), dict):
            return body[field]
    return {}


def post_id_of(body: object) -> str | None:
    post = post_of(body)
    for value in (post.get("_id"), post.get("id"), body.get("postId") if isinstance(body, dict) else None):
        if isinstance(value, str) and value:
            return value
    return None


def platform_result(post: dict, target: str, secret: str | None = None) -> tuple[str, str | None, str | None]:
    """(status, url, error) for one Target's entry: status is pending, posted or failed."""
    entries = [e for e in post.get("platforms") or [] if isinstance(e, dict)]
    entry = next((e for e in entries if e.get("platform") == PLATFORMS[target]), entries[0] if entries else {})
    raw = entry.get("status") or post.get("status")
    url = entry.get("platformPostUrl")
    url = url if isinstance(url, str) and url.startswith("https://") and len(url) <= 2048 else None
    if raw == "published":
        return "posted", url, None
    if raw == "failed":
        return "failed", None, sanitize(entry.get("errorMessage"), secret) or "publishing failed"
    if raw == "cancelled":
        return "failed", None, "the post was cancelled in Zernio"
    return "pending", None, None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        return None  # urllib then raises HTTPError: the Authorization header never follows a redirect


_OPENER = urllib.request.build_opener(_NoRedirect)


def _json(raw: bytes) -> dict:
    if not raw or len(raw) > MAX_RESPONSE_BYTES:
        return {}
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {"items": value}


def _error_message(status: int, body: dict, secret: str | None) -> str:
    text = sanitize(body.get("error") or body.get("message"), secret)
    if status == 401:
        return "Zernio rejected the API key"
    if status == 429:
        return "Zernio's rate limit was reached"
    if status >= 500:
        return f"Zernio had a problem on its side (HTTP {status})"
    if 300 <= status < 400:
        return f"Zernio answered with an unexpected redirect (HTTP {status})"
    if status == 402:
        return text or "Zernio needs a payment method or balance for this"
    return text or f"Zernio refused the request (HTTP {status})"


def _request(method: str, url: str, *, bearer: str | None = None, body: dict | None = None,
             headers: dict | None = None, timeout: float = REQUEST_TIMEOUT_S) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode("utf-8")
    sent = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if data is not None:
        sent["Content-Type"] = "application/json"
    if bearer:
        sent["Authorization"] = f"Bearer {bearer}"
    sent.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=sent)
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.status, _json(resp.read(MAX_RESPONSE_BYTES + 1))
    except urllib.error.HTTPError as err:
        try:
            parsed = _json(err.read(MAX_RESPONSE_BYTES + 1))
        except (OSError, http.client.HTTPException):
            parsed = {}
        finally:
            err.close()
        code = parsed.get("code") if isinstance(parsed.get("code"), str) else None
        raise ZernioError(err.code, _error_message(err.code, parsed, bearer), code, parsed) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        raise ZernioError(0, "couldn't reach Zernio") from None


class Client:
    """Zernio REST API v1 with the user's own key."""

    def __init__(self, api_key: str, origin: str = ORIGIN):
        self._key = api_key
        self._api = origin.rstrip("/") + "/api/v1"

    def _call(self, method: str, path: str, **kwargs) -> tuple[int, dict]:
        return _request(method, self._api + path, bearer=self._key, **kwargs)

    def connected(self) -> dict[str, dict]:
        """First postable account per Target: {target: {"id": ..., "handle": ...}}."""
        _, body = self._call("GET", "/accounts?limit=100")
        items = body.get("accounts")
        if not isinstance(items, list):
            items = body.get("items") if isinstance(body.get("items"), list) else []
        found: dict[str, dict] = {}
        for item in items:
            if not isinstance(item, dict) or item.get("isActive") is False or item.get("needsReconnection") is True:
                continue
            target = next((t for t, p in PLATFORMS.items() if p == item.get("platform")), None)
            account_id = item.get("_id") or item.get("id")
            if target and target not in found and isinstance(account_id, str) and account_id:
                handle = sanitize(item.get("username") or item.get("displayName"), self._key, 120)
                found[target] = {"id": account_id, "handle": handle.lstrip("@")}
        return found

    def presign(self, filename: str, size: int) -> tuple[str, str]:
        _, body = self._call("POST", "/media/presign",
                             body={"filename": filename, "contentType": VIDEO_TYPE, "size": size})
        upload_url, public_url = body.get("uploadUrl"), body.get("publicUrl")
        if not (isinstance(upload_url, str) and upload_url and isinstance(public_url, str) and public_url):
            raise ZernioError(502, "Zernio did not return an upload link")
        return upload_url, public_url

    def upload(self, upload_url: str, path: Path, size: int) -> None:
        """PUT the clip to storage: exact length, the presigned type, and no Authorization header."""
        with open(path, "rb") as handle:
            req = urllib.request.Request(upload_url, data=handle, method="PUT", headers={
                "Content-Type": VIDEO_TYPE, "Content-Length": str(size), "User-Agent": USER_AGENT})
            try:
                with _OPENER.open(req, timeout=UPLOAD_TIMEOUT_S) as resp:
                    resp.read(65536)
            except urllib.error.HTTPError as err:
                err.close()
                raise ZernioError(err.code, f"uploading the clip to Zernio failed (HTTP {err.code})") from None
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                raise ZernioError(0, "the clip upload to Zernio was interrupted") from None

    def create_post(self, body: dict, request_id: str) -> tuple[int, dict]:
        """POST /v1/posts. The same request_id on a retry returns the original post (24 h)."""
        return self._call("POST", "/posts", body=body, timeout=PUBLISH_TIMEOUT_S,
                          headers={"Idempotency-Key": request_id, "x-request-id": request_id})

    def get_post(self, post_id: str) -> dict:
        _, body = self._call("GET", "/posts/" + urllib.parse.quote(post_id, safe=""))
        return post_of(body) or body

    def post_metrics(self, account_id: str, from_date: str, cursor: str | None = None) -> dict:
        """GET /v1/metrics/posts for one account: the posts published since `from_date` (YYYY-MM-DD), each with its
        `platformPostId`, `publishedAt`, `lastSyncedAt` and `metrics`, one page. The answer's `pagination.nextCursor` goes
        back as `cursor` while `pagination.hasMore` is true. A read can queue a sync on Zernio's side and can
        answer 429 with `details.scope` `team_budget` (a ZernioError with `.uncertain`)."""
        query = {"accountId": account_id, "fromDate": from_date}
        if cursor:
            query["cursor"] = cursor
        _, body = self._call("GET", "/metrics/posts?" + urllib.parse.urlencode(query))
        return body

    def post_comment(self, account_id: str, post_id: str, message: str, request_id: str) -> dict:
        """POST /v1/inbox/comments/{postId}: a top-level comment under a TikTok video. The same request_id on a retry replays the first answer instead of posting a second
        comment (Zernio keeps the key 24 h). Returns the answer's `data` ({commentId, isReply, ...})."""
        _, body = self._call("POST", "/inbox/comments/" + urllib.parse.quote(post_id, safe=""),
                             body={"accountId": account_id, "message": message},
                             headers={"Idempotency-Key": request_id, "x-request-id": request_id})
        data = body.get("data")
        return data if isinstance(data, dict) else {}

    def pin_comment(self, account_id: str, post_id: str, comment_id: str) -> dict:
        """POST /v1/inbox/comments/{postId}/{commentId}/pin: pins a top-level comment. Returns the answer
        ({status, commentId, pinned, platform})."""
        path = f"/inbox/comments/{urllib.parse.quote(post_id, safe='')}/{urllib.parse.quote(comment_id, safe='')}/pin"
        _, body = self._call("POST", path, body={"accountId": account_id})
        return body

    def post_comments(self, account_id: str, post_id: str, cursor: str | None = None) -> dict:
        """GET /v1/inbox/comments/{postId}: one page of a TikTok video's top-level comments, each with `id`, `message`
        and `isHidden`. The answer's `pagination.cursor` goes back as `cursor` while `hasMore` is true."""
        query = {"accountId": account_id, "limit": str(COMMENTS_PAGE_LIMIT)}
        if cursor:
            query["cursor"] = cursor
        _, body = self._call("GET", f"/inbox/comments/{urllib.parse.quote(post_id, safe='')}?"
                                    + urllib.parse.urlencode(query))
        return body


def login_start(device_name: str, origin: str = ORIGIN) -> dict:
    """Start Zernio's browser sign-in. Returns deviceCode, userCode, browserUrl, expiresAt, interval."""
    _, body = _request("POST", origin.rstrip("/") + "/api/auth/cli/initiate", body={"deviceName": device_name})
    return body


def login_poll(device_code: str, origin: str = ORIGIN) -> tuple[int, dict]:
    """One poll of the sign-in: (HTTP status, body). 410 means expired; never raises."""
    try:
        return _request("GET", origin.rstrip("/") + "/api/auth/cli/poll", bearer=device_code)
    except ZernioError as err:
        return err.status, err.body
