"""YouTube Data API v3 + Google OAuth client for the replay clean-up.

Only what the clean-up needs: refresh an access token, read a video, update its snippet, set a custom
thumbnail, check/insert a playlist item, read the signed-in channel. Standard library only. Built against
Google's reference pages for videos.update, thumbnails.set, playlistItems.insert/list and OAuth 2.0 for desktop
apps.

Credentials live in the env file (env_store.ENV_FILE: `.env` next to config.json), never in the repo: YOUTUBE_CLIENT_ID,
YOUTUBE_CLIENT_SECRET (optional: Google calls it optional for desktop clients) and YOUTUBE_REFRESH_TOKEN.
The access token is kept in memory for one run. Nothing here prints or logs a token, secret or code, and
redirects are refused so the Authorization header never follows one to another host.

Every failure is a YouTubeError whose `message` is plain English and safe to show.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import env_store  # noqa: E402  (this folder's module)
from zernio import sanitize  # noqa: E402  (provider text made safe to show)

SCOPE = "https://www.googleapis.com/auth/youtube"  # videos, thumbnails and playlists; force-ssl only if captions come in scope
ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"  # the first-week numbers (stats.py)
SCOPES = (SCOPE, ANALYTICS_SCOPE)  # what youtube_connect.py asks for and insists on
# The per-video numbers stats.py saves (YouTube Analytics API v2 metric names).
ANALYTICS_METRICS = ("views", "engagedViews", "averageViewDuration", "averageViewPercentage", "likes", "comments", "shares",
                     "subscribersGained")
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
CLIENT_ID_NAME, CLIENT_SECRET_NAME, REFRESH_TOKEN_NAME = "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"

REQUEST_TIMEOUT_S = 30
UPLOAD_TIMEOUT_S = 120
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_THUMBNAIL_BYTES = 50 * 1024 * 1024  # thumbnails.set: "Maximum file size: 50MB"
USER_AGENT = "the-clipper-replay-cleanup/1"
THUMBNAIL_WAIT_MINUTES = 6 * 60  # a refused or rate-limited thumbnail is asked again this much later (50 units a try)
IMAGE_TYPES = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"))

# Kinds: signin (a person must sign in again), quota (retry after the daily reset), wait (retry much later),
# rejected (YouTube refused the content or the target; a person must change something), transient (try again soon).
SIGNIN, QUOTA, WAIT, REJECTED, TRANSIENT = "signin", "quota", "wait", "rejected", "transient"
SIGNIN_TAIL = " Run youtube_connect.py to sign in."
# Google's reasons for an API switched off in our Cloud project: the whole project, never one video.
API_SWITCHED_OFF = ("accessNotConfigured", "SERVICE_DISABLED")


def _origin(name: str, default: str) -> str:
    """Test servers only: an override must be a loopback http origin, so a stray variable can't send tokens elsewhere."""
    value = os.environ.get(name)
    if not value:
        return default
    if not value.startswith("http://127.0.0.1:"):
        raise ValueError(f"{name} may only point at http://127.0.0.1:<port>")
    return value.rstrip("/")


API_ORIGIN = _origin("SHORTS_YT_API_ORIGIN", "https://www.googleapis.com")
ANALYTICS_ORIGIN = _origin("SHORTS_YT_ANALYTICS_ORIGIN", "https://youtubeanalytics.googleapis.com")  # YouTube Analytics API v2
TOKEN_URL = _origin("SHORTS_YT_TOKEN_ORIGIN", "https://oauth2.googleapis.com") + "/token"


class YouTubeError(Exception):
    def __init__(self, kind: str, message: str, status: int = 0, reason: str | None = None):
        super().__init__(message)
        self.kind, self.message, self.status, self.reason = kind, message, status, reason


@dataclass(frozen=True)
class Credentials:
    client_id: str
    client_secret: str | None
    refresh_token: str


def read_credentials(env_file: Path | None = None) -> Credentials | None:
    """The saved sign-in, or None when youtube_connect.py has not been run (or the file lacks a part)."""
    path = env_file or env_store.ENV_FILE
    client_id = env_store.read_env_value(CLIENT_ID_NAME, path)
    refresh = env_store.read_env_value(REFRESH_TOKEN_NAME, path)
    if not client_id or not refresh:
        return None
    return Credentials(client_id, env_store.read_env_value(CLIENT_SECRET_NAME, path), refresh)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _json(raw: bytes) -> dict:
    if not raw or len(raw) > MAX_RESPONSE_BYTES:
        return {}
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _send(req: urllib.request.Request, timeout: float) -> tuple[int, dict]:
    """(status, body); an HTTP error status is returned, not raised. Network trouble is a transient YouTubeError."""
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return resp.status, _json(resp.read(MAX_RESPONSE_BYTES + 1))
    except urllib.error.HTTPError as err:
        try:
            return err.code, _json(err.read(MAX_RESPONSE_BYTES + 1))
        except (OSError, http.client.HTTPException):
            return err.code, {}
        finally:
            err.close()
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        raise YouTubeError(TRANSIENT, "couldn't reach Google") from None


def post_form(form: dict[str, str]) -> tuple[int, dict]:
    """POST to Google's token endpoint (refresh and code exchange). Returns (status, body); network trouble raises."""
    req = urllib.request.Request(TOKEN_URL, data=urllib.parse.urlencode(form).encode(), method="POST", headers={
        "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json", "User-Agent": USER_AGENT})
    return _send(req, REQUEST_TIMEOUT_S)


def refresh_access_token(creds: Credentials) -> str:
    """Trade the saved refresh token for a short-lived access token."""
    form = {"client_id": creds.client_id, "refresh_token": creds.refresh_token, "grant_type": "refresh_token"}
    if creds.client_secret:
        form["client_secret"] = creds.client_secret
    status, body = post_form(form)
    token = body.get("access_token")
    if status == 200 and isinstance(token, str) and token:
        return token
    code = body.get("error") if isinstance(body.get("error"), str) else ""
    if code == "invalid_grant":
        raise YouTubeError(SIGNIN, "One Google sign-in is needed: Google no longer accepts the saved YouTube sign-in "
                                   f"(it expired or was revoked).{SIGNIN_TAIL}", status, code)
    if code in ("invalid_client", "unauthorized_client", "deleted_client"):
        raise YouTubeError(SIGNIN, "One Google sign-in is needed: Google doesn't recognise our app's client any more "
                                   f"(it was deleted or its secret changed).{SIGNIN_TAIL}", status, code)
    if status == 429 or status >= 500 or status == 0:
        raise YouTubeError(TRANSIENT, f"Google's sign-in service had a problem (HTTP {status})", status)
    raise YouTubeError(SIGNIN, "One Google sign-in is needed: Google's sign-in service refused the saved sign-in "
                               f"({sanitize(code, limit=60) or f'HTTP {status}'}).{SIGNIN_TAIL}", status, code)


def _error_reason(body: dict) -> tuple[str, str]:
    """(reason, message) from a Google API error body: {"error": {"message", "errors": [{"reason"}]}}."""
    error = body.get("error")
    if not isinstance(error, dict):
        return "", ""
    errors = error.get("errors")
    first = errors[0] if isinstance(errors, list) and errors and isinstance(errors[0], dict) else {}
    reason = first.get("reason")
    if not isinstance(reason, str):  # newer Google error bodies carry it as details[].reason (google.rpc.ErrorInfo) only
        details = error.get("details")
        info = next((d for d in details if isinstance(d, dict) and isinstance(d.get("reason"), str)), {}) \
            if isinstance(details, list) else {}
        reason = info.get("reason")
    return (reason if isinstance(reason, str) else ""), sanitize(error.get("message"), limit=160)


def _api_error(status: int, body: dict, what: str) -> YouTubeError:
    """Plain English for a failed YouTube call. `what` names the step ("setting the thumbnail")."""
    reason, text = _error_reason(body)
    if reason in ("quotaExceeded", "dailyLimitExceeded"):
        return YouTubeError(QUOTA, "YouTube's daily limit for our Google project is used up (it resets at midnight Pacific time)",
                            status, reason)
    if status == 401 or reason in ("authError", "insufficientPermissions", "forbiddenInsufficientScope",
                                   "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
        return YouTubeError(SIGNIN, f"One Google sign-in is needed: YouTube refused the saved sign-in while {what}."
                                    f"{SIGNIN_TAIL}", status, reason)
    if reason in API_SWITCHED_OFF:  # the Analytics API is its own switch in the project
        return YouTubeError(REJECTED, f"a Google API we need is switched off in our Google Cloud project (seen while {what}); "
                                      "the operator: enable it in the Cloud console (APIs & Services)", status, reason)
    if reason == "uploadRateLimitExceeded":
        return YouTubeError(WAIT, "YouTube says this channel set too many custom thumbnails recently, so the thumbnail is asked again later",
                            status, reason)
    if status in (429, 500, 502, 503, 504) or reason in ("rateLimitExceeded", "userRateLimitExceeded", "backendError"):
        return YouTubeError(TRANSIENT, f"YouTube had a temporary problem while {what} (HTTP {status})", status, reason)
    if status == 404:
        return YouTubeError(REJECTED, f"YouTube says what we were {what} wasn't found ({reason or 'HTTP 404'})", status, reason)
    detail = f" ({reason}: {text})" if reason and text else f" ({reason or text})" if (reason or text) else ""
    return YouTubeError(REJECTED, f"YouTube refused the request while {what}{detail}", status, reason)


def image_type(path: Path) -> str:
    """The MIME type of a PNG or JPEG file by its first bytes; anything else is refused before an upload."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as handle:
            head = handle.read(8)
    except OSError:
        raise YouTubeError(REJECTED, f"the thumbnail file {path.name} can't be read") from None
    if not 0 < size <= MAX_THUMBNAIL_BYTES:
        raise YouTubeError(REJECTED, f"the thumbnail file {path.name} is empty or over 50 MB")
    for magic, mime in IMAGE_TYPES:
        if head.startswith(magic):
            return mime
    raise YouTubeError(REJECTED, f"the thumbnail file {path.name} isn't a PNG or JPEG picture")


class Client:
    """One run's view of the YouTube Data API for the signed-in channel."""

    def __init__(self, creds: Credentials, api_origin: str | None = None, analytics_origin: str | None = None):
        self._creds = creds
        self._api = api_origin or API_ORIGIN  # read when the client is made, so tests can point it at a fake
        self._analytics = analytics_origin or ANALYTICS_ORIGIN
        self._access: str | None = None

    def _token(self) -> str:
        if self._access is None:
            self._access = refresh_access_token(self._creds)
        return self._access

    def _call(self, method: str, path: str, what: str, *, query: dict | None = None, body: dict | None = None,
              raw: bytes | None = None, content_type: str | None = None, timeout: float = REQUEST_TIMEOUT_S,
              origin: str | None = None) -> dict:
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode("utf-8"))
        headers = {"Authorization": f"Bearer {self._token()}", "Accept": "application/json", "User-Agent": USER_AGENT}
        if data is not None:
            headers["Content-Type"] = content_type or "application/json"
        url = f"{origin or self._api}{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        status, parsed = _send(urllib.request.Request(url, data=data, method=method, headers=headers), timeout)
        if not 200 <= status < 300:
            raise _api_error(status, parsed, what)
        return parsed

    def video(self, video_id: str) -> dict | None:
        """The video's snippet, or None when YouTube has no such video. 1 unit."""
        found = self._call("GET", "/youtube/v3/videos", "reading the video", query={"part": "snippet", "id": video_id})
        items = found.get("items")
        return items[0] if isinstance(items, list) and items and isinstance(items[0], dict) else None

    def update_snippet(self, video_id: str, snippet: dict) -> None:
        """videos.update with part=snippet. 50 units. Unsent mutable fields would be deleted, so callers send them all."""
        self._call("PUT", "/youtube/v3/videos", "updating the title and description", query={"part": "snippet"},
                   body={"id": video_id, "snippet": snippet})

    def set_thumbnail(self, video_id: str, path: Path) -> None:
        """thumbnails.set: the picture's bytes as the request body. 50 units."""
        mime = image_type(path)
        try:
            self._call("POST", "/upload/youtube/v3/thumbnails/set", "setting the thumbnail",
                       query={"videoId": video_id, "uploadType": "media"}, raw=path.read_bytes(), content_type=mime,
                       timeout=UPLOAD_TIMEOUT_S)
        except YouTubeError as err:
            if err.kind == REJECTED and err.status == 403 and err.reason == "forbidden":
                # Docs: "The authenticated user doesn't have permissions to upload and set custom video thumbnails"
                # (an unverified channel) or "can't be set for the specified video" (not this channel's video).
                raise YouTubeError(WAIT, "YouTube won't let this account set a custom thumbnail. Usually the channel isn't "
                                         "phone-verified yet (youtube.com/verify); it also happens when the video belongs "
                                         "to a different channel", err.status, err.reason) from None
            raise

    def in_playlist(self, playlist_id: str, video_id: str) -> bool:
        """playlistItems.list filtered to this video: is it already in the playlist? 1 unit."""
        found = self._call("GET", "/youtube/v3/playlistItems", "checking the playlist",
                           query={"part": "id", "playlistId": playlist_id, "videoId": video_id, "maxResults": 1})
        return bool(found.get("items"))

    def add_to_playlist(self, playlist_id: str, video_id: str) -> None:
        """playlistItems.insert. 50 units. Not idempotent: callers check in_playlist first."""
        self._call("POST", "/youtube/v3/playlistItems", "adding the video to the playlist", query={"part": "snippet"},
                   body={"snippet": {"playlistId": playlist_id, "resourceId": {"kind": "youtube#video", "videoId": video_id}}})

    def video_report(self, video_id: str, start_date: str, end_date: str) -> dict[str, float] | None:
        """YouTube Analytics API v2 `reports` for one video of the signed-in channel over start..end (YYYY-MM-DD, both days
        counted, Pacific-time days as YouTube keeps them): {metric name: number} for ANALYTICS_METRICS, or None when the
        report has no row (no data for that video and those days).

        A saved sign-in without the analytics permission is a SIGNIN error that says so (Google answers 403)."""
        query = {"ids": "channel==MINE", "startDate": start_date, "endDate": end_date,
                 "metrics": ",".join(ANALYTICS_METRICS), "filters": f"video=={video_id}"}
        try:
            found = self._call("GET", "/v2/reports", "reading the video's analytics", query=query, origin=self._analytics)
        except YouTubeError as err:
            if err.kind == SIGNIN and err.status == 403:
                raise YouTubeError(SIGNIN, "One Google sign-in is needed: the saved YouTube sign-in doesn't include "
                                           f"permission to read analytics yet, so the YouTube numbers wait.{SIGNIN_TAIL}",
                                   err.status, err.reason) from None
            raise
        rows, headers = found.get("rows"), found.get("columnHeaders")
        if not isinstance(rows, list) or not rows:
            return None
        names = [h.get("name") if isinstance(h, dict) else None for h in headers] if isinstance(headers, list) else []
        row = rows[0]
        if not isinstance(row, list) or len(row) != len(names):
            raise YouTubeError(REJECTED, "YouTube Analytics answered in a shape this script doesn't know")
        values = {name: value for name, value in zip(names, row)
                  if isinstance(value, (int, float)) and not isinstance(value, bool)}
        return {metric: values[metric] for metric in ANALYTICS_METRICS if metric in values}

    def channel_title(self) -> str:
        """The signed-in channel's name (1 unit): shown after sign-in so the right channel is confirmed."""
        found = self._call("GET", "/youtube/v3/channels", "reading the channel", query={"part": "snippet", "mine": "true"})
        items = found.get("items")
        snippet = items[0].get("snippet") if isinstance(items, list) and items and isinstance(items[0], dict) else None
        title = snippet.get("title") if isinstance(snippet, dict) else None
        if not isinstance(title, str) or not title:
            raise YouTubeError(REJECTED, "this Google account has no YouTube channel")
        return sanitize(title, limit=100)
