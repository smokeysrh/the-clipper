"""The review queue: where finished Shorts wait for a person (or their agent) to approve them.

Two backends behind the same three calls, picked by config.json's `queue` block:

  local (default)  one JSON file, `queue.path` (by default `<dataDir>/queue.json`), written under a lock. The
                   `review.py` command lists, shows, edits, approves and rejects what is in it.
  http             any service that speaks the small API below (kept so a team can plug in a dashboard of their
                   own): GET <url> -> {"posts": [...]}; POST <url> with a post -> {"post": {"id": ...}};
                   PUT <url> with {"id": ..., changes...} -> any 2xx. A 4xx answer is a refusal (the post is as
                   it was); a 404 or 409 means the post changed or is gone.

A post is a plain dict (platform "shorts", postType "short", title, content, status, scheduledFor, notes,
videoPath, shortTargets, sourceUrl, slopScore, ...). Statuses: draft (waiting for a person), scheduled (approved:
approvedBy is set, the publisher posts it at scheduledFor), posted, rejected.

Every failure is a QueueError with a plain-English message; `status` carries the HTTP status (or the one the local
backend would have answered) so a caller can tell a refusal from an outage.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from pathlib import Path

import stream_state as state

HTTP_TIMEOUT_SECONDS = 30
LOCK_NAME = "queue.lock"
SLOP_MAX = 29  # the queue refuses a post whose humanizer score is above this, whatever wrote it
POST_ID_KEY = "id"
GUARD_KEYS = ("expectedStatus", "expectedUpdatedAt")
MERGED_KEYS = ("postResults",)  # a PUT adds to these per key instead of replacing them
HTTP_CLIENT_ERRORS = (400, 500)  # a status in this range is a definite refusal


class QueueError(Exception):
    """The queue could not do what was asked. `status`: an HTTP status, or None when nothing answered."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def refused(self) -> bool:
        """A definite refusal: the post is exactly as it was."""
        return self.status is not None and HTTP_CLIENT_ERRORS[0] <= self.status < HTTP_CLIENT_ERRORS[1]

    @property
    def conflict(self) -> bool:
        """The post changed since it was read, or is gone."""
        return self.status in (404, 409)


def settings(cfg: dict) -> dict:
    return cfg["queue"]


def describe(cfg: dict) -> str:
    """Where the queue is, for messages."""
    queue = settings(cfg)
    return queue["url"] if queue["kind"] == "http" else queue["path"]


# ---------------------------------------------------------------------------
# The three calls
# ---------------------------------------------------------------------------

def read_posts(cfg: dict) -> list[dict]:
    """Every post in the queue, oldest first."""
    if settings(cfg)["kind"] == "http":
        return http_read(cfg)
    return local_read(cfg)


def create_post(cfg: dict, body: dict) -> dict:
    """Add a post. Returns it as stored (with its id)."""
    if body.get("slopScore") is not None and body["slopScore"] > SLOP_MAX:
        raise QueueError(f"the queue refused a short: its slopScore {body['slopScore']} is over {SLOP_MAX}", 400)
    if settings(cfg)["kind"] == "http":
        return http_create(cfg, body)
    return local_create(cfg, body)


def update_post(cfg: dict, body: dict) -> None:
    """Change a post: `body` has its `id`, the fields to change and optionally `expectedStatus` and
    `expectedUpdatedAt`, which must still match or nothing changes (409)."""
    if settings(cfg)["kind"] == "http":
        return http_update(cfg, body)
    return local_update(cfg, body)


# ---------------------------------------------------------------------------
# Local file
# ---------------------------------------------------------------------------

def local_path(cfg: dict) -> Path:
    return Path(settings(cfg)["path"])


def local_load(path: Path) -> dict:
    if not path.exists():
        return {"nextId": 1, "posts": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise QueueError(f"the review queue file {path} can't be read ({type(error).__name__}); "
                         "fix or move it aside, it is never overwritten") from None
    if not isinstance(data, dict) or not isinstance(data.get("posts"), list) or type(data.get("nextId")) is not int:
        raise QueueError(f"the review queue file {path} is not in the shape this version writes; it was left alone")
    return data


def local_locked(cfg: dict):
    path = local_path(cfg)
    return state.flock(path.with_name(LOCK_NAME))


def local_read(cfg: dict) -> list[dict]:
    path = local_path(cfg)
    with local_locked(cfg):
        return local_load(path)["posts"]


def local_create(cfg: dict, body: dict) -> dict:
    path = local_path(cfg)
    stamp = state.iso(state.now())
    with local_locked(cfg):
        data = local_load(path)
        post = {**body, POST_ID_KEY: str(data["nextId"]), "createdAt": stamp, "updatedAt": stamp}
        data["nextId"] += 1
        data["posts"].append(post)
        state.write_json_atomic(path, data)
    return post


def local_update(cfg: dict, body: dict) -> None:
    path = local_path(cfg)
    post_id = body.get(POST_ID_KEY)
    if post_id is None:
        raise QueueError("the change names no post (it has no id)", 400)
    changes = {key: value for key, value in body.items() if key != POST_ID_KEY and key not in GUARD_KEYS}
    with local_locked(cfg):
        data = local_load(path)
        post = next((p for p in data["posts"] if str(p.get(POST_ID_KEY)) == str(post_id)), None)
        if post is None:
            raise QueueError(f"there is no post {post_id} in the review queue", 404)
        if "expectedStatus" in body and post.get("status") != body["expectedStatus"]:
            raise QueueError(f"post {post_id} is {post.get('status')}, not {body['expectedStatus']}: it changed meanwhile", 409)
        if "expectedUpdatedAt" in body and post.get("updatedAt") != body["expectedUpdatedAt"]:
            raise QueueError(f"post {post_id} changed meanwhile", 409)
        for key, value in changes.items():
            if key in MERGED_KEYS and isinstance(value, dict) and isinstance(post.get(key), dict):
                post[key] = {**post[key], **value}
            else:
                post[key] = value
        post["updatedAt"] = state.iso(state.now())
        state.write_json_atomic(path, data)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def http_call(cfg: dict, method: str, body: dict | None = None) -> object:
    url = settings(cfg)["url"]
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        try:
            detail = str(json.load(error).get("error") or "")[:150]
        except (ValueError, AttributeError, OSError):
            detail = ""
        finally:
            error.close()
        raise QueueError(f"the review queue at {url} answered HTTP {error.code}{': ' + detail if detail else ''}", error.code) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException):
        raise QueueError(f"the review queue at {url} couldn't be reached") from None
    if not raw.strip():
        return None
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError:
        raise QueueError(f"the review queue at {url} answered with something that is not JSON") from None


def http_read(cfg: dict) -> list[dict]:
    data = http_call(cfg, "GET")
    posts = data.get("posts") if isinstance(data, dict) else None
    if not isinstance(posts, list):
        raise QueueError("the review queue returned an unexpected list of posts")
    return posts


def http_create(cfg: dict, body: dict) -> dict:
    data = http_call(cfg, "POST", body)
    post = data.get("post") if isinstance(data, dict) else None
    if not isinstance(post, dict) or not post.get(POST_ID_KEY):
        raise QueueError("the review queue accepted a short but returned no id")
    return post


def http_update(cfg: dict, body: dict) -> None:
    http_call(cfg, "PUT", body)

