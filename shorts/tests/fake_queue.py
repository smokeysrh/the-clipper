"""A fake http review queue (`queue.kind` "http") for the clip-job tests.

Mimics /api/review-queue as far as the clip job uses it: the POST rules of a queue service plus the Shorts record
rules

  GET   -> 200 {"posts": [...]}
  POST  -> 415 without Content-Type: application/json (local write boundary)
           400 without platform, scheduledFor or content, or with a scheduledFor in the past
           422 when slopScore > 29 (the cap applies to Shorts too)
           400 {error, details: {code}} for a Short with an empty title, a postType other than
               "short", a videoPath that is not an existing .mp4 inside the Media Root,
               bad shortTargets or a sourceUrl that is neither http(s) nor file:<name>
           400 {error, errors} when an unposted post with the same content is scheduled within 5 minutes
           201 {"post": {...body, "id": "<new id>"}} otherwise
Every request is kept in `requests` and, when a record file is given, appended to it as JSON.

    python3 fake_queue.py --port 39871 --record requests.jsonl --store posts.json --media-root <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PATH = "/api/review-queue"
MAX_SLOP_SCORE = 29
PAST_GRACE = timedelta(minutes=1)
DUPLICATE_WINDOW = timedelta(minutes=5)  # the service's duplicate check: same fingerprint within +-5 minutes is refused
FINGERPRINT_CHARS = 200  # the service's content fingerprint keeps this many characters
SHORT_TARGETS = ("youtube", "tiktok", "instagram", "x")
QUEUE_STATUSES = ("draft", "pending_review", "approved", "scheduled", "posted")  # the statuses the service knows
BAD_FILE_NAME = re.compile(r"[\\/\x00-\x1f\x7f]")


def fingerprint(content: str) -> str:
    """The service's content fingerprint: whitespace runs made one space, trimmed, lowercased, the first
    FINGERPRINT_CHARS characters."""
    return " ".join(content.split()).lower()[:FINGERPRINT_CHARS]


def duplicate_ids(posts: list, content: str, when: datetime) -> list[str]:
    """The service's duplicate check for a POST: every post not yet posted, scheduled within DUPLICATE_WINDOW
    of `when`, whose content has the same fingerprint."""
    found = []
    for post in posts:
        if post.get("status") == "posted" or not isinstance(post.get("scheduledFor"), str):
            continue
        try:
            moment = datetime.fromisoformat(post["scheduledFor"].replace("Z", "+00:00"))
        except ValueError:
            continue
        if abs(moment - when) <= DUPLICATE_WINDOW and fingerprint(str(post.get("content") or "")) == fingerprint(content):
            found.append(str(post.get("id")))
    return found


def short_error(body: dict, media_root: Path | None) -> str | None:
    """The Shorts field checks (route.ts parseNewShort); returns the error code or None."""
    if not isinstance(body.get("title"), str) or not body["title"].strip():
        return "invalid_short_title"
    if body.get("postType") is not None and body["postType"] != "short":
        return "invalid_short_post_type"
    video = body.get("videoPath")
    if media_root is not None:
        if not isinstance(video, str) or not os.path.isabs(video) or not video.endswith(".mp4"):
            return "invalid_short_video_path"
        real, root = Path(os.path.realpath(video)), Path(os.path.realpath(media_root))
        if not real.is_file() or root not in real.parents:
            return "invalid_short_video_path"
    targets = body.get("shortTargets")
    if not isinstance(targets, list) or not targets or any(t not in SHORT_TARGETS for t in targets) or len(set(targets)) != len(targets):
        return "invalid_short_targets"
    source = body.get("sourceUrl")
    if isinstance(source, str) and source.startswith("file:"):
        name = source[len("file:"):]
        if not name or len(name) > 255 or BAD_FILE_NAME.search(name):
            return "invalid_short_source_url"
    else:
        parts = urlsplit(source) if isinstance(source, str) else None
        if not parts or parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password:
            return "invalid_short_source_url"
    return None


class FakeQueue:
    def __init__(self, port: int = 0, posts: list | None = None, record: Path | None = None, store: Path | None = None,
                 media_root: Path | None = None):
        self.posts = list(posts or [])
        self.requests: list[dict] = []
        self.next_id = 9001
        self.record = record
        self.store = store
        self.media_root = media_root
        self.lock = threading.Lock()
        self.server = ThreadingHTTPServer(("127.0.0.1", port), self._handler_class())

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}{PATH}"

    def start(self) -> "FakeQueue":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def posts_by_method(self, method: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == method]

    def _keep(self, entry: dict) -> None:
        self.requests.append(entry)
        if self.record:
            with open(self.record, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _post(self, content_type: str, raw: bytes) -> tuple[int, dict]:
        """Checks run in the service's order: required fields, Shorts fields, content, slop cap, schedule."""
        if content_type.split(";")[0].strip().lower() != "application/json":
            return 415, {"error": "invalid_content_type"}
        try:
            body = json.loads(raw)
        except ValueError:
            return 400, {"error": "invalid JSON"}
        for field in ("platform", "scheduledFor"):
            if not isinstance(body.get(field), str) or not body[field]:
                return 400, {"error": f"{field} is required"}
        if body["platform"] == "shorts":
            code = short_error(body, self.media_root)
            if code:
                return 400, {"error": f"Short refused ({code})", "details": {"code": code}}
            body = {**body, "postType": "short", "postResults": body.get("postResults") or {}}
        if not isinstance(body.get("content"), str) or not body["content"]:
            return 400, {"error": "content is required"}
        slop = body.get("slopScore")
        if isinstance(slop, (int, float)) and slop > MAX_SLOP_SCORE:
            return 422, {"error": f"Content rejected: slopScore {slop} exceeds maximum ({MAX_SLOP_SCORE}). Run through humanizer and resubmit."}
        when = datetime.fromisoformat(body["scheduledFor"].replace("Z", "+00:00"))
        errors = []
        if when < datetime.now(timezone.utc) - PAST_GRACE:
            errors.append(f"scheduledFor is in the past: {body['scheduledFor']}")
        dupes = duplicate_ids(self.posts, str(body["content"]), when)
        if dupes:
            errors.append(f"Duplicate content scheduled at same time (conflicts: post {', '.join(dupes)})")
        if errors:
            return 400, {"error": "Scheduling validation failed", "errors": errors}
        record = {**body, "id": str(self.next_id)}
        self.next_id += 1
        self.posts.append(record)
        if self.store:
            self.store.write_text(json.dumps({"posts": self.posts}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 201, {"post": record}

    def _put(self, raw: bytes) -> tuple[int, dict]:
        """The service's PUT on a Short: `id` names the post, `expectedStatus` and `expectedUpdatedAt`
        refuse a post that moved on (409), and a Shorts field is checked the way POST checks it.

        Like the service's PUT, a guard field that is present is
        checked as present: `expectedStatus` must be a queue status string and `expectedUpdatedAt` a string, else 400
        (a JSON null is not "left out"), and a present `expectedUpdatedAt` must equal the post's `updatedAt`, so it
        never matches a post that has none. The service's PUT does not stamp `updatedAt` on a queue post, so neither does
        this one (real drafts can have none, and a null guard is refused)."""
        try:
            body = json.loads(raw)
        except ValueError:
            return 400, {"error": "invalid JSON"}
        if not isinstance(body.get("id"), str) or not body["id"]:
            return 400, {"error": "id is required"}
        if "expectedStatus" in body and body["expectedStatus"] not in QUEUE_STATUSES:
            return 400, {"error": "expectedStatus is invalid"}
        if "expectedUpdatedAt" in body and not isinstance(body["expectedUpdatedAt"], str):
            return 400, {"error": "expectedUpdatedAt is invalid"}
        post = next((p for p in self.posts if p.get("id") == body.get("id")), None)
        if "expectedUpdatedAt" in body and (post or {}).get("updatedAt") != body["expectedUpdatedAt"]:
            return 409, {"error": "Post updatedAt changed", "details": {"code": "updated_at_conflict"}}
        if post is None:
            return 404, {"error": f"Post {body.get('id')} not found"}
        if "expectedStatus" in body and post.get("status") != body["expectedStatus"]:
            return 409, {"error": "Post status changed", "details": {"code": "status_conflict"}}
        updates = {key: value for key, value in body.items() if key not in ("id", "expectedStatus", "expectedUpdatedAt")}
        if "videoPath" in updates or "sourceUrl" in updates:
            code = short_error({**post, **updates}, self.media_root)
            if code:
                return 400, {"error": f"Short refused ({code})", "details": {"code": code}}
        post.update(updates)
        if self.store:
            self.store.write_text(json.dumps({"posts": self.posts}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return 200, {"post": post}

    def _handler_class(self):
        queue = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):  # keep test output clean
                return

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                with queue.lock:
                    queue._keep({"method": "GET", "path": self.path})
                    status, payload = (200, {"posts": list(queue.posts)}) if self.path == PATH else (404, {"error": "not found"})
                self._send(status, payload)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                content_type = self.headers.get("Content-Type") or ""
                with queue.lock:
                    status, payload = queue._post(content_type, raw) if self.path == PATH else (404, {"error": "not found"})
                    try:
                        body = json.loads(raw)
                    except ValueError:
                        body = raw.decode("utf-8", "replace")
                    queue._keep({"method": "POST", "path": self.path, "contentType": content_type, "body": body,
                                 "status": status, "response": payload})
                self._send(status, payload)

            def do_PUT(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                with queue.lock:
                    status, payload = queue._put(raw) if self.path == PATH else (404, {"error": "not found"})
                    queue._keep({"method": "PUT", "path": self.path, "body": json.loads(raw) if raw else None,
                                 "status": status, "response": payload})
                self._send(status, payload)

        return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--record", type=Path, help="append every request here as JSON lines")
    parser.add_argument("--store", type=Path, help="write the stored posts here after every POST")
    parser.add_argument("--media-root", type=Path, help="enforce the videoPath rule against this Media Root")
    parser.add_argument("--seed", type=Path, help="start with the posts in this JSON file ({\"posts\": [...]})")
    args = parser.parse_args()
    seed = json.loads(args.seed.read_text(encoding="utf-8"))["posts"] if args.seed else None
    queue = FakeQueue(args.port, posts=seed, record=args.record, store=args.store, media_root=args.media_root)
    print(f"fake content queue on {queue.url}", flush=True)
    queue.server.serve_forever()


if __name__ == "__main__":
    main()
