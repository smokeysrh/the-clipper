#!/usr/bin/env python3
"""Stream Shorts publisher: posts approved, due Shorts to their connected Targets through Zernio.

Run it every 10 minutes from cron or a systemd timer (no agent is involved).

Each run, under a lock:
1. No Zernio key: write the not-connected accounts status, print nothing, exit 0.
2. Refresh the connected accounts into accounts-status.json (target + handle only). No accounts,
   or Zernio unreachable: post nothing (a Zernio problem is reported once, when it first appears).
3. Read the content queue. A Short is due when status == "scheduled", approvedBy is set and
   scheduledFor <= now; only a due Short is ever uploaded or posted. Its clip is uploaded once,
   then each connected Target gets its own Zernio post, published now, with an idempotency key
   that is written to the ledger before the request. Targets without an account get "not
   connected". Posts still pending are polled on later runs. An upload or send that fails before
   Zernio made a post is said the first time, retried on later runs and recorded failed after
   MAX_ATTEMPTS tries. Per-Target results go back to the record with PUT (Content-Type
   application/json, expectedStatus CAS); the record becomes "posted" once any Target succeeded,
   but only from "scheduled" and still approved: a Short moved back to draft, or whose approval
   was withdrawn, keeps its status and only gains its results.
   The YouTube request alone also carries config.json's youtubeShorts tags and playlistId, copied onto the Short's YouTube entry in the ledger when the Short starts, so every
   retry sends what the first try sent.

Output for cron delivery: nothing when nothing happened; one line per Short posted and one per
failure reason (a first failure that will be retried says so). Exit 1 only when the publisher
itself could not do its job (config.json unreadable or its youtubeShorts block wrong, content
queue unreadable or not saved, ledger unreadable, unexpected error).
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import sys
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shorts_queue  # noqa: E402
import stream_state as state  # noqa: E402
import zernio  # noqa: E402  (this folder's zernio.py, ahead of any installed package of that name)

# Absolute paths on purpose: a scheduled job may run with HOME pointed at another folder (some agent runners do
# that), so nothing here derives from HOME.
# The folders come from config.json (configure() below, at the start of a run); SHORTS_DATA_DIR and SHORTS_MEDIA_ROOT
# override them (tests).
DATA_DIR = Path(os.environ.get("SHORTS_DATA_DIR") or state.HOME_DIR / "data")
MEDIA_ROOT = Path(os.environ.get("SHORTS_MEDIA_ROOT") or state.HOME_DIR / "clips")
# the config.json beside this file (SHORTS_CONFIG names another). The publisher reads the data and media folders, the
# queue and the youtubeShorts block from it.
CONFIG = state.DEFAULT_CONFIG
CFG: dict | None = None  # the checked config, once configure() has read it
LEDGER = DATA_DIR / "publish-ledger.json"
STATUS = DATA_DIR / "accounts-status.json"
LOCK = DATA_DIR / "publish.lock"

TARGETS = ("youtube", "tiktok", "instagram", "x")  # also the order output lines name them in
MAX_SHORTS_PER_RUN = 2  # keeps a run short and stops a backlog from flooding every platform at once
REPLAY_SAFE = timedelta(hours=20)  # never resend after this: Zernio honours an idempotency key for 24 h
GIVE_UP = timedelta(hours=72)  # Zernio says TikTok can take up to 48 h; stop polling after this
MAX_ATTEMPTS = 3  # failed tries per Short (upload) or per Target (send) before it is recorded failed
FAR_FUTURE = datetime.max.replace(tzinfo=timezone.utc)
NOT_CONFIRMED = "Zernio never confirmed this post; check Zernio before posting it again"
YOUTUBE_SETTINGS = "youtubeShorts"  # config.json block with the tags and playlist of every YouTube Short
# the TikTok question. After the TikTok post is confirmed published (status posted and a video link), the
# publisher posts it as a top-level comment, pins it and reads it back; one attempt plus one retry, never more.
STREAMS = DATA_DIR / "streams.json"  # the clip job's ledger: where the TikTok question of a queued Short is kept
COMMENT_ATTEMPTS = 2  # one attempt plus one retry (the retry is the next run, ten minutes later)
COMMENT_MAX_CHARS = 150  # clip_job's TIKTOK_QUESTION_MAX_CHARS, and TikTok's own limit for a comment
COMMENT_READBACK_PAGES = 3  # pages of a video's comments searched for our own (a pinned comment is on the first)
PLAYLIST_ID = re.compile(r"[A-Za-z0-9_-]{10,64}")  # replay_cleanup's playlistId rule (10-64 characters), ASCII only
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


class PublishFailure(Exception):
    """The publisher could not do its own job; the message is the line cron delivers."""


class CCConflict(Exception):
    """the review queue refused the update because the Short changed or was deleted meanwhile."""


def configure() -> dict:
    """Read config.json and point the publisher's folders and queue at it (SHORTS_DATA_DIR and SHORTS_MEDIA_ROOT still
    win). A config that can't be used stops the run before anything is read or sent."""
    global CFG, DATA_DIR, MEDIA_ROOT, LEDGER, STATUS, LOCK, STREAMS
    try:
        CFG = state.load_config(CONFIG)
    except state.ConfigError as error:
        raise PublishFailure(f"The Shorts publisher can't use {CONFIG}: {error}. Nothing was posted.") from None
    if not os.environ.get("SHORTS_DATA_DIR"):
        DATA_DIR = state.data_dir(CFG)
    if not os.environ.get("SHORTS_MEDIA_ROOT"):
        MEDIA_ROOT = Path(CFG["mediaRoot"])
    LEDGER, STATUS, LOCK, STREAMS = (DATA_DIR / "publish-ledger.json", DATA_DIR / "accounts-status.json",
                                     DATA_DIR / "publish.lock", DATA_DIR / "streams.json")
    return CFG


def queue_config() -> dict:
    """The checked config (the queue block says where the review queue is)."""
    return CFG if CFG is not None else configure()


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.astimezone()  # no offset: local time, as JavaScript reads it


def write_json(path: Path, data: dict) -> None:
    """Atomic write: a temp file in the same folder, then rename over the target."""
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def read_status() -> dict:
    try:
        data = json.loads(STATUS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_status(connected: bool, error: str | None, accounts: list[dict]) -> None:
    """accounts-status.json (the accounts status file): no ids, no secrets."""
    write_json(STATUS, {"checkedAt": iso(utcnow()), "zernioConnected": connected,
                        "lastError": error, "accounts": accounts})


def save_accounts(accounts: dict[str, dict]) -> None:
    write_status(True, None, [{"target": t, "handle": accounts[t]["handle"]} for t in TARGETS if t in accounts])


@contextmanager
def run_lock():
    """One run at a time; a run that finds the lock taken does nothing."""
    fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        os.close(fd)


def load_ledger() -> dict:
    try:
        data = json.loads(LEDGER.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"version": 1, "records": {}}
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
        # Never treat a damaged ledger as empty: that would post everything a second time.
        raise PublishFailure("The Shorts publish ledger is unreadable, so nothing was posted. "
                             f"Restore or repair {LEDGER}.")
    return data


def youtube_settings_problem(block: object) -> str | None:
    """What is wrong with config.json's youtubeShorts block, in plain words; None when nothing is."""
    if not isinstance(block, dict):
        return f"{YOUTUBE_SETTINGS} must be an object"
    unknown = sorted(set(block) - {"tags", "playlistId"})
    if unknown:
        return f"{YOUTUBE_SETTINGS} has unknown key(s): {', '.join(unknown)}"
    tags = block.get("tags", [])
    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
        return f"{YOUTUBE_SETTINGS}.tags must be a list of tags in quotes"
    for tag in tags:
        shown = json.dumps(tag, ensure_ascii=False)
        if not tag.strip():
            return f"{YOUTUBE_SETTINGS}.tags has an empty tag"
        if _CONTROL.search(tag):
            return f"the tag {shown} has a line break or a control character"
        if tag != tag.strip():
            return f"the tag {shown} starts or ends with a space"
        if "," in tag:
            return f"the tag {shown} has a comma (Zernio would split it into two tags)"
        if "<" in tag or ">" in tag:
            return f"the tag {shown} has an angle bracket (YouTube refuses those)"
        if len(tag) > zernio.YOUTUBE_TAG_MAX:
            return f"the tag {shown} is {len(tag)} characters, over the {zernio.YOUTUBE_TAG_MAX} a tag may have"
    total = zernio.youtube_tags_length(tags)
    if total > zernio.YOUTUBE_TAGS_MAX:
        return (f"the tags come to {total} of YouTube's {zernio.YOUTUBE_TAGS_MAX} characters (a tag with a space "
                "counts 2 more for its quotes, and each comma between tags counts 1)")
    playlist = block.get("playlistId", "")
    if not isinstance(playlist, str) or (playlist and not PLAYLIST_ID.fullmatch(playlist)):
        return f"{YOUTUBE_SETTINGS}.playlistId must be a YouTube playlist ID (10 to 64 letters, digits, - or _) or empty"
    return None


def youtube_settings(path: Path) -> dict:
    """What every YouTube request carries from config.json's youtubeShorts block: {"tags": [...],
    "playlistId": "PL..."}, each key only when set. No block, an empty list or an empty playlistId sends nothing
    for it, so the YouTube request carries nothing extra.

    A config that can't be read, or a block that breaks a rule, stops the run before anything is read from the queue
    or sent: a Short that went up without the creator's tags, or with Zernio quietly dropping the ones past 500
    characters, can't be taken back, while a stopped run posts on the next one after the fix.
    """
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise PublishFailure(f"The Shorts publisher couldn't read {path} ({type(error).__name__}), "
                             "so nothing was posted") from None
    if not isinstance(cfg, dict):
        raise PublishFailure(f"The Shorts publisher couldn't read {path} (not a JSON object), so nothing was posted")
    block = cfg.get(YOUTUBE_SETTINGS)
    if block is None:
        return {}
    problem = youtube_settings_problem(block)
    if problem:
        raise PublishFailure(f"The Shorts publisher's YouTube settings in {path} are wrong: {problem}. "
                             "Nothing was posted.")
    found: dict = {}
    if block.get("tags"):
        found["tags"] = list(block["tags"])
    if block.get("playlistId"):
        found["playlistId"] = block["playlistId"]
    return found


def queue_get_shorts() -> list[dict]:
    try:
        posts = shorts_queue.read_posts(queue_config())
    except shorts_queue.QueueError as error:
        raise PublishFailure(f"Couldn't read the review queue: {error}") from None
    return [p for p in posts if isinstance(p, dict) and p.get("platform") == "shorts"]


def queue_put(body: dict, title: str) -> None:
    try:
        shorts_queue.update_post(queue_config(), body)
    except shorts_queue.QueueError as error:
        if error.conflict:
            raise CCConflict() from None
        raise PublishFailure(f"Couldn't save the result for {title} in the review queue ({error})") from None


def approved(rec: dict) -> bool:
    approver = rec.get("approvedBy")
    return isinstance(approver, str) and approver.strip() != ""


def is_due(rec: dict, now: datetime, started: bool = False) -> bool:
    """The only gate to posting: scheduled, approved in the review queue, and its slot has come.

    A Short the publisher already started stays postable after its own PUT marked it "posted"
    (one Target done, another still to send); withdrawing approval or a draft status stops it.
    """
    when = parse_time(rec.get("scheduledFor"))
    statuses = ("scheduled", "posted") if started else ("scheduled",)
    return (rec.get("status") in statuses and approved(rec)
            and when is not None and when <= now)


def record_targets(rec: dict) -> list[str]:
    chosen = rec.get("shortTargets")
    return [t for t in TARGETS if isinstance(chosen, list) and t in chosen]


def contained_clip(value: object) -> Path | None:
    """The clip as a real .mp4 file inside the Media Root, else None: nothing else is ever uploaded."""
    if not isinstance(value, str) or not os.path.isabs(value):
        return None
    try:
        clip = Path(value).resolve(strict=True)
        root = MEDIA_ROOT.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if clip.suffix != ".mp4" or not clip.is_relative_to(root) or not clip.is_file():
        return None
    return clip


def definitive(err: zernio.ZernioError) -> bool:
    """Zernio answered and created nothing; a bad key (401) is left to the next accounts check."""
    return 400 <= err.status < 500 and err.status != 401 and not err.uncertain


def needs_poll(st: dict, now: datetime) -> bool:
    if not st.get("postId"):
        return False
    if st.get("status") == "pending":
        return True
    sent = parse_time(st.get("sentAt")) or now
    return st.get("status") == "posted" and not st.get("url") and now - sent <= GIVE_UP


def settle(target: str, st: dict, entry: dict, now: datetime, status: str, error: str | None = None) -> list:
    st["status"] = status
    st["at"] = iso(now)
    if error:
        st["error"] = error
    entry["synced"] = False
    if status == "posted":
        entry.setdefault("postedAt", iso(now))
    return [(target, status)] if status in ("posted", "failed") else []


def apply_result(target: str, st: dict, entry: dict, post: dict, key: str, now: datetime) -> list:
    status, url, error = zernio.platform_result(post, target, key)
    if url and st.get("url") != url:
        st["url"] = url
        entry["synced"] = False
    if st.get("status") in ("posted", "failed") or status == st.get("status"):
        return []  # a settled Target only ever gains its link
    return settle(target, st, entry, now, status, error)


def poll(client: zernio.Client, target: str, st: dict, entry: dict, key: str, now: datetime) -> list:
    try:
        post = client.get_post(st["postId"])
    except zernio.ZernioError as err:
        if err.status == 404:
            return settle(target, st, entry, now, "failed", "the post is no longer in Zernio")
        return []  # try again next run
    return apply_result(target, st, entry, post, key, now)


def attempt_failed(target: str, st: dict, entry: dict, now: datetime, reason: str, attempts: int) -> list:
    """A failed try before Zernio made a post (the Short's upload or this Target's send): said the
    first time, retried on later runs, and recorded failed once there have been MAX_ATTEMPTS tries."""
    if attempts >= MAX_ATTEMPTS:
        return settle(target, st, entry, now, "failed", f"{reason}; stopped after {MAX_ATTEMPTS} tries")
    st["error"] = reason
    return [(target, "retrying")] if attempts == 1 else []


def send(client: zernio.Client, target: str, st: dict, entry: dict, key: str, now: datetime, save) -> list:
    if not st.get("requestId"):
        st["requestId"] = str(uuid.uuid4())
        st["sentAt"] = iso(now)
        save()  # the key is on disk before Zernio can act on it
    elif now - (parse_time(st.get("sentAt")) or now) >= REPLAY_SAFE:
        return settle(target, st, entry, now, "failed", NOT_CONFIRMED)
    body = zernio.build_post(target, st["accountId"], entry["content"], entry["title"], entry["mediaUrl"],
                             tags=st.get("tags"), playlist_id=st.get("playlistId"))  # YouTube's only
    reason = "Zernio didn't confirm the post"  # kept when an answer carries no post id
    try:
        _, answer = client.create_post(body, st["requestId"])
    except zernio.ZernioError as err:
        if err.existing_post_id:  # 409: Zernio already has this exact post for the account
            st["postId"] = err.existing_post_id
            save()
            return poll(client, target, st, entry, key, now)
        if definitive(err):
            return settle(target, st, entry, now, "failed", err.message)
        answer, reason = {}, err.message  # uncertain: Zernio may have made the post
    post_id = zernio.post_id_of(answer)
    if not post_id:  # no post confirmed: the same key next run returns it if Zernio made one
        st["attempts"] = st.get("attempts", 0) + 1
        return attempt_failed(target, st, entry, now, reason, st["attempts"])
    st["postId"] = post_id
    moved = apply_result(target, st, entry, zernio.post_of(answer), key, now)
    save()
    return moved


def send_all(client: zernio.Client, rec: dict, entry: dict, unsent: list[str], key: str, now: datetime,
             save) -> list:
    targets = entry["targets"]
    if "mediaUrl" not in entry:
        clip = contained_clip(rec.get("videoPath"))
        if clip is None:
            reason = "the clip file is missing or outside the Shorts folder"
            return [m for t in unsent for m in settle(t, targets[t], entry, now, "failed", reason)]
        size = clip.stat().st_size
        upload_url = None
        try:
            upload_url, public_url = client.presign(clip.name, size)
            client.upload(upload_url, clip, size)
        except zernio.ZernioError as err:
            if upload_url is None and definitive(err):  # Zernio refused the upload link for good
                return [m for t in unsent for m in settle(t, targets[t], entry, now, "failed", err.message)]
            # Anything else (Zernio down, a storage error, an expired link) gets a new link next run.
            entry["uploadAttempts"] = entry.get("uploadAttempts", 0) + 1
            return [m for t in unsent
                    for m in attempt_failed(t, targets[t], entry, now, err.message, entry["uploadAttempts"])]
        entry["mediaUrl"] = public_url
        entry["uploadedAt"] = iso(now)
        save()
    moved: list = []
    for target in unsent:
        moved += send(client, target, targets[target], entry, key, now, save)
    return moved


COMMENT_TERMINAL = ("done", "failed")  # a comment in one of these states is never attempted again
COMMENT_NOT_CONFIRMED = "20 hours have passed since the first try"
COMMENT_NOT_LISTED = "it isn't in the video's comment list yet"
COMMENT_CHECK_TIKTOK = ("it won't be sent again, so check the video in the TikTok app and post and pin the question "
                        "yourself if it isn't there")


class CommentFailed(Exception):
    """One step of the TikTok comment went wrong. `step` is post, pin or readback; the message is plain English."""

    def __init__(self, step: str, message: str):
        super().__init__(message)
        self.step = step
        self.message = message


def post_may_have_landed(err: zernio.ZernioError) -> bool:
    """A failed comment POST that TikTok may still have acted on: no answer, a 5xx, or Zernio still busy with the
    same key (409 idempotency_conflict). Zernio stores only 2xx answers for replay and releases the key on anything
    else, so re-sending after one of these can post a second comment. Any other refusal (4xx, 429) posted nothing."""
    return err.status == 0 or err.status >= 500 or (err.status == 409 and err.code == "idempotency_conflict")


def tiktok_question(rid: str) -> tuple[str | None, str | None]:
    """(the TikTok question of the Short whose TikTok queue record is `rid`, why it couldn't be read), from the clip
    job's ledger. (None, None) is a Short without a question: no ledger, an older clip, or none written.
    The question is copied onto the publish ledger when the Short starts, so a retry posts what the first try would."""
    try:
        data = json.loads(STREAMS.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as error:
        return None, f"the clip ledger couldn't be read ({type(error).__name__})"
    sources = data.get("sources") if isinstance(data, dict) else None
    if not isinstance(sources, dict):
        return None, "the clip ledger has an unexpected shape"
    for entry in sources.values():
        clips = entry.get("clips") if isinstance(entry, dict) else None
        for clip in clips if isinstance(clips, list) else []:
            records = clip.get("records") if isinstance(clip, dict) else None
            record = records.get("tiktok") if isinstance(records, dict) else None
            if not isinstance(record, dict) or str(record.get("id")) != rid:
                continue
            question = clip.get("tiktokQuestion")
            if not isinstance(question, str) or not question.strip():
                return None, None
            question = " ".join(question.split())
            if len(question) > COMMENT_MAX_CHARS or _CONTROL.search(question):
                return None, f"the question is over {COMMENT_MAX_CHARS} characters or has a control character"
            return question, None
    return None, None


def find_comment(client: zernio.Client, account_id: str, video_id: str, matches) -> dict | None:
    """The first top-level comment of a TikTok video that `matches` (a function of the comment), searching up to
    COMMENT_READBACK_PAGES pages of Zernio's list."""
    cursor = None
    for _ in range(COMMENT_READBACK_PAGES):
        page = client.post_comments(account_id, video_id, cursor)
        comments = page.get("comments")
        for item in comments if isinstance(comments, list) else []:
            if isinstance(item, dict) and matches(item):
                return item
        paging = page.get("pagination")
        cursor = paging.get("cursor") if isinstance(paging, dict) and paging.get("hasMore") else None
        if not isinstance(cursor, str) or not cursor:
            break
    return None


def is_ours(item: dict, question: str) -> bool:
    author = item.get("from")
    return isinstance(author, dict) and author.get("isOwner") is True and item.get("message") == question


def comment_pass(client: zernio.Client, st: dict, comment: dict, video_id: str, save) -> None:
    """One pass over the steps of the TikTok comment still to do, in order: post it, pin it, read it back. A step
    already recorded in the ledger (comment id, pinned) is never repeated, so a retry never posts a second comment.
    Raises CommentFailed at the first step that fails; what finished stays in `comment`. `postUncertain` records
    whether the last POST may have posted the comment without our knowing its id (missing: the run died mid-POST)."""
    account, question = st["accountId"], st["question"]
    if not comment.get("commentId"):
        try:
            if comment["attempts"] > 1:  # an earlier try may have posted it and lost the answer: look before posting
                found = find_comment(client, account, video_id, lambda item: is_ours(item, question))
                if found and isinstance(found.get("id"), str) and found["id"]:
                    comment["commentId"] = found["id"]
                    save()
                elif comment.get("postUncertain") is not False:
                    # Not proof nothing was posted: the list is cached up to 10 minutes and the key was released.
                    # A missing comment the creator can type by hand; a duplicate is worse, so never re-send here.
                    raise CommentFailed("post", COMMENT_NOT_LISTED)
            if not comment.get("commentId"):
                try:
                    data = client.post_comment(account, video_id, question, comment["requestId"])
                except zernio.ZernioError as err:
                    comment["postUncertain"] = post_may_have_landed(err)
                    raise
                comment_id = data.get("commentId")
                if not isinstance(comment_id, str) or not comment_id:
                    comment["postUncertain"] = True  # Zernio said yes without an id: the comment is likely up
                    raise CommentFailed("post", "Zernio didn't say which comment it posted")
                comment["commentId"] = comment_id
                save()  # the id is on disk before anything else is asked of Zernio
        except zernio.ZernioError as err:
            raise CommentFailed("post", err.message) from None
    if not comment.get("pinned"):
        try:
            answer = client.pin_comment(account, video_id, comment["commentId"])
        except zernio.ZernioError as err:
            raise CommentFailed("pin", err.message) from None
        if answer.get("pinned") is not True:
            raise CommentFailed("pin", "TikTok didn't confirm the pin")
        comment["pinned"] = True
        save()
    try:
        item = find_comment(client, account, video_id, lambda found: found.get("id") == comment["commentId"])
    except zernio.ZernioError as err:
        raise CommentFailed("readback", err.message) from None
    if item is None:
        raise CommentFailed("readback", "the comment isn't in TikTok's list of comments yet")
    comment["hidden"] = item.get("isHidden") is True  # TikTok can hide a comment we post, and refuse to unhide it


def settle_comment(st: dict, comment: dict, now: datetime, state: str, error: str | None = None) -> None:
    comment["state"] = state
    comment["at"] = iso(now)
    if error:
        comment["error"] = error
    else:
        comment.pop("error", None)
    st["comment"] = comment


def comment_note(comment: dict) -> str | None:
    """What a finished comment says to the people reading the posts channel; None when it was posted, pinned, read
    back and is visible, which needs no word."""
    error = comment.get("error") or "no reason given"
    if not comment.get("commentId"):
        if comment.get("postUncertain") is True:  # a POST may have landed: say so, never claim it wasn't posted
            return f"the TikTok comment may already be on the video but Zernio never confirmed it ({error}); " \
                   + COMMENT_CHECK_TIKTOK
        return f"the TikTok comment wasn't posted: {error}"
    if not comment.get("pinned"):
        return f"the TikTok comment was posted but not pinned: {error}"
    if comment.get("hidden") is None:
        return f"the TikTok comment was posted and pinned, but couldn't be read back to check it: {error}"
    if comment["hidden"]:
        return "TikTok hid the pinned comment (check the account's comment filters in the TikTok app)"
    return None


def comment_step(client: zernio.Client, st: dict, now: datetime, save) -> list[str]:
    """the TikTok question of a Short, posted as a top-level comment, pinned and read back, only once the
    TikTok post is confirmed published (status posted and a TikTok video link: the comments routes take the video id).
    One attempt plus one retry on the next run (COMMENT_ATTEMPTS), recorded in the ledger as `comment` on the TikTok
    target: state (pending, done, failed), attempts, requestId (Zernio's idempotency key for the comment), commentId,
    pinned, hidden, postUncertain and error. A Short without a question has no `question` and never reaches Zernio. The
    video is never touched: a failure here only leaves a note. Returns the notes to say, empty when nothing is worth
    saying. The retry re-sends the POST only after a refusal that posted nothing (postUncertain false), never after
    one that may have posted it (no answer, 5xx, 409 idempotency_conflict, a run killed mid-POST)."""
    comment = st.get("comment") if isinstance(st.get("comment"), dict) else {}
    if not st.get("question") or st.get("status") != "posted" or comment.get("state") in COMMENT_TERMINAL:
        return []
    video_id = zernio.tiktok_video_id(st.get("url"))
    if video_id is None:
        if not st.get("url") and now - (parse_time(st.get("sentAt")) or now) <= GIVE_UP:
            return []  # TikTok's link comes with a later poll; nothing is commented without it
        settle_comment(st, comment, now, "failed", "TikTok gave no video link to comment under")
        save()
        return [note] if (note:= comment_note(comment)) else []
    attempts = comment.get("attempts", 0)
    comment.setdefault("startedAt", iso(now))
    if not comment.get("commentId") and attempts and now - (parse_time(comment["startedAt"]) or now) >= REPLAY_SAFE:
        if comment.get("postUncertain") is not False:
            comment["postUncertain"] = True  # the earlier POST may have landed (or the run died during it)
        settle_comment(st, comment, now, "failed", COMMENT_NOT_CONFIRMED)  # past Zernio's idempotency window
        save()
        return [note] if (note:= comment_note(comment)) else []
    comment["attempts"] = attempts + 1
    comment.setdefault("requestId", str(uuid.uuid4()))
    comment["state"] = "pending"
    st["comment"] = comment
    save()  # the key and the attempt are on disk before Zernio can act on them
    try:
        comment_pass(client, st, comment, video_id, save)
    except CommentFailed as failure:
        comment["error"] = failure.message
        if comment["attempts"] < COMMENT_ATTEMPTS:
            save()
            return []  # the next run retries what is still to do
        if failure.step == "post" and comment.get("postUncertain") is not False:
            comment["postUncertain"] = True  # the last POST may have landed (or the run before died during it)
        settle_comment(st, comment, now, "failed", failure.message)
        save()
        return [note] if (note:= comment_note(comment)) else []
    settle_comment(st, comment, now, "done")
    save()
    return [note] if (note:= comment_note(comment)) else []


def run_comment(client: zernio.Client, st: dict, now: datetime, save) -> list[str]:
    """comment_step, which can never stop the run: a bug in the comment records a failed comment and a note, and the
    other Shorts still post."""
    try:
        return comment_step(client, st, now, save)
    except Exception as exc:  # noqa: BLE001 - the video is posted; a comment bug must not stop the other posts
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{type(exc).__name__} at {Path(frame.filename).name}:{frame.lineno}"
        comment = st.get("comment") if isinstance(st.get("comment"), dict) else {}
        settle_comment(st, comment, now, "failed", f"unexpected error ({where})")
        save()
        return [note] if (note:= comment_note(comment)) else []


def comment_due(entry: dict) -> bool:
    """A Short whose TikTok comment still has steps to do (it has a question and isn't done or failed)."""
    st = entry.get("targets", {}).get("tiktok")
    if not isinstance(st, dict) or not st.get("question") or st.get("status") != "posted":
        return False
    comment = st.get("comment")
    return not (isinstance(comment, dict) and comment.get("state") in COMMENT_TERMINAL)


def advance(client: zernio.Client, rec: dict, entry: dict, may_send: bool, accounts: dict, key: str,
            now: datetime, save, youtube: dict, notes: list[str] | None = None) -> list:
    """Move one Short forward; returns this run's (target, "posted" | "failed" | "retrying") transitions.

    `youtube` is youtube_settings(): on first contact it is copied onto the YouTube Target's ledger entry, so this
    Short's YouTube request always carries the tags and playlist it started with (a Short started before
    has none and is sent as it was). on first contact the TikTok Target also gets the Short's TikTok
    question (tiktok_question), and once TikTok is posted its comment is posted and pinned (run_comment); what that
    has to say goes into `notes`."""
    moved: list = []
    notes = [] if notes is None else notes
    targets = entry.setdefault("targets", {})
    if "startedAt" not in entry:  # first contact, only ever for a due Short
        entry.update(startedAt=iso(now), title=str(rec.get("title") or ""),
                     content=str(rec.get("content") or ""), synced=False)
        for target in record_targets(rec):
            if target in accounts:
                targets[target] = {"status": "new", "accountId": accounts[target]["id"], "at": iso(now)}
                if target == "youtube":
                    targets[target].update(youtube)
                if target == "tiktok":  # frozen now, so a retry comments what the first try would have
                    question, problem = tiktok_question(str(rec.get("id")))
                    if question:
                        targets[target]["question"] = question
                    if problem:
                        settle_comment(targets[target], {}, now, "failed", problem)
                        notes.append(comment_note(targets[target]["comment"]) or problem)
            else:
                targets[target] = {"status": "failed", "error": "not connected", "at": iso(now)}
                moved.append((target, "failed"))
        save()
    for target, st in targets.items():
        if not needs_poll(st, now):
            continue
        if st.get("status") == "pending" and now - (parse_time(st.get("sentAt")) or now) > GIVE_UP:
            moved += settle(target, st, entry, now, "failed", "Zernio didn't finish publishing within 3 days")
        else:
            moved += poll(client, target, st, entry, key, now)
        save()
    unsent = [t for t, st in targets.items() if st.get("status") == "new"]
    if may_send and unsent:
        moved += send_all(client, rec, entry, unsent, key, now, save)
    if isinstance(targets.get("tiktok"), dict):  # only once the post is confirmed published (comment_step)
        notes += run_comment(client, targets["tiktok"], now, save)
    save()  # every settled Target is on disk before the record is updated or anything is printed
    return moved


def names(targets: list[str]) -> str:
    shown = [zernio.TARGET_NAMES[t] for t in TARGETS if t in targets]
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


def title_of(rec: dict, entry: dict) -> str:
    title = " ".join(str(entry.get("title") or rec.get("title") or "").split())
    return f"“{title}”" if title else f"Short {rec.get('id')}"


def report(lines: list[str], title: str, moved: list, entry: dict, notes: list[str] | None = None) -> None:
    """The run's lines for one Short. `notes` (the TikTok comment's problems) join the Posted line when
    TikTok was posted in this run, else they stand as a line of their own."""
    posted = [t for t, status in moved if status == "posted"]
    posted_line = None
    if posted:
        lines.append(f"Posted {title} to {names(posted)}")
        posted_line = len(lines) - 1
    for kind, still in (("failed", ""), ("retrying", " yet, will try again")):
        reasons: dict[str, list[str]] = {}
        for target, status in moved:
            if status == kind:
                reason = str(entry["targets"][target].get("error") or "publishing failed").rstrip(".")
                reasons.setdefault(reason, []).append(target)
        for reason, targets in reasons.items():
            lines.append(f"Couldn't post {title} to {names(targets)}{still}: {reason}")
    for note in notes or []:
        if posted_line is not None and "tiktok" in posted:
            lines[posted_line] += f"; {note}"
        else:
            lines.append(f"On {title}: {note}")


def put_body(rec: dict, entry: dict) -> dict:
    """The queue update's body: postResults, plus posted/postedAt once a Target succeeded.

    Only the publisher's own step changes the status: scheduled (still approved) -> posted. A Short
    the creator moved back to draft or withdrew approval from keeps its status; it only gains results.
    """
    results = {}
    for target in TARGETS:
        st = entry["targets"].get(target)
        if st is None:
            continue
        item = {"status": "pending" if st.get("status") == "new" else st.get("status"), "at": st.get("at")}
        if st.get("url"):
            item["url"] = st["url"]
        if st.get("status") == "failed" and st.get("error"):
            item["error"] = st["error"]
        results[target] = item
    body = {"id": rec["id"], "expectedStatus": rec.get("status"), "postResults": results}
    own_step = rec.get("status") == "posted" or (rec.get("status") == "scheduled" and approved(rec))
    if own_step and any(item["status"] == "posted" for item in results.values()):
        body["status"] = "posted"
        if not rec.get("postedAt"):
            body["postedAt"] = entry.get("postedAt")
    return body


def sync(rec: dict, entry: dict, title: str, lines: list[str], save) -> bool:
    try:
        queue_put(put_body(rec, entry), title)
    except CCConflict:
        lines.append(f"Couldn't save the result for {title} in the review queue: "
                     "the Short changed there while it was posting")
    except PublishFailure as failure:
        lines.append(str(failure))
        return False  # tried again next run
    entry["synced"] = True
    save()
    return True


def refresh_accounts(client: zernio.Client, lines: list[str]) -> dict | None:
    previous = read_status()
    try:
        accounts = client.connected()
    except zernio.ZernioError as err:
        rejected = err.status == 401
        kept = [{"target": a["target"], "handle": a["handle"]} for a in previous.get("accounts") or []
                if isinstance(a, dict) and a.get("target") in TARGETS and isinstance(a.get("handle"), str)]
        write_status(not rejected, err.message, [] if rejected else kept)
        if previous.get("lastError") != err.message:  # report a Zernio problem once, not every run
            hint = " Run the Zernio connect step again." if rejected else ""
            lines.append(f"Couldn't check the Zernio accounts: {err.message}.{hint}")
        return None
    save_accounts(accounts)
    return accounts


def publish(client: zernio.Client, accounts: dict, key: str, lines: list[str]) -> bool:
    youtube = youtube_settings(CONFIG)  # first: a wrong setting stops the run before anything is read or sent
    shorts = queue_get_shorts()
    ledger = load_ledger()
    records = ledger["records"]

    def save() -> None:
        write_json(LEDGER, ledger)

    now = utcnow()
    budget = MAX_SHORTS_PER_RUN
    ok = True
    for rec in sorted(shorts, key=lambda r: parse_time(r.get("scheduledFor")) or FAR_FUTURE):
        rid = rec.get("id")
        if not isinstance(rid, str) or not rid or not record_targets(rec):
            continue
        entry = records.get(rid)
        has_new = entry is not None and any(st.get("status") == "new" for st in entry.get("targets", {}).values())
        may_send = is_due(rec, now, started=entry is not None) and (entry is None or has_new) and budget > 0
        if may_send:
            budget -= 1
        if entry is None:
            if not may_send:
                continue
            entry = records[rid] = {}
        elif not may_send and entry.get("synced") and not comment_due(entry) and not any(
                needs_poll(st, now) for st in entry.get("targets", {}).values()):
            continue
        notes: list[str] = []
        moved = advance(client, rec, entry, may_send, accounts, key, now, save, youtube, notes)
        title = title_of(rec, entry)
        report(lines, title, moved, entry, notes)
        if not entry.get("synced"):
            ok = sync(rec, entry, title, lines, save) and ok
    return ok


def run(key: str | None, lines: list[str]) -> bool:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with run_lock() as acquired:
        if not acquired:
            return True  # another run is still working and reports for itself
        if not key:
            write_status(False, None, [])
            return True
        client = zernio.Client(key)
        accounts = refresh_accounts(client, lines)
        if not accounts:
            return True  # no accounts, or Zernio unreachable: post nothing
        return publish(client, accounts, key, lines)


def main() -> int:
    lines: list[str] = []
    key = None
    try:
        configure()
        key = zernio.read_api_key()
        ok = run(key, lines)
    except PublishFailure as failure:
        lines.append(str(failure))
        ok = False
    except Exception as exc:  # noqa: BLE001 - cron gets one safe line instead of a traceback
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        where = f"{Path(frame.filename).name}:{frame.lineno}"
        lines.append(f"The Shorts publisher failed unexpectedly at {where}: "
                     + zernio.sanitize(f"{type(exc).__name__}: {exc}", key))
        ok = False
    if lines:
        print("\n".join(lines))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
