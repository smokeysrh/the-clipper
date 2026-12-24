#!/usr/bin/env python3
"""Review the Shorts waiting in the queue: list them, look at one, change its title or words, approve or reject it, or
ask for a re-cut. A person (or their agent) approves here; the publisher only ever posts what was approved.

    python3 review.py [--config PATH] list [--status draft|scheduled|posted|rejected|all]
    python3 review.py show ID
    python3 review.py edit ID [--title TEXT] [--content TEXT]
    python3 review.py approve ID [ID ...] [--clip] [--by NAME]
    python3 review.py reject ID [ID ...] [--clip] [--reason TEXT]
    python3 review.py recut ID --piece FROM-TO [--piece FROM-TO ...] [--times source|clip] [--title TEXT]
                            [--hook-seconds N] [--dry-run DIR]

Each Short has one record per platform (YouTube, TikTok) that share one video file; `--clip` applies approve and reject
to every record that plays the same video. A record is `draft` until approved, then `scheduled` (the publisher posts it
at its time), then `posted`; `rejected` ones are never posted. Edit a title or post text before you approve it: what you
approved is what posts, and your title edits teach the copy engine (the gold set).

Exit codes: 0 done, 1 refused or failed (one plain line says why), 2 bad arguments or config.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import shorts_queue  # noqa: E402
import stream_state as state  # noqa: E402

STATUS_CHOICES = ("draft", "scheduled", "posted", "rejected", "all")
DEFAULT_STATUS = "draft"
SHORT_PLATFORM = "shorts"


class ReviewError(Exception):
    """Something the person asked for can't be done; the message is the line printed."""


def shorts(cfg: dict) -> list[dict]:
    try:
        posts = shorts_queue.read_posts(cfg)
    except shorts_queue.QueueError as error:
        raise ReviewError(str(error)) from None
    return [post for post in posts if isinstance(post, dict) and post.get("platform") == SHORT_PLATFORM]


def find(cfg: dict, post_id: str) -> dict:
    for post in shorts(cfg):
        if str(post.get("id")) == str(post_id):
            return post
    raise ReviewError(f"there is no Short {post_id} in the review queue (run `review.py list --status all` to see them)")


def same_clip(cfg: dict, post: dict) -> list[dict]:
    """Every record that plays the same video as `post`, itself included."""
    video = post.get("videoPath")
    return [other for other in shorts(cfg) if video and other.get("videoPath") == video] or [post]


def target_of(post: dict) -> str:
    targets = post.get("shortTargets")
    return "+".join(targets) if isinstance(targets, list) and targets else "?"


def when_text(cfg: dict, post: dict) -> str:
    moment = state.parse_iso(post.get("scheduledFor"))
    return state.local_time_text(moment, cfg) if moment else "no time"


def list_command(cfg: dict, args: argparse.Namespace, out=print) -> int:
    posts = [post for post in shorts(cfg) if args.status == "all" or post.get("status") == args.status]
    if not posts:
        out(f"No Shorts with status {args.status}." if args.status != "all" else "The review queue has no Shorts.")
        return 0
    for post in sorted(posts, key=lambda p: (str(p.get("scheduledFor") or ""), str(p.get("id")))):
        out(f"{post.get('id')}  {post.get('status')}  {target_of(post)}  {when_text(cfg, post)}  {post.get('title')}")
    return 0


def show_command(cfg: dict, args: argparse.Namespace, out=print) -> int:
    post = find(cfg, args.id)
    siblings = [str(other.get("id")) for other in same_clip(cfg, post) if str(other.get("id")) != str(post.get("id"))]
    out(f"Short {post.get('id')}: {post.get('status')}"
        + (f", approved by {post.get('approvedBy')}" if post.get("approvedBy") else ""))
    out(f"Title: {post.get('title')}")
    out(f"For: {target_of(post)}, posts at {when_text(cfg, post)}")
    out(f"Video: {post.get('videoPath')}")
    out(f"From: {post.get('sourceUrl')}")
    if siblings:
        out(f"Same video, other records: {', '.join(siblings)} (approve them together with --clip)")
    out(f"Post text:\n{post.get('content')}")
    out(f"Notes: {post.get('notes')}")
    return 0


def change(cfg: dict, post: dict, changes: dict) -> None:
    body = {"id": post["id"], "expectedStatus": post.get("status"), **changes}
    try:
        shorts_queue.update_post(cfg, body)
    except shorts_queue.QueueError as error:
        raise ReviewError(f"Short {post['id']} was not changed: {error}") from None


def targets_of_command(cfg: dict, args: argparse.Namespace) -> list[dict]:
    posts = [find(cfg, post_id) for post_id in args.id]
    if getattr(args, "clip", False):
        by_id = {str(p["id"]): p for post in posts for p in same_clip(cfg, post)}
        posts = list(by_id.values())
    return posts


def edit_command(cfg: dict, args: argparse.Namespace, out=print) -> int:
    post = find(cfg, args.id)
    if post.get("status") != "draft":
        raise ReviewError(f"Short {post['id']} is {post.get('status')}; only a draft can be edited")
    changes = {key: value.strip() for key, value in (("title", args.title), ("content", args.content)) if value is not None}
    if not changes or any(not value for value in changes.values()):
        raise ReviewError("give --title and/or --content, with some text")
    change(cfg, post, changes)
    out(f"Short {post['id']} changed ({', '.join(changes)}).")
    if "title" in changes:
        out("The hook card burned into the video still shows the old title; `recut` with --title draws it again.")
    return 0


def approve_command(cfg: dict, args: argparse.Namespace, out=print) -> int:
    by = (args.by or "").strip() or getpass.getuser()
    posts = targets_of_command(cfg, args)
    for post in posts:  # every record is checked before any is changed: a refusal leaves all of them as they were
        if post.get("status") != "draft":
            raise ReviewError(f"Short {post['id']} is {post.get('status')}, not a draft, so it can't be approved")
    for post in posts:
        change(cfg, post, {"status": "scheduled", "approvedBy": by, "approvedAt": state.iso(state.now())})
        out(f"Approved Short {post['id']} ({target_of(post)}): it posts at {when_text(cfg, post)}.")
    return 0


def reject_command(cfg: dict, args: argparse.Namespace, out=print) -> int:
    posts = targets_of_command(cfg, args)
    for post in posts:  # every record is checked before any is changed
        if post.get("status") not in ("draft", "scheduled"):
            raise ReviewError(f"Short {post['id']} is {post.get('status')}, so it can't be rejected")
    for post in posts:
        change(cfg, post, {"status": "rejected", "rejectedReason": (args.reason or "").strip() or None})
        out(f"Rejected Short {post['id']} ({target_of(post)}): it will not be posted.")
    return 0


def clip_key(cfg: dict, post: dict) -> str:
    """The ledger key of the clip a record belongs to."""
    for entry in state.read_ledger(cfg)["sources"].values():
        for clip in entry.get("clips") or []:
            if str(post.get("id")) in state.record_ids(clip):
                return clip["key"]
    raise ReviewError(f"Short {post.get('id')} isn't in the clip ledger, so it can't be re-cut")


def recut_command(cfg: dict, args: argparse.Namespace, config_path: str, out=print) -> int:
    import recut  # noqa: PLC0415  (loads the whole clip pipeline; only a re-cut needs it)
    argv = ["--clip", clip_key(cfg, find(cfg, args.id)), "--config", config_path, "--times", args.times]
    for piece in args.piece:
        argv += ["--piece", piece]
    if args.title:
        argv += ["--title", args.title]
    if args.hook_seconds is not None:
        argv += ["--hook-seconds", str(args.hook_seconds)]
    if args.dry_run:
        argv += ["--dry-run", args.dry_run]
    return recut.main(argv)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review the Shorts waiting in the queue.")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG), help="config file (default: config.json next to this script)")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="list Shorts (default: the drafts waiting for you)")
    listing.add_argument("--status", choices=STATUS_CHOICES, default=DEFAULT_STATUS)
    commands.add_parser("show", help="show one Short in full").add_argument("id")
    edit = commands.add_parser("edit", help="change a draft's title or post text")
    edit.add_argument("id")
    edit.add_argument("--title")
    edit.add_argument("--content")
    approve = commands.add_parser("approve", help="approve drafts: the publisher posts them at their time")
    approve.add_argument("id", nargs="+")
    approve.add_argument("--clip", action="store_true", help="also approve every record that plays the same video")
    approve.add_argument("--by", help="who approves (default: your user name)")
    reject = commands.add_parser("reject", help="never post these")
    reject.add_argument("id", nargs="+")
    reject.add_argument("--clip", action="store_true", help="also reject every record that plays the same video")
    reject.add_argument("--reason")
    cut = commands.add_parser("recut", help="cut the Short again from pieces of the recording you choose")
    cut.add_argument("id")
    cut.add_argument("--piece", action="append", default=[], metavar="FROM-TO", required=True)
    cut.add_argument("--times", choices=("source", "clip"), default="source")
    cut.add_argument("--title")
    cut.add_argument("--hook-seconds", type=float)
    cut.add_argument("--dry-run", metavar="DIR")
    return parser


def main(argv: list[str] | None = None, out=print) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = state.load_config(args.config)
    except state.ConfigError as error:
        out(f"Review can't start: {error}.")
        return 2
    try:
        if args.command == "list":
            return list_command(cfg, args, out)
        if args.command == "show":
            return show_command(cfg, args, out)
        if args.command == "edit":
            return edit_command(cfg, args, out)
        if args.command == "approve":
            return approve_command(cfg, args, out)
        if args.command == "reject":
            return reject_command(cfg, args, out)
        return recut_command(cfg, args, str(Path(args.config).resolve()), out)
    except ReviewError as error:
        out(str(error))
        return 1
    except state.LedgerError as error:
        out(f"Review can't read the clip ledger: {error}.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
