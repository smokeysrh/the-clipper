#!/usr/bin/env python3
"""Re-cut a Short that is already in the queue, from the creator's notes.

A queued draft is re-rendered from the pieces of the recording the creator names (jump cuts join them), through the
same engine render and the same brand step as every other Short, and replaces the draft in place: same review queue
record, same slot, new video, and a new title only when one is given. Nothing is chosen by a model: the pieces are the
creator's. A Short queued with a record per Target (YouTube and TikTok, one video file) is re-cut on all of its records
together: each gets the same new video, source link and new title, and keeps its own words and slot. One record that
can't be re-cut stops the whole re-cut, and a re-cut that reached only some of them is put back on those.

    recut.py --clip KEY --piece FROM-TO [--piece FROM-TO ...] [--times source|clip] [--title TEXT]
             [--hook-seconds N] [--dry-run DIR] [--config PATH]
    recut.py --clip KEY --undo [--config PATH]

Times are seconds ("63.5"), minutes ("1:03.5") or hours ("1:03:05.5"). `--times source` (default) reads them on the
recording's own clock. `--times clip` reads them on the queued Short's own clock (what the creator sees when they
watch it); the Short's ledger record must hold its timeline, which every Short cut by this version does. `end` as a
piece's close means the end of the Short. With `--dry-run DIR` the result is rendered into DIR and nothing else is
touched: not the ledger, not the queue, not the media root.

The ledger keeps what was replaced (`recuts`), a backup of the old record and queue post goes to
<dataDir>/recut/, and the old video stays where it was. A re-cut that fails after the ledger was changed puts the old
record back before it exits; `--undo` puts a finished re-cut back the same way. Only a draft can be re-cut: one that is
scheduled or posted is the creator's to decide. Each re-cut gets the next file name with nothing on disk under it, so
a re-cut after `--undo` (whose video is kept) or after a failed one never collides with or brands an older file.

When the review queue's answer to the PUT is lost, the post is read back: it plays the re-cut (done), or it plays the
old video (the ledger is put back; the new file is kept, since the draft could still have shown it), or it can't be read
(the ledger keeps the re-cut). A draft still playing the video the last re-cut replaced while the ledger holds the
re-cut (that last case, or a kill between the ledger write and the PUT) is repaired by `--undo`, which then puts back
the ledger only.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import clip_fx  # noqa: E402  (sibling modules; import after the bytecode switch)
import clip_job  # noqa: E402
import shorts_queue  # noqa: E402
import stream_state as state  # noqa: E402
from clip_job import JobError  # noqa: E402

MAX_PIECES = 6  # the fork's jump_cuts.MAX_RECUT_PIECES: one Short, a few jumps
RECUT_DIR = "recut"  # under the pipeline's data folder: the backup of what a re-cut replaced
WORD_TOKEN = re.compile(r"[^a-z0-9']+")
CARRIED_PICK_MAX_GAP_MS = 1500  # a sound or emoji pick moves with the word it sat on; one this far from any word is dropped
TIME_PART = re.compile(r"^\d+(?:\.\d+)?$")
HTTP_CLIENT_ERRORS = (400, 500)  # an answer in this range is a definite refusal: the PUT was not applied


# ---------------------------------------------------------------------------
# The creator's notes -> pieces of the recording
# ---------------------------------------------------------------------------

def parse_time(text: str) -> int:
    """Milliseconds from "63.5", "1:03.5" or "1:03:05.5"."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(TIME_PART.match(part) for part in parts):
        raise JobError(f"{text!r} is not a time (use seconds, minutes:seconds or hours:minutes:seconds)")
    seconds = 0.0
    for part in parts:
        seconds = seconds * 60 + float(part)
    return round(seconds * 1000)


def parse_piece(text: str) -> tuple[int, int | None]:
    """One `--piece FROM-TO`; TO may be `end` (the end of the Short, for `--times clip`)."""
    pieces = text.split("-")
    if len(pieces) != 2 or not pieces[0].strip() or not pieces[1].strip():
        raise JobError(f"{text!r} is not a piece (write FROM-TO, for example 3785.5-3790)")
    start = parse_time(pieces[0])
    end = None if pieces[1].strip().lower() == "end" else parse_time(pieces[1])
    if end is not None and end <= start:
        raise JobError(f"the piece {text!r} ends before it starts")
    return start, end


def clip_to_source(timeline: dict, clip_ms: int, side: str) -> int:
    """The recording's time (ms) for a time on a queued Short's own clock, from the timeline the engine reported
    (`windowStartMs`, `keepsMs` relative to the window, `speed`). It is the inverse of short_clock. At a join
    `side="start"` maps to the beginning of the stretch that follows and `side="end"` to the end of the one before."""
    played = clip_ms * float(timeline["speed"])
    gone = 0
    last_end = timeline["windowStartMs"]
    for begin, end in timeline["keepsMs"]:
        length = end - begin
        inside = played < gone + length if side == "start" else played <= gone + length
        if inside:
            return round(timeline["windowStartMs"] + begin + (played - gone))
        gone += length
        last_end = timeline["windowStartMs"] + end
    return round(last_end)


def resolve_pieces(clip: dict, texts: list[str], times: str) -> list[tuple[int, int]]:
    """The pieces in the recording's own milliseconds, in the order given (which must be the order they play)."""
    if not texts:
        raise JobError("give at least one --piece FROM-TO")
    if len(texts) > MAX_PIECES:
        raise JobError(f"{len(texts)} pieces is too many for one Short (the limit is {MAX_PIECES})")
    timeline = clip.get("timeline")
    if times == "clip":
        valid = (isinstance(timeline, dict) and isinstance(timeline.get("keepsMs"), list) and timeline["keepsMs"]
                 and isinstance(timeline.get("windowStartMs"), (int, float)) and isinstance(timeline.get("speed"), (int, float)))
        if not valid:
            raise JobError(f"{clip['key']} was cut before the ledger kept its timeline, so times on the Short can't be "
                           "turned into times on the recording; give --times source")
    pieces = []
    for text in texts:
        start, end = parse_piece(text)
        if times == "clip" and isinstance(timeline, dict):
            end = clip["durationMs"] if end is None else end
            pieces.append((clip_to_source(timeline, start, "start"), clip_to_source(timeline, end, "end")))
        else:
            if end is None:
                raise JobError(f"`end` only means something with --times clip ({text!r})")
            pieces.append((start, end))
    for (_a, previous_end), (next_start, _b) in zip(pieces, pieces[1:]):
        if next_start < previous_end:
            raise JobError("the pieces must be in the order they happen in the recording and may not overlap")
    return pieces


# ---------------------------------------------------------------------------
# Sound and emoji picks follow their word
# ---------------------------------------------------------------------------

def normal_word(word: str) -> str:
    return WORD_TOKEN.sub("", word.lower())


def remap_ms(old_words: list[dict], new_words: list[dict], old_ms: int) -> int | None:
    """Where a time on the old Short lands on the new one: the word it sat on is found again in the new Short's words
    (the two word lists are aligned in order), and the time keeps its place inside that word. None when the word was
    cut out of the new Short or no word is near the time."""
    if not old_words or not new_words:
        return None
    index = None
    for position, word in enumerate(old_words):
        if word["startMs"] <= old_ms:
            index = position
    if index is None:
        index = 0
    if old_ms - old_words[index]["endMs"] > CARRIED_PICK_MAX_GAP_MS:
        return None
    matcher = difflib.SequenceMatcher(None, [normal_word(w["word"]) for w in old_words],
                                      [normal_word(w["word"]) for w in new_words], autojunk=False)
    for block in matcher.get_matching_blocks():
        if block.a <= index < block.a + block.size:
            old = old_words[index]
            new = new_words[block.b + index - block.a]
            return new["startMs"] + min(max(0, old_ms - old["startMs"]), new["endMs"] - new["startMs"])
    return None


def carried_picks(old_plan: dict | None, old_words: list[dict], new_words: list[dict]) -> tuple[dict, int]:
    """The old Short's sound effects and emoji as the `picks` clip_fx.build_plan reads, each moved to where its word
    is in the new Short, and how many could not be moved (their word is not in the new Short)."""
    picks: dict = {"effects": [], "emoji": []}
    if isinstance(old_plan, dict) and old_plan.get("coverMode"):
        picks["cover_mode"] = old_plan["coverMode"]
    lost = 0
    for kind, name_key, pick_key, label in (("effects", "name", "effect", "effects"), ("emoji", "emoji", "emoji", "emoji")):
        for item in (old_plan or {}).get(kind) or []:
            moved = remap_ms(old_words, new_words, int(item["atMs"]))
            if moved is None:
                lost += 1
            else:
                picks[label].append({"time": moved / 1000, pick_key: item[name_key]})
    return picks, lost


# ---------------------------------------------------------------------------
# The queue and the ledger
# ---------------------------------------------------------------------------

def find_clip(cfg: dict, key: str) -> tuple[str, dict, dict]:
    """(source id, its ledger entry, the clip record) for a clip key; the key must name exactly one clip."""
    ledger = state.read_ledger(cfg)
    hits = [(sid, entry, clip) for sid, entry in ledger["sources"].items() for clip in entry.get("clips") or []
            if clip.get("key") == key]
    if not hits:
        raise JobError(f"no short with the key {key} is in the ledger")
    if len(hits) > 1:
        raise JobError(f"the key {key} names {len(hits)} shorts")
    return hits[0]


def queue_record(cfg: dict, record_id: str) -> dict:
    for post in clip_job.queue_get(cfg):
        if isinstance(post, dict) and str(post.get("id")) == str(record_id):
            return post
    raise JobError(f"the review queue has no post {record_id} any more")


def clip_records(clip: dict) -> list[tuple[str | None, str]]:
    """(Target, record id) for every queue record of a clip, in COPY_TARGETS order. a clip queued since then
    has one record per Target (`records`) and a re-cut keeps them in step (the same video, title and slot on each, every
    record or none); a clip queued before it has one record for every Target (`recordId`, Target None), re-cut as before."""
    by_target = state.records_by_target(clip)
    if by_target:
        return [(target, str(record["id"])) for target, record in by_target.items()]
    return [(None, str(clip["recordId"]))] if clip.get("recordId") else []


def record_names(clip: dict) -> str:
    """The clip's record ids as a report line names them: "1230", or "1230 and 1231"."""
    return " and ".join(record_id for _target, record_id in clip_records(clip))


class QueueRefused(JobError):
    """the review queue answered the PUT and did not apply it (an HTTP 4xx): the draft is as it was."""


class RenderKept(JobError):
    """A re-cut stopped after its PUT was sent but not answered, so the new video stays on disk: the draft may show it.
    The reason names the file."""


class OutcomeUnknown(RenderKept):
    """The PUT's answer was lost and the review queue couldn't be read back. The ledger keeps the re-cut (it is the
    state the queue most likely shows); `--undo` puts the ledger back if the draft still plays the old video."""


def queue_put(cfg: dict, body: dict) -> None:
    """Raises QueueRefused for a definite refusal (an HTTP 4xx, or the local queue's own refusal). Anything else (no
    answer, a timeout, a 5xx, a broken reply) leaves it open whether the queue applied the change, and raises a plain
    JobError."""
    try:
        shorts_queue.update_post(cfg, body)
    except shorts_queue.QueueError as error:
        if error.refused:
            raise QueueRefused(f"the review queue refused the re-cut ({error})") from None
        raise JobError(str(error)) from None


def check_target(entry: dict, clip: dict, dry_run: bool) -> None:
    source = entry.get("source") or ""
    if state.is_url(source) or not Path(source).is_file():
        raise JobError(f"the recording {Path(source).name or source} is not on this machine, so the Short can't be re-cut")
    if clip.get("held"):
        raise JobError(f"{clip['key']} is held ({clip['held'].get('what')}); it was never queued")
    if not dry_run and not clip_records(clip):
        raise JobError(f"{clip['key']} has no queued draft to replace")


def draft_guard(post: dict) -> dict:
    """The PUT's guard for a draft read back as `post`: the status always, and the post's `updatedAt` only when it has
    one. the review queue takes `expectedUpdatedAt` as a string or not at all (a JSON null is a 400), and posts it
    never stamped (most drafts) have none, so the status check is then the only guard."""
    guard = {"expectedStatus": "draft"}
    if isinstance(post.get("updatedAt"), str):
        guard["expectedUpdatedAt"] = post["updatedAt"]
    return guard


def draft_problems(post: dict) -> list[str]:
    problems = []
    if post.get("platform") != "shorts":
        problems.append("it is not a Short")
    if post.get("status") != "draft":
        problems.append(f"it is {post.get('status')}, not a draft")
    return problems


def replaced_video(clip: dict) -> str | None:
    """The video the clip's last re-cut replaced (None when it was never re-cut)."""
    history = clip.get("recuts") or []
    return (history[-1].get("from") or {}).get("videoPath") if history and isinstance(history[-1], dict) else None


def check_drafts(cfg: dict, clip: dict, dry_run: bool) -> dict[str, dict] | None:
    """The queue's post for each of this Short's records, by record id (None when it has none); each must be a draft
    showing the file the ledger says (a re-cut replaces a draft, never a scheduled or posted Short, and never a post it
    can't prove is this one). the records of a clip are re-cut together or not at all, so one record that
    can't be re-cut stops the whole re-cut."""
    records = clip_records(clip)
    if not records:
        return None
    posts, refusals = {}, []
    for _target, record_id in records:
        post = queue_record(cfg, record_id)
        posts[record_id] = post
        problems = draft_problems(post)
        if post.get("videoPath") != clip.get("videoPath"):
            if post.get("videoPath") and post.get("videoPath") == replaced_video(clip):
                # a re-cut that stopped between its ledger write and the queue (a kill, a lost answer): the way back is --undo
                problems.append(f"it still plays {Path(post['videoPath']).name}, the video its last re-cut replaced, so "
                                "that re-cut never reached the queue; run --undo first")
            else:
                problems.append("its video is not the file the ledger holds")
        if problems:
            refusals.append(f"post {record_id} can't be re-cut: " + "; ".join(problems))
    if refusals and not dry_run:
        together = " (a re-cut changes every record of the clip together)" if len(records) > 1 else ""
        raise JobError("; ".join(refusals) + together)
    return posts


# ---------------------------------------------------------------------------
# The job
# ---------------------------------------------------------------------------

def whisper_words(cfg: dict, sid: str, video: Path, tag: str) -> list[dict]:
    settings = clip_job.fx_settings(cfg)
    try:
        return clip_fx.transcribe_words(clip_job.ENGINE_BIN / "ffmpeg", clip_job.WHISPER_PYTHON, clip_job.WHISPER_WORKER, video,
                                        state.work_dir(cfg, sid) / f"{clip_job.FX_DIR}-{tag}", state.child_env(),
                                        clip_job.whisper_env(), str(settings.get("whisperModel") or clip_job.DEFAULT_WHISPER_MODEL),
                                        clip_job.SPEECH_CHECK_TIMEOUT_SECONDS)
    except clip_fx.FxError as error:
        raise JobError(f"listening to {video.name} failed: {error.reason}") from None


def render_pieces(cfg: dict, sid: str, entry: dict, pieces: list[tuple[int, int]], hook_seconds: float | None = None) -> dict:
    """One finished the engine render of the pieces (the engine's own Short: captions, pacing, shot styles, shot
    direction). `hook_seconds` is the hook the finished Short will carry: the engine keeps exactly that
    much of the opening below the card."""
    video = Path(entry["source"])
    duration = clip_job.probe(video)["duration"]
    if duration <= 0:
        raise JobError("the recording has no readable duration")
    if duration > clip_job.MAX_SOURCE_SECONDS:
        raise JobError("the recording is longer than the engine takes in one piece, so it would have to be split first")
    if pieces[-1][1] > duration * 1000:
        raise JobError(f"a piece reaches {clip_job.stamp(pieces[-1][1])}, past the end of the recording")
    claude = clip_job.write_claude_wrapper(cfg, sid)
    output = clip_job.run_bridge(cfg, sid, 0, video, claude, 1, recut={"pieces_ms": [list(piece) for piece in pieces]},
                                 card_safe_seconds=clip_job.card_safe_for_hook(hook_seconds))
    found = clip_job.collect_clips(output, 0, 0.0)
    if len(found) != 1:
        raise JobError(f"The engine returned {len(found)} clips for a re-cut (expected one)")
    info = clip_job.probe(found[0]["path"])
    if (info["codec"] != "h264" or (info["width"], info["height"]) != clip_job.CLIP_SIZE
            or not clip_job.RECUT_MIN_SECONDS <= info["duration"] <= clip_job.MAX_CLIP_SECONDS):
        raise JobError(f"the re-cut came out as {info['width']}x{info['height']} {info['codec']} of {info['duration']:.1f} s; "
                       f"a Short is 1080x1920 H.264 between {clip_job.RECUT_MIN_SECONDS:g} and {clip_job.MAX_CLIP_SECONDS:g} s")
    return {**found[0], "durationMs": round(info["duration"] * 1000)}


def new_copy(cfg: dict, title: str) -> dict:
    """The creator's own title through the same checks as a written one (card fit, hard or flagged words, humanizer):
    checked with a caption built the old way from it and a fixed valid hashtag set from the library, so a title fails only for its own words, whatever the draft's description says (since the description is its own line, without the hashtags the probe used to take from it, and
    every title failed). A failing title stops the re-cut. The description is not part of the copy a re-cut changes: it
    is edited in the review queue, so the Short keeps it (recut_fields, finish)."""
    library = clip_job.load_hashtag_library(cfg["hashtagLibraryPath"])
    probe_type = next(iter(library["types"]))
    caption = clip_job.build_caption(title, " ".join(clip_job.hashtag_set(library, probe_type, False)))
    fit = clip_job.title_fit_problems([title])[0]
    checked = clip_job.check_copy(title, caption, fit, clip_job.hard_words_of(cfg),
                                  clip_job.flagged_words_of(cfg),
                                  {"library": library, "clipType": probe_type, "alsoBusiness": False})
    if checked["problems"]:
        raise JobError("the new title doesn't pass the copy checks: " + "; ".join(checked["problems"]))
    return {"title": title, "onVideoTitle": title, "slopScore": checked["score"]}


def live_description(post: dict | None) -> str | None:
    """The description the draft carries in the review queue now, or None when there is no readable one."""
    content = (post or {}).get("content")
    return content if isinstance(content, str) and content.strip() else None


def check_live_title(clip: dict, posts: dict[str, dict] | None, title: str | None) -> None:
    """A re-cut without --title draws the ledger's title on the hook card. When a draft's title was changed in
    the review queue since, that card would contradict the post, so the re-cut
    stops before any render and says how to carry the new title over."""
    if title:
        return
    for post in (posts or {}).values():
        live = post.get("title")
        if isinstance(live, str) and live.strip() and live != (clip.get("onVideoTitle") or clip.get("title")):
            raise JobError(f"the draft's title was changed in the review queue to \"{live}\"; re-cut with --title \"{live}\" "
                           "so the hook card shows it")


def recut_fields(cfg: dict, sid: str, old: dict, made: dict, target: Path, pieces: list[tuple[int, int]],
                 title: str | None, hook_seconds: float | None, log: list[str], posts: dict[str, dict] | None = None) -> dict:
    """The ledger fields the re-cut replaces. The old record's identity (key, score, record ids, slot, rank, rubric
    scores) is not among them. The description is the draft's own (`posts`, read from the review queue): the ledger
    takes it over so the two agree, and the re-cut never sends one. each record's post text goes to its
    Target's ledger field (clip_job.CONTENT_FIELDS); a record from before holds `content`, as before."""
    fields: dict = {
        "videoPath": str(target), "startMs": made["startMs"], "endMs": made["endMs"], "durationMs": made["durationMs"],
        "transcript": made["transcript"], "timedTranscript": made["timedTranscript"], "timedClock": made["timedClock"],
        "skipsMs": made["skipsMs"], "joinSeconds": made["joinSeconds"], "timeline": made["timeline"],
        "footageShots": made["footageShots"], "opening": None,
        "punchlineSeconds": None if made.get("punchlineMs") is None else round(made["punchlineMs"] / 1000, 2),
        "punchlineText": None, "brand": {"state": "pending"},
    }
    for record_target, record_id in clip_records(old):
        description = live_description((posts or {}).get(record_id))
        if description is not None:
            fields[clip_job.CONTENT_FIELDS.get(record_target, "content")] = description
    if title and title != old.get("title"):
        fields.update(new_copy(cfg, title))
        fields["runnersUp"] = [t for t in dict.fromkeys([old["title"], *(old.get("runnersUp") or [])]) if t != title][:clip_job.RUNNERS_UP]
    candidate = {**old, **fields}
    fields["hookSeconds"] = round(clip_job.clamp_hook_seconds(hook_seconds if hook_seconds is not None else old.get("hookSeconds"),
                                                              made["durationMs"] / 1000, clip_job.MAX_CARD_SAFE_SECONDS), 2)
    candidate["hookSeconds"] = fields["hookSeconds"]
    notes = []
    assets, _problems = clip_job.fx_assets(cfg)
    if assets is not None:
        hard = clip_job.hard_words_of(cfg)
        flagged = clip_job.flagged_words_of(cfg)
        covers = clip_job.clip_covers(cfg, sid, candidate, hard, flagged)
        unplaced = covers["expectedFlagged"] - covers["foundFlagged"]
        if unplaced > 0:
            raise JobError(f"{unplaced} flagged word(s) in the re-cut could not be placed in its audio, so they could not be covered")
        picks, lost = ({}, 0)
        old_plan = old.get("fx")
        if old_plan and (old_plan.get("effects") or old_plan.get("emoji")):
            picks, lost = carried_picks(old_plan, whisper_words(cfg, sid, Path(old["videoPath"]), "old"),
                                        whisper_words(cfg, sid, Path(target), "new"))
        plan, dropped = clip_fx.build_plan(covers["covers"], picks, assets, made["durationMs"] / 1000, fields["hookSeconds"])
        log += [f"dropped {line}" for line in dropped]
        if lost:
            notes.append(f"{lost} sound or emoji pick(s) were not carried over (their words are not in the re-cut)")
        if covers["found"] < covers["expected"]:
            notes.append(f"check the audio: {covers['expected'] - covers['found']} hard word(s) in the transcript could not be placed in the clip's audio")
        if not clip_fx.plan_is_empty(plan):
            fields["fx"] = plan
    base_note = old.get("copyNote")
    fields["copyNote"] = "; ".join([*([base_note] if base_note else []), "re-cut from the creator's notes", *notes])
    return fields


def describe(clip: dict, made: dict, pieces: list[tuple[int, int]]) -> str:
    spans = " + ".join(f"{clip_job.stamp(a)}-{clip_job.stamp(b)}" for a, b in pieces)
    return f"{clip['key']}: {spans} of the recording, {made['durationMs'] / 1000:.1f} s"


def made_files(target: Path) -> tuple[Path, Path, Path]:
    """Every file a re-cut makes under one name: the video, the brand step's base copy and its partial overlay."""
    return (target, target.with_name(f"{target.stem}{clip_job.BASE_SUFFIX}"),
            target.with_name(f"{target.stem}{clip_job.PARTIAL_SUFFIX}"))


def free_target(folder: Path, key: str, first: int) -> tuple[int, Path]:
    """The first re-cut number from `first` on with none of its files on disk. A re-cut never overwrites, never brands
    a base file it did not make (the brand step brands an existing base file instead of the new render) and never
    collides with a re-cut's video kept after --undo."""
    number = first
    while any(path.exists() for path in made_files(folder / f"{key}.recut{number}.mp4")):
        number += 1
    return number, folder / f"{key}.recut{number}.mp4"


def recut(cfg: dict, key: str, pieces_texts: list[str], times: str = "source", title: str | None = None,
          hook_seconds: float | None = None, dry_run: Path | None = None, out=print) -> str:
    """The whole re-cut, under the job lock. Returns the one line to report. Raises JobError with the plain reason;
    nothing is changed unless the render, the checks and the brand step all passed. RenderKept (and OutcomeUnknown)
    mean the PUT went out and its answer was lost: the new video is then kept, because the draft may show it."""
    clip_job.configure(cfg)
    clip_job.configure_theme(cfg)
    clip_job.require_brand_look()
    clip_job.require_caption_masking()
    clip_job.require_picker()
    clip_job.require_shot_styles()
    clip_job.require_shot_direction()
    clip_job.require_jump_cuts()
    clip_job.require_speech_activity()
    with state.flock(state.job_lock_path(cfg), blocking=False) as acquired:
        if not acquired:
            raise JobError("Another clip job is running; nothing was started.")
        sid, entry, old = find_clip(cfg, key)
        check_target(entry, old, dry_run is not None)
        posts = check_drafts(cfg, old, dry_run is not None)
        check_live_title(old, posts, title)
        pieces = resolve_pieces(old, pieces_texts, times)
        if posts is None and dry_run is None:
            raise JobError(f"{key} has no queued draft to replace")
        folder = dry_run if dry_run is not None else Path(cfg["mediaRoot"]) / sid
        number, target = free_target(folder, key, len(old.get("recuts") or []) + 1)  # chosen before the render is spent
        work = state.work_dir(cfg, sid)
        state.remove_work(cfg, sid)
        work.mkdir(parents=True, exist_ok=True)
        try:
            made = render_pieces(cfg, sid, entry, pieces, hook_seconds if hook_seconds is not None else old.get("hookSeconds"))
            folder.mkdir(parents=True, exist_ok=True)
            if any(path.exists() for path in made_files(target)):
                raise JobError(f"{target.name} already exists; it is not overwritten")
            shutil.move(str(made["path"]), str(target))
            try:
                return finish(cfg, sid, entry, old, posts, made, target, pieces, title, hook_seconds, number, dry_run, out)
            except RenderKept:
                raise
            except BaseException:
                for path in made_files(target):
                    path.unlink(missing_ok=True)
                raise
        finally:
            state.remove_work(cfg, sid)


def put_landed(cfg: dict, record_id: str, target: Path) -> bool | None:
    """Whether the post now plays the re-cut, read back from the review queue; None when it can't be read."""
    try:
        post = queue_record(cfg, record_id)
    except JobError:
        return None
    return post.get("videoPath") == str(target)


def done_line(old: dict, made: dict, pieces: list[tuple[int, int]], title: str | None) -> str:
    many = len(clip_records(old)) > 1  # a draft per Target, re-cut together
    drafts = "Both drafts in the review queue now play" if many else "The draft in the review queue now plays"
    return (f"Re-cut {record_names(old)}: {describe(old, made, pieces)}. {drafts} the new video"
            + (f" and {'are' if many else 'is'} titled \"{title}\"" if title and title != old.get("title") else "")
            + f". The old video stays at {old['videoPath']}.")


def finish(cfg: dict, sid: str, entry: dict, old: dict, posts: dict[str, dict] | None, made: dict, target: Path,
           pieces: list[tuple[int, int]], title: str | None, hook_seconds: float | None, number: int,
           dry_run: Path | None, out) -> str:
    log: list[str] = []
    fields = recut_fields(cfg, sid, old, made, target, pieces, title, hook_seconds, log, posts)
    new = {key: value for key, value in {**old, **fields}.items() if key != "fx" or "fx" in fields}
    scratch = state.work_dir(cfg, sid) / "brand"
    scratch.mkdir(parents=True, exist_ok=True)
    mark = clip_job.run_brand_helper({"op": "watermark", "out": str(scratch / "watermark.png")})
    assets, _problems = clip_job.fx_assets(cfg)
    levels = clip_fx.pack_loudness(clip_job.ENGINE_BIN / "ffmpeg", assets, state.child_env()) if assets is not None else {}
    if dry_run is not None:
        clip_job.brand_clip(cfg, sid, new, scratch, mark, assets, levels, commit=False)
        line = f"Dry run, nothing was changed. {describe(old, made, pieces)} -> {target}"
        out(line)
        return line
    if not posts:
        raise JobError(f"{old['key']} has no queued draft to replace")
    records = clip_records(old)
    backup = state.data_dir(cfg) / RECUT_DIR / f"{old['key']}.{state.now().strftime('%Y%m%dT%H%M%SZ')}.previous.json"
    backup.parent.mkdir(parents=True, exist_ok=True)
    # every record's post (`posts`, by record id); a clip from before it keeps its one post as `post`
    saved_posts = {"posts": posts} if state.records_by_target(old) else {"post": posts[records[0][1]]}
    state.write_json_atomic(backup, {"clip": old, **saved_posts})
    history = {"n": number, "at": state.iso(state.now()), "pieces": [list(piece) for piece in pieces],
               "from": {key: old.get(key) for key in ("videoPath", "startMs", "endMs", "durationMs", "title", "hookSeconds")},
               "backup": str(backup)}
    fields["recuts"] = [*(old.get("recuts") or []), history]
    snapshot = copy.deepcopy(old)

    def restore() -> None:
        with state.ledger_update(cfg) as ledger:
            for saved in ledger["sources"][sid]["clips"]:
                if saved["key"] == old["key"]:
                    saved.clear()
                    saved.update(snapshot)

    with state.ledger_update(cfg) as ledger:
        for saved in ledger["sources"][sid]["clips"]:
            if saved["key"] == old["key"]:
                saved.update(fields)
                if "fx" not in fields:
                    saved.pop("fx", None)
    landed: dict[str, bool | None] = {}  # per record whose PUT went out: applied, not applied, or not known
    sending = None
    try:
        clip_job.brand_clip(cfg, sid, new, scratch, mark, assets, levels)
        done = clip_job.read_entry(cfg, sid)
        saved = next(clip for clip in done["clips"] if clip["key"] == old["key"])
        if saved.get("held") or (saved.get("brand") or {}).get("state") != "done":
            raise JobError("the re-cut's title card could not be added")
        # The draft's description (and its title, unless the creator gave a new one) stay as the review queue has them:
        # the PUT carries neither, so an edit made there since the Short was queued survives the re-cut.
        # every record of the clip gets the same video, source link and title, in COPY_TARGETS order.
        retitled = {"title": saved["title"], "slopScore": saved["slopScore"]} if title else {}
        for record_target, record_id in records:
            body = {"id": record_id, **draft_guard(posts[record_id]), **retitled,
                    "notes": clip_job.clip_notes(done, saved, record_target), "videoPath": saved["videoPath"],
                    "sourceUrl": clip_job.source_url(done["source"], saved["startMs"])}
            sending = record_id
            queue_put(cfg, body)
            landed[record_id], sending = True, None
    except BaseException as error:
        if sending is None and not landed:  # no PUT went out
            restore()
            raise
        # A PUT went out and no answer says it was refused: the review queue may have applied it. Read the post back.
        why = error.reason if isinstance(error, JobError) else f"the re-cut was stopped ({type(error).__name__})"
        if sending is not None:
            landed[sending] = (False if isinstance(error, QueueRefused)
                               else put_landed(cfg, sending, target) if isinstance(error, Exception) else None)
        return settle(cfg, old, records, posts, landed, error, why, target, restore, made, pieces, title, out)
    line = done_line(old, made, pieces, title)
    out(line)
    return line


def settle(cfg: dict, old: dict, records: list[tuple[str | None, str]], posts: dict[str, dict],
           landed: dict[str, bool | None], error: BaseException, why: str, target: Path, restore, made: dict,
           pieces: list[tuple[int, int]], title: str | None, out) -> str:
    """Where a re-cut ends whose PUTs did not all come back answered (`landed`: per record whose PUT went out, whether
    the post now plays the re-cut; a record whose PUT never went out still plays the old video). Every record plays the
    re-cut: finished. None does: the ledger is put back (a refusal is raised as it came, else RenderKept keeps the
    render). A record that can't be read back (or a run stopped by a signal): OutcomeUnknown leaves the ledger on the
    re-cut for --undo, which reads each draft. a clip whose records are known to disagree is put back on the
    ones that changed, so its records never stay out of step; when that fails, OutcomeUnknown again."""
    plays = [landed.get(record_id, False) for _target, record_id in records]
    old_name = Path(old["videoPath"]).name
    if all(value is True for value in plays):
        line = done_line(old, made, pieces, title) + " (the review queue's answer was lost; the post read back shows the new video.)"
        out(line)
        return line
    if all(value is False for value in plays):
        restore()
        if isinstance(error, QueueRefused) and len(landed) == 1:
            raise error
        drafts = "the drafts still play" if len(records) > 1 else "the draft still plays"
        raise RenderKept(f"{why}; {drafts} the old video and the ledger is as it was. The unused re-cut "
                         f"stays at {target}") from error
    unknown = [record_id for (_target, record_id), value in zip(records, plays) if value is None]
    if unknown and len(records) == 1:
        raise OutcomeUnknown(
            f"{why}, and the review queue couldn't be read back, so it is not known whether post {unknown[0]} now "
            f"plays {target.name}. The ledger holds the re-cut and its video stays at {target}. Look at the draft: if it "
            f"still plays {old_name}, run --undo (it then puts back the ledger only)") from error
    undo_line = (f"The ledger holds the re-cut and its video stays at {target}. Run --undo: it puts back each draft that "
                 "plays the re-cut, then the ledger")
    if unknown or not isinstance(error, Exception):  # putting the others back could leave the opposite mismatch
        raise OutcomeUnknown(f"{why}, so the clip's drafts may not all play the same video now. {undo_line}") from error
    changed = [record_id for (_target, record_id), value in zip(records, plays) if value is True]
    for record_id in changed:  # one record plays the re-cut and another the old video
        try:
            put_back(cfg, record_id, posts[record_id], queue_record(cfg, record_id))
        except JobError as problem:
            raise OutcomeUnknown(f"{why}; post {record_id} played the re-cut and couldn't be put back "
                                 f"({problem.reason}), so the clip's drafts may not all play the same video. "
                                 f"{undo_line}") from error
    restore()
    raise RenderKept(f"{why}; post {' and '.join(changed)} already played the re-cut and was put back, so every draft "
                     f"plays {old_name} again and the ledger is as it was. The unused re-cut stays at {target}") from error


PUT_BACK_FIELDS = ("title", "content", "slopScore", "notes", "videoPath", "sourceUrl")  # what a put-back restores


def put_back(cfg: dict, record_id: str, before: dict, post: dict) -> None:
    """PUT a draft (`post`, as read now) back to `before`, its post as the backup holds it (undo; also a
    re-cut that reached only some of a clip's records). Raises QueueRefused or JobError like queue_put."""
    queue_put(cfg, {"id": record_id, **draft_guard(post),
                    **{field: before[field] for field in PUT_BACK_FIELDS if field in before}})


def undo(cfg: dict, key: str, out=print) -> str:
    """Put a Short back to what its last re-cut replaced: the ledger record and the queue post (title, caption, notes,
    video) come from the backup the re-cut wrote. The re-cut's video stays on disk. Only a draft is touched.

    A re-cut that stopped between its ledger write and the queue (a kill, or an answer lost while the review queue was
    unreachable) leaves the ledger on the re-cut while the draft still plays the video it replaced; undo then puts back
    the ledger only, since the draft never changed.

    a clip with a record per Target is put back on every record. Each must be a draft playing the re-cut or
    the video it replaced (checked on all of them before any PUT); each that plays the re-cut is put back from the
    backup, and the ledger goes last, so a put-back that stops half way is finished by running --undo again."""
    with state.flock(state.job_lock_path(cfg), blocking=False) as acquired:
        if not acquired:
            raise JobError("Another clip job is running; nothing was started.")
        sid, _entry, current = find_clip(cfg, key)
        history = current.get("recuts") or []
        if not history:
            raise JobError(f"{key} has not been re-cut, so there is nothing to undo")
        records = clip_records(current)
        try:
            saved = json.loads(Path(history[-1]["backup"]).read_text(encoding="utf-8"))
            previous = saved["clip"]
            # a backup from before holds the clip's one post as `post`
            befores = saved["posts"] if "posts" in saved else {record_id: saved["post"] for _target, record_id in records[:1]}
            if not all(isinstance(befores[record_id], dict) for _target, record_id in records):
                raise TypeError("a post in the backup is not an object")
        except (OSError, ValueError, KeyError, TypeError):
            raise JobError(f"the backup of what the last re-cut replaced ({history[-1].get('backup')}) can't be read") from None
        if not records:
            raise JobError(f"{key} has no queued draft to put back")
        old_name = Path(previous["videoPath"]).name
        posts, waiting = {}, []
        for _target, record_id in records:  # every record is checked before any PUT
            post = posts[record_id] = queue_record(cfg, record_id)
            problems = draft_problems(post)
            if problems:
                raise JobError(f"post {record_id} can't be put back: " + "; ".join(problems))
            if post.get("videoPath") == current.get("videoPath"):
                waiting.append(record_id)
            elif post.get("videoPath") != previous.get("videoPath"):
                raise JobError(f"post {record_id} can't be put back: it plays neither the re-cut "
                               f"({Path(str(current.get('videoPath'))).name}) nor the video it replaced ({old_name})")
        if waiting and not Path(previous["videoPath"]).is_file():
            raise JobError(f"the old video {old_name} is gone, so it can't be put back")
        many = len(records) > 1
        for record_id in waiting:
            try:
                put_back(cfg, record_id, befores[record_id], posts[record_id])
            except QueueRefused:
                raise
            except JobError as error:  # no answer: the post may already be back; a second --undo then sees that
                draft = f"post {record_id}" if many else "the draft"
                raise OutcomeUnknown(f"{error.reason}, so it is not known whether {draft} plays {old_name} again; the ledger "
                                     f"still holds the re-cut. Run --undo again: if the draft was put back, it puts back the "
                                     f"ledger only") from None
        names = record_names(current)
        if not many:
            line = (f"Put back {names}: the draft in the review queue plays {old_name} again." if waiting else
                    f"Put back {names}: the draft still played {old_name} (the last re-cut never reached it), "
                    "so only the ledger was put back.")
        elif not waiting:
            line = (f"Put back {names}: the drafts still played {old_name} (the last re-cut never reached them), "
                    "so only the ledger was put back.")
        else:
            already = [record_id for _target, record_id in records if record_id not in waiting]
            line = (f"Put back {names}: the drafts in the review queue play {old_name} again"
                    + (f" (post {' and '.join(already)} already did)." if already else "."))
        with state.ledger_update(cfg) as ledger:
            for saved_clip in ledger["sources"][sid]["clips"]:
                if saved_clip["key"] == key:
                    saved_clip.clear()
                    saved_clip.update(previous)
        out(line)
        return line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-cut a queued Short from the pieces you choose.")
    parser.add_argument("--clip", required=True, help="the Short's ledger key, for example 20261213T142828Z-04")
    parser.add_argument("--piece", action="append", default=[], metavar="FROM-TO", help="a piece to keep, in the order they play (repeat)")
    parser.add_argument("--times", choices=("source", "clip"), default="source", help="whose clock the piece times are on")
    parser.add_argument("--title", help="a new title (the hook card and the post); the old one becomes a runner-up")
    parser.add_argument("--hook-seconds", type=float, help="how long the hook card stays up (default: the old Short's)")
    parser.add_argument("--dry-run", metavar="DIR", help="render into DIR and change nothing else")
    parser.add_argument("--undo", action="store_true", help="put the Short back to what its last re-cut replaced")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG), help="config file (default: config.json next to this script)")
    args = parser.parse_args(argv)
    try:
        cfg = state.load_config(args.config)
    except state.ConfigError as error:
        print(f"Re-cut can't start: {error}.")
        return 2
    try:
        if args.undo:
            undo(cfg, args.clip)
        else:
            recut(cfg, args.clip, args.piece, args.times, args.title.strip() if args.title else None, args.hook_seconds,
                  Path(args.dry_run).expanduser().resolve() if args.dry_run else None)
    except OutcomeUnknown as error:
        print(f"Re-cut unfinished: {error.reason.rstrip('.')}.")
        return 1
    except JobError as error:
        print(f"Re-cut failed: {error.reason.rstrip('.')}. Nothing was changed.")
        return 3 if error.reason.startswith("Another clip job") else 1
    except state.LedgerError as error:
        print(f"Re-cut can't start: {error}.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
