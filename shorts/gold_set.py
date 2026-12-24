"""Gold set of your title edits: the copy model learns from what you change.

When you edit a Short's title in your review queue before approving it, the before/after pair is saved here with the
moment it was written for (what was said, the source link with the time). The copy call loads the newest pairs as
examples. Examples are worthless without the clip they were written for, so a pair never travels without its moment.

File: `<dataDir>/title-examples.json` = {"version": 1, "pairs": [...]}, one pair per queued Short (`id` = source id and record id,
so a pair is never saved twice). The file starts empty: nothing ships with it. `edit` pairs are captured by
`capture_edits`, which the watcher runs every pass (`run_step`): it reads the content queue (GET only) and the ledger,
and a clip is checked once, marked `gold` in the ledger, whether or not its title was edited. `seed` pairs (kind
`seed`) are for a creator who wants to hand-write a few starting examples: put them in `SEED_PAIRS` or in the file.

Capture rule: a record counts once it is approved (`approved`, `scheduled` or `posted` with `approvedBy` set, as the
publisher reads it) and its title differs from the title the copy engine queued (the ledger's `title`, compared with
whitespace collapsed). A draft being edited is never captured: only the title you approved says what you wanted. A clip
queued with a record per Target is one clip, so it gives at most one pair: its title is read from the first of its
records still in the queue, in COPY_TARGETS order (YouTube's, the one the title is posted on, while it is there).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable

sys.dont_write_bytecode = True
import stream_state as state  # noqa: E402  (sibling module; import after the bytecode switch)

GOLD_FILE = "title-examples.json"
GOLD_LOCK = "gold.lock"
GOLD_VERSION = 1
GOLD_ERROR_LOG = "gold-error.log"
GOLD_PROMPT_PAIRS = 8  # the copy call loads this many of the newest pairs; more would crowd out the clip itself
EXCERPT_MAX_CHARS = 500  # what was said, cut from the end: a Short ends on its punchline
APPROVED_STATUSES = ("approved", "scheduled", "posted")
KIND_EDIT = "edit"
KIND_SEED = "seed"

# Nothing ships here: the gold set is your own taste. A pair is {"id", "kind": KIND_SEED, "at", "before", "after",
# "transcript", ...} (valid_pair lists the required text fields); ensure_seeded adds any that are missing from the file.
SEED_PAIRS: tuple[dict, ...] = ()


class GoldError(Exception):
    """The gold set file is unreadable or not shaped as written here."""


def gold_path(cfg: dict) -> Path:
    return state.data_dir(cfg) / GOLD_FILE


def normal(text: object) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def excerpt(transcript: object) -> str:
    """What was said, at most EXCERPT_MAX_CHARS, keeping the end (the payoff) and cutting at a word boundary."""
    text = normal(transcript)
    if len(text) <= EXCERPT_MAX_CHARS:
        return text
    cut = text[-EXCERPT_MAX_CHARS:]
    return cut.split(" ", 1)[1] if " " in cut else cut


def valid_pair(pair: object) -> bool:
    return (isinstance(pair, dict) and all(isinstance(pair.get(key), str) and pair[key].strip()
                                           for key in ("id", "at", "before", "after")))


def read_pairs(cfg: dict) -> list[dict]:
    """Every pair in the file ([] when there is no file). Raises GoldError for a file that exists and is not usable."""
    path = gold_path(cfg)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise GoldError(f"{path.name} is unreadable ({type(error).__name__})") from None
    pairs = data.get("pairs") if isinstance(data, dict) else None
    if not isinstance(pairs, list) or not all(valid_pair(pair) for pair in pairs):
        raise GoldError(f"{path.name} has an unexpected shape")
    return pairs


def write_pairs(cfg: dict, pairs: list[dict]) -> None:
    state.write_json_atomic(gold_path(cfg), {"version": GOLD_VERSION, "pairs": pairs})


def add_pairs(cfg: dict, new: list[dict]) -> list[dict]:
    """Append the pairs whose id is not in the file yet, under gold.lock. Returns the pairs that were added."""
    with state.flock(state.data_dir(cfg) / GOLD_LOCK):
        pairs = read_pairs(cfg)
        known = {pair["id"] for pair in pairs}
        fresh = [pair for pair in new if pair["id"] not in known]
        if fresh or not gold_path(cfg).exists():
            write_pairs(cfg, pairs + fresh)
        return fresh


def ensure_seeded(cfg: dict) -> None:
    """Create the file (empty, unless SEED_PAIRS holds some), or add SEED_PAIRS back if missing from an existing file."""
    add_pairs(cfg, [dict(pair) for pair in SEED_PAIRS])


def newest(pairs: list[dict], limit: int = GOLD_PROMPT_PAIRS) -> list[dict]:
    """The `limit` newest pairs, newest first (ISO timestamps sort as text; ties keep the file's later entry first)."""
    ordered = sorted(enumerate(pairs), key=lambda item: (item[1]["at"], item[0]), reverse=True)
    return [pair for _index, pair in ordered[:max(limit, 0)]]


def load_newest(cfg: dict, limit: int = GOLD_PROMPT_PAIRS) -> list[dict]:
    """What the copy call loads: create the file if needed, then the newest pairs. Raises GoldError for a bad file."""
    ensure_seeded(cfg)
    return newest(read_pairs(cfg), limit)


# ---------------------------------------------------------------------------
# Capture: a step in the watcher's run
# ---------------------------------------------------------------------------

def is_approved(record: dict) -> bool:
    return (record.get("status") in APPROVED_STATUSES and isinstance(record.get("approvedBy"), str)
            and bool(record["approvedBy"].strip()))


def pending_clips(ledger: dict) -> list[tuple[str, dict]]:
    """(sourceId, clip) for every queued clip whose approved title has not been looked at yet."""
    return [(sid, clip) for sid, entry in ledger["sources"].items() for clip in entry.get("clips") or []
            if state.record_ids(clip) and clip.get("title") and not clip.get("gold")]


def title_record(clip: dict, by_id: dict) -> tuple[str, dict] | None:
    """(record id, record) whose title counts for a clip: the first of its records still in the queue as a Short, in
    COPY_TARGETS order (YouTube's while it is there); None when none is."""
    for record_id in state.record_ids(clip):
        record = by_id.get(record_id)
        if record is not None and record.get("platform") == "shorts":
            return record_id, record
    return None


def pair_for(sid: str, entry: dict, clip: dict, record_id: str, record: dict, at: datetime) -> dict:
    return {"id": f"{sid}-{record_id}", "kind": KIND_EDIT, "at": state.iso(at), "before": normal(clip["title"]),
            "after": normal(record.get("title")), "sourceId": sid, "key": clip["key"], "recordId": record_id,
            "fromRunnerUp": normal(record.get("title")).casefold() in {normal(t).casefold() for t in clip.get("runnersUp") or []},
            "sourceUrl": str(record.get("sourceUrl") or ""), "streamTitle": state.display_title(entry),
            "transcript": excerpt(clip.get("transcript"))}


def capture_edits(cfg: dict, posts: list, at: datetime) -> list[dict]:
    """Save the before/after pair of every queued clip whose approved title you changed. Marks each approved clip
    checked in the ledger (`gold: {checkedAt, edited}`), so it is looked at once. Returns the pairs added."""
    by_id = {str(post.get("id")): post for post in posts if isinstance(post, dict) and post.get("id") is not None}
    ledger = state.read_ledger(cfg)
    found, checked = [], []
    for sid, clip in pending_clips(ledger):
        chosen = title_record(clip, by_id)
        if chosen is None or not is_approved(chosen[1]):
            continue  # still a draft (or gone): nothing to learn from it yet
        record_id, record = chosen
        edited = normal(record.get("title")) not in ("", normal(clip["title"]))
        checked.append((sid, clip["key"], edited))
        if edited:
            found.append(pair_for(sid, ledger["sources"][sid], clip, record_id, record, at))
    if not checked:
        return []
    added = add_pairs(cfg, found) if found else []
    with state.ledger_update(cfg) as live:  # marked only after the pairs are safely in the file
        for sid, key, edited in checked:
            for clip in live["sources"].get(sid, {}).get("clips") or []:
                if clip.get("key") == key:
                    clip["gold"] = {"checkedAt": state.iso(at), "edited": edited}
    return added


def run_step(cfg: dict, at: datetime, read_posts: Callable[[dict], list] | None = None) -> str | None:
    """The watcher's pass. Never raises: a problem is logged to logs/gold-error.log and returned as one plain line
    (None when all is well). With no clip waiting for a look there is no request at all."""
    try:
        if not pending_clips(state.read_ledger(cfg)):
            return None
        if read_posts is None:
            import replay_cleanup  # noqa: PLC0415  (only the queue GET; imported here so tests need no Google client)

            read_posts = replay_cleanup.read_queue
        capture_edits(cfg, read_posts(cfg), at)
        return None
    except Exception as error:  # noqa: BLE001  (a gold set problem must never stop the watcher; it is logged below)
        try:
            log = state.logs_dir(cfg) / GOLD_ERROR_LOG
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"--- {state.iso(at)}\n{traceback.format_exc()}")
        except OSError as log_error:
            print(f"(could not write the gold set error log: {type(log_error).__name__})", file=sys.stderr)
        return f"Your title edits weren't saved to the gold set ({type(error).__name__}; details in data/shorts/logs/{GOLD_ERROR_LOG})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show or create the gold set of your title edits.")
    parser.add_argument("command", choices=("seed", "show"), help="seed: create the file (empty unless SEED_PAIRS holds pairs); show: list the pairs")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG))
    args = parser.parse_args(argv)
    try:
        cfg = state.load_config(args.config)
        if args.command == "seed":
            ensure_seeded(cfg)
        for pair in newest(read_pairs(cfg), limit=10**6):
            print(f"{pair['at']}  [{pair['kind']}]  {pair['before']!r} -> {pair['after']!r}")
    except (state.ConfigError, GoldError, OSError) as error:
        print(f"Gold set: {error}.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
