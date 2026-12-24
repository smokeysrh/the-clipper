#!/usr/bin/env python3
"""Copy one stream recording from the recording PC. Started detached by watch.py:

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 shorts/pull_recording.py --key <recording key> [--config PATH]

It waits (looking at the folder every minute) until the recording has stopped growing, resumes a partial copy,
waits out the PC going away (asleep, link down) and a second recording starting meanwhile (paused, changed: each
resume lists the folder afresh and settles again), verifies the finished copy, marks the recording `pulled` and
starts the clip job itself (once; the watcher run that follows is a backstop).
Exit 0: pulled, or a quiet stop (budget used up; the next day's watcher run continues). 1: a counted failure or a
bug. 2: bad arguments or config. 3: another copy is running. Details are in recordings.json and the journal.
"""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path
from typing import Callable

sys.dont_write_bytecode = True
import recordings  # noqa: E402  (sibling module; import after the bytecode switch)
import stream_state as state  # noqa: E402
import watch  # noqa: E402  (starts the clip job once the copy is verified)

QUIET_OUTCOMES = (recordings.OUTCOME_PULLED, recordings.OUTCOME_OFFLINE, recordings.OUTCOME_PAUSED,
                  recordings.OUTCOME_CHANGED, recordings.OUTCOME_GONE, recordings.OUTCOME_NOT_READY)
RESUME_OUTCOMES = (recordings.OUTCOME_OFFLINE, recordings.OUTCOME_PAUSED, recordings.OUTCOME_CHANGED)
JOB_BUDGET_SECONDS = 22 * 3600  # keep resuming after drops for this long; its unit is limited to 24 h (watch.PULL_RUNTIME_MAX_SECONDS)


def pull_until_done(cfg: dict, key: str, clock: Callable[[], float] = time.monotonic,
                    sleep: Callable[[float], None] = time.sleep, poll_seconds: float = recordings.IDLE_CHECK_SECONDS,
                    budget: float = JOB_BUDGET_SECONDS) -> str:
    """One `recordings.pull`, and while it ends quietly without a finished copy, ask again inside the job budget:
    the PC went to sleep or the link dropped (offline: wait until it answers), another recording started while
    this one copied (paused) or this recording changed as the copy started or finished (changed). Each new `pull`
    lists the folder afresh and settles first, so a stream that started meanwhile is waited out, never fetched
    over. `max_wait` for every settle is what is left of the budget (at most SETTLE_MAX_SECONDS), so repeated waits
    can't outrun the job's unit. Stops at any other outcome, when the budget is used up, or when the recording is
    no longer `watching` (a counted failure moved it to retry/failed: the watcher's backoff decides when it is
    tried again)."""
    began = clock()
    s = recordings.settings(cfg)

    def remaining() -> float:
        return max(0.0, budget - (clock() - began))

    def ask() -> str:
        return recordings.pull(cfg, key, clock=clock, sleep=sleep, idle_check_seconds=poll_seconds,
                               max_wait=min(remaining(), recordings.SETTLE_MAX_SECONDS))

    outcome = ask()
    while outcome in RESUME_OUTCOMES and remaining() > 0:
        entry = recordings.read_ledger(cfg)["files"].get(key) or {}
        if entry.get("state") != "watching":
            break
        sleep(poll_seconds)  # no hot loop when the link answers but keeps dropping (note_stall ends that)
        if not recordings.wait_for_pc(s, poll_seconds, clock, sleep, began + budget):
            break
        outcome = ask()
    return outcome


def _stop_on_sigterm(_signum, _frame):
    raise SystemExit(143)  # unwinds through the copy's finally blocks, which flush the partial file


def main(argv: list[str] | None = None, clock: Callable[[], float] = time.monotonic,
         sleep: Callable[[float], None] = time.sleep) -> int:
    """`clock` and `sleep` are the job's own timing; tests pass a fake pair so nothing waits for real."""
    parser = argparse.ArgumentParser(description="Copy one stream recording from the recording PC and verify it.")
    parser.add_argument("--key", required=True, help="the recording's key in recordings.json (its name without extension, lowercase)")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG), help="config file (default: config.json next to this script)")
    args = parser.parse_args(argv)
    try:
        cfg = state.load_config(args.config)
        recordings.settings(cfg)
    except state.ConfigError as exc:
        print(f"Recording copy can't start: {exc}.")
        return 2
    signal.signal(signal.SIGTERM, _stop_on_sigterm)
    try:
        outcome = pull_until_done(cfg, args.key, clock=clock, sleep=sleep)
    except state.LedgerError as exc:
        print(f"Recording copy can't start: {exc}.")
        return 2
    except Exception as exc:  # noqa: BLE001 - a bug: counted as a failed try, traceback kept for the operator
        recordings.log_pull_error(cfg, state.now())
        recordings.pull_crashed(cfg, args.key, state.now())
        print(f"Recording copy hit an unexpected error ({type(exc).__name__}); see <dataDir>/logs/{recordings.ERROR_LOG}.")
        return 1
    print(f"Recording {args.key}: {outcome}.")
    if outcome == recordings.OUTCOME_PULLED:
        try:
            started = watch.start_clip_after_pull(cfg, Path(args.config).resolve())
        except Exception as exc:  # noqa: BLE001 - the copy is safe; the next watcher run starts the clip job
            recordings.log_pull_error(cfg, state.now())
            print(f"The copy is verified but the clip job couldn't be started from here ({type(exc).__name__}); "
                  "the next watcher run starts it.")
            return 1
        print("Clip job started." if started else "No clip job started from here; the next watcher run starts it.")
    if outcome == recordings.OUTCOME_BUSY:
        return 3
    return 0 if outcome in QUIET_OUTCOMES else 1


if __name__ == "__main__":
    sys.exit(main())
