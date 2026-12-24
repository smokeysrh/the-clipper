#!/usr/bin/env python3
"""Stream Shorts watcher.

Runs once a day as a no-agent cron script:

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 shorts/watch.py [--config PATH] [--dry-run]

Nothing depends on a second run: each run reports finished sources once, notices a clip job or a copy job that
died, looks at the recordings folder on the recording PC (a read-only share over Tailscale, see recordings.py) and
then starts at most one of each, detached with systemd-run --user:
  - a copy job (pull_recording.py) for the NEWEST recording that is not copied yet (the most recent stream; an
    older one that was missed is picked on a day with nothing newer). It waits, looking every
    minute, until the recording has stopped growing (and through a night of the PC sleeping), copies it,
    verifies it, and starts the clip job itself;
  - a clip job (clip_job.py --source <local file>) for a copied, verified recording the copy job could not
    start one for, or for a failed source whose backoff time has come.
It writes pipeline-status.json every run. Nothing here talks to YouTube: no yt-dlp, no browser cookies.

With no recording share (`recordings.baseUrl` empty: the recordings are on this machine and clipped with
`clip_job.py --source <file>`) every step that looks at the share or its copies is skipped; a run still notices a
clip job that died, retries a recording file's failed clip job when its backoff time has come, reports finished
sources, runs replay clean-up and the gold set, and writes the status file. A link source is never retried here.

Output (cron delivery): nothing when nothing happened; one plain-English line per finished source or recording
copy that failed for good; one line when the PC has been unreachable for `recordings.unreachableAlertHours` (20: the
second missed daily run) and one when it is back (the PC sleeps about ten hours a night, so one missed run is a
quiet state, not an alert); exit 1 with one line only when the watcher itself failed (unreadable config or ledger,
unexpected error).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
import stream_state as state  # noqa: E402  (sibling module; import after the bytecode switch)
import gold_set  # noqa: E402
import recordings  # noqa: E402
import replay_cleanup  # noqa: E402

CLIP_JOB = Path(__file__).resolve().with_name("clip_job.py")
PULL_JOB = Path(__file__).resolve().with_name("pull_recording.py")
PYTHON = sys.executable or "/usr/bin/python3"
SYSTEMD_RUN = "/usr/bin/systemd-run"
DEAD_JOB_REASON = "the clip job stopped before it finished"
PULL_RUNTIME_MAX_SECONDS = 24 * 3600  # a copy over a slow link can take hours; a day is the most one job may run


class LaunchError(Exception):
    """systemd-run did not start the job."""


def no_replay_detection(_video: str) -> dict:
    """Replay clean-up used yt-dlp, with the signed-in cookies, to see that a replay was `was_live`. That is
    gone from the watcher, so this answers "not ready" and the clean-up stays dormant (it is off in
    config.json anyway) until a detector that doesn't scrape YouTube replaces it."""
    return {}


def launch_command(source: str, config_path: Path, at: datetime) -> list[str]:
    """systemd-run starts the clip job in its own transient user unit, so it outlives this run."""
    clean_env = [f"{key}={value}" for key, value in state.child_env().items()]
    return [SYSTEMD_RUN, "--user", "--collect", "--quiet", f"--unit=the-clipper-clip-{at:%Y%m%d%H%M%S}",
            "--description=Stream Shorts clip job",
            "/usr/bin/env", "-i", *clean_env, PYTHON, str(CLIP_JOB), "--source", source, "--config", str(config_path)]


def pull_command(key: str, config_path: Path, at: datetime) -> list[str]:
    """The copy job is its own transient unit too; it holds pull.lock while it runs."""
    clean_env = [f"{name}={value}" for name, value in state.child_env().items()]
    return [SYSTEMD_RUN, "--user", "--collect", "--quiet", f"--unit=the-clipper-pull-{at:%Y%m%d%H%M%S}",
            f"--property=RuntimeMaxSec={PULL_RUNTIME_MAX_SECONDS}", "--description=Stream recording copy job",
            "/usr/bin/env", "-i", *clean_env, PYTHON, str(PULL_JOB), f"--key={key}", "--config", str(config_path)]


def systemd_run(cmd: list[str]) -> tuple[int, str]:
    # systemd-run --user reaches the user manager through XDG_RUNTIME_DIR; the job itself gets env -i.
    env = state.child_env(XDG_RUNTIME_DIR=f"/run/user/{os.getuid()}")
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    return done.returncode, (done.stderr or done.stdout).strip()


def launch(cmd: list[str]) -> None:
    code, detail = systemd_run(cmd)
    if code != 0:
        raise LaunchError(detail[:200] or f"systemd-run exited {code}")


def start_clip(cfg: dict, config_path: Path, sid: str, source: str, title: str, at: datetime) -> bool:
    """Count the attempt in the ledger, then start the clip job. A launch failure is a failed attempt (backoff)."""
    with state.ledger_update(cfg) as ledger:
        state.begin_attempt(state.get_or_create(ledger, sid, source, title), at)
    try:
        launch(launch_command(source, config_path, at))
    except (LaunchError, OSError, subprocess.SubprocessError) as exc:
        with state.ledger_update(cfg) as ledger:
            terminal = state.record_failure(ledger["sources"][sid], f"the clip job couldn't be started ({exc})", at,
                                            cfg["retryDelaysMinutes"])
        if terminal:
            state.remove_work(cfg, sid)
        return False
    return True


def next_recording_clip(cfg: dict, s: recordings.Settings, at: datetime) -> tuple[str, str, str] | None:
    """The oldest verified copy that has no clip job yet, as (recording key, sourceId, local path), or None.

    The streams ledger is the once-only guard: a source id (`file-<hash of the path>`) that is already there, in any
    state, is adopted (the recording becomes `clipping`) and never launched again, which also covers a crash between
    the two ledger writes. A copy that vanished from the disk goes back to be copied again."""
    streams = state.read_ledger(cfg)["sources"]
    while True:
        with recordings.update(cfg) as rec:
            key = recordings.next_clip(rec)
            if key is None:
                return None
            entry = rec["files"][key]
            path = Path(entry["localPath"] or "")
            if not path.is_file():
                entry.update(state="watching", error=None, localPath=None)  # lost: it is copied again once it is quiet
                continue
            sid = state.source_id(str(path))
            if sid not in streams:
                return key, sid, str(path)
            entry.update(state="clipping", sourceId=sid, clipStartedAt=state.iso(at))  # adopted: its clip job was started before


def due_retry(cfg: dict, at: datetime) -> tuple[str, dict] | None:
    """The first recording file whose failed clip job is due for its retry, as (sourceId, ledger entry), or None.
    Read only. Link sources are never retried here: rerun `clip_job.py --source <link>` by hand."""
    for sid, entry in state.read_ledger(cfg)["sources"].items():
        if state.retry_due(entry, at) and not state.is_url(entry["source"]):  # a link would mean yt-dlp and cookies
            return sid, entry
    return None


def pick_and_launch(cfg: dict, config_path: Path, s: recordings.Settings | None, at: datetime) -> bool:
    """At most one clip job per run: a due retry of a recording file that failed, otherwise the next verified copy
    from the share (none when there is no share, `s` None)."""
    if state.job_is_running(cfg):
        return False
    retry = due_retry(cfg, at)
    if retry is not None:
        sid, entry = retry
        return start_clip(cfg, config_path, sid, entry["source"], entry.get("title") or "", at)
    if s is None:
        return False  # no share: recordings.json is never created
    picked = next_recording_clip(cfg, s, at)
    if picked is None:
        return False
    key, sid, path = picked
    started = start_clip(cfg, config_path, sid, path, Path(path).stem, at)  # writes the streams ledger entry first ...
    with recordings.update(cfg) as rec:  # ... and only then is the recording marked, so a crash in between is adopted next run
        rec["files"][key].update(state="clipping", sourceId=sid, clipStartedAt=state.iso(at))
    return started


def start_clip_after_pull(cfg: dict, config_path: Path, at: datetime | None = None) -> bool:
    """Called by the copy job (pull_recording.py) the moment it has verified a recording. The watcher runs once a
    day, so waiting for its next run would add a day; this starts the clip job now with the very same once-only
    guards a watcher run uses, and holds watch.lock so it can never overlap a watcher run."""
    s = recordings.settings(cfg)
    with state.flock(state.data_dir(cfg) / "watch.lock"):  # blocking: a watcher run takes seconds
        return pick_and_launch(cfg, config_path, s, at or state.now())


def start_pull(cfg: dict, config_path: Path, s: recordings.Settings, at: datetime) -> str | None:
    """Start the copy job for the newest recording that is not copied yet (it waits for the recording to settle
    itself, so it is started for a recording that is still growing too). Returns a problem text, or None."""
    if recordings.pull_is_running(cfg):
        return None
    with recordings.update(cfg) as rec:
        key = recordings.next_candidate(rec, at, s)
    if key is None:
        return None
    try:
        launch(pull_command(key, config_path, at))
    except (LaunchError, OSError, subprocess.SubprocessError) as exc:
        return f"The recording copy couldn't be started ({exc})."
    return None


def run(cfg: dict, config_path: Path, at: datetime | None = None, out=print) -> int:
    """One watcher run. With no share (`recordings.baseUrl` empty) the share's steps are skipped; dead clip jobs,
    retries of recording files, reports, replay clean-up, the gold set and the status file run either way."""
    at = at or state.now()
    s = recordings.share_settings(cfg)
    state.data_dir(cfg).mkdir(parents=True, exist_ok=True)
    with state.flock(state.data_dir(cfg) / "watch.lock", blocking=False) as acquired:
        if not acquired:
            return 0  # another watcher run is still going
        reports, finished = [], []
        with state.ledger_update(cfg) as ledger:
            running = state.job_is_running(cfg)  # checked under the ledger lock: a job starting now waits for it
            if not running:
                for sid, entry in ledger["sources"].items():
                    if entry.get("state") == "running" and state.record_failure(
                            entry, DEAD_JOB_REASON, at, cfg["retryDelaysMinutes"]):
                        finished.append(sid)
            for entry in ledger["sources"].values():
                if entry.get("state") in state.TERMINAL_STATES and not entry.get("reported"):
                    reports.append(state.report_line(entry))
                    entry["reported"] = True
        for sid in finished:
            state.remove_work(cfg, sid)
        if s is not None:  # the share's own ledger: copies whose clip job finished, dead copy jobs, failed copies
            streams = state.read_ledger(cfg)["sources"]
            with recordings.update(cfg) as rec:
                if not recordings.pull_is_running(cfg):
                    recordings.reset_dead_pulls(rec)  # a copy job that died resumes; it is not a failed try
                recordings.finish_clipped(rec, streams, s, at)
                reports += recordings.collect_reports(rec)
        for line in reports:
            out(line)

        error, notice, remotes = None, None, None
        if s is not None:
            try:
                remotes = recordings.list_remote(s)
            except (recordings.Unreachable, recordings.RemoteError) as exc:
                # The PC asleep, offline or the share down: quiet. Only a day of it is announced, once.
                notice, error = recordings.unreachable(cfg, at, str(exc), s)
            else:
                notice = recordings.reachable(cfg)
                with recordings.update(cfg) as rec:
                    vanished = recordings.observe(rec, recordings.select(remotes, s), at)
                for name in vanished:
                    recordings.remove_local(s, name)
        launched = pick_and_launch(cfg, config_path, s, at)
        if s is not None and remotes is not None:  # a copy starts only right after the PC answered
            error = start_pull(cfg, config_path, s, at) or error
        # Replay clean-up is independent of the clip job; its YouTube detector is gone (see no_replay_detection).
        replay_problem = replay_cleanup.run_step(cfg, [], at, no_replay_detection, out)
        # Learn from edits: save the title the creator changed before approving; a problem shows as lastError.
        gold_problem = gold_set.run_step(cfg, at)
        status = state.build_status(state.read_ledger(cfg), cfg, at, error or replay_problem or gold_problem, running or launched)
        state.write_status(cfg, status)
        if notice:
            out(notice)
        return 0


def clip_plan_line(cfg: dict, at: datetime, recording: str | None) -> str:
    """What a real run would start as its one clip job: nothing while one runs, a due retry first, otherwise the
    verified copy `recording` (a name, or None). Read only: job.lock is only opened when it already exists."""
    if state.job_lock_path(cfg).exists() and state.job_is_running(cfg):
        return "Would start no clip job (one is running)."
    retry = due_retry(cfg, at)
    if retry is not None:
        entry = retry[1]
        return f"Would retry the clip job for {entry['source']} (its last try failed: {entry.get('error')})."
    return f"Would start a clip job for {recording}." if recording else "Would start no clip job."


def dry_run(cfg: dict, at: datetime | None = None, out=print) -> int:
    """List the recordings on the PC and what a real run would copy and clip. Writes and launches nothing. With no
    share it says so and only what a real run would retry."""
    at = at or state.now()
    s = recordings.share_settings(cfg)
    if s is None:
        out("No recording share is set (recordings.baseUrl is empty), so nothing is copied; clip a recording with "
            "clip_job.py --source <file> (dry run: nothing is written or started).")
        out(clip_plan_line(cfg, at, None))
        return 0
    try:
        remotes = recordings.list_remote(s)
    except recordings.Unreachable as exc:
        out(f"the recording PC isn't answering: {exc}. A real run waits quietly and asks again at its next run. Nothing is written or started.")
        return 0
    except recordings.RemoteError as exc:
        out(f"the recording PC answered, but the recordings folder couldn't be read: {exc}.")
        return 1
    selected = recordings.select(remotes, s)
    ledger = recordings.read_ledger(cfg)  # read only: observe() below changes this copy, never the file
    recordings.observe(ledger, selected, at)
    # pull.lock is only opened when it already exists: a dry run creates nothing
    copy_running = recordings.pull_lock_path(cfg).exists() and recordings.pull_is_running(cfg)
    lines, pull_key, clip_key = recordings.describe(ledger, at, s, copy_running=copy_running)
    ignored = len(remotes) - len(selected)
    out(f"{len(selected)} recording(s) on {s.host} since {state.iso(s.not_before)} (dry run: nothing is written or started"
        f"{f'; {ignored} other file(s) ignored: older, other type or a duplicate name' if ignored else ''}):")
    if not lines:
        out("  none")
    for line in lines:
        out(line)
    if any(e["firstSeenAt"] == state.iso(at) for e in ledger["files"].values()):
        out("  (a copy job waits for a new or growing recording to stay unchanged for "
            f"{recordings.minutes_text(s.quiet_seconds)} before it copies anything)")
    out(f"Would start the copy job for {ledger['files'][pull_key]['name']}." if pull_key
        else "Would start no copy job (one is already running)." if copy_running else "Would start no copy job.")
    out(clip_plan_line(cfg, at, ledger["files"][clip_key]["name"] if clip_key else None))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy the creator's finished stream recordings from the PC and start a clip job for each.")
    parser.add_argument("--config", default=str(state.DEFAULT_CONFIG), help="config file (default: config.json next to this script)")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be copied and clipped; write and launch nothing")
    args = parser.parse_args(argv)
    try:
        cfg = state.load_config(args.config)
        recordings.share_settings(cfg)
    except state.ConfigError as exc:
        print(f"Shorts watcher failed: {exc}.")
        return 1
    try:
        if args.dry_run:
            return dry_run(cfg)
        return run(cfg, Path(args.config).resolve())
    except state.LedgerError as exc:
        print(f"Shorts watcher failed: {exc}.")
        return 1
    except Exception as exc:  # a real watcher failure: one plain line for cron delivery, details in the log
        print(f"Shorts watcher failed unexpectedly ({type(exc).__name__}). Details are in <dataDir>/logs/watch-error.log.")
        try:
            log = state.logs_dir(cfg) / "watch-error.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(f"--- {state.iso(state.now())}\n{traceback.format_exc()}")
        except OSError as log_error:
            print(f"(could not write the error log: {type(log_error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
