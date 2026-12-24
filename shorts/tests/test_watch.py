"""Watcher tests: one copy and one clip job per
recording however often the watcher runs (once a day is enough), a recording that is still growing is waited for
by the copy job and never fetched by the watcher, a sleeping PC is a quiet state, backoff with one terminal
report, the status contract, detached launches, the dry run, and no YouTube.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -m unittest discover -s shorts/tests -v

systemd-run is replaced by a recorder; the copy job is run in-process by the test where a detached unit would run
it; the share is tests/fake_recordings.py. Nothing reaches the recording PC, YouTube, a real queue or Claude.
"""

from __future__ import annotations

import ast
import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from recording_fixtures import KEY, NAME, T0, FakeClock, ShareCase
from stream_fixtures import FAKE_KEYS, make_config, secret_names, state

import clip_job
import pull_recording
import recordings
import watch

STATUS_KEYS = {"checkedAt", "channel", "lastError", "job", "recent"}
SHORTS = Path(watch.__file__).resolve().parent


def code_tokens(path: Path) -> list[str]:
    """Every name, attribute, import and string a module's code uses, without docstrings and comments."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {id(node.body[0].value) for node in ast.walk(tree)
                  if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False)}
    tokens: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            tokens.append(node.value)
        elif isinstance(node, ast.Name):
            tokens.append(node.id)
        elif isinstance(node, ast.Attribute):
            tokens.append(node.attr)
        elif isinstance(node, ast.Import):
            tokens += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            tokens += [node.module or "", *(alias.name for alias in node.names)]
    return tokens


class WatcherTest(ShareCase):
    def setUp(self) -> None:
        super().setUp()
        self.launches: list[list[str]] = []
        self.launch_result = (0, "")
        patcher = mock.patch.object(watch, "systemd_run", side_effect=lambda cmd: self.launches.append(cmd) or self.launch_result)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out: list[str] = []

    # -- helpers ------------------------------------------------------------
    def run_watch(self, at: datetime) -> int:
        return watch.run(self.cfg, self.config_path, at=at, out=self.out.append)

    def pulls(self) -> list[str]:
        return [part.removeprefix("--key=") for cmd in self.launches for part in cmd if part.startswith("--key=")]

    def clips(self) -> list[str]:
        return [cmd[cmd.index("--source") + 1] for cmd in self.launches if "--source" in cmd]

    def streams(self) -> dict:
        return state.read_ledger(self.cfg)["sources"]

    def status(self) -> dict:
        return json.loads((Path(self.cfg["dataDir"]) / "pipeline-status.json").read_text(encoding="utf-8"))

    def at(self, minutes: float) -> datetime:
        return T0 + timedelta(minutes=minutes)

    def copy_it(self, minutes: float) -> str:
        """What the detached copy unit does when the watcher has launched it: it waits (on a fake clock) until the
        recording has settled, copies it and verifies it."""
        fake = FakeClock()
        return recordings.pull(self.cfg, KEY, at=self.at(minutes), clock=fake.clock, sleep=fake.sleep)

    def watch_until_copied(self) -> int:
        """ONE watcher run (+0) starts the copy job; the job waits for the recording to settle, copies and verifies
        it. Nothing needs a second watcher run. Returns the minute the job started."""
        self.put()
        self.assertEqual(self.run_watch(self.at(0)), 0)
        self.assertEqual(self.pulls(), [KEY])
        self.assertEqual(self.copy_it(0), recordings.OUTCOME_PULLED)
        return 0

    def finish_clip_job(self, minutes: float, result: str = "queued", clips: list | None = None) -> None:
        """What the clip job leaves in the ledger when it is done (`clips`: the ledger clips; tests pass ones
        with a record per Target, and `shorts` is then counted from them as the job counts it)."""
        sid = next(iter(self.streams()))
        shorts = 3 if clips is None else state.queued_count({"clips": clips})
        with state.ledger_update(self.cfg) as ledger:
            ledger["sources"][sid].update(state=result, shorts=shorts, reported=False, finishedAt=state.iso(self.at(minutes)),
                                          clips=clips if clips is not None else [{"recordId": str(i)} for i in range(3)])

    # -- a growing recording is waited for by the copy job, never fetched by the watcher -----------------
    def test_a_recording_that_is_still_growing_gets_a_waiting_copy_job_and_the_watcher_fetches_nothing(self):
        self.put()
        self.run_watch(self.at(0))
        self.share.grow(NAME, b"x" * 4000, self.at(5))  # OBS still writing
        with state.flock(recordings.pull_lock_path(self.cfg)):  # the started copy job is running and waiting
            self.run_watch(self.at(6))
        self.assertEqual(self.pulls(), [KEY], "the one watcher run of the day starts the job that waits")
        self.assertEqual(self.share.gets(), [], "the watcher never fetches a recording; the job does, after it has settled")
        self.assertEqual(self.out, [])

    def test_one_watcher_run_a_day_is_enough_to_copy_and_clip_a_recording_that_has_just_stopped(self):
        self.put()
        self.run_watch(self.at(0))  # the only watcher run: the recording was seen for the first time just now
        fake = FakeClock()
        with mock.patch.object(state, "now", return_value=self.at(0)):  # the copy job's wall clock
            self.assertEqual(pull_recording.pull_until_done(self.cfg, KEY, clock=fake.clock, sleep=fake.sleep),
                             recordings.OUTCOME_PULLED)
            self.assertTrue(watch.start_clip_after_pull(self.cfg, self.config_path))
        self.assertGreaterEqual(fake.seconds, self.s.quiet_seconds, "the job itself waited out the quiet period")
        local = str(self.s.local_dir / NAME)
        self.assertEqual((self.pulls(), self.clips()), ([KEY], [local]))
        self.assertEqual(self.entry()["state"], "clipping")
        self.finish_clip_job(60)
        self.run_watch(self.at(24 * 60))  # tomorrow's run
        self.assertEqual(self.entry()["state"], "done")
        self.assertFalse((self.s.local_dir / NAME).exists())
        self.assertEqual((len(self.pulls()), len(self.clips())), (1, 1), "tomorrow's run starts nothing for yesterday's recording")

    # -- one copy, one clip job, whatever happens -------------------------------
    def test_a_finished_recording_launches_exactly_one_clip_job_and_a_second_run_skips_it(self):
        self.watch_until_copied()
        self.run_watch(self.at(30))
        local = str(self.s.local_dir / NAME)
        self.assertEqual(self.clips(), [local], "exactly one clip job, for the verified local copy")
        self.assertEqual(self.entry()["state"], "clipping")
        self.assertEqual(list(self.streams()), [state.source_id(local)])
        self.assertEqual(self.status()["job"]["sourceId"], state.source_id(local))
        for later in (40, 50, 60):  # the same recording is on the PC; the clip job is "running" (dead job path aside)
            with state.flock(state.job_lock_path(self.cfg)):
                self.run_watch(self.at(later))
        self.assertEqual((len(self.clips()), len(self.pulls())), (1, 1))
        self.finish_clip_job(61)
        self.run_watch(self.at(70))
        self.assertEqual(self.entry()["state"], "done")
        self.assertFalse((self.s.local_dir / NAME).exists(), "the copy is deleted once the shorts are queued")
        self.assertEqual(self.out, ['3 shorts from "2026-12-12 20-01-33" are ready in the review queue'])
        for later in (80, 90, 1000):  # the original is still on the PC; the copy is gone
            self.run_watch(self.at(later))
        self.assertEqual((len(self.clips()), len(self.pulls())), (1, 1), "a clipped recording is never pulled or clipped again")
        self.assertEqual(len(self.out), 1, "said once")

    def test_the_report_counts_shorts_not_their_per_target_records(self):
        """a Short queued with a record per Target is one short in the watcher's line and in the status,
        next to one queued before (one record for every Target) and one that is held."""
        self.watch_until_copied()
        self.run_watch(self.at(30))
        clips = [{"records": {"youtube": {"id": "10", "scheduledFor": None}, "tiktok": {"id": "11", "scheduledFor": None}}},
                 {"records": {"youtube": {"id": "20", "scheduledFor": None}, "tiktok": {"id": "21", "scheduledFor": None}}},
                 {"recordId": "30"}, {"held": {"what": "copy", "why": "its copy failed"}}]
        self.finish_clip_job(61, clips=clips)
        self.run_watch(self.at(70))
        self.assertEqual(self.out, ['3 shorts from "2026-12-12 20-01-33" are ready in the review queue; 1 held because its '
                                    "copy didn't pass the checks."])
        self.assertEqual(self.status()["recent"][0]["shorts"], 3, "5 records, 3 shorts")

    def test_a_restarted_watcher_and_overlapping_runs_never_duplicate_work(self):
        self.watch_until_copied()
        self.run_watch(self.at(30))
        fresh_cfg = state.load_config(self.config_path)  # a new process re-reads everything from disk
        for _ in range(3):
            watch.run(fresh_cfg, self.config_path, at=self.at(30), out=self.out.append)
        self.assertEqual((len(self.clips()), len(self.pulls())), (1, 1))
        with state.flock(state.data_dir(self.cfg) / "watch.lock"):  # a run that overlaps another one
            self.assertEqual(self.run_watch(self.at(40)), 0)
        self.assertEqual((len(self.clips()), len(self.pulls())), (1, 1))
        self.assertEqual(self.out, [])

    def test_no_second_copy_starts_while_one_is_running(self):
        self.put()
        with state.flock(recordings.pull_lock_path(self.cfg)):
            self.run_watch(self.at(0))
            self.run_watch(self.at(20))
            self.run_watch(self.at(30))
        self.assertEqual(self.pulls(), [])
        self.run_watch(self.at(40))
        self.assertEqual(self.pulls(), [KEY])

    def test_the_copy_job_is_started_for_the_newest_recording_and_an_older_one_only_on_a_day_with_nothing_newer(self):
        """The creator's rule is to find the most recent recording; one copy job per daily run."""
        older = "2026-12-11 20-00-00"
        self.put(older + ".mp4", b"o" * 5000, T0 - timedelta(hours=25))  # missed yesterday
        self.put()  # last night's stream
        self.run_watch(self.at(0))
        self.assertEqual(self.pulls(), [KEY], "the most recent stream, not the oldest")
        with recordings.update(self.cfg) as ledger:
            ledger["files"][KEY]["state"] = "done"  # clipped
        self.run_watch(self.at(24 * 60))
        self.assertEqual(self.pulls(), [KEY, older], "the next day, with nothing newer, the missed one is picked up")

    def test_mkv_and_mp4_of_one_recording_are_one_recording(self):
        self.put("2026-12-12 20-01-33.mkv", b"k" * 5000)
        self.put(NAME)
        self.run_watch(self.at(0))
        self.assertEqual(list(recordings.read_ledger(self.cfg)["files"]), [KEY])
        self.assertEqual(self.entry()["name"], NAME)

    def test_a_clip_job_that_cannot_be_started_is_a_failed_try_not_a_second_job(self):
        self.watch_until_copied()
        self.launch_result = (1, "Failed to connect to bus")
        self.run_watch(self.at(30))
        sid = state.source_id(str(self.s.local_dir / NAME))
        self.assertEqual((self.streams()[sid]["state"], self.streams()[sid]["attempts"]), ("retry", 1))
        self.assertEqual(self.entry()["state"], "clipping", "the retry belongs to the clip ledger, not to a new pull")
        self.launch_result = (0, "")
        self.run_watch(self.at(40))
        self.assertEqual(len(self.clips()), 1, "not before its retry time")
        self.run_watch(self.at(46))
        self.assertEqual(self.clips(), [str(self.s.local_dir / NAME)] * 2, "the same source is retried")
        self.assertEqual(len(self.pulls()), 1)

    def test_a_crash_between_the_two_ledger_writes_is_adopted_not_launched_twice(self):
        self.watch_until_copied()
        local = str(self.s.local_dir / NAME)
        with state.ledger_update(self.cfg) as ledger:  # the clip job's ledger entry exists; the recording was not marked yet
            state.begin_attempt(state.get_or_create(ledger, state.source_id(local), local, KEY), self.at(25))
        self.run_watch(self.at(30))
        self.assertEqual(self.clips(), [])
        self.assertEqual(self.entry()["state"], "clipping")

    def test_a_copy_that_vanished_from_disk_is_copied_again(self):
        self.watch_until_copied()
        (self.s.local_dir / NAME).unlink()
        self.run_watch(self.at(30))
        self.assertEqual(self.clips(), [])
        self.assertEqual(self.entry()["state"], "watching")
        self.assertEqual(self.pulls(), [KEY, KEY], "quiet for hours already: copied again at once")

    def test_a_clip_job_that_fails_for_good_keeps_the_copy_and_never_starts_over(self):
        self.watch_until_copied()
        self.run_watch(self.at(30))
        self.finish_clip_job(35, result="failed")
        self.run_watch(self.at(40))
        self.assertEqual(self.entry()["state"], "done")
        self.assertTrue((self.s.local_dir / NAME).exists(), "kept for a manual clip_job.py --source")
        self.run_watch(self.at(500))
        self.assertEqual((len(self.clips()), len(self.pulls())), (1, 1))

    def test_old_youtube_link_retries_are_never_started_by_the_watcher(self):
        url = "https://www.youtube.com/watch?v=AAAAAAAAAAA"
        with state.ledger_update(self.cfg) as ledger:
            entry = state.get_or_create(ledger, "yt-AAAAAAAAAAA", url, "Old stream")
            state.begin_attempt(entry, self.at(-60))
            state.record_failure(entry, "the download failed", self.at(-60), self.cfg["retryDelaysMinutes"])
        self.run_watch(self.at(0))
        self.assertEqual(self.launches, [], "a YouTube link would mean yt-dlp and cookies")

    # -- the PC sleeps: a quiet, retried state -----------------------------------
    def test_a_sleeping_pc_is_quiet_for_a_night_then_one_line_after_a_day_and_one_on_return(self):
        self.put()
        self.share.stop()
        for minutes in range(0, 12 * 60, 10):  # a whole night of 10-minute runs
            self.assertEqual(self.run_watch(self.at(minutes)), 0)
        self.assertEqual(self.out, [])
        self.assertIsNone(self.status()["lastError"], "not an error in the Shorts tab either")
        self.assertEqual(self.launches, [])
        for minutes in range(12 * 60, 26 * 60, 60):
            self.run_watch(self.at(minutes))
        self.assertEqual(len(self.out), 1, self.out)
        self.assertIn("Can't reach the recording PC", self.out[0])
        self.assertIn("Can't reach the recording PC", self.status()["lastError"])
        self.share.start(self.share.port)
        self.run_watch(self.at(27 * 60))
        self.assertEqual(len(self.out), 2)
        self.assertIn("reachable again", self.out[1])
        self.assertIsNone(self.status()["lastError"])

    def test_a_short_outage_between_runs_says_nothing_and_loses_nothing(self):
        self.put()
        self.run_watch(self.at(0))
        port = self.share.port
        self.share.stop()
        self.run_watch(self.at(10))
        self.share.start(port)
        self.run_watch(self.at(20))
        self.assertEqual(self.out, [])
        self.assertEqual(self.entry()["stableSince"], state.iso(self.at(0)), "the outage didn't reset anything")

    def test_a_verified_copy_is_still_clipped_while_the_pc_sleeps(self):
        self.watch_until_copied()
        self.share.stop()
        self.run_watch(self.at(30))
        self.assertEqual(self.clips(), [str(self.s.local_dir / NAME)])

    def test_a_share_that_answers_wrongly_is_the_same_quiet_state(self):
        self.put()
        self.share.status_for["PROPFIND"] = 500
        self.run_watch(self.at(0))
        self.assertEqual((self.out, self.launches, self.status()["lastError"]), ([], [], None))

    def test_a_copy_job_that_died_resumes_without_counting_a_failure(self):
        self.put()
        self.ready()
        with recordings.update(self.cfg) as ledger:
            ledger["files"][KEY]["state"] = "pulling"  # the job died: nothing holds pull.lock
        self.run_watch(self.at(30))
        self.assertEqual(self.entry()["attempts"], 0)
        self.assertEqual(self.pulls(), [KEY])
        self.assertEqual(self.out, [])

    def test_a_recording_that_never_verifies_ends_in_one_terminal_report_and_stops(self):
        self.put(data=b"not a video" * 500)
        self.run_watch(self.at(0))
        at, launched = 0, 1
        for delay in (15, 60, 240):
            self.assertEqual(self.copy_it(at), recordings.OUTCOME_FAILED)
            self.assertEqual(self.out, [], "nothing is said while retries remain")
            self.run_watch(self.at(at + delay - 1))
            self.assertEqual(len(self.pulls()), launched, "no retry before its time")
            at += delay
            self.run_watch(self.at(at))
            launched += 1
            self.assertEqual(len(self.pulls()), launched, "retried when due")
        self.assertEqual(self.copy_it(at), recordings.OUTCOME_FAILED)
        self.run_watch(self.at(at + 10))
        self.run_watch(self.at(at + 20))
        self.assertEqual(len(self.out), 1, self.out)
        self.assertIn(f'Couldn\'t copy the stream recording "{NAME}" from the recording PC after 4 tries', self.out[0])
        self.assertEqual(len(self.pulls()), 4, "no fifth copy")
        self.assertEqual(self.clips(), [], "a copy that failed verification is never clipped")

    def test_a_recording_that_leaves_the_pc_before_it_is_copied_is_dropped_quietly(self):
        self.put()
        self.run_watch(self.at(0))
        self.share.remove(NAME)
        self.run_watch(self.at(10))
        self.assertEqual(recordings.read_ledger(self.cfg)["files"], {})
        self.assertEqual(self.out, [])

    # -- contracts -------------------------------------------------------------------
    def test_the_status_contract_is_unchanged(self):
        self.run_watch(self.at(0))
        status = self.status()
        self.assertEqual(set(status), STATUS_KEYS)
        self.assertEqual(status, {"checkedAt": state.iso(self.at(0)), "channel": self.cfg["channelUrl"],
                                  "lastError": None, "job": None, "recent": []})

    def test_a_dead_clip_job_counts_as_a_failed_attempt(self):
        self.watch_until_copied()
        self.run_watch(self.at(30))  # launches; the "job" never takes the lock (it died)
        self.run_watch(self.at(40))
        sid = state.source_id(str(self.s.local_dir / NAME))
        entry = self.streams()[sid]
        self.assertEqual((entry["state"], entry["error"]), ("retry", watch.DEAD_JOB_REASON))
        self.assertEqual(entry["nextAttemptAt"], state.iso(self.at(55)), "detected at +40, retried 15 minutes later")

    def test_nothing_starts_while_a_clip_job_holds_the_lock(self):
        self.watch_until_copied()
        with state.flock(state.job_lock_path(self.cfg)) as held:
            self.assertTrue(held)
            self.assertEqual(self.run_watch(self.at(30)), 0)
        self.assertEqual(self.clips(), [])
        self.assertEqual(set(self.status()), STATUS_KEYS)

    def test_the_clip_job_refuses_to_run_while_another_holds_the_lock(self):
        source = str(self.tmp / "recording.mp4")
        Path(source).write_bytes(b"not used")
        lines: list[str] = []
        with mock.patch.object(clip_job, "process", side_effect=AssertionError("must not run")):
            with state.flock(state.job_lock_path(self.cfg)):
                self.assertEqual(clip_job.run(self.cfg, source, out=lines.append), 3)
        self.assertEqual(self.streams(), {})
        self.assertIn("Another clip job is running", lines[0])

    def test_backoff_for_a_failing_clip_job_ends_in_one_terminal_report(self):
        self.watch_until_copied()
        sid, at, job_lines = state.source_id(str(self.s.local_dir / NAME)), 30, []
        for attempt, delay in enumerate([15, 60, 240, None], start=1):
            self.run_watch(self.at(at))
            self.assertEqual(len(self.clips()), attempt, f"attempt {attempt} should launch at +{at}")
            with state.flock(state.job_lock_path(self.cfg)), mock.patch.object(state, "now", return_value=self.at(at)):
                clip_job.fail(self.cfg, sid, clip_job.JobError("The engine failed: nothing to clip"), job_lines.append)
            if delay is None:
                break
            self.assertEqual(self.streams()[sid]["nextAttemptAt"], state.iso(self.at(at + delay)))
            self.run_watch(self.at(at + delay - 1))
            self.assertEqual(len(self.clips()), attempt, "must not retry before the backoff time")
            at += delay
        self.assertEqual(self.out, [])
        self.run_watch(self.at(at + 10))
        self.run_watch(self.at(at + 20))
        self.assertEqual(len(self.out), 1, self.out)
        self.assertIn('Couldn\'t make shorts from "2026-12-12 20-01-33" after 4 tries: The engine failed', self.out[0])
        self.assertNotIn(state.MANUAL_PATH, self.out[0], "it is a local file: nothing to send")
        self.assertEqual(len(self.clips()), 4)
        self.assertEqual(self.entry()["state"], "done")

    def test_the_manual_path_is_offered_only_when_nothing_was_made_from_a_link(self):
        clips = [{"recordId": "9001"}, {"recordId": None}]
        cases = {"yt-AAAAAAAAAAA": ("https://www.youtube.com/watch?v=AAAAAAAAAAA", []),
                 "yt-BBBBBBBBBBB": ("https://www.youtube.com/watch?v=BBBBBBBBBBB", clips),
                 "file-0123456789ab": ("/recordings/stream.mp4", [])}
        with state.ledger_update(self.cfg) as ledger:
            for sid, (source, made) in cases.items():
                entry = state.get_or_create(ledger, sid, source, sid)
                entry.update(attempts=4, clips=made)
                state.record_failure(entry, "it broke", self.at(0), self.cfg["retryDelaysMinutes"])
        self.run_watch(self.at(0))
        self.assertEqual(len(self.out), 3)
        by_title = {line.split('"')[1]: line for line in self.out}
        self.assertTrue(by_title["yt-AAAAAAAAAAA"].endswith(state.MANUAL_PATH))
        self.assertNotIn(state.MANUAL_PATH, by_title["yt-BBBBBBBBBBB"])
        self.assertIn("1 short is already in the review queue.", by_title["yt-BBBBBBBBBBB"])
        self.assertNotIn(state.MANUAL_PATH, by_title["file-0123456789ab"])

    def test_the_report_says_once_how_many_shorts_were_held_and_why(self):
        held = [{"recordId": None, "held": {"what": "copy", "why": "the caption scores 33 on the humanizer"}}] * 2
        with state.ledger_update(self.cfg) as ledger:
            entry = state.get_or_create(ledger, "file-0123456789ab", "/recordings/stream.mp4", "Stream A")
            entry.update(state="queued", shorts=6, finishedAt=state.iso(self.at(0)), clips=[{"recordId": str(i)} for i in range(6)] + held)
        self.run_watch(self.at(0))
        self.run_watch(self.at(10))
        self.assertEqual(self.out, ['6 shorts from "Stream A" are ready in the review queue; 2 held because their copy '
                                    "didn't pass the checks."])
        self.assertEqual(self.status()["recent"][0]["reason"], "2 held because their copy didn't pass the checks")

    # -- launches ----------------------------------------------------------------------
    def test_the_clip_job_is_a_detached_user_unit_with_a_clean_environment(self):
        with mock.patch.dict("os.environ", FAKE_KEYS):
            cmd = watch.launch_command("/<dataDir>/recordings/stream.mp4", self.config_path, T0)
        self.assertEqual(cmd[:4], ["/usr/bin/systemd-run", "--user", "--collect", "--quiet"])
        self.assertEqual(cmd[cmd.index("/usr/bin/env") + 1], "-i")
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", cmd)
        self.assertIn(str(watch.CLIP_JOB), cmd)
        self.assertEqual(cmd[-4:], ["--source", "/<dataDir>/recordings/stream.mp4", "--config", str(self.config_path)])
        self.assertEqual(secret_names(part.split("=", 1)[0] for part in cmd if "=" in part), [])
        self.assertFalse([value for value in FAKE_KEYS.values() if value in " ".join(cmd)])

    def test_the_copy_job_is_a_detached_user_unit_with_a_clean_environment_and_a_time_limit(self):
        with mock.patch.dict("os.environ", FAKE_KEYS):
            cmd = watch.pull_command("a key with spaces", self.config_path, T0)
        self.assertEqual(cmd[:4], ["/usr/bin/systemd-run", "--user", "--collect", "--quiet"])
        self.assertIn(f"--property=RuntimeMaxSec={watch.PULL_RUNTIME_MAX_SECONDS}", cmd)
        self.assertEqual(cmd[cmd.index("/usr/bin/env") + 1], "-i")
        self.assertEqual(cmd[-4:-2], [str(watch.PULL_JOB), "--key=a key with spaces"])
        self.assertEqual(secret_names(part.split("=", 1)[0] for part in cmd if "=" in part and not part.startswith("--key=")), [])
        self.assertFalse([value for value in FAKE_KEYS.values() if value in " ".join(cmd)])

    def test_a_copy_job_that_cannot_be_started_shows_in_the_status_and_is_tried_again(self):
        self.put()
        self.launch_result = (1, "Failed to connect to bus")
        self.run_watch(self.at(0))
        self.assertIn("The recording copy couldn't be started", self.status()["lastError"])
        self.assertEqual(self.out, [])
        self.launch_result = (0, "")
        self.run_watch(self.at(10))
        self.assertEqual(self.pulls(), [KEY, KEY])
        self.assertIsNone(self.status()["lastError"])

    # -- YouTube is gone from the watcher --------------------------------------------------
    def test_no_yt_dlp_or_cookie_use_is_left_in_the_watcher_path(self):
        forbidden = ("yt_dlp", "yt-dlp", "ytdlp", "cookie", "youtube", "watch_url")
        for name in ("watch.py", "recordings.py", "pull_recording.py"):
            for token in code_tokens(SHORTS / name):
                self.assertFalse([word for word in forbidden if word in token.lower()], f"{name} uses {token!r}")
        self.assertFalse(hasattr(watch, "ytdlp"))
        self.assertFalse(hasattr(watch, "list_streams"))

    def test_a_whole_watcher_flow_starts_no_yt_dlp_and_reads_no_cookies(self):
        commands: list[str] = []
        real_run = subprocess.run

        def spy(cmd, *args, **kwargs):
            commands.append(" ".join(str(part) for part in cmd))
            return real_run(cmd, *args, **kwargs)

        self.cfg["ytdlp"] = {"cookiesFromBrowser": "firefox:/nowhere"}  # the watcher must ignore even a configured cookie profile
        with mock.patch.object(subprocess, "run", spy):
            self.watch_until_copied()
            self.run_watch(self.at(30))
            self.finish_clip_job(35)
            self.run_watch(self.at(40))
        joined = "\n".join(commands + [" ".join(c) for c in self.launches])
        for forbidden in ("yt_dlp", "yt-dlp", "cookies", "youtube"):
            self.assertNotIn(forbidden, joined)
        self.assertTrue(commands, "the spy saw the ffprobe verification")

    def test_the_replay_step_gets_no_listing_and_no_youtube_lookup(self):
        captured = {}

        def fake_run_step(cfg, listing, at, video_status, out):
            captured.update(listing=listing, answer=video_status("AAAAAAAAAAA"))
            return None

        with mock.patch.object(watch.replay_cleanup, "run_step", side_effect=fake_run_step):
            self.assertEqual(self.run_watch(self.at(0)), 0)
        self.assertEqual(captured, {"listing": [], "answer": {}})

    # -- the dry run ------------------------------------------------------------------------
    def dry(self, at: datetime) -> tuple[int, list[str]]:
        lines: list[str] = []
        return watch.dry_run(self.cfg, at=at, out=lines.append), lines

    def test_dry_run_says_what_it_would_copy_and_clip_and_writes_nothing(self):
        self.put()
        newest = "2026-12-12 21-59-00.mp4"
        self.put(newest, b"o" * 5000, self.at(-1))
        code, lines = self.dry(self.at(0))
        self.assertEqual(code, 0)
        self.assertIn("2 recording(s) on 127.0.0.1", lines[0])
        self.assertTrue(any(newest in line and "waits until the recording has been unchanged for 15 min" in line for line in lines), lines)
        self.assertTrue(any(NAME in line and "later: one copy at a time" in line for line in lines), "the older recording waits for another day")
        self.assertIn("a copy job waits for a new or growing recording", "\n".join(lines))
        self.assertEqual(lines[-2:], [f"Would start the copy job for {newest}.", "Would start no clip job."])
        # a ledger that has seen it unchanged for 20 minutes: a real run's copy job would copy at once
        with recordings.update(self.cfg) as ledger:
            recordings.observe(ledger, recordings.select(recordings.list_remote(self.s), self.s), self.at(-20))
        before = (Path(self.cfg["dataDir"]) / "recordings.json").read_bytes()
        code, lines = self.dry(self.at(0))
        self.assertRegex("\n".join(lines), rf"{newest}  \(\d+ MiB\)  START COPY JOB: unchanged for 20 min")
        self.assertEqual(lines[-2:], [f"Would start the copy job for {newest}.", "Would start no clip job."])
        self.assertEqual((Path(self.cfg["dataDir"]) / "recordings.json").read_bytes(), before, "nothing was written")
        self.assertEqual(self.launches, [])

    def test_dry_run_would_start_the_clip_job_for_a_verified_copy_and_skips_a_clipped_one(self):
        self.watch_until_copied()
        code, lines = self.dry(self.at(30))
        self.assertIn("START CLIP JOB: the copy is verified", "\n".join(lines))
        self.assertEqual(lines[-1], f"Would start a clip job for {NAME}.")
        self.run_watch(self.at(30))
        self.finish_clip_job(35)
        self.run_watch(self.at(40))
        code, lines = self.dry(self.at(50))
        self.assertIn("skip: already clipped (queued); never copied again", "\n".join(lines))
        self.assertEqual(lines[-2:], ["Would start no copy job.", "Would start no clip job."])

    def test_dry_run_with_a_sleeping_pc_is_a_plain_message_and_not_a_failure(self):
        self.share.stop()
        code, lines = self.dry(self.at(0))
        self.assertEqual(code, 0)
        self.assertIn("the recording PC isn't answering", lines[0])
        self.assertFalse(Path(self.cfg["dataDir"]).exists(), "a dry run creates nothing")

    def test_dry_run_says_so_while_a_copy_job_is_already_waiting_or_copying(self):
        self.put()
        self.run_watch(self.at(0))  # creates pull.lock and the ledger
        with state.flock(recordings.pull_lock_path(self.cfg)):  # the launched copy job is settling right now
            code, lines = self.dry(self.at(1))
        self.assertEqual(code, 0)
        text = "\n".join(lines)
        self.assertIn("a copy job is already running", text)
        self.assertNotIn("START COPY JOB", text)
        self.assertEqual(lines[-2:], ["Would start no copy job (one is already running).", "Would start no clip job."])

    def test_dry_run_through_the_command_line_writes_nothing_and_starts_nothing(self):
        self.put()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(watch.main(["--dry-run", "--config", str(self.config_path)]), 0)
        self.assertIn(NAME, buffer.getvalue())
        self.assertFalse(Path(self.cfg["dataDir"]).exists())
        self.assertEqual(self.launches, [])

    def test_the_watcher_refuses_a_config_without_a_usable_recordings_block(self):
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        del raw["recordings"]
        self.config_path.write_text(json.dumps(raw), encoding="utf-8")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(watch.main(["--config", str(self.config_path)]), 1)
        self.assertIn("Shorts watcher failed: recordings must be an object", buffer.getvalue())


class NoShareTest(unittest.TestCase):
    """`recordings.baseUrl` empty, as in the shipped example: there is no recording share (the recordings are on this
    machine and clipped with clip_job.py --source <file>). The watcher skips every step of the share and keeps the
    rest: dead clip jobs, retries of recording files, reports, replay clean-up, the gold set and the status file."""

    SHARE_FILES = ("recordings.json", "recordings.lock", "pull.lock")

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-noshare-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg, self.config_path = make_config(self.tmp, recordings={"baseUrl": ""})
        self.data = Path(self.cfg["dataDir"])
        self.launches: list[list[str]] = []
        patcher = mock.patch.object(watch, "systemd_run", side_effect=lambda cmd: self.launches.append(cmd) or (0, ""))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.source = str(self.tmp / "stream.mp4")

    def main(self, *args: str) -> tuple[int, str]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = watch.main([*args, "--config", str(self.config_path)])
        return code, buffer.getvalue()

    def add_source(self, source: str, title: str, **fields) -> str:
        sid = state.source_id(source)
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, sid, source, title).update(fields)
        return sid

    def failed(self, source: str) -> str:
        """A clip job that failed half an hour ago: its first retry (15 minutes) is due now."""
        sid = self.add_source(source, "My stream")
        before = state.now() - timedelta(minutes=30)
        with state.ledger_update(self.cfg) as ledger:
            entry = ledger["sources"][sid]
            state.begin_attempt(entry, before)
            state.record_failure(entry, "the engine stopped", before, self.cfg["retryDelaysMinutes"])
        return sid

    def clips(self) -> list[str]:
        return [cmd[cmd.index("--source") + 1] for cmd in self.launches if "--source" in cmd]

    def assert_share_untouched(self) -> None:
        self.assertEqual([name for name in self.SHARE_FILES if (self.data / name).exists()], [],
                         "with no share the watcher never creates the share's files")

    def test_a_run_retries_a_failed_recording_file_and_writes_the_status(self):
        self.failed(self.source)
        self.assertEqual(self.main(), (0, ""))
        self.assertEqual(self.clips(), [self.source], "the due retry is started")
        status = json.loads((self.data / "pipeline-status.json").read_text(encoding="utf-8"))
        self.assertEqual(set(status), STATUS_KEYS)
        self.assertEqual(status["job"]["title"], "My stream")
        self.assert_share_untouched()

    def test_a_run_counts_a_dead_clip_job_and_reports_a_finished_source_once(self):
        dead = self.add_source(self.source, "Dead stream", state="running", attempts=1, startedAt=state.iso(state.now()))
        self.add_source(str(self.tmp / "done.mp4"), "Done stream", state="queued", shorts=2, reported=False,
                        clips=[{"recordId": "1"}, {"recordId": "2"}], finishedAt=state.iso(state.now()))
        code, out = self.main()
        self.assertEqual((code, out), (0, '2 shorts from "Done stream" are ready in the review queue\n'))
        entry = state.read_ledger(self.cfg)["sources"][dead]
        self.assertEqual((entry["state"], entry["error"]), ("retry", watch.DEAD_JOB_REASON), "a dead job is a failed try")
        self.assertEqual(self.main(), (0, ""), "each report is said once")
        self.assertEqual(self.launches, [], "the retry is not due yet")
        self.assert_share_untouched()

    def test_a_link_source_is_never_retried_by_the_watcher(self):
        self.failed("https://www.youtube.com/watch?v=AAAAAAAAAAA")
        self.assertEqual(self.main(), (0, ""))
        self.assertEqual(self.launches, [], "a link is rerun by hand with clip_job.py --source")

    def test_replay_clean_up_and_the_gold_set_still_run(self):
        with mock.patch.object(watch.replay_cleanup, "run_step", return_value=None) as replay, \
                mock.patch.object(watch.gold_set, "run_step", return_value="the gold set said so") as gold:
            self.assertEqual(self.main(), (0, ""))
        self.assertEqual((replay.call_count, gold.call_count), (1, 1))
        status = json.loads((self.data / "pipeline-status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["lastError"], "the gold set said so")

    def test_the_dry_run_says_there_is_no_share_names_a_due_retry_and_writes_nothing(self):
        code, out = self.main("--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("No recording share is set (recordings.baseUrl is empty)", out)
        self.assertTrue(out.endswith("Would start no clip job.\n"), out)
        self.assertFalse(self.data.exists(), "a dry run creates nothing")
        self.failed(self.source)
        before = sorted(path.name for path in self.data.iterdir())
        code, out = self.main("--dry-run")
        self.assertEqual(code, 0)
        self.assertIn(f"Would retry the clip job for {self.source} (its last try failed: the engine stopped).", out)
        self.assertEqual(sorted(path.name for path in self.data.iterdir()), before, "nothing was written")
        self.assertEqual(self.launches, [])
        with state.flock(state.job_lock_path(self.cfg)):  # a clip job is running
            code, out = self.main("--dry-run")
        self.assertTrue(out.endswith("Would start no clip job (one is running).\n"), out)

    def test_the_shipped_example_config_passes_the_dry_run(self):
        self.use_example()
        code, out = self.main("--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("No recording share is set", out)
        self.assertFalse((self.tmp / "example-data").exists())

    def test_a_run_on_the_shipped_example_config_says_nothing_and_records_no_error(self):
        self.use_example()
        self.assertEqual(self.main(), (0, ""))
        status = json.loads((self.tmp / "example-data" / "pipeline-status.json").read_text(encoding="utf-8"))
        self.assertIsNone(status["lastError"], "a switched-off step is not an error")

    def use_example(self) -> None:
        """The shipped config.example.json, as copied, with its data folders in the test's temp folder."""
        raw = json.loads((SHORTS / "config.example.json").read_text(encoding="utf-8"))
        raw.update(dataDir=str(self.tmp / "example-data"), mediaRoot=str(self.tmp / "example-media"))
        self.config_path.write_text(json.dumps(raw), encoding="utf-8")


class PullCommandLineTest(ShareCase):
    """pull_recording.py as the detached unit runs it: its own process, a clean environment."""

    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        env = state.child_env()
        return subprocess.run(["/usr/bin/python3", "-B", str(SHORTS / "pull_recording.py"), *args], env=env, capture_output=True,
                              text=True, timeout=120)

    def main_in_process(self, *args: str) -> int:
        """pull_recording.main on a fake clock and sleep, at a wall-clock time when the recording is already quiet:
        nothing here may wait for real time."""
        fake = FakeClock()
        with mock.patch.object(state, "now", return_value=T0 + timedelta(seconds=self.s.quiet_seconds + 120)):
            return pull_recording.main([f"--key={KEY}", "--config", str(self.config_path), *args], clock=fake.clock, sleep=fake.sleep)

    def test_the_command_line_copies_verifies_and_then_starts_the_one_clip_job(self):
        self.put()
        self.ready()
        launches: list[list[str]] = []
        with mock.patch.object(watch, "systemd_run", side_effect=lambda cmd: launches.append(cmd) or (0, "")):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self.assertEqual(self.main_in_process(), 0)
        self.assertEqual(buffer.getvalue().strip().splitlines(), [f"Recording {KEY}: pulled.", "Clip job started."])
        self.assertEqual(self.entry()["state"], "clipping")
        self.assertEqual([cmd[cmd.index("--source") + 1] for cmd in launches], [str(self.s.local_dir / NAME)])

    def test_a_clip_job_that_cannot_be_started_from_the_copy_job_is_left_for_the_next_watcher_run(self):
        self.put()
        self.ready()
        buffer = io.StringIO()
        with mock.patch.object(watch, "start_clip_after_pull", side_effect=OSError("no bus")), contextlib.redirect_stdout(buffer):
            self.assertEqual(self.main_in_process(), 1)
        self.assertIn("the next watcher run starts it", buffer.getvalue())
        self.assertEqual(self.entry()["state"], "pulled", "the verified copy is safe and still waits for its clip job")

    def test_a_retired_ytdlp_runtime_path_does_not_stop_the_copy_job_or_the_watcher(self):
        """Neither the copy job nor the watcher uses yt-dlp, so its JS runtime path is none of their business."""
        self.put()
        self.ready()
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        raw["ytdlp"] = {"jsRuntimeNode": "/retired/runtime/node/bin/node"}
        self.config_path.write_text(json.dumps(raw), encoding="utf-8")
        with mock.patch.object(watch, "systemd_run", return_value=(0, "")), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.main_in_process(), 0)
            self.assertEqual(watch.main(["--dry-run", "--config", str(self.config_path)]), 0)
        self.assertEqual(self.entry()["state"], "clipping")

    def test_the_command_line_refuses_while_another_copy_runs_and_a_bad_config(self):
        self.put()
        self.ready()
        with state.flock(recordings.pull_lock_path(self.cfg)):
            self.assertEqual(self.run_cli(f"--key={KEY}", "--config", str(self.config_path)).returncode, 3)
        self.config_path.write_text("{}", encoding="utf-8")
        self.assertEqual(self.run_cli(f"--key={KEY}", "--config", str(self.config_path)).returncode, 2)

    def test_an_unexpected_error_is_logged_and_counted_not_retried_quietly_for_ever(self):
        self.put()
        self.ready()
        with mock.patch.object(recordings, "pull", side_effect=RuntimeError("boom")):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.main_in_process(), 1)
        log = Path(self.cfg["dataDir"]) / "logs" / recordings.ERROR_LOG
        self.assertIn("RuntimeError: boom", log.read_text(encoding="utf-8"))

    def test_an_unexpected_error_while_copying_is_a_counted_failure(self):
        self.put()
        self.ready()
        with recordings.update(self.cfg) as ledger:
            ledger["files"][KEY]["state"] = "pulling"
        recordings.pull_crashed(self.cfg, KEY, T0)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("retry", 1))
        self.assertIn("unexpected error", entry["error"])


if __name__ == "__main__":
    unittest.main()
