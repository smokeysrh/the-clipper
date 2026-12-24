"""The copy job on a once-a-day watcher: it, not a later watcher run, waits for a recording to stop
growing, waits out the PC sleeping, resumes dropped copies, and starts the clip job itself.

The job's clock and sleep are fakes (recording_fixtures.FakeClock), so a night of waiting takes milliseconds; the
share is the local fake (fake_recordings.py). No real PC, systemd, YouTube or Claude call is made.
"""

from __future__ import annotations

import unittest
from datetime import timedelta
from unittest import mock

from recording_fixtures import KEY, NAME, T0, FakeClock, ShareCase
from stream_fixtures import state

import pull_recording
import recordings
import watch

OTHER = "2026-12-12 21-30-00.mp4"
OTHER_KEY = "2026-12-12 21-30-00"
LATER = "2026-12-12 22-30-00.mp4"
LATER_KEY = "2026-12-12 22-30-00"
HOUR = 3600


class NextCandidateTest(ShareCase):
    def test_a_new_recording_is_a_candidate_before_it_is_quiet_but_not_ready(self):
        self.put()
        self.observe(T0)
        ledger = recordings.read_ledger(self.cfg)
        self.assertIsNone(recordings.next_pull(ledger, T0, self.s), "not ready: it was only just seen")
        self.assertEqual(recordings.next_candidate(ledger, T0, self.s), KEY, "but the copy job is started for it, and it waits")

    def test_nothing_is_a_candidate_for_a_tiny_file_a_busy_copy_or_a_retry_that_is_not_due(self):
        self.put(NAME, b"tiny")
        self.observe(T0)
        self.assertIsNone(recordings.next_candidate(recordings.read_ledger(self.cfg), T0, self.s))
        self.put(OTHER, b"b" * 5000)
        self.put(LATER, b"c" * 5000, T0 - timedelta(minutes=30))
        self.observe(T0)
        ledger = recordings.read_ledger(self.cfg)
        self.assertEqual(recordings.next_candidate(ledger, T0, self.s), LATER_KEY, "newest first: the most recent stream")
        ledger["files"][LATER_KEY]["state"] = "pulled"
        self.assertIsNone(recordings.next_candidate(ledger, T0, self.s), "a verified copy still waits for its clip job: the next one is not started")
        ledger["files"][LATER_KEY]["state"] = "pulling"
        self.assertIsNone(recordings.next_candidate(ledger, T0, self.s), "one copy at a time")
        ledger["files"][LATER_KEY].update(state="retry", nextAttemptAt=state.iso(T0 + timedelta(hours=1)))
        self.assertEqual(recordings.next_candidate(ledger, T0, self.s), OTHER_KEY, "its retry time has not come: the older recording goes")
        self.assertEqual(recordings.next_candidate(ledger, T0 + timedelta(hours=2), self.s), LATER_KEY, "due again: newest first")

    def test_the_newest_uncopied_recording_is_picked_and_an_older_one_only_when_nothing_newer_is_left(self):
        self.put(OTHER, b"b" * 5000, T0 - timedelta(hours=30))  # missed yesterday
        self.put(LATER, b"c" * 5000, T0 - timedelta(hours=1))  # last night's stream
        self.observe(T0)
        ledger = recordings.read_ledger(self.cfg)
        self.assertEqual(recordings.next_candidate(ledger, T0, self.s), LATER_KEY, "one per daily run: the most recent")
        ledger["files"][LATER_KEY]["state"] = "done"
        self.assertEqual(recordings.next_candidate(ledger, T0, self.s), OTHER_KEY, "a day with no new stream catches up")
        lines, pull_key, _clip = recordings.describe(recordings.read_ledger(self.cfg), T0, self.s)
        self.assertEqual(pull_key, LATER_KEY)
        self.assertEqual(len(lines), 2)

    def test_the_dry_run_text_does_not_start_a_copy_job_while_one_is_running(self):
        self.put()
        self.observe(T0)
        lines, pull_key, _clip = recordings.describe(recordings.read_ledger(self.cfg), T0, self.s, copy_running=True)
        self.assertIsNone(pull_key)
        self.assertIn("a copy job is already running", lines[0])
        self.assertNotIn("START COPY JOB", lines[0])


class SettleTest(ShareCase):
    """`pull` on a recording that is not quiet yet: the job waits (looking every minute), then copies."""

    def run_job(self, fake: FakeClock, **kwargs) -> str:
        return recordings.pull(self.cfg, KEY, at=T0, clock=fake.clock, sleep=fake.sleep, idle_check_seconds=60, **kwargs)

    def first_copy_second(self, fake: FakeClock) -> list[float]:
        """Fills the list with the job's clock at the moment the first byte of the recording is asked for."""
        moments: list[float] = []
        self.share.on_chunk = lambda *_: moments.append(fake.seconds) if not moments else None
        return moments

    def test_a_just_seen_recording_is_copied_only_after_a_full_quiet_period_in_one_job(self):
        data = self.put()
        self.observe(T0)
        fake = FakeClock()
        moments = self.first_copy_second(fake)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], self.s.quiet_seconds, "no byte was fetched before 15 quiet minutes")
        self.assertLess(moments[0], self.s.quiet_seconds + 120)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        self.assertEqual(self.entry()["state"], "pulled")

    def test_a_change_while_waiting_restarts_the_quiet_period(self):
        data = self.put()
        self.observe(T0)
        changed = []

        def stream_still_running(now: float) -> None:
            if now >= 300 and not changed:
                changed.append(now)
                self.share.put(NAME, data, T0 + timedelta(minutes=5))  # OBS wrote again at +5 min

        fake = FakeClock(stream_still_running)
        moments = self.first_copy_second(fake)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], changed[0] + self.s.quiet_seconds, "the clock restarted at the change")

    def test_nothing_is_fetched_while_another_recording_is_still_being_written(self):
        self.put()
        self.put(OTHER, b"o" * 5000)
        self.observe(T0)
        wrote = []

        def next_stream(now: float) -> None:
            if now >= 600 and not wrote:
                wrote.append(now)
                self.share.put(OTHER, b"o" * 6000, T0 + timedelta(minutes=10))

        fake = FakeClock(next_stream)
        moments = self.first_copy_second(fake)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], wrote[0] + self.s.quiet_seconds, "its upload belongs to the live stream")

    def test_a_pc_that_sleeps_through_the_night_is_waited_out_without_counting_anything(self):
        data = self.put()
        self.observe(T0)
        port = self.share.port
        woke = []

        def night(now: float) -> None:
            if now >= 300 and self.share.server is not None and not woke:
                self.share.stop()  # the PC goes to sleep while the job waits for the recording to settle
            elif now >= 8 * HOUR and self.share.server is None:
                woke.append(now)
                self.share.start(port)

        fake = FakeClock(night)
        moments = self.first_copy_second(fake)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], 8 * HOUR, "copied once the PC woke up, not a day later")
        entry = self.entry()
        self.assertEqual((entry["attempts"], entry["error"]), (0, None), "a night of sleep is not a failure")
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_pc_that_never_comes_back_ends_the_job_quietly(self):
        self.put()
        self.observe(T0)
        fake = FakeClock(lambda now: self.share.stop() if self.share.server is not None else None)  # away from the first wait on
        with mock.patch.object(recordings, "SETTLE_MAX_SECONDS", 600):
            self.assertEqual(self.run_job(fake), recordings.OUTCOME_OFFLINE)
        self.assertEqual((self.entry()["state"], self.entry()["attempts"]), ("watching", 0))

    def test_a_recording_that_never_stops_growing_ends_the_job_quietly_and_copies_nothing(self):
        self.put()
        self.observe(T0)
        sizes = iter(range(5000, 10 ** 6, 100))

        def always_growing(now: float) -> None:
            self.share.put(NAME, b"g" * next(sizes), T0 + timedelta(seconds=now))

        fake = FakeClock(always_growing)
        with mock.patch.object(recordings, "SETTLE_MAX_SECONDS", 1200):
            self.assertEqual(self.run_job(fake), recordings.OUTCOME_PAUSED)
        self.assertEqual(self.share.gets(), [], "not one byte of a growing recording was fetched")
        self.assertEqual(self.entry()["state"], "watching")

    def test_a_stream_that_started_since_the_ledger_was_written_is_waited_out_before_any_byte_is_fetched(self):
        """The ledger says this recording is quiet, but a new stream began on the PC after it was last written."""
        data = self.put()
        self.ready()  # quiet in the ledger
        later = T0 + timedelta(hours=1)
        self.put(OTHER, b"o" * 5000, later)  # the next stream: on the PC, not in the ledger yet
        fake = FakeClock()
        moments = self.first_copy_second(fake)
        self.assertEqual(recordings.pull(self.cfg, KEY, at=later, clock=fake.clock, sleep=fake.sleep, idle_check_seconds=60),
                         recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], self.s.quiet_seconds, "nothing was fetched while the new stream was the live upload")
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        self.assertIn(OTHER_KEY, recordings.read_ledger(self.cfg)["files"], "the fresh listing was recorded")

    def test_a_recording_that_changed_since_the_ledger_was_written_is_waited_for_too(self):
        data = self.put()
        self.ready()
        later = T0 + timedelta(hours=1)
        self.share.put(NAME, data, later)  # same bytes, written again: OBS finalising the file
        fake = FakeClock()
        moments = self.first_copy_second(fake)
        self.assertEqual(recordings.pull(self.cfg, KEY, at=later, clock=fake.clock, sleep=fake.sleep, idle_check_seconds=60),
                         recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], self.s.quiet_seconds)

    def test_a_recording_that_leaves_the_pc_while_waiting_is_forgotten(self):
        self.put()
        self.observe(T0)
        fake = FakeClock(lambda now: self.share.remove(NAME) if now >= 300 else None)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_GONE)
        self.assertNotIn(KEY, recordings.read_ledger(self.cfg)["files"])

    def test_a_recording_that_is_already_quiet_is_copied_at_once_without_any_waiting(self):
        self.put()
        self.ready()
        fake = FakeClock()
        self.assertEqual(recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1), clock=fake.clock, sleep=fake.sleep),
                         recordings.OUTCOME_PULLED)
        self.assertEqual(fake.seconds, 0)


class PullUntilDoneTest(ShareCase):
    """The job resumes by itself after the link drops or the PC sleeps; it does not wait for tomorrow's watcher run."""

    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(state, "now", return_value=T0 + timedelta(hours=1))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, fake: FakeClock, **kwargs) -> str:
        return pull_recording.pull_until_done(self.cfg, KEY, clock=fake.clock, sleep=fake.sleep, poll_seconds=60, **kwargs)

    def during_the_copy(self, fake: FakeClock, event) -> list[int]:
        """Runs `event` (the PC's folder changes) once, at the first piece of the copy, and only then lets the copy's own
        60-second check come due (the fake clock starts ticking), so the check is certain to see it."""
        fired: list[int] = []

        def on_piece(*_args) -> None:
            if not fired:
                fired.append(1)
                event()
                fake.tick = 61

        self.share.on_chunk = on_piece
        return fired

    def test_a_dropped_copy_resumes_in_the_same_job(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 2
        fake = FakeClock()
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        self.assertEqual(len([g for g in self.share.gets() if g[2]]), 1 + len(recordings.sample_spans(len(data))),
                         "one resuming ranged read, then the verification samples")

    def test_his_pc_going_to_sleep_mid_copy_costs_the_night_not_a_day(self):
        data = self.put()
        self.ready()
        port = self.share.port
        self.share.drop_after = len(data) // 3

        def night(now: float) -> None:
            if now >= 8 * HOUR:
                if self.share.server is None:
                    self.share.start(port)
            elif self.share.server is not None:
                self.share.stop()

        fake = FakeClock(night)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(fake.seconds, 8 * HOUR)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"], entry["error"]), ("pulled", 0, None))

    def test_a_share_that_keeps_dropping_at_the_same_byte_still_ends_in_a_counted_failure(self):
        self.put()
        self.ready()

        def drop_again(_now: float) -> None:
            self.share.drop_after = 0

        self.share.drop_after = 0
        fake = FakeClock(drop_again)
        with mock.patch.object(recordings, "MAX_STALLS", 3):
            self.assertEqual(self.run_job(fake), recordings.OUTCOME_OFFLINE)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("retry", 1))
        self.assertLess(fake.seconds, HOUR, "it gave up in minutes; it did not spin for a day")

    def test_the_job_stops_when_its_time_budget_is_used_up(self):
        self.put()
        self.ready()
        self.share.drop_after = 0
        self.share.stop()
        fake = FakeClock()
        self.assertEqual(self.run_job(fake, budget=2 * HOUR), recordings.OUTCOME_OFFLINE)
        self.assertEqual(self.entry()["state"], "watching", "the next watcher run starts a new job; nothing was counted")
        self.assertEqual(self.entry()["attempts"], 0)
        self.assertGreaterEqual(fake.seconds, 2 * HOUR, "it kept asking until the budget was used up")
        self.assertLess(fake.seconds, 3 * HOUR, "and then stopped")

    def test_a_pc_that_is_asleep_when_the_job_starts_is_waited_out_and_the_copy_costs_nothing_counted(self):
        data = self.put()
        self.observe(T0)
        port = self.share.port
        self.share.stop()

        def morning(now: float) -> None:
            if now >= 8 * HOUR and self.share.server is None:
                self.share.start(port)

        fake = FakeClock(morning)
        moments: list[float] = []
        self.share.on_chunk = lambda *_: moments.append(fake.seconds) if not moments else None
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertGreaterEqual(moments[0], 8 * HOUR, "copied once the PC woke up, not a day later")
        entry = self.entry()
        self.assertEqual((entry["attempts"], entry["error"], entry.get("stalls")), (0, None, None))
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_stream_that_starts_while_his_pc_sleeps_is_waited_out_after_it_wakes_before_the_copy_resumes(self):
        """Through the job: the copy was interrupted, the PC slept, and on waking a new stream is the live upload."""
        data = self.put()
        self.ready()
        port = self.share.port
        self.share.drop_after = len(data) // 3
        fake = FakeClock()
        woke_at = HOUR * 8
        grew_until = woke_at + 1800
        sizes = iter(range(5000, 10 ** 6, 100))
        chunks_after_waking: list[float] = []

        def night(now: float) -> None:
            if now < woke_at:
                if self.share.server is not None:
                    self.share.stop()
                return
            if self.share.server is None:
                self.share.start(port)
            if now <= grew_until:  # the new stream is being written all this time
                self.share.put(OTHER, b"o" * next(sizes), T0 + timedelta(hours=1, seconds=now))

        self.share.on_chunk = lambda *_: chunks_after_waking.append(fake.seconds) if fake.seconds >= woke_at else None
        fake.on_sleep = night
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertTrue(chunks_after_waking, "the rest of the copy was fetched after the PC woke up")
        self.assertGreaterEqual(min(chunks_after_waking), grew_until + self.s.quiet_seconds,
                                "not a byte while the new stream was growing: its upload is the live stream's")
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_second_stream_that_starts_mid_copy_pauses_it_and_the_same_job_finishes_it_afterwards(self):
        """PAUSED used to end the job until tomorrow's watcher run."""
        data = self.put()
        self.ready()
        fake = FakeClock()
        fired = self.during_the_copy(fake, lambda: self.share.put(OTHER, b"o" * 5000, T0 + timedelta(hours=1)))  # the next stream
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertTrue(fired, "the second stream did start during the copy")
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"], entry["error"]), ("pulled", 0, None))
        self.assertGreaterEqual(len([g for g in self.share.gets() if g[2]]), 1, "the paused copy was resumed with a ranged read")
        self.assertGreaterEqual(fake.seconds, self.s.quiet_seconds, "after waiting for the new stream to stop")

    def test_a_file_that_changes_during_the_copy_is_settled_and_copied_again_by_the_same_job(self):
        """CHANGED (OBS finalising the file as the copy runs) used to end the job until tomorrow's watcher run."""
        data = self.put()
        self.ready()
        fake = FakeClock()
        fired = self.during_the_copy(fake, lambda: self.share.put(NAME, data, T0 + timedelta(hours=2)))  # same bytes, new modified time
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PULLED)
        self.assertTrue(fired)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)
        self.assertEqual(self.entry()["mtime"], state.iso(T0 + timedelta(hours=2)), "it copied the file as it is now")
        self.assertGreaterEqual(fake.seconds, self.s.quiet_seconds, "after the quiet period restarted")

    def test_every_wait_inside_the_job_is_bounded_by_what_is_left_of_the_budget(self):
        """A PC that wakes at 21 h 55 m must not get a fresh 20 h settle window inside a 22 h job."""
        self.put()
        self.observe(T0 + timedelta(hours=1))  # just seen: not quiet, so the job settles
        port = self.share.port
        self.share.stop()
        sizes = iter(range(5000, 10 ** 7, 100))
        wake = 21 * HOUR + 55 * 60

        def morning_then_growing(now: float) -> None:
            if now >= wake:
                if self.share.server is None:
                    self.share.start(port)
                self.share.put(NAME, b"g" * next(sizes), T0 + timedelta(hours=1, seconds=now))

        fake = FakeClock(morning_then_growing)
        self.assertEqual(self.run_job(fake), recordings.OUTCOME_PAUSED)
        self.assertLess(fake.seconds, pull_recording.JOB_BUDGET_SECONDS + 10 * 60, "the job ended with its budget, not 20 h later")
        self.assertEqual(self.share.gets(), [], "and fetched nothing of a recording that never stopped growing")


class ClipAfterPullTest(ShareCase):
    """The copy job starts the clip job the moment its copy is verified: once, under the watcher's own guards."""

    def setUp(self) -> None:
        super().setUp()
        self.launches: list[list[str]] = []
        patcher = mock.patch.object(watch, "systemd_run", side_effect=lambda cmd: self.launches.append(cmd) or (0, ""))
        patcher.start()
        self.addCleanup(patcher.stop)

    def clips(self) -> list[str]:
        return [cmd[cmd.index("--source") + 1] for cmd in self.launches if "--source" in cmd]

    def test_a_verified_copy_gets_exactly_one_clip_job_even_if_asked_twice_or_by_the_watcher_too(self):
        self.put()
        self.ready()
        self.assertEqual(recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1)), recordings.OUTCOME_PULLED)
        at = T0 + timedelta(hours=2)
        self.assertTrue(watch.start_clip_after_pull(self.cfg, self.config_path, at=at))
        self.assertFalse(watch.start_clip_after_pull(self.cfg, self.config_path, at=at), "the second ask finds nothing to start")
        watch.run(self.cfg, self.config_path, at=at + timedelta(minutes=5), out=lambda _line: None)
        self.assertEqual(self.clips(), [str(self.s.local_dir / NAME)])
        self.assertEqual(self.entry()["state"], "clipping")

    def test_it_waits_for_a_running_watcher_run_instead_of_overlapping_it(self):
        self.put()
        self.ready()
        recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1))
        with mock.patch.object(state, "flock", wraps=state.flock) as flock:
            watch.start_clip_after_pull(self.cfg, self.config_path, at=T0 + timedelta(hours=2))
        locked = [call.args[0].name for call in flock.call_args_list]
        self.assertIn("watch.lock", locked, "it takes the watcher's own lock")

    def test_a_clip_job_that_is_already_running_leaves_the_copy_for_the_next_watcher_run(self):
        self.put()
        self.ready()
        recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1))
        with state.flock(state.job_lock_path(self.cfg)):  # yesterday's clip job still runs
            self.assertFalse(watch.start_clip_after_pull(self.cfg, self.config_path, at=T0 + timedelta(hours=2)))
        self.assertEqual((self.clips(), self.entry()["state"]), ([], "pulled"))
        watch.run(self.cfg, self.config_path, at=T0 + timedelta(hours=3), out=lambda _line: None)
        self.assertEqual(len(self.clips()), 1)


if __name__ == "__main__":
    unittest.main()
