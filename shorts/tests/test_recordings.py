"""Recording source tests: the listing, the quiet gate, the copy (resume, truncation, changes, pauses),
verification, and the once-only ledger. A local fake share (tests/fake_recordings.py, shaped like rclone's WebDAV
server) stands in for the recording PC; no real PC, Tailscale, YouTube, systemd or Claude call is made.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -B -m unittest discover -s shorts/tests -v
"""

from __future__ import annotations

import collections
import json
import shutil
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from recording_fixtures import KEY, NAME, SMALL_OVERLAP, T0, ShareCase, video_bytes
from stream_fixtures import FIXTURES, make_config, state

import recordings


class ListingTest(unittest.TestCase):
    def test_a_real_rclone_listing_gives_the_file_and_skips_the_folder(self):
        found = recordings.parse_listing((FIXTURES / "rclone-webdav-propfind.xml").read_bytes())
        self.assertEqual([(r.name, r.size) for r in found], [("2026-12-12 20-01-33.mp4", 3000000)])
        self.assertEqual(found[0].mtime, datetime(2026, 12, 12, 15, 54, 14, tzinfo=timezone.utc))

    def test_an_unsafe_or_unreadable_listing_is_refused(self):
        with self.assertRaises(recordings.RemoteError):
            recordings.parse_listing(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><D:multistatus xmlns:D="DAV:"/>')
        with self.assertRaises(recordings.RemoteError):
            recordings.parse_listing(b"not xml at all")

    def test_names_that_are_not_plain_file_names_are_never_used(self):
        for bad in ("../evil.mp4", "a/b.mp4", "a\\b.mp4", ".hidden.mp4", "x\x00.mp4", "", " lead.mp4", "..", "x" * 300 + ".mp4"):
            self.assertFalse(recordings.safe_name(bad), repr(bad))
        self.assertTrue(recordings.safe_name("2026-12-12 20-01-33.mp4"))

    def test_a_listing_entry_with_an_unsafe_name_is_dropped(self):
        xml = (FIXTURES / "rclone-webdav-propfind.xml").read_text(encoding="utf-8")
        row = xml[xml.index("<D:response><D:href>/2026"):xml.index("</D:multistatus>")]
        hidden = row.replace("/2026-12-12%2020-01-33.mp4", "/.hidden.mp4")
        names = [r.name for r in recordings.parse_listing((xml.replace("</D:multistatus>", hidden + "</D:multistatus>")).encode("utf-8"))]
        self.assertEqual(names, ["2026-12-12 20-01-33.mp4"])

    def test_select_keeps_wanted_recent_recordings_and_prefers_mp4_over_mkv_of_the_same_name(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg, _ = make_config(tmp, recordings={"notBefore": "2026-12-01T00:00:00Z"})
        s = recordings.settings(cfg)
        new, old = datetime(2026, 12, 10, tzinfo=timezone.utc), datetime(2026, 11, 1, tzinfo=timezone.utc)
        chosen = recordings.select([
            recordings.Remote("A 1.mkv", 10, new), recordings.Remote("a 1.MP4", 10, new),  # same recording, two containers
            recordings.Remote("old.mp4", 10, old), recordings.Remote("notes.txt", 10, new), recordings.Remote("B.mkv", 10, new)], s)
        self.assertEqual(sorted(r.name for r in chosen.values()), ["B.mkv", "a 1.MP4"])


class SettingsTest(unittest.TestCase):
    def config(self, **recordings_cfg) -> dict:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        return make_config(tmp, recordings=recordings_cfg)[0]

    def bad(self, message: str, **recordings_cfg) -> None:
        with self.assertRaisesRegex(state.ConfigError, message):
            recordings.settings(self.config(**recordings_cfg))

    def test_the_share_must_be_on_this_machine_tailscale_or_a_private_network(self):
        refused = "must point at this machine, a Tailscale address .* public addresses are refused"
        url = "http://{}:8788/".format
        # each allowed range at both of its edges, and the public address just outside each edge
        inside, outside = [], []
        for network in recordings.PRIVATE_SHARE_NETWORKS:
            inside += [network.network_address + 1, network.broadcast_address - 1]
            outside += [network.network_address - 1, network.broadcast_address + 1]
        for public in ([url(address) for address in outside]
                       + ["http://203.0.113.9:8788/", "http://[2001:db8::1]:8788/", "http://my-desktop:8788/",
                          "http://share.example.com:8788/", "http://ts.net:8788/", "http://evil.ts.net.example.com:8788/",
                          "http://local:8788/", "http://box.local.example.com:8788/", "http://localhost.example.com:8788/",
                          "http://my-localhost:8788/"]):
            with self.subTest(public=public):
                self.bad(refused, baseUrl=public)
        self.bad("baseUrl", baseUrl="https://127.0.0.1:8788/")
        self.bad("baseUrl", baseUrl="http://user:pw@127.0.0.1:8788/")
        self.bad("baseUrl", baseUrl="http://127.0.0.1/")
        for allowed, host in ([(url(address), str(address)) for address in inside]
                              + [("http://127.0.0.1:8788/", "127.0.0.1"), ("http://[::1]:8788/", "::1"),
                                 ("http://localhost:8788/", "localhost"), ("http://LocalHost:8788/", "localhost"),
                                 ("http://stream-pc.tail1234.ts.net:8788/", "stream-pc.tail1234.ts.net"),
                                 ("http://Stream-PC.local:8788/", "stream-pc.local")]):
            with self.subTest(allowed=allowed):
                try:
                    found = recordings.settings(self.config(baseUrl=allowed)).host
                except state.ConfigError as error:  # a refusal is this test's failure, not a crash
                    found = f"refused: {error}"
                self.assertEqual(found, host)
        self.assertEqual([str(network) for network in recordings.PRIVATE_SHARE_NETWORKS],
                         ["100.64.0.0/10", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"])

    def test_other_keys_are_checked(self):
        self.bad("unknown key", surprise=1)
        self.bad("notBefore", notBefore="yesterday")
        self.bad("quietSeconds", quietSeconds=30)
        self.bad("extensions", extensions=["mp4"])
        self.bad("localDir", localDir="relative/dir")
        self.bad("minBytes", minBytes=-1)

    def test_the_shipped_config_has_a_safe_default(self):
        shipped = json.loads((Path(recordings.__file__).parent / "config.example.json").read_text(encoding="utf-8"))
        raw = shipped["recordings"].get("notBefore")
        self.assertIsInstance(raw, str, "recordings.notBefore is set in the example config")
        self.assertIsNotNone(datetime.fromisoformat(raw.replace("Z", "+00:00")).tzinfo, "notBefore names its time zone")
        # the example's baseUrl is empty (the buyer has no recording PC until they set one up): a plain message, no default
        with self.assertRaisesRegex(state.ConfigError, "recordings.baseUrl is empty"):
            recordings.settings({**shipped, "dataDir": "/tmp/x"})
        s = recordings.settings({**shipped, "dataDir": "/tmp/x",
                                 "recordings": {**shipped["recordings"], "baseUrl": "http://127.0.0.1:8788/"}})
        self.assertEqual((s.host, s.port, s.quiet_seconds, s.not_before), ("127.0.0.1", 8788, 900, state.parse_iso(raw)))


class QuietGateTest(ShareCase):
    """A recording is copied only after this host has seen it unchanged for quietSeconds."""

    def test_a_new_or_growing_recording_is_not_ready(self):
        self.put()
        self.observe(T0)
        self.observe(T0 + timedelta(minutes=10))
        self.assertIsNone(recordings.next_pull(recordings.read_ledger(self.cfg), T0 + timedelta(minutes=10), self.s))
        self.share.grow(NAME, b"x" * 5000, T0 + timedelta(minutes=11))  # OBS is still writing
        self.observe(T0 + timedelta(minutes=20))
        ledger = recordings.read_ledger(self.cfg)
        self.assertEqual(ledger["files"][KEY]["stableSince"], state.iso(T0 + timedelta(minutes=20)))
        self.assertIsNone(recordings.next_pull(ledger, T0 + timedelta(minutes=30), self.s), "10 min after the last change is not enough")
        self.observe(T0 + timedelta(minutes=36))
        self.assertEqual(recordings.next_pull(recordings.read_ledger(self.cfg), T0 + timedelta(minutes=36), self.s), KEY)

    def test_nothing_is_copied_while_any_recording_is_still_being_written(self):
        self.put(NAME)
        self.put("2026-12-12 21-30-00.mp4", b"y" * 5000)
        self.observe(T0)
        self.share.grow("2026-12-12 21-30-00.mp4", b"z" * 100, T0 + timedelta(minutes=20))  # the next stream started
        self.observe(T0 + timedelta(minutes=20))
        ledger = recordings.read_ledger(self.cfg)
        self.assertIsNone(recordings.next_pull(ledger, T0 + timedelta(minutes=20), self.s), "its upload belongs to the live stream")

    def test_a_file_under_the_minimum_size_is_never_copied_but_counts_as_a_recording_starting(self):
        self.put("2026-12-12 21-59-00.mp4", b"tiny")
        self.observe(T0)
        ledger = recordings.read_ledger(self.cfg)
        self.assertEqual(recordings.growing(ledger, T0 + timedelta(minutes=1), self.s), ["2026-12-12 21-59-00.mp4"])
        self.assertIsNone(recordings.next_pull(ledger, T0 + timedelta(hours=2), self.s))

    def test_old_files_and_other_types_are_ignored_completely(self):
        self.put("last-month.mp4", b"a" * 5000, datetime(2026, 11, 3, tzinfo=timezone.utc))
        self.put("notes.txt", b"b" * 5000)
        self.observe(T0)
        self.assertEqual(recordings.read_ledger(self.cfg)["files"], {})

    def test_the_newest_ready_recording_goes_first_one_at_a_time(self):
        self.put("2026-12-12 18-00-00.mp4", b"a" * 5000, T0 - timedelta(hours=4))
        self.put(NAME, b"b" * 5000, T0 - timedelta(hours=1))
        self.ready()
        ledger = recordings.read_ledger(self.cfg)
        self.assertEqual(recordings.next_pull(ledger, T0 + timedelta(hours=1), self.s), KEY, "the most recent stream, not the oldest")
        ledger["files"][KEY]["state"] = "pulled"
        self.assertIsNone(recordings.next_pull(ledger, T0 + timedelta(hours=1), self.s), "a verified copy still waits for its clip job")
        ledger["files"][KEY]["state"] = "done"
        self.assertEqual(recordings.next_pull(ledger, T0 + timedelta(hours=1), self.s), "2026-12-12 18-00-00",
                         "on a day with nothing newer the older, still uncopied one is picked")


class PullTest(ShareCase):
    def pull(self, **kwargs) -> str:
        kwargs.setdefault("sleep", self.refuse_to_wait)  # these recordings are already quiet: waiting would be a bug
        return recordings.pull(self.cfg, KEY, at=T0 + timedelta(hours=1), **kwargs)

    @staticmethod
    def refuse_to_wait(_seconds: float) -> None:
        raise AssertionError("the copy job waited for a recording that was already quiet")

    def test_a_quiet_recording_is_copied_verified_and_marked_pulled(self):
        data = self.put()
        self.ready()
        self.assertEqual(self.pull(), recordings.OUTCOME_PULLED)
        entry = self.entry()
        self.assertEqual(entry["state"], "pulled")
        final = self.s.local_dir / NAME
        self.assertEqual(final.read_bytes(), data)
        self.assertEqual(entry["sha256"], recordings.sha256_file(final))
        self.assertEqual(entry["localPath"], str(final))
        self.assertFalse(self.part().exists(), "no partial file is left behind")
        self.assertFalse((self.s.local_dir / (NAME + ".part.json")).exists())

    def test_an_interrupted_copy_resumes_from_where_it_stopped_and_still_verifies(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 2  # the link drops half way
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        self.assertFalse((self.s.local_dir / NAME).exists(), "a half file is never promoted to a finished copy")
        written = self.part().stat().st_size
        self.assertTrue(0 < written < len(data), written)
        self.assertEqual((self.entry()["state"], self.entry()["attempts"], self.entry()["error"]), ("watching", 0, None))
        self.share.requests.clear()
        self.assertEqual(self.pull(), recordings.OUTCOME_PULLED)
        header = self.share.gets()[0][2]
        start = int(header.removeprefix("bytes=").removesuffix("-")) if header else 0
        self.assertEqual(start, written - SMALL_OVERLAP, "it asks only for the missing part, stepping back over the unsynced tail")
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_sleeping_pc_stops_the_copy_quietly_and_it_resumes_when_the_pc_is_back(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 3
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        port = self.share.port
        self.share.stop()  # asleep
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"], entry["error"]), ("watching", 0, None), "not a failure")
        self.share.start(port)  # awake
        self.assertEqual(self.pull(), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_share_that_ignores_ranges_still_gives_a_correct_copy(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 2
        self.pull()
        self.share.ignore_ranges = 1  # the resuming request is answered 200 from the top; the sample reads are not
        self.assertEqual(self.pull(), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_copy_that_is_the_right_size_but_not_the_right_bytes_is_rejected(self):
        data = self.put()
        self.ready()
        self.part().parent.mkdir(parents=True, exist_ok=True)
        corrupt = bytearray(data)
        corrupt[1000:1100] = b"\0" * 100  # damage far from the end: the resume overlap does not refetch it
        self.part().write_bytes(bytes(corrupt))
        state.write_json_atomic(self.s.local_dir / (NAME + ".part.json"), recordings.Remote(
            NAME, len(data), state.parse_iso(self.entry()["mtime"])).identity())
        self.assertEqual(self.pull(), recordings.OUTCOME_FAILED)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("retry", 1))
        self.assertIn("doesn't match the file on the PC", entry["error"])
        self.assertFalse((self.s.local_dir / NAME).exists())
        self.assertFalse(self.part().exists(), "the bad copy is thrown away, so the retry starts clean")

    def test_a_truncated_copy_never_becomes_a_finished_copy(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) - 100  # all but the last 100 bytes arrive
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        self.assertFalse((self.s.local_dir / NAME).exists())
        self.assertNotEqual(self.entry()["state"], "pulled")
        with self.assertRaisesRegex(recordings.VerifyError, "bytes but the file on the PC is"):
            remote = recordings.Remote(NAME, len(data), T0)
            recordings.verify_copy(self.s, remote, self.part(), lambda: [remote])

    def test_a_recording_that_grows_in_the_last_moment_is_caught_when_the_copy_is_verified(self):
        data = self.put()
        self.ready()

        def grow_at_the_end(name, start, sent):
            if sent >= len(data) - start:
                self.share.grow(NAME, b"the last words", T0 + timedelta(hours=1))

        self.share.on_chunk = grow_at_the_end
        self.assertEqual(self.pull(idle_check_seconds=3600), recordings.OUTCOME_CHANGED, "no periodic look happened; the final check found it")
        self.assertEqual(self.entry()["state"], "watching")
        self.assertFalse((self.s.local_dir / NAME).exists())

    def test_a_resume_against_a_file_that_has_grown_since_it_was_listed_is_a_change_not_an_error(self):
        data = self.put()
        stale = recordings.Remote(NAME, len(data) - 10, T0)  # what the listing said a moment ago
        part = self.part()
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data[:100])
        with self.assertRaises(recordings.Changed):
            recordings.copy_remote(self.s, stale, part, 100, lambda: None, 60, time.monotonic)

    def test_a_file_that_is_not_a_video_is_rejected_even_when_every_byte_matches(self):
        self.put(data=b"this is not a video " * 500)
        self.ready()
        self.assertEqual(self.pull(), recordings.OUTCOME_FAILED)
        self.assertIn("not a readable video", self.entry()["error"])
        self.assertFalse((self.s.local_dir / NAME).exists())

    def test_a_recording_that_changes_while_it_is_copied_starts_over_when_quiet_again(self):
        data = self.put()
        self.ready()
        grown = []

        def grow(name, _start, _sent):
            if not grown:
                grown.append(1)
                self.share.grow(NAME, b"more bytes" * 100, T0 + timedelta(hours=1))

        self.share.on_chunk = grow
        self.assertEqual(self.pull(idle_check_seconds=0), recordings.OUTCOME_CHANGED)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["size"]), ("watching", len(data) + 1000))
        self.assertEqual(entry["stableSince"], state.iso(T0 + timedelta(hours=1)))
        self.assertFalse(self.part().exists())
        self.share.on_chunk = None
        self.assertIsNone(recordings.next_pull(recordings.read_ledger(self.cfg), T0 + timedelta(hours=1, minutes=5), self.s))

    def test_a_copy_pauses_when_the_next_stream_starts_and_resumes_after_it_stops(self):
        data = self.put()
        self.ready()
        started = []

        def next_stream(name, _start, _sent):
            if not started:
                started.append(1)
                self.share.put("2026-12-12 23-00-00.mp4", b"obs" * 1000, T0 + timedelta(hours=1))

        self.share.on_chunk = next_stream
        self.assertEqual(self.pull(idle_check_seconds=0), recordings.OUTCOME_PAUSED)
        self.assertTrue(self.part().exists(), "the partial copy is kept")
        self.assertEqual(self.entry()["state"], "watching")
        self.assertEqual(self.entry()["attempts"], 0)
        self.share.on_chunk = None
        self.observe(T0 + timedelta(hours=1, minutes=1))
        self.assertIsNone(recordings.next_pull(recordings.read_ledger(self.cfg), T0 + timedelta(hours=1, minutes=1), self.s),
                          "the new recording is growing, so nothing is copied")
        later = T0 + timedelta(hours=1, minutes=30)
        self.observe(later)
        self.assertEqual(recordings.next_pull(recordings.read_ledger(self.cfg), later, self.s), "2026-12-12 23-00-00",
                         "the new recording has stopped too, and it is the newest one")
        self.assertEqual(recordings.pull(self.cfg, KEY, at=later, sleep=self.refuse_to_wait), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_a_recording_that_left_the_pc_is_forgotten(self):
        self.put()
        self.ready()
        self.share.remove(NAME)
        self.assertEqual(self.pull(), recordings.OUTCOME_GONE)
        self.assertNotIn(KEY, recordings.read_ledger(self.cfg)["files"])

    def test_not_enough_free_disk_is_a_counted_failure_not_a_half_copy(self):
        self.put()
        self.ready()
        with mock.patch.object(recordings.shutil, "disk_usage", return_value=collections.namedtuple("usage", "total used free")(10, 9, 1)):
            self.assertEqual(self.pull(), recordings.OUTCOME_FAILED)
        self.assertIn("not enough free disk space", self.entry()["error"])
        self.assertFalse(self.part().exists())

    def test_a_share_that_keeps_dropping_at_the_same_byte_becomes_a_counted_failure(self):
        self.put()
        self.ready()
        with mock.patch.object(recordings, "MAX_STALLS", 3):
            for _ in range(3):
                self.share.drop_after = 0  # accepts the request, sends nothing, hangs up
                self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("retry", 1))
        self.assertIn("keeps dropping", entry["error"])

    def test_an_unreachable_pc_at_the_start_is_offline_and_counts_nothing(self):
        self.put()
        self.ready()
        self.share.stop()  # asleep when the job asks
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"], entry.get("stalls"), entry["error"]), ("watching", 0, None, None),
                         "nothing was fetched, so there is no stall to count")

    def test_preparing_a_resume_does_not_cut_the_partial_file_before_the_share_has_answered(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 2
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        written = self.part().stat().st_size
        entry = self.entry()
        remote = recordings.Remote(entry["name"], entry["size"], state.parse_iso(entry["mtime"]))
        part, offset = recordings.prepare_part(self.s, remote)
        self.assertEqual(offset, written - SMALL_OVERLAP, "it will ask from the overlap")
        self.assertEqual(part.stat().st_size, written, "but the bytes stay until the share has answered: a failed connect loses none")

    def test_a_video_check_that_cannot_run_is_a_counted_failure_that_says_so_and_keeps_the_copy(self):
        self.put()
        self.ready()
        self.cfg["recordings"]["ffprobe"] = str(self.tmp / "no-such-ffprobe")
        self.assertEqual(self.pull(), recordings.OUTCOME_FAILED)
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"]), ("retry", 1), "counted, with the normal backoff")
        self.assertIn("video check couldn't run", entry["error"])
        self.assertIn("no-such-ffprobe", entry["error"], "the real reason, not 'the copy keeps dropping'")
        self.assertTrue(self.part().exists(), "the finished copy is kept: the retry only re-reads its tail and checks again")
        self.assertFalse((self.s.local_dir / NAME).exists(), "and it is not promoted unchecked")

    def test_a_partial_copy_already_on_the_disk_counts_towards_the_free_space_it_needs(self):
        data = self.put()
        self.ready()
        self.share.drop_after = len(data) // 2
        self.assertEqual(self.pull(), recordings.OUTCOME_OFFLINE)
        written = self.part().stat().st_size
        usage = collections.namedtuple("usage", "total used free")
        free = len(data) - written + self.s.free_margin  # room for the missing part only
        with mock.patch.object(recordings.shutil, "disk_usage", return_value=usage(10, 9, free)):
            self.assertEqual(self.pull(), recordings.OUTCOME_PULLED)
        self.assertEqual((self.s.local_dir / NAME).read_bytes(), data)

    def test_two_copies_never_run_at_once(self):
        self.put()
        self.ready()
        with state.flock(recordings.pull_lock_path(self.cfg)):
            self.assertEqual(self.pull(), recordings.OUTCOME_BUSY)
        self.assertEqual(self.entry()["state"], "watching")

    def test_failures_are_counted_with_backoff_and_end_in_one_terminal_report(self):
        self.put(data=b"junk" * 1000)
        self.ready()
        at = T0 + timedelta(hours=1)
        for attempt, delay in enumerate([15, 60, 240, None], start=1):
            self.assertEqual(recordings.pull(self.cfg, KEY, at=at), recordings.OUTCOME_FAILED)
            entry = self.entry()
            self.assertEqual(entry["attempts"], attempt)
            if delay is None:
                self.assertEqual(entry["state"], "failed")
                break
            self.assertEqual((entry["state"], entry["nextAttemptAt"]), ("retry", state.iso(at + timedelta(minutes=delay))))
            self.assertIsNone(recordings.next_pull(recordings.read_ledger(self.cfg), at + timedelta(minutes=delay - 1), self.s))
            at += timedelta(minutes=delay)
        with recordings.update(self.cfg) as ledger:
            lines = recordings.collect_reports(ledger)
            self.assertEqual(recordings.collect_reports(ledger), [], "said once")
        self.assertEqual(len(lines), 1)
        self.assertIn(f'Couldn\'t copy the stream recording "{NAME}" from the recording PC after 4 tries', lines[0])
        self.assertIsNone(recordings.next_pull(recordings.read_ledger(self.cfg), at + timedelta(days=3), self.s), "a failed one is not retried")


class LedgerTest(ShareCase):
    def test_a_changed_file_restarts_the_quiet_period_and_a_failed_one_gets_a_fresh_start(self):
        self.put()
        self.observe(T0)
        with recordings.update(self.cfg) as ledger:
            ledger["files"][KEY].update(state="failed", attempts=4, error="x", reported=True)
        self.share.grow(NAME, b"q" * 100, T0 + timedelta(minutes=5))
        self.observe(T0 + timedelta(minutes=10))
        entry = self.entry()
        self.assertEqual((entry["state"], entry["attempts"], entry["reported"]), ("watching", 0, False))

    def test_later_states_are_never_touched_by_a_listing(self):
        self.put()
        self.observe(T0)
        for later in ("pulling", "pulled", "clipping", "done"):
            with recordings.update(self.cfg) as ledger:
                ledger["files"][KEY]["state"] = later
            self.share.grow(NAME, b"q", T0 + timedelta(minutes=5))
            self.observe(T0 + timedelta(minutes=10))
            self.assertEqual(self.entry()["state"], later)
        self.share.remove(NAME)
        self.observe(T0 + timedelta(minutes=20))
        self.assertEqual(self.entry()["state"], "done", "a clipped recording stays on record even when its file leaves the PC")

    def test_dead_copy_jobs_resume_without_counting(self):
        self.put()
        self.observe(T0)
        with recordings.update(self.cfg) as ledger:
            ledger["files"][KEY]["state"] = "pulling"
            self.assertEqual(recordings.reset_dead_pulls(ledger), 1)
            self.assertEqual((ledger["files"][KEY]["state"], ledger["files"][KEY]["attempts"]), ("watching", 0))

    def test_an_outage_is_announced_once_after_the_alert_time_and_the_return_once(self):
        lines = []
        for hours in (0, 3, 10, 19):
            lines.append(recordings.unreachable(self.cfg, T0 + timedelta(hours=hours), "the PC didn't answer in time", self.s))
        self.assertEqual(lines, [(None, None)] * 4, "a night of sleep says nothing, not even in the status file")
        first = recordings.unreachable(self.cfg, T0 + timedelta(hours=24), "the PC didn't answer in time", self.s)  # the 2nd daily run
        again = recordings.unreachable(self.cfg, T0 + timedelta(hours=25), "the PC didn't answer in time", self.s)
        self.assertIsNotNone(first[0], "the second daily run that still finds the PC unreachable speaks")
        self.assertIn("Can't reach the recording PC (127.0.0.1) to collect stream recordings since 5:00 PM EST", first[0])
        self.assertEqual((again[0], again[1]), (None, first[1]), "printed once; the status text stays while it lasts")
        self.assertIn("reachable again", recordings.reachable(self.cfg))
        self.assertIsNone(recordings.reachable(self.cfg))

    def test_the_shipped_alert_time_is_the_second_missed_daily_run_not_the_third(self):
        """The watcher runs once a day, so 24 h of failure is the 2nd missed run; the PC sleeps about 10 h a night."""
        shipped = json.loads((Path(recordings.__file__).resolve().parent / "config.example.json").read_text(encoding="utf-8"))
        hours = shipped["recordings"]["unreachableAlertHours"]
        self.assertGreater(hours, 12, "one night of sleep is never an alert")
        self.assertLessEqual(hours, 24, "but the second daily run that still finds the PC unreachable is")

    def test_a_short_outage_that_recovers_says_nothing(self):
        recordings.unreachable(self.cfg, T0, "x", self.s)
        self.assertIsNone(recordings.reachable(self.cfg))


if __name__ == "__main__":
    unittest.main()
