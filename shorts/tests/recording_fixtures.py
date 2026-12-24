"""Shared base for the recording-source tests: a fake share, a config pointing at it, one real small video."""

from __future__ import annotations

import atexit
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from fake_recordings import FakeRecordings
from stream_fixtures import make_config, make_video, state

import recordings

T0 = datetime(2026, 12, 12, 22, 0, tzinfo=timezone.utc)
NAME = "2026-12-12 20-01-33.mp4"
KEY = "2026-12-12 20-01-33"
SMALL_CHUNK, SMALL_OVERLAP = 8 * 1024, 16 * 1024  # so a few hundred KB of video exercises resume and overlap

_VIDEO: list[bytes] = []


def video_bytes() -> bytes:
    """One small real H.264 file (ffprobe must be able to read it), built once per process."""
    if not _VIDEO:
        folder = Path(tempfile.mkdtemp(prefix="shorts-rec-video-"))
        atexit.register(shutil.rmtree, folder, True)
        _VIDEO.append(make_video(folder / "v.mp4", 20, "320x240").read_bytes())
    return _VIDEO[0]


class FakeClock:
    """The copy job's own clock and sleep for tests: sleeping moves the clock, nothing really waits. `on_sleep(seconds_now)`
    lets a test change the PC's folder at a chosen moment (a stream ending, the PC waking up)."""

    def __init__(self, on_sleep=None, tick: float = 0.0) -> None:
        self.seconds = 0.0
        self.on_sleep = on_sleep
        self.tick = tick  # seconds that pass on every look at the clock (a copy that runs for minutes, with nothing real waited)

    def clock(self) -> float:
        now = self.seconds
        self.seconds += self.tick
        return now

    def sleep(self, seconds: float) -> None:
        self.seconds += seconds
        if self.on_sleep:
            self.on_sleep(self.seconds)


class ShareCase(unittest.TestCase):
    """A fake share plus a config pointing at it. Subclasses add their own tests."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-rec-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.share = FakeRecordings().start()
        self.addCleanup(self.share.stop)
        self.cfg, self.config_path = make_config(self.tmp, recordings={
            "baseUrl": self.share.base_url, "notBefore": "2026-12-01T00:00:00Z", "minBytes": 1000})
        for name, value in (("CHUNK", SMALL_CHUNK), ("RESUME_OVERLAP", SMALL_OVERLAP)):
            patcher = mock.patch.object(recordings, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.s = recordings.settings(self.cfg)

    def put(self, name: str = NAME, data: bytes | None = None, mtime: datetime | None = None) -> bytes:
        data = video_bytes() if data is None else data
        self.share.put(name, data, mtime or T0 - timedelta(hours=1))
        return data

    def observe(self, at: datetime) -> None:
        with recordings.update(self.cfg) as ledger:
            recordings.observe(ledger, recordings.select(recordings.list_remote(self.s), self.s), at)

    def entry(self, key: str = KEY) -> dict:
        return recordings.read_ledger(self.cfg)["files"][key]

    def ready(self) -> None:
        """Seen at T0, unchanged until it is quiet."""
        self.observe(T0)
        self.observe(T0 + timedelta(seconds=self.s.quiet_seconds + 60))

    def part(self, name: str = NAME) -> Path:
        return self.s.local_dir / (name + ".part")
