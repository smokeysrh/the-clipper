"""A per-call timeout or cancel stops the call's whole descendant tree, and only that.

The CLI/Whisper child stays in the bridge's process group (the desktop's group kill is the
backstop), so the call cannot use killpg. These tests run a bridge stand-in in its own session,
next to a sentinel process in the same group, and check by pid that the CLI, everything it forked
(which ignore SIGTERM) die while the bridge and the sentinel live.
"""
import asyncio
import gc
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time
import warnings

import pytest

from clip_engine.services import process_tree
from clip_engine.services.cli_llm import CliLlmError, run_cli
from .test_cli_process_group import ENGINE_DIR, START_WAIT_SECONDS, is_alive, wait_for

DEATH_WAIT_SECONDS = 10
CALL_TIMEOUT_SECONDS = 2
CANCEL_AFTER_SECONDS = 2.0
TEST_GRACE_SECONDS = 0.4

pytestmark = pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc to inspect process state")

# Shell bodies. Each records every pid it starts in $PIDS, one or more per line.
STUBBORN = """trap '' TERM
sleep 120 &
echo $$ $! >> "$PIDS"
wait
"""

BRIDGE = textwrap.dedent("""
    import asyncio, os, subprocess, sys
    from clip_engine.services import process_tree
    from clip_engine.services.cli_llm import CliLlmError, run_cli
    from clip_engine.services.local_whisper import LocalWhisperError, run_local_whisper

    mode, stand_in, audio, sentinel_file, timeout, cancel_after, grace = sys.argv[1:8]
    process_tree.PROCESS_KILL_GRACE_SECONDS = float(grace)

    async def call():
        if mode == "whisper":
            await run_local_whisper(audio, python=stand_in, model="m", device="auto", language=None,
                                    initial_prompt=None, timeout_seconds=float(timeout))
        else:
            await run_cli([stand_in], "", os.getcwd(), float(timeout))

    async def main():
        sentinel = subprocess.Popen(["sleep", "120"])  # same process group as this bridge
        with open(sentinel_file, "w") as handle:
            handle.write(str(sentinel.pid))
        try:
            task = asyncio.ensure_future(call())
            if mode == "cancel":
                await asyncio.sleep(float(cancel_after))
                task.cancel()
            try:
                await task
            except (CliLlmError, LocalWhisperError, asyncio.CancelledError) as error:
                print("stopped", type(error).__name__, flush=True)
            print("sentinel-alive" if sentinel.poll() is None else "sentinel-dead", flush=True)
            print("own-group-intact" if os.getpgid(0) == os.getpid() else "own-group-changed", flush=True)
        finally:
            sentinel.kill()
            sentinel.wait()

    asyncio.run(main())
    print("bridge-done", flush=True)
""")


def stand_in_script(path, body, pid_file):
    """An executable shell script that records the pids it starts into `pid_file`."""
    path.write_text(f"#!/bin/sh\nPIDS='{pid_file}'\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def read_pids(pid_file):
    if not pid_file.exists():
        return []
    return [int(value) for value in pid_file.read_text().split()]


def run_bridge(tmp_path, mode, body, started_count):
    pid_file = tmp_path / "pids"
    stand_in = stand_in_script(tmp_path / "stand-in", body, pid_file)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")
    script = tmp_path / "bridge.py"
    script.write_text(BRIDGE)
    sentinel_file = tmp_path / "sentinel"
    env = {**os.environ, "PYTHONPATH": ENGINE_DIR}
    bridge = subprocess.Popen(
        [sys.executable, str(script), mode, stand_in, str(audio), str(sentinel_file),
         str(CALL_TIMEOUT_SECONDS), str(CANCEL_AFTER_SECONDS), str(TEST_GRACE_SECONDS)],
        env=env, start_new_session=True, stdout=subprocess.PIPE, text=True)
    try:
        assert wait_for(lambda: len(read_pids(pid_file)) >= started_count, START_WAIT_SECONDS), \
            f"children did not start: {read_pids(pid_file)}"
        started = list(read_pids(pid_file))
        assert all(is_alive(pid) for pid in started[:started_count])
        output, _ = bridge.communicate(timeout=DEATH_WAIT_SECONDS + CALL_TIMEOUT_SECONDS + 10)
        return bridge, output, pid_file, int(sentinel_file.read_text())
    finally:
        if bridge.poll() is None:
            os.killpg(bridge.pid, signal.SIGKILL)
            bridge.wait()


@pytest.mark.parametrize("mode, body, started_count", [
    ("timeout", STUBBORN, 2),
    ("cancel", STUBBORN, 2),
    ("whisper", STUBBORN, 2),
])
def test_call_stop_kills_child_and_descendants_and_leaves_the_bridge_alone(tmp_path, mode, body, started_count):
    bridge, output, pid_file, sentinel = run_bridge(tmp_path, mode, body, started_count)
    try:
        # Everything the stand-in started is gone.
        assert wait_for(lambda: not any(is_alive(pid) for pid in read_pids(pid_file)), DEATH_WAIT_SECONDS), \
            f"survivors: {[pid for pid in read_pids(pid_file) if is_alive(pid)]}"
        # The bridge kept running, kept its own group, and its group-mate was not signalled.
        assert bridge.returncode == 0, output
        assert "bridge-done" in output and "sentinel-alive" in output and "own-group-intact" in output, output
        assert "stopped" in output, output
    finally:
        for pid in read_pids(pid_file) + [sentinel]:
            if is_alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_cancelled_call_leaves_no_unclosed_transport_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(process_tree, "PROCESS_KILL_GRACE_SECONDS", TEST_GRACE_SECONDS)
    pid_file = tmp_path / "pids"
    script = stand_in_script(tmp_path / "stand-in", STUBBORN, pid_file)

    async def scenario():
        task = asyncio.ensure_future(run_cli([script], "", str(tmp_path), 30))
        for _ in range(100):
            if len(read_pids(pid_file)) >= 2:
                break
            await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        asyncio.run(scenario())
        gc.collect()
    leaks = [str(item.message) for item in caught if issubclass(item.category, ResourceWarning)]
    assert leaks == []


# Ignores SIGTERM and floods stdout, so the pipe buffer fills while nobody is reading.
FLOODING = textwrap.dedent("""\
    import os, signal, sys
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    with open(sys.argv[1], "w") as handle:
        handle.write(str(os.getpid()))
    chunk = b"x" * 65536
    while True:
        os.write(1, chunk)
""")
FLOOD_BOUND_SLACK_SECONDS = 2.0


def test_timeout_with_full_stdout_buffer_does_not_hang_and_reaps_the_child(monkeypatch, tmp_path):
    """After SIGKILL, an unbounded process.wait() never returns: the cancelled communicate() left
    the stdout StreamReader paused with a full buffer, so the pipe never reaches EOF."""
    monkeypatch.setattr(process_tree, "PROCESS_KILL_GRACE_SECONDS", TEST_GRACE_SECONDS)
    pid_file = tmp_path / "pid"
    script = tmp_path / "flood.py"
    script.write_text(FLOODING)
    bound = (CALL_TIMEOUT_SECONDS + TEST_GRACE_SECONDS + process_tree.PIPE_DRAIN_SECONDS
             + FLOOD_BOUND_SLACK_SECONDS)

    async def scenario():
        started = time.monotonic()
        with pytest.raises(CliLlmError) as raised:
            await asyncio.wait_for(
                run_cli([sys.executable, str(script), str(pid_file)], "", str(tmp_path), CALL_TIMEOUT_SECONDS),
                timeout=bound)
        return raised.value, time.monotonic() - started

    try:
        error, elapsed = asyncio.run(scenario())
    finally:
        if pid_file.exists() and is_alive(int(pid_file.read_text())):
            os.kill(int(pid_file.read_text()), signal.SIGKILL)
    assert error.reason == "cli_timeout"
    assert elapsed < bound
    assert not is_alive(int(pid_file.read_text()))
