"""The desktop app cancels a job with kill(-bridgePid). CLI and Whisper children must die with that group.

A child that starts its own session survives the group kill and keeps spending subscription usage or GPU time.
The bridge is replaced by a small parent started in its own group, exactly like Electron's detached spawn.
"""
import os
import signal
import stat
import subprocess
import sys
import textwrap
import time

import pytest

ENGINE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHILD_PIDS_PER_STAND_IN = 2  # the stand-in itself plus one grandchild it forks
STAND_IN_COUNT = 2  # one CLI stand-in and one Whisper stand-in
START_WAIT_SECONDS = 15
DEATH_WAIT_SECONDS = 5

PARENT = textwrap.dedent("""
    import asyncio, os, sys
    from clip_engine.services.cli_llm import run_cli
    from clip_engine.services.local_whisper import run_local_whisper

    cli, python, audio = sys.argv[1:4]

    async def main():
        await asyncio.gather(
            run_cli([cli], "", os.getcwd(), 120),
            run_local_whisper(audio, python=python, model="m", device="auto", language=None,
                              initial_prompt=None, timeout_seconds=120),
        )

    asyncio.run(main())
""")


def stand_in(path, pid_file):
    """Records its own pid and a grandchild's, then waits like a long CLI call."""
    path.write_text(f"#!/bin/sh\nsleep 120 &\necho $$ $! >> '{pid_file}'\nsleep 120\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def is_alive(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] != "Z"  # a zombie is already dead
    except (FileNotFoundError, ProcessLookupError):
        return False


def wait_for(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.1)
    return predicate()


@pytest.mark.skipif(not os.path.isdir("/proc"), reason="needs /proc to inspect process state")
def test_group_kill_of_the_bridge_leaves_no_cli_or_whisper_survivors(tmp_path):
    pid_file = tmp_path / "pids"
    cli = stand_in(tmp_path / "claude", pid_file)
    python = stand_in(tmp_path / "python", pid_file)
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"")
    parent_script = tmp_path / "parent.py"
    parent_script.write_text(PARENT)
    env = {**os.environ, "PYTHONPATH": ENGINE_DIR}

    bridge = subprocess.Popen(
        [sys.executable, str(parent_script), cli, python, str(audio)], env=env, start_new_session=True)
    pids = []
    try:
        def started():
            pids[:] = [int(value) for line in (pid_file.read_text().split("\n") if pid_file.exists() else [])
                       for value in line.split()]
            return len(pids) == CHILD_PIDS_PER_STAND_IN * STAND_IN_COUNT
        assert wait_for(started, START_WAIT_SECONDS), f"children did not start: {pids}"
        assert all(is_alive(pid) for pid in pids)

        os.killpg(bridge.pid, signal.SIGKILL)  # what pipeline-runner.ts terminateProcessTree does
        bridge.wait(timeout=DEATH_WAIT_SECONDS)

        assert wait_for(lambda: not any(is_alive(pid) for pid in pids), DEATH_WAIT_SECONDS), \
            f"survivors after the group kill: {[pid for pid in pids if is_alive(pid)]}"
    finally:
        for pid in pids:
            if is_alive(pid):
                os.kill(pid, signal.SIGKILL)
        if bridge.poll() is None:
            bridge.kill()
            bridge.wait()
