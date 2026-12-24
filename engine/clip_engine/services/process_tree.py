"""Stop a child and the descendants it had at that moment, pid by pid, never by process group.

The child stays in the bridge's group so the desktop's `kill(-bridgePid)` is the backstop.
Descendants come from a Linux /proc scan; elsewhere only the immediate child is stopped.
"""

import asyncio
import logging
import os
import signal

logger = logging.getLogger(__name__)

PROCESS_KILL_GRACE_SECONDS = 3.0
PIPE_DRAIN_SECONDS = 2.0  # bounded wait for pipes to reach EOF after the tree is dead


def _descendants(root_pid: int) -> list[int]:
    """Descendants of `root_pid` (not the root) from one /proc scan; [] without /proc."""
    if not os.path.isdir("/proc/self"):
        return []
    children: dict[int, list[int]] = {}
    for entry in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{entry}/stat", encoding="utf-8", errors="replace") as handle:
                children.setdefault(int(handle.read().rsplit(")", 1)[1].split()[1]), []).append(int(entry))
        except (OSError, IndexError, ValueError):
            continue  # exited while we scanned
    found, queue = [], [root_pid]
    while queue:
        for child in children.get(queue.pop(), []):
            found.append(child)
            queue.append(child)
    return found


def _signal(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass  # already gone


async def terminate_process(process: asyncio.subprocess.Process) -> None:
    """SIGTERM the child and its descendants, wait briefly, SIGKILL survivors, release pipes."""
    if process.returncode is None:
        descendants = _descendants(process.pid)  # snapshot first: they are re-parented once the child dies
        process.terminate()
        _signal(descendants, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), timeout=PROCESS_KILL_GRACE_SECONDS)
        except asyncio.TimeoutError:
            logger.warning("CLI child ignored SIGTERM; killing it")
        finally:  # also when cancelled during the grace wait
            if process.returncode is None:
                process.kill()
            _signal(descendants, signal.SIGKILL)
    # No bare process.wait() here: a cancelled communicate() can leave a full-buffer stdout reader
    # paused, so the pipes never hit EOF and the waiter is never released. The bounded communicate()
    # below drains the pipes and awaits exit.
    try:  # a cancelled communicate() leaves the pipes open ("unclosed transport" warnings)
        await asyncio.wait_for(process.communicate(), timeout=PIPE_DRAIN_SECONDS)
    except asyncio.TimeoutError:
        logger.warning("CLI pipes did not close after the process tree was stopped")
    except (OSError, ValueError, RuntimeError) as error:
        logger.debug("Draining CLI pipes after stop failed: %s", error)
