"""How long a finished clip may run.

Short-form clips often have to run 30 seconds or less. The bridge job's optional `max_finished_seconds`
caps the finished clip; the caller measures the rendered file itself. Tight pacing cuts dead air after the planner has
picked (every pause between two words longer than the cap), so the planner aims for the cap, and with the
build-in-public preset, whose prompt says so, a planned runtime may run a little past it.
"""

from typing import Optional

# How far a planned runtime (window minus skips) may run past the finished cap when the prompt says pacing will cut
# it. On simulated windows its pacing cut 5.1 to 17.8 s (23 to 34 % of the planned runtime).
PACED_RUNTIME_ALLOWANCE_SECONDS = 5


def planned_max_seconds(min_seconds: int, max_seconds: int, finished_max: Optional[int], paced: bool) -> int:
    """The longest planned runtime the planner may return when the finished clip is capped at `finished_max` seconds.

    `paced`: the planner is told that dead air is cut after it picks, so the runtime may run up to
    PACED_RUNTIME_ALLOWANCE_SECONDS past the cap. Never above `max_seconds` nor below `min_seconds`; no cap keeps
    `max_seconds`.
    """
    if finished_max is None:
        return max_seconds
    allowed = finished_max + (PACED_RUNTIME_ALLOWANCE_SECONDS if paced else 0)
    return max(min_seconds, min(max_seconds, allowed))
