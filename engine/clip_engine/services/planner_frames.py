"""Frames for the clip planner.

With speech the planner used to read words only. A build-in-public stream is won or lost on what the screen shows
(an error, "it works", a test going green), so the planner call also gets a modest set of frames: a thin even grid
over the whole recording, plus two frames around each of the strongest audio peaks (just before it, and in the
middle of it), because that is where something happened.

The frames travel as a few contact sheets (a labelled grid per image) rather than dozens of single images: the CLI
backend reads each image file as one tool step, and a sheet is one step for nine frames. Same single planner call.
"""

import asyncio
import logging
import math
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw, ImageFont

from clip_engine.services.audio_peaks import AudioPeak, SignalList
from clip_engine.services.intelligence_planner import VisionFrame
from clip_engine.services.visual_clip_sampling import _sample_one

logger = logging.getLogger(__name__)

MAX_PLANNER_FRAMES = 27
SHEET_COLUMNS = 3
SHEET_ROWS = 3
FRAMES_PER_SHEET = SHEET_COLUMNS * SHEET_ROWS
TILE_WIDTH = 512  # 3 tiles = 1536 px, under the 1568 px long edge the model reads without downscaling
TILE_HEIGHT = 288
LABEL_SIZE = 22
GRID_MIN_FRAMES = 6
GRID_MAX_FRAMES = 12
GRID_SECONDS_PER_FRAME = 90
PEAK_FRAME_LIMIT = 8  # peaks that get their own two frames
BEFORE_PEAK_SECONDS = 1.5
MIN_FRAME_GAP_SECONDS = 2.0
GRAB_CONCURRENCY = 4
SHEET_QUALITY = 80


def choose_frame_times(start_seconds: float, end_seconds: float, peaks: list[AudioPeak]) -> list[float]:
    """Seconds to grab, sorted: two per strong peak (before it, middle of it), then an even grid, capped.

    Peak frames come first when the cap bites, because the grid is only there to show the general state of the screen.
    """
    if not (math.isfinite(start_seconds) and math.isfinite(end_seconds)) or end_seconds <= start_seconds:
        return []
    span = end_seconds - start_seconds
    chosen: list[float] = []

    def add(time_s: float) -> None:
        time_s = min(max(time_s, start_seconds), max(start_seconds, end_seconds - 0.2))
        if len(chosen) < MAX_PLANNER_FRAMES and all(abs(time_s - other) >= MIN_FRAME_GAP_SECONDS for other in chosen):
            chosen.append(time_s)

    strongest = sorted((p for p in peaks if start_seconds * 1000 <= p.mid_ms <= end_seconds * 1000),
                       key=lambda p: (-p.db_over, p.start_ms))[:PEAK_FRAME_LIMIT]
    for peak in strongest:
        add(peak.start_ms / 1000 - BEFORE_PEAK_SECONDS)
        add(peak.mid_ms / 1000)
    grid = min(GRID_MAX_FRAMES, max(GRID_MIN_FRAMES, math.ceil(span / GRID_SECONDS_PER_FRAME)))
    for index in range(grid):
        add(start_seconds + (index + 0.5) * span / grid)
    return sorted(chosen)


def _timestamp_label(time_s: float) -> str:
    """Seconds from the start of the source, the unit the transcript lines use."""
    return f"{time_s:.0f}s"


def build_contact_sheets(frames: list[VisionFrame], out_dir: Path) -> list[VisionFrame]:
    """Grids of up to nine frames, each tile stamped with its time in the source; one VisionFrame per sheet."""
    sheets: list[VisionFrame] = []
    font = ImageFont.load_default(size=LABEL_SIZE)
    for number, first in enumerate(range(0, len(frames), FRAMES_PER_SHEET), start=1):
        group = frames[first:first + FRAMES_PER_SHEET]
        rows = math.ceil(len(group) / SHEET_COLUMNS)
        sheet = Image.new("RGB", (SHEET_COLUMNS * TILE_WIDTH, rows * TILE_HEIGHT), (17, 15, 46))
        draw = ImageDraw.Draw(sheet)
        for position, frame in enumerate(group):
            with Image.open(frame.file_path) as source:
                tile = source.convert("RGB")
            tile.thumbnail((TILE_WIDTH, TILE_HEIGHT))
            x = (position % SHEET_COLUMNS) * TILE_WIDTH
            y = (position // SHEET_COLUMNS) * TILE_HEIGHT
            sheet.paste(tile, (x + (TILE_WIDTH - tile.width) // 2, y + (TILE_HEIGHT - tile.height) // 2))
            text = _timestamp_label(frame.timestamp_ms / 1000)
            box = draw.textbbox((x + 6, y + 6), text, font=font)
            draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
            draw.text((x + 6, y + 6), text, fill=(251, 161, 2), font=font)
        path = out_dir / f"sheet_{number:02d}.jpg"
        sheet.save(path, "JPEG", quality=SHEET_QUALITY)
        times = ", ".join(f"{frame.timestamp_ms / 1000:.0f}s" for frame in group)
        sheets.append(VisionFrame(
            timestamp_ms=group[0].timestamp_ms, file_path=str(path), width=sheet.width, height=sheet.height,
            label=f"Contact sheet {number}: {len(group)} frames, left to right and top to bottom, "
                  f"taken at {times} of the source (each tile is stamped with its time):",
        ))
    return sheets


async def _gather_planner_frames(
    video_path: str,
    duration_seconds: float,
    work_dir: str,
    peaks: list[AudioPeak],
    start_time_seconds: Optional[float] = None,
    end_time_seconds: Optional[float] = None,
) -> list[VisionFrame]:
    """The sampling itself; may raise on trouble nobody planned for (the public wrapper degrades it)."""
    start = max(0.0, start_time_seconds or 0.0)
    end = min(duration_seconds, end_time_seconds if end_time_seconds is not None else duration_seconds)
    times = choose_frame_times(start, end, peaks)
    if not times:
        return []
    frame_dir = Path(work_dir) / "planner_frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(GRAB_CONCURRENCY)

    async def grab(index: int, time_s: float) -> Optional[VisionFrame]:
        output = frame_dir / f"frame_{index:02d}.jpg"
        async with semaphore:
            ok = await asyncio.to_thread(_sample_one, video_path, output, time_s, TILE_WIDTH)
        if not ok:
            logger.warning("Planner frame unavailable at %.1fs", time_s)
            return None
        return VisionFrame(timestamp_ms=round(time_s * 1000), file_path=str(output), width=TILE_WIDTH, height=0)

    grabbed = [f for f in await asyncio.gather(*(grab(i, t) for i, t in enumerate(times))) if f is not None]
    if not grabbed:
        logger.warning("No planner frames could be read; planning from words and audio events only")
        return []
    sheets = await asyncio.to_thread(build_contact_sheets, grabbed, frame_dir)
    logger.info("Planner frames: %d frames on %d contact sheet(s)", len(grabbed), len(sheets))
    return sheets


async def sample_planner_frames(
    video_path: str,
    duration_seconds: float,
    work_dir: str,
    peaks: list[AudioPeak],
    start_time_seconds: Optional[float] = None,
    end_time_seconds: Optional[float] = None,
) -> list[VisionFrame]:
    """Contact sheets for the planner call; an empty list (with a warning) when no frame can be read.

    An optional signal, so it never raises: a directory that cannot be made, an unreadable
    frame, an image error or anything else gives an empty list whose `.note` says why, and the planner works from
    words and audio events alone. Only `Exception` is caught, so a cancelled job still stops.
    """
    try:
        sheets = await _gather_planner_frames(
            video_path, duration_seconds, work_dir, peaks, start_time_seconds, end_time_seconds)
    except Exception as error:  # noqa: BLE001 - optional signal: every failure degrades to words-only planning
        logger.warning("Planner frames skipped (%s)", type(error).__name__)
        return SignalList(note=f"planner frames unavailable ({type(error).__name__}); planned without pictures")
    if not sheets:
        return SignalList(note="planner frames unavailable (no frames were sampled); planned without pictures")
    return sheets
