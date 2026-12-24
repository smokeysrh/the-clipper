"""
Intelligence Planner Service - Uses a frontier LLM via OpenRouter to plan viral clips.

The model, its fallbacks and its reasoning effort come from settings
(PLANNER_MODEL, PLANNER_FALLBACK_MODELS, PLANNER_REASONING_EFFORT) so models
can be swapped per deployment without a code change.
"""

import asyncio
import base64
import copy
import json
import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import httpx

from clip_engine.config import DURATION_RANGES, get_settings, is_longform, resolve_clip_duration_bounds
from clip_engine.services import clip_length, jump_cuts
from clip_engine.services.audio_peaks import AudioPeak
from clip_engine.services.cli_llm import CLAUDE_MAX_OUTPUT_TOKENS, cli_chat_completion
from clip_engine.services.openrouter import (
    OpenRouterError,
    apply_reasoning,
    chat_completion,
    json_schema_format,
    message_text,
)
from clip_engine.services.shot_styles import Beat, parse_focus_beats
from clip_engine.services.transcription_service import (
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
    find_sentence_end_boundary,
    find_sentence_start_boundary,
    last_sentence_end_between,
    next_start_at_or_after,
)

logger = logging.getLogger(__name__)


@dataclass
class ClipPlanSegment:
    """A planned clip segment with timing and metadata."""

    start_time_ms: int
    end_time_ms: int
    virality_score: float
    layout_type: str = "center_crop"
    summary: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    # Punch words to highlight in captions, as spoken in the clip.
    emphasis_words: list[str] = field(default_factory=list)
    # Filled in after rendering, like layout_type (see RenderResult.render_fallback).
    render_fallback: Optional[str] = None
    # Longform skips (tangents cut out of an episode) and, with a content preset, jump cuts inside a Short
    # (source ms): stretches of the clip the render removes. Chapters, description: longform only.
    skip_ranges_ms: list[tuple[int, int]] = field(default_factory=list)
    chapters: list[tuple[int, str]] = field(default_factory=list)
    description: Optional[str] = None
    # Filled in after rendering: chapters as (output ms, title) on the edited
    # timeline, and the SRT sidecar path.
    output_chapters: list[tuple[int, str]] = field(default_factory=list)
    subtitle_path: Optional[str] = None
    # Shot styles only (source ms, face/screen/both): what the clip's beats are about,
    # contiguous over the clip. Empty when the planner was not asked or gave nothing usable.
    focus_beats_ms: list[Beat] = field(default_factory=list)
    # Build-in-public preset only, source ms: when the punchline or payoff finishes landing
    # (the end of the funny line, the moment "it works" shows), and when a beat still resolving after it
    # finishes. The copy step uses the payoff as the hook; the clip ends within about a second of the later one.
    payoff_ms: Optional[int] = None
    resolves_ms: Optional[int] = None
    laugh_end_ms: Optional[int] = None
    payoff_text: Optional[str] = None
    # What is already happening in the first second, and what kind of moment this is (preset only).
    opening: Optional[str] = None
    moment_kind: Optional[str] = None


@dataclass
class PlanningApiCosts:
    """Cost tracking for planning calls (OpenRouter, or subscription CLI usage)."""

    provider: str = "openrouter"
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    attempts: int = 0
    cost_incomplete: bool = False
    # "subscription" when a CLI backend ran the call: tokens are recorded but
    # no dollar amount exists, so the UI must not present one.
    billing: str = "metered"


# OpenRouter reports the billed cost of every request in `usage.cost`, which
# is what we record. This per-token table is only used if that field is
# missing, so it only needs to be roughly right.
MODEL_PRICING: dict[str, dict[str, float]] = {
    "anthropic/claude-opus-5.5": {"input": 4.00e-6, "output": 20.0e-6},
    "z-ai/glm-5.3-flash": {"input": 0.075e-6, "output": 0.25e-6},
    "google/gemini-3.8-flash": {"input": 0.75e-6, "output": 3.75e-6},
    "openai/gpt-6-sol": {"input": 2.00e-6, "output": 10.0e-6},
}

# Conservative fallback when model is unknown
DEFAULT_PRICING = {"input": 2.00e-6, "output": 12.0e-6}

# The five rubric dimensions the model scores each clip on (0-10 each).
# virality_score is computed from these rather than trusting model arithmetic.
RUBRIC_DIMENSIONS = ("hook", "standalone", "arc", "quotability", "ending")

# Content presets: a job names the kind of footage so the planner judges it by the right rubric.
# None keeps the upstream podcast-oriented prompt exactly as it was.
PRESET_BUILD_IN_PUBLIC = "build-in-public"
CONTENT_PRESETS = (PRESET_BUILD_IN_PUBLIC,)
# The build-in-public rubric keeps the same five slots, with "energy" (real laughter or excitement) in place of
# podcast "quotability".
BIP_RUBRIC_DIMENSIONS = ("hook", "standalone", "arc", "energy", "ending")
BIP_MOMENT_KINDS = ("laughter", "excitement", "breakthrough", "fail-then-fix", "motivation", "banter")
# After the punchline or payoff lands (or the beat that was still resolving finishes) the clip may keep
# rolling this long, and never more than the hard cap: "end within about 1 s".
PAYOFF_TAIL_MS = 700
PAYOFF_MAX_TAIL_MS = 1000
# Less than this after a payoff is the payoff itself being cut off.
PAYOFF_MIN_TAIL_MS = 150
# A resolving beat longer than this is a different clip, not a tail.
MAX_RESOLVE_AFTER_PAYOFF_MS = 15000
# The renderer adds Settings.audio_padding_ms (150) of audio after a clip's end. A clip that ends before the next
# word starts keeps that padding plus this margin clear of it, so the first syllable of the next sentence never leaks.
NEXT_WORD_GUARD_MS = 150 + 60
# Tight pacing cuts dead air, so a clip's rendered length is a little under its planned window. The preset
# prompt asks for this much more than the platform minimum so a good short clip is not dropped for 14.8 s.
PACING_ALLOWANCE_SECONDS = 2


def rubric_dimensions(preset: Optional[str] = None) -> tuple[str, ...]:
    return BIP_RUBRIC_DIMENSIONS if preset == PRESET_BUILD_IN_PUBLIC else RUBRIC_DIMENSIONS


AUDIO_PEAK_EXAMPLE = "(loud moment, strong, +12 dB over the room: likely laughter, cheering or shouting)"


def audio_peak_line(peak: AudioPeak) -> str:
    """One transcript-style line for a measured audio peak, in seconds like the transcript lines."""
    return (f"[{peak.start_ms / 1000:.1f} - {peak.end_ms / 1000:.1f}] (loud moment, {peak.strength}, "
            f"+{peak.db_over:.0f} dB over the room: likely laughter, cheering or shouting)")


CLIP_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "insights": {
            "type": "string",
            "description": "Content type classification plus a brief analysis of the video's themes and why these clips were chosen.",
        },
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_time": {"type": "number", "description": "Clip start, seconds from the start of the video."},
                    "end_time": {"type": "number", "description": "Clip end, seconds from the start of the video."},
                    "summary": {"type": "string", "description": "2-7 word on-screen title."},
                    "scores": {
                        "type": "object",
                        "properties": {
                            dim: {"type": "number", "description": "0-10"} for dim in RUBRIC_DIMENSIONS
                        },
                        "required": list(RUBRIC_DIMENSIONS),
                        "additionalProperties": False,
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "emphasis": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "2-5 single punch words spoken in the clip, highlighted in captions.",
                    },
                },
                "required": ["start_time", "end_time", "summary", "scores", "tags", "emphasis"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["insights", "clips"],
    "additionalProperties": False,
}

_TIME_RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "start_time": {"type": "number", "description": "Seconds from the start of the video."},
        "end_time": {"type": "number", "description": "Seconds from the start of the video."},
    },
    "required": ["start_time", "end_time"],
    "additionalProperties": False,
}

_CHAPTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "time": {"type": "number", "description": "Chapter start, seconds from the start of the video."},
        "title": {"type": "string", "description": "2-6 word chapter title."},
    },
    "required": ["time", "title"],
    "additionalProperties": False,
}

# Shot styles: the planner labels what each beat of a clip is about, so a
# screen + webcam shot can be a camera cut, a screen cut, an inset or a stack. Part of
# the call that already runs; asked only when the job enables shot styles.
_FOCUS_DESCRIPTION = (
    "Consecutive beats covering the clip, each labelled by what the viewer should be looking at."
)
_FOCUS_BEAT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "start_time": {"type": "number", "description": "Beat start, seconds from the start of the video."},
        "end_time": {"type": "number", "description": "Beat end, seconds from the start of the video."},
        "on": {"type": "string", "enum": ["face", "screen", "both"]},
    },
    "required": ["start_time", "end_time", "on"],
    "additionalProperties": False,
}

FOCUS_PROMPT = """

## SCREEN + WEBCAM FOCUS (the picture follows the words)

This footage is a screen recording with the presenter's webcam in a corner. For every clip, also return "focus": the clip cut into consecutive beats, each labelled by what the viewer should be looking at. The picture is part of the story: change it when the words change what matters, cut to a face because something is felt, cut to the screen because something is being pointed at, never because time has passed.
- "face": the presenter's face carries the moment: a reaction or laugh, a joke's delivery and its last word, an admission or opinion ("I think", "honestly", "I was wrong"), talking straight to the viewer ("you", "listen", "here's the thing"), an opening line said to the viewer, the closing line.
- "screen": something on the screen is the subject: "look", "this", "here", "it says", a name or number being read out, a result, an error, a page or list being described.
- "both": a reaction and the thing it reacts to are one moment (pointing at it while laughing). Rare: at most one beat in four.

Each beat is {"start_time": <seconds>, "end_time": <seconds>, "on": "face" | "screen" | "both"}, with times in seconds taken from the transcript, in order, with no gaps or overlaps, together covering the clip. The picture changes at a natural beat of the speech, about every 2 to 5 seconds, and never stays on one view longer than 6 seconds: a 15 second clip usually has 4 to 6 beats, a 45 second one 10 to 14. Beats shorter than 1.5 seconds are merged away. Cuts land where a phrase starts, not in the middle of a word. Audio events such as (laughter) are strong evidence for "face". Alternating mechanically (face, screen, face, screen) is as bad as never cutting: every cut needs a reason in the words, and a stretch where one view is right is one beat. A clip labelled "both" throughout, or one long beat, is wrong."""


def clip_plan_schema(longform: bool, focus: bool = False, preset: Optional[str] = None) -> dict[str, Any]:
    """Planner output schema; longform clips also carry skips, chapters and a description.

    `focus` adds the per-beat screen/face labels the shot styles read. A content preset swaps the rubric keys
    and adds the fields that preset's boundary rules read (the build-in-public payoff and opening).
    """
    if not longform and not focus and preset is None:
        return CLIP_PLAN_SCHEMA
    schema = copy.deepcopy(CLIP_PLAN_SCHEMA)
    item = schema["properties"]["clips"]["items"]
    if preset == PRESET_BUILD_IN_PUBLIC:
        item["properties"]["scores"] = {
            "type": "object",
            "properties": {dim: {"type": "number", "description": "0-10"} for dim in BIP_RUBRIC_DIMENSIONS},
            "required": list(BIP_RUBRIC_DIMENSIONS),
            "additionalProperties": False,
        }
        item["properties"].update({
            "kind": {"type": "string", "enum": list(BIP_MOMENT_KINDS), "description": "What kind of moment this is."},
            "opening": {
                "type": "string",
                "description": "What is already happening in the clip's first second (a reaction, an error on "
                               "screen, a strong line, the setup of the laugh).",
            },
            "payoff": {"type": "string", "description": "The exact words of the punchline line as spoken (its last few words), or what the screen shows."},
            "payoff_time": {
                "type": "number",
                "description": "Seconds from the start of the video when the punchline or payoff has finished landing "
                               "(the end of the last word of the funny line, the moment the result shows).",
            },
            "resolves_at": {
                "type": ["number", "null"],
                "description": "Seconds when a beat that is still resolving after the payoff has finished "
                               "(the second kill, a test run completing), or null when nothing is.",
            },
        })
        item["required"] = [*item["required"], "kind", "opening", "payoff", "payoff_time", "resolves_at", "skip"]
        item["properties"]["skip"] = {
            "type": "array",
            "items": _TIME_RANGE_SCHEMA,
            "description": "Flat stretches inside this one moment to cut out so its important parts play joined "
                           "together (jump cuts). Usually empty.",
        }
    if focus:
        item["properties"]["focus"] = {"type": "array", "items": _FOCUS_BEAT_SCHEMA, "description": _FOCUS_DESCRIPTION}
        item["required"] = [*item["required"], "focus"]
    if not longform:
        return schema
    item["properties"].update({
        "skip": {
            "type": "array",
            "items": _TIME_RANGE_SCHEMA,
            "description": "Tangents or dead stretches inside the clip to cut out (may be empty).",
        },
        "chapters": {
            "type": "array",
            "items": _CHAPTER_SCHEMA,
            "description": "Chapter starts inside the clip, the first at the clip start.",
        },
        "description": {"type": "string", "description": "2-4 sentence upload description."},
    })
    item["required"] = [*item["required"], "skip", "chapters", "description"]
    return schema


# Two clips may share at most this much footage before the weaker one is dropped.
MAX_CLIP_OVERLAP_MS = 5000

# Longform skips: shorter than this is pacing's job, not a content cut.
MIN_SKIP_MS = 8000
# A skip never removes more than this share of the clip's footage.
MAX_SKIP_SHARE = 0.4
# Chapters closer together than this are merged (YouTube needs 10 s minimum).
MIN_CHAPTER_GAP_MS = 20000


@dataclass
class ClipPlanResponse:
    """Response from clip planning."""
    
    segments: list[ClipPlanSegment]  # Renamed from clips to match pipeline expectation
    total_clips: int = 0
    target_platform: str = "tiktok"
    insights: Optional[str] = None
    api_costs: Optional[PlanningApiCosts] = None


@dataclass
class VisionFrame:
    """A video frame for vision analysis."""
    
    timestamp_ms: int
    file_path: str
    width: int
    height: int
    # Replaces the default "Frame at N seconds:" caption, for an image that holds several frames (a contact sheet).
    label: Optional[str] = None


@dataclass(frozen=True)
class PayoffWindow:
    """A clip's edges after the payoff rules (source ms), and the payoff times they were cut around."""

    start_ms: int
    end_ms: int
    payoff_ms: int
    resolves_ms: Optional[int]
    # Set when the planner's payoff time was moved to where its own quoted line ends (source ms: the time it gave).
    claimed_payoff_ms: Optional[int] = None
    # Set when a bigger measured laugh followed the first joke within BIGGER_LAUGH_WITHIN_MS: where it ends.
    laugh_end_ms: Optional[int] = None


# A word counts as the one the payoff time falls inside only when the time is clearly past its start:
# the planner reads times rounded to 0.1 s, so a time right at a word's start means the previous word.
PAYOFF_WORD_SNAP_TOLERANCE_MS = 100
# A payoff time this far past the planner's own end is the planner ending too early, not nonsense.
PAYOFF_MAX_OVERRUN_MS = 3000
# The quoted payoff line is evidence for the payoff time. At least this many words of it must be found back to
# back in the transcript, and at least this share of its words.
PAYOFF_TEXT_MIN_WORDS = 2
PAYOFF_TEXT_MATCH_SHARE = 0.6
# The planner's time is moved back to the end of its quoted line only when this many other words are spoken between
# the two: a few words of laughter or an "ha" after the line is the laugh landing, a new sentence is not.
PAYOFF_LATER_TALK_MIN_WORDS = 3
# Joke ending rule: a joke clip ends at the first joke that lands,
# unless a bigger measured laugh starts within this long after it, and then it ends after that laugh. A reaction
# counts as the first joke's own when it is still going at the payoff and starts within LANDS_WITHIN_MS of it.
JOKE_KINDS = ("laughter", "banter")
LAUGH_LANDS_WITHIN_MS = 2000
BIGGER_LAUGH_WITHIN_MS = 5000


def bigger_laugh_after_payoff(payoff_ms: int, peaks: Optional[list[AudioPeak]]) -> Optional[AudioPeak]:
    """The measured laugh the clip should run to after the first joke, or None when it ends at the joke.

    The first joke's own reaction is the first peak still going at the payoff that starts within
    LAUGH_LANDS_WITHIN_MS of it (none when the joke drew no measured laugh). A bigger laugh is a LATER peak
    (it starts after the payoff and after that reaction began) that starts within BIGGER_LAUGH_WITHIN_MS of the
    payoff and measures strictly more dB over its surroundings than the reaction does; with no reaction at all
    any laugh in that window is bigger. The strongest such laugh wins (the earliest on a tie).
    Pure and deterministic: the same payoff and peaks always give the same answer.
    """
    ordered = sorted(peaks or [], key=lambda p: (p.start_ms, p.end_ms))
    reaction = next((p for p in ordered if p.end_ms > payoff_ms and p.start_ms <= payoff_ms + LAUGH_LANDS_WITHIN_MS), None)
    floor_db = reaction.db_over if reaction is not None else float("-inf")
    after = reaction.start_ms if reaction is not None else payoff_ms
    bigger = [p for p in ordered if p.start_ms > max(payoff_ms, after)
              and p.start_ms <= payoff_ms + BIGGER_LAUGH_WITHIN_MS and p.db_over > floor_db]
    return min(bigger, key=lambda p: (-p.db_over, p.start_ms)) if bigger else None


def _as_ms(value: Any) -> Optional[int]:
    """Seconds as the planner gave them -> ms, or None when it is not a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(round(value * 1000))


def _spoken_form(text: Any) -> str:
    """A word as compared across the planner's quote and the transcript: lower case, letters and digits only."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def locate_payoff_text(
    payoff_text: Any,
    words: list[TranscriptWord],
    start_ms: int,
    claimed_ms: int,
) -> Optional[int]:
    """Where the planner's quoted payoff line ends in the transcript (ms), or None without a confident match.

    The planner quotes the line in "payoff" and gives its end in "payoff_time"; the two disagree when it reads a
    time off the end of the clip instead of off the line. The words are the evidence. The best match is the longest
    run of the quote's words found back to back inside the clip (to its claimed time); among equals the one nearest
    the claimed time wins.
    """
    if not isinstance(payoff_text, str):
        return None
    wanted = [form for form in (_spoken_form(part) for part in payoff_text.split()) if form]
    needed = max(PAYOFF_TEXT_MIN_WORDS, math.ceil(PAYOFF_TEXT_MATCH_SHARE * len(wanted)))  # a one-word quote never reaches it
    window = [w for w in words if start_ms <= w.start_time_ms <= claimed_ms + PAYOFF_MAX_OVERRUN_MS]
    spoken = [_spoken_form(w.word) for w in window]
    best: Optional[tuple[int, int, int]] = None  # (run length, -distance from the claimed time, end ms)
    previous = [0] * (len(spoken) + 1)
    for wanted_form in wanted:
        current = [0] * (len(spoken) + 1)
        for index, form in enumerate(spoken, 1):
            if form and form == wanted_form:
                current[index] = previous[index - 1] + 1
                if current[index] >= needed:
                    end_ms = window[index - 1].end_time_ms
                    candidate = (current[index], -abs(end_ms - claimed_ms), end_ms)
                    if best is None or candidate[:2] > best[:2]:
                        best = candidate
        previous = current
    return best[2] if best else None


def fit_payoff_window(
    start_ms: int,
    end_ms: int,
    payoff_s: Any,
    resolves_s: Any,
    transcript: list[TranscriptSegment],
    min_duration_ms: int,
    max_duration_ms: int,
    range_start_ms: Optional[int] = None,
    range_end_ms: Optional[int] = None,
    payoff_text: Any = None,
    peaks: Optional[list[AudioPeak]] = None,
    kind: Any = None,
) -> Optional[PayoffWindow]:
    """Cut a clip around its payoff: it ends within about a second of the punchline (or of the beat still
    resolving after it) and never inside a word or on top of the next one.

    The planner is told to do this; this makes it so, because a model that is asked for "about a second" still
    rolls on. A clip that ended before its payoff finished landing is extended to it. When that leaves the
    clip under the minimum length the in-point moves earlier (more setup for a stranger), never the end later.
    When the planner's quoted payoff line ends earlier in the transcript than the time it gave, with real talk
    in between, the line wins: the clip ends after the line, not after what was said next.
    Joke ending rule: a joke clip (`kind` in JOKE_KINDS) with measured `peaks` runs on to the end
    of a bigger laugh that starts within BIGGER_LAUGH_WITHIN_MS of the first joke, then ends within about a
    second of that laugh; see `bigger_laugh_after_payoff`. The planner's `resolves_s` is ignored for joke clips,
    so it cannot push the end past the first joke or that laugh.
    Returns None when the planner gave no usable payoff time; the caller then keeps the planner's own edges.
    """
    payoff_ms = _as_ms(payoff_s)
    if payoff_ms is None or not (start_ms <= payoff_ms <= end_ms + PAYOFF_MAX_OVERRUN_MS):
        return None
    words = sorted((w for seg in transcript for w in seg.words), key=lambda w: w.start_time_ms)
    claimed_ms = None
    line_end_ms = locate_payoff_text(payoff_text, words, start_ms, payoff_ms)
    if line_end_ms is not None:
        # Only a line that ends before the claimed time can have talk after it (none can lie between a line that
        # ends at or after the time and the time), so a time at or before the line is never moved.
        later_words = sum(1 for w in words if line_end_ms <= w.start_time_ms < payoff_ms)
        if later_words >= PAYOFF_LATER_TALK_MIN_WORDS:
            claimed_ms, payoff_ms = payoff_ms, line_end_ms
    resolves_ms = _as_ms(resolves_s)
    if resolves_ms is not None and not (payoff_ms <= resolves_ms <= payoff_ms + MAX_RESOLVE_AFTER_PAYOFF_MS):
        resolves_ms = None
    if kind in JOKE_KINDS:
        resolves_ms = None  # joke ending rule: a joke clip ends at its first joke or its bigger laugh, never a later beat

    def finish_word(time_ms: int) -> int:
        """A time inside a word moves to that word's end, so the payoff and the cut never split it."""
        for word in words:
            if word.start_time_ms + PAYOFF_WORD_SNAP_TOLERANCE_MS < time_ms < word.end_time_ms:
                return word.end_time_ms
        return time_ms

    payoff_ms = finish_word(payoff_ms)
    resolves_ms = finish_word(resolves_ms) if resolves_ms is not None else None
    laugh = bigger_laugh_after_payoff(payoff_ms, peaks) if kind in JOKE_KINDS else None
    if laugh is not None and range_end_ms is not None and laugh.end_ms > range_end_ms:
        laugh = None  # the chosen range ends inside that laugh: end at the first joke instead of dropping the clip
    laugh_end_ms = finish_word(laugh.end_ms) if laugh is not None else None
    cutoff_ms = max(payoff_ms, resolves_ms or 0, laugh_end_ms or 0)
    following = next((w for w in words if w.start_time_ms >= cutoff_ms), None)
    desired_end_ms = cutoff_ms + PAYOFF_TAIL_MS
    if following is not None:
        # Speech right after the payoff: stop before it, with room for the renderer's own audio padding.
        desired_end_ms = min(desired_end_ms, max(cutoff_ms, following.start_time_ms - NEXT_WORD_GUARD_MS))
    desired_end_ms = min(desired_end_ms, cutoff_ms + PAYOFF_MAX_TAIL_MS)

    if end_ms > desired_end_ms or end_ms < min(desired_end_ms, cutoff_ms + PAYOFF_MIN_TAIL_MS):
        end_ms = desired_end_ms
    if range_end_ms is not None:
        end_ms = min(end_ms, range_end_ms)
    if end_ms < cutoff_ms or end_ms <= start_ms:
        return None

    floor_ms = max(0, range_start_ms or 0)
    if end_ms - start_ms < min_duration_ms:
        wanted_start = end_ms - min_duration_ms
        if wanted_start < floor_ms:
            return None
        # Start at the latest transcript line that begins at or before the wanted in-point, when that keeps
        # the clip within its maximum; otherwise at the wanted time (word snapping settles it later).
        line_start = max((s.start_time_ms for s in transcript if floor_ms <= s.start_time_ms <= wanted_start),
                         default=wanted_start)
        start_ms = line_start if end_ms - line_start <= max_duration_ms else wanted_start
    elif end_ms - start_ms > max_duration_ms:
        # A tight cap makes this common. The in-point is the first word that starts at or after the latest
        # start the maximum allows, when the clip still keeps its minimum from there (a wordless stretch
        # after the latest start must not cost the clip); otherwise the latest start itself. The parser keeps this
        # start when its word snapping would put the clip past its maximum (see `_parse_planner_response`).
        latest_start = end_ms - max_duration_ms
        start_ms = next((w.start_time_ms for w in words
                         if latest_start <= w.start_time_ms < payoff_ms and end_ms - w.start_time_ms >= min_duration_ms),
                        latest_start)
    return PayoffWindow(start_ms=start_ms, end_ms=end_ms, payoff_ms=payoff_ms, resolves_ms=resolves_ms,
                        claimed_payoff_ms=claimed_ms, laugh_end_ms=laugh_end_ms)


class IntelligencePlannerService:
    """
    Service for planning viral clips with a frontier LLM via OpenRouter.

    Features:
    - Reads the full timestamped transcript (with speaker turns and audio
      events) and optional vision frames
    - Strict JSON-schema output with per-dimension rubric scores
    - Automatic model failover through OpenRouter's `models` routing
    - Retries on rate limits, provider outages and malformed output
    - Automatic clip count scaling based on video duration
    """

    def __init__(self):
        self.settings = get_settings()
        self._http_client: Optional[httpx.AsyncClient] = None
        
        if self.settings.uses_cli_backend:
            logger.info("Clip planning runs through the %s backend", self.settings.llm_backend)
        elif not self.settings.openrouter_api_key:
            logger.warning("OPENROUTER_API_KEY not set, intelligence planning will fail")

    def calculate_optimal_clip_count(
        self,
        video_duration_seconds: float,
        user_max_clips: Optional[int],
        auto_clip_count: bool = True,
        words_per_minute: Optional[float] = None,
    ) -> int:
        """
        Calculate optimal clip count based on video duration.
        
        Uses a scaled approach: longer videos get more clips, but with diminishing
        returns to prevent excessive clips on very long videos.
        
        Args:
            video_duration_seconds: Total video duration in seconds
            user_max_clips: User-requested maximum clips (upper bound). None = use config max_clips_absolute
            auto_clip_count: If True, auto-scale based on duration. If False, use user's max_clips directly.
            
        Returns:
            Optimal number of clips to generate
        """
        # Use config's max_clips_absolute as default when user_max_clips is None
        effective_max = user_max_clips if user_max_clips is not None else self.settings.max_clips_absolute
        
        if not auto_clip_count or not self.settings.clip_scaling_enabled:
            # Auto-scaling disabled by request or config, use user's requested count directly
            final_clips = min(effective_max, self.settings.max_clips_absolute)
            logger.info(
                f"Clip count (auto-scaling OFF): using max {effective_max} -> final: {final_clips}"
            )
            return final_clips
        
        video_duration_minutes = max(0.0, video_duration_seconds / 60.0)

        min_clips = self.settings.min_clips
        max_auto_clips = min(
            self.settings.max_suggested_clips,
            self.settings.max_clips_absolute,
        )
        tau_minutes = self.settings.clip_count_tau_minutes

        # Smooth saturation curve: grows quickly early, flattens for long videos.
        if tau_minutes <= 0:
            base_clips = min_clips
        else:
            growth = 1.0 - math.exp(-video_duration_minutes / tau_minutes)
            base_clips = min_clips + (max_auto_clips - min_clips) * growth

        base_clips = max(min_clips, int(round(base_clips)))

        # Transcript density multiplier (words per minute).
        density_factor = 1.0
        if words_per_minute and words_per_minute > 0:
            target_wpm = self.settings.transcript_density_target_wpm
            raw_factor = words_per_minute / max(1.0, target_wpm)
            density_factor = max(
                self.settings.transcript_density_min_factor,
                min(raw_factor, self.settings.transcript_density_max_factor),
            )

        adjusted_clips = int(round(base_clips * density_factor))
        adjusted_clips = min(adjusted_clips, max_auto_clips)

        # Don't exceed user's requested maximum (if provided)
        final_clips = min(adjusted_clips, effective_max, self.settings.max_clips_absolute)
        final_clips = max(final_clips, min_clips)

        logger.info(
            "Clip count scaling: "
            f"{video_duration_minutes:.1f} min video -> base {base_clips} clips "
            f"(tau: {tau_minutes}, min: {min_clips}, max_auto: {max_auto_clips}), "
            f"density_factor: {density_factor:.2f}, "
            f"effective max: {effective_max}, final: {final_clips}"
        )

        return final_clips

    def _count_transcript_words(self, transcript: list[TranscriptSegment]) -> int:
        """Count words in transcript segments for density calculation."""
        word_count = 0
        for seg in transcript:
            if not seg.text:
                continue
            word_count += len(re.findall(r"\b\w+\b", seg.text))
        return word_count

    def _resolve_effective_duration_seconds(
        self,
        start_time_seconds: Optional[float],
        end_time_seconds: Optional[float],
        video_metadata: Any,
        transcript: list[TranscriptSegment],
    ) -> tuple[float, str]:
        """Determine effective duration for scaling with a source label."""
        if start_time_seconds is not None or end_time_seconds is not None:
            start = max(0.0, start_time_seconds or 0.0)
            end = end_time_seconds
            if end is None:
                metadata_duration = getattr(video_metadata, "duration_seconds", None)
                if metadata_duration is not None and metadata_duration > 0:
                    end = metadata_duration
                elif transcript:
                    end = transcript[-1].end_time_ms / 1000.0
                else:
                    end = start
            return max(0.0, float(end) - start), "time_range"

        metadata_duration = getattr(video_metadata, "duration_seconds", None)
        if metadata_duration is not None and metadata_duration > 0:
            return float(metadata_duration), "metadata"

        if transcript:
            first_segment_start = transcript[0].start_time_ms / 1000.0
            last_segment_end = transcript[-1].end_time_ms / 1000.0
            return max(0.0, last_segment_end - first_segment_start), "transcript"

        return 0.0, "fallback"

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(
                base_url=self.settings.openrouter_base_url,
                # Reasoning over a multi-hour transcript can take minutes.
                timeout=httpx.Timeout(600.0, connect=30.0),
                headers={
                    "Authorization": f"Bearer {self.settings.openrouter_api_key}",
                    "HTTP-Referer": "https://github.com/smokeysrh/the-clipper",
                    "X-Title": "The Clipper AI Clipping Agent",
                },
            )
        return self._http_client

    async def plan_clips(
        self,
        transcript_result: TranscriptionResult,
        video_metadata: Any = None,
        max_clips: int = 5,
        auto_clip_count: bool = True,
        min_duration_seconds: Optional[int] = None,
        max_duration_seconds: Optional[int] = None,
        duration_ranges: Optional[list[str]] = None,
        target_platform: str = "tiktok",
        frames: Optional[list[VisionFrame]] = None,
        start_time_seconds: Optional[float] = None,
        end_time_seconds: Optional[float] = None,
        aspect_ratio: str = "9:16",
        focus_beats: bool = False,
        content_preset: Optional[str] = None,
        audio_peaks: Optional[list[AudioPeak]] = None,
        max_finished_seconds: Optional[int] = None,
    ) -> ClipPlanResponse:
        """
        Plan viral clips from video content.

        Args:
            transcript_result: TranscriptionResult from transcription service
            video_metadata: Optional video metadata
            max_clips: Maximum number of clips to generate
            auto_clip_count: If True, auto-scale clip count based on video duration
            min_duration_seconds: Minimum clip duration (ignored when duration_ranges is set)
            max_duration_seconds: Maximum clip duration (ignored when duration_ranges is set)
            duration_ranges: Optional list of selected duration ranges ('short', 'medium', 'long')
            target_platform: Target platform (tiktok, youtube_shorts, instagram_reels)
            frames: Optional sampled video frames for vision analysis
            start_time_seconds: Optional start of processing range (clips only from this point)
            end_time_seconds: Optional end of processing range (clips only until this point)
            aspect_ratio: Output aspect ratio; long 16:9 clips are planned as longform edits
            focus_beats: Also ask for per-beat face/screen/both labels (shot styles). Same call,
                a longer answer; a 16:9 longform edit never asks.
            content_preset: Name of the kind of footage (CONTENT_PRESETS) so the clips are judged by that
                footage's rubric and bounded by its payoff rules. None keeps the upstream podcast prompt;
                a 16:9 longform edit ignores it.
            audio_peaks: Measured loud moments (audio_peaks.py); with a preset they appear as events in
                the transcript the model reads.
            max_finished_seconds: The longest a finished clip may run once pacing has cut its dead air
                (clip_length.py). It lowers the planned maximum; with the preset the planner aims for it and a
                planned runtime may run a little past it. A 16:9 longform edit ignores it.

        Returns:
            ClipPlanResponse with identified clips
        """
        transcript = transcript_result.segments if transcript_result else []
        frames = frames or []

        if not transcript and not frames:
            logger.warning("No transcript or frames provided for clip planning")
            return ClipPlanResponse(segments=[], total_clips=0, target_platform=target_platform, insights="No content provided for analysis")

        # Store time range for validation
        self._start_time_seconds = start_time_seconds
        self._end_time_seconds = end_time_seconds
        
        # Filter transcript segments by time range if specified
        if start_time_seconds is not None or end_time_seconds is not None:
            start_ms = int((start_time_seconds or 0) * 1000)
            end_ms = int((end_time_seconds or float('inf')) * 1000)
            
            original_count = len(transcript)
            transcript = [
                seg for seg in transcript
                if seg.start_time_ms >= start_ms and seg.end_time_ms <= end_ms
            ]
            logger.info(
                f"Time range filter: {start_time_seconds}s - {end_time_seconds}s, "
                f"filtered {original_count} -> {len(transcript)} transcript segments"
            )
            
            # Also filter frames by time range
            if frames:
                original_frame_count = len(frames)
                frames = [
                    f for f in frames
                    if f.timestamp_ms >= start_ms and f.timestamp_ms <= end_ms
                ]
                logger.info(
                    f"Time range filter: filtered {original_frame_count} -> {len(frames)} frames"
                )
            audio_peaks = [p for p in audio_peaks or [] if p.end_ms > start_ms and p.start_ms < end_ms]

        if not transcript and len(frames) < 3:
            return ClipPlanResponse(
                segments=[], total_clips=0, target_platform=target_platform,
                insights="Visual-only planning needs at least three sampled frames",
            )

        # Calculate effective duration for clip count scaling
        effective_duration_seconds, duration_source = self._resolve_effective_duration_seconds(
            start_time_seconds,
            end_time_seconds,
            video_metadata,
            transcript,
        )

        word_count = self._count_transcript_words(transcript) if transcript else 0
        words_per_minute = None
        if effective_duration_seconds > 0 and word_count > 0:
            words_per_minute = word_count / (effective_duration_seconds / 60.0)
        
        # Apply clip count scaling algorithm
        user_max_clips = max_clips or self.settings.max_suggested_clips
        clip_count = self.calculate_optimal_clip_count(
            effective_duration_seconds,
            user_max_clips,
            auto_clip_count=auto_clip_count,
            words_per_minute=words_per_minute,
        )

        wpm_label = f"{words_per_minute:.1f}" if words_per_minute is not None else "n/a"
        logger.info(
            f"Planning clips: {len(transcript)} transcript segments, "
            f"{len(frames)} frames, requesting {clip_count} clips (scaled from user max {user_max_clips}), "
            f"duration_source={duration_source}, duration_seconds={effective_duration_seconds:.1f}, "
            f"words_per_minute={wpm_label} "
            f"duration_ranges={duration_ranges}"
        )

        # One set of bounds for the prompt, the parser and the end-snap cap.
        min_duration_seconds, max_duration_seconds = resolve_clip_duration_bounds(
            duration_ranges, min_duration_seconds, max_duration_seconds,
        )
        logger.info(f"Clip duration bounds: {min_duration_seconds}-{max_duration_seconds}s")

        # Clips can't overlap, so the range only fits so many of the minimum
        # length. Asking for more forces the model to pad or overlap.
        if effective_duration_seconds > 0:
            max_fit = max(1, int(effective_duration_seconds // min_duration_seconds))
            if clip_count > max_fit:
                logger.info(
                    f"Clip count capped {clip_count} -> {max_fit}: "
                    f"{effective_duration_seconds:.0f}s fits at most {max_fit} clips of {min_duration_seconds}s+"
                )
                clip_count = max_fit
        longform = bool(transcript) and is_longform(aspect_ratio, min_duration_seconds)
        self._current_longform = longform
        # Shot styles frame 9:16 shots; the labels ride on the planner call that runs anyway.
        self._current_focus = focus_beats and not longform
        if content_preset is not None and content_preset not in CONTENT_PRESETS:
            raise IntelligencePlanningError(f"Unknown content preset {content_preset!r}", retryable=False)
        # A preset judges 9:16 Shorts from speech. A 16:9 longform edit has its own prompt and ignores it,
        # and so does visual-only planning (no words to find a payoff in).
        self._current_preset = content_preset if (not longform and transcript) else None
        self._current_peaks = list(audio_peaks or []) if self._current_preset else []
        # The caller caps the finished clip. Pacing cuts dead air after this plan, so with the preset (its
        # prompt says so) the planned runtime may run a little past the cap; a cap at or over the maximum changes nothing.
        finished_max = (max_finished_seconds if max_finished_seconds is not None and not longform
                        and max_finished_seconds < max_duration_seconds else None)
        if finished_max is not None:
            max_duration_seconds = clip_length.planned_max_seconds(
                min_duration_seconds, max_duration_seconds, finished_max,
                paced=self._current_preset == PRESET_BUILD_IN_PUBLIC)
            logger.info(f"Finished clips capped at {finished_max}s: planned runtime "
                        f"{min_duration_seconds}-{max_duration_seconds}s")
        if longform:
            logger.info("Planning longform edits (16:9, 5+ minute clips)")

        # A range shorter than the shortest allowed clip can't yield a clip;
        # don't pay for a planner call to find that out.
        if duration_source != "fallback" and effective_duration_seconds < min_duration_seconds:
            reason = (
                f"Selected range ({effective_duration_seconds:.0f}s) is shorter than the "
                f"minimum clip length ({min_duration_seconds}s)"
            )
            logger.warning(f"{reason}; skipping clip planning")
            return ClipPlanResponse(segments=[], total_clips=0, target_platform=target_platform, insights=reason)

        self._current_target_platform = target_platform
        self._current_min_duration = min_duration_seconds
        self._current_max_duration = max_duration_seconds
        # A capped maximum is explicit: the parser's re-resolve must not take the selected ranges' maximum back.
        self._current_duration_ranges = None if finished_max is not None else duration_ranges
        self._current_transcript = transcript
        metadata_duration = getattr(video_metadata, "duration_seconds", None)
        self._current_video_duration = float(metadata_duration) if metadata_duration is not None else None
        
        # Build prompts
        has_frames = bool(frames) and bool(transcript) and not (
            self.settings.clipping_mode == "advanced" and not self.settings.planner_supports_images
        )
        if self._current_preset == PRESET_BUILD_IN_PUBLIC and transcript:
            system_prompt = self._build_build_in_public_system_prompt(
                clip_count, min_duration_seconds, max_duration_seconds,
                has_peaks=bool(self._current_peaks), has_frames=has_frames, finished_max=finished_max,
            )
        else:
            system_prompt = (
                self._build_longform_system_prompt(clip_count, min_duration_seconds, max_duration_seconds)
                if longform else
                self._build_system_prompt(clip_count, min_duration_seconds, max_duration_seconds, duration_ranges)
                if transcript else
                self._build_visual_only_system_prompt(clip_count, min_duration_seconds, max_duration_seconds, duration_ranges)
            )
        if self._current_focus:
            system_prompt += FOCUS_PROMPT
        transcript_text = self._build_transcript_text(transcript, self._current_peaks)
        
        logger.info("Transcript text length: %s chars", len(transcript_text))
        
        frames_to_send = frames[:48]
        if self.settings.clipping_mode == "advanced" and not self.settings.planner_supports_images:
            if not transcript:
                raise VisualPlanningUnsupportedError("Selected planner requires a video with speech")
            frames_to_send = []
        frame_images = await self._load_frames_as_base64(frames_to_send)
        if not transcript and len(frame_images) < 3:
            return ClipPlanResponse(
                segments=[], total_clips=0, target_platform=target_platform,
                insights="Visual-only planning could not load enough sampled frames",
            )
        self._current_visual_frame_times = (
            sorted(frame["timestamp_ms"] / 1000 for frame in frame_images)
            if not transcript else []
        )
        if not transcript and not any(
            right - left <= 45
            for left, right in zip(self._current_visual_frame_times, self._current_visual_frame_times[1:])
        ):
            return ClipPlanResponse(
                segments=[], total_clips=0, target_platform=target_platform,
                insights="Sampled visual frames are too far apart to support a short clip",
            )
        
        logger.debug(
            f"Loaded {len(frame_images)} frames as base64 images for vision analysis"
        )
        
        # Build multimodal message
        messages = self._build_vision_messages(
            system_prompt,
            transcript_text,
            frame_images,
            clip_count,
            transcript,
            self._current_video_duration or effective_duration_seconds,
            longform,
        )
        
        model_name = self.settings.cli_planner_model if self.settings.uses_cli_backend else self.settings.planner_model
        fallback_models = [] if self.settings.uses_cli_backend else self.settings.get_planner_fallback_models()
        logger.info(
            f"Calling planner model {model_name or 'CLI default'} "
            f"(backend: {self.settings.llm_backend}, "
            f"fallbacks: {fallback_models or 'none'}, "
            f"reasoning: {'model default' if self.settings.clipping_mode == 'advanced' else self.settings.planner_reasoning_effort}) for clip planning..."
        )

        max_attempts = 3
        cumulative_prompt_tokens = 0
        cumulative_completion_tokens = 0
        cumulative_total_tokens = 0
        cumulative_cost = 0.0
        cost_reported = True
        cost_incomplete = False
        attempts_made = 0
        served_by = model_name

        for attempt in range(max_attempts):
            attempts_made += 1
            try:
                response, usage_data = await self._call_openrouter(
                    model=model_name,
                    fallback_models=fallback_models,
                    messages=messages,
                )
                served_by = response.get("model") or model_name
                cumulative_prompt_tokens += usage_data["prompt_tokens"]
                cumulative_completion_tokens += usage_data["completion_tokens"]
                cumulative_total_tokens += usage_data["total_tokens"]
                if usage_data["cost"] is not None:
                    cumulative_cost += usage_data["cost"]
                else:
                    cost_reported = False
                    pricing = MODEL_PRICING.get(served_by, DEFAULT_PRICING)
                    if self.settings.clipping_mode == "advanced":
                        if self.settings.planner_input_price is not None and self.settings.planner_output_price is not None:
                            pricing = {"input": self.settings.planner_input_price, "output": self.settings.planner_output_price}
                        else:
                            pricing = None
                    if pricing is None:
                        cost_incomplete = True
                    else:
                        # Estimate only this response. Preserve reported charges
                        # from other attempts, including malformed responses.
                        cumulative_cost += (
                            usage_data["prompt_tokens"] * pricing["input"]
                            + usage_data["completion_tokens"] * pricing["output"]
                        )

                result = self._parse_clip_plan_response(response)
            except IntelligencePlanningError as e:
                if not e.retryable or attempt == max_attempts - 1:
                    logger.error(f"Clip planning failed after {attempts_made} attempt(s): {e}")
                    raise
                delay = 2 ** attempt
                logger.warning(
                    f"Clip planning attempt {attempts_made} failed ({e}); retrying in {delay}s..."
                )
                await asyncio.sleep(delay)
                continue

            result.segments = self._finalize_clips(result.segments, clip_count)
            result.total_clips = len(result.segments)
            result.api_costs = PlanningApiCosts(
                provider=self.settings.llm_backend if self.settings.uses_cli_backend else "openrouter",
                model=served_by,
                prompt_tokens=cumulative_prompt_tokens,
                completion_tokens=cumulative_completion_tokens,
                total_tokens=cumulative_total_tokens,
                estimated_cost_usd=round(cumulative_cost, 6),
                attempts=attempts_made,
                cost_incomplete=cost_incomplete,
                billing="subscription" if self.settings.uses_cli_backend else "metered",
            )
            if self.settings.uses_cli_backend:
                logger.info(
                    f"Planning used the subscription backend ({cumulative_total_tokens} tokens, "
                    f"{attempts_made} attempt(s), model={served_by}); no per-call cost"
                )
            else:
                logger.info(
                    f"Planning API cost: ${cumulative_cost:.6f} "
                    f"({cumulative_total_tokens} tokens, {attempts_made} attempt(s), "
                    f"model={served_by}, source={'openrouter' if cost_reported else 'estimate'})"
                )
            return result

    def _build_system_prompt(
        self,
        clip_count: int,
        min_duration: Optional[int] = None,
        max_duration: Optional[int] = None,
        duration_ranges: Optional[list[str]] = None,
    ) -> str:
        """Build the system prompt for the planner model."""
        min_duration, max_duration = resolve_clip_duration_bounds(duration_ranges, min_duration, max_duration)
        strict_bounds_text = f"STRICTLY between {min_duration} and {max_duration} seconds"

        duration_guidance = ""
        selected_ranges = [DURATION_RANGES[r][2] for r in duration_ranges or [] if r in DURATION_RANGES]
        if selected_ranges:
            duration_guidance = f"""
CRITICAL DURATION REQUIREMENTS:
The user has selected specific clip lengths. You MUST follow these EXACTLY:
{chr(10).join(f'- {r}' for r in selected_ranges)}

Each clip MUST be {strict_bounds_text}. Clips outside this range will be REJECTED.
Do NOT generate clips shorter than {min_duration} seconds or longer than {max_duration} seconds."""

        return f"""## YOUR ROLE

You are AI-Clipping-Agent, an elite virality analyst who identifies the most engaging, scroll-stopping segments from long-form videos for short-form content (TikTok, Reels, Shorts).

Before selecting clips, classify the video content type:
- Podcast/Interview: Prioritize quotable opinions, debate moments, surprising admissions, hot takes
- Tutorial/How-To: Prioritize "aha moment" reveals, before/after demonstrations, common-mistake warnings
- Vlog/Personal: Prioritize emotional peaks, story climaxes, humor, raw authenticity
- Presentation/Talk: Prioritize key insights, powerful analogies, audience-reaction moments
- Debate/Discussion: Prioritize clashes, counterarguments, concession moments

Include your content type classification in the "insights" field.

## TRANSCRIPT FORMAT

Each transcript line is `[start - end] (speaker) text (audio events)`, with times in seconds.
- Speaker labels (S1, S2, ...) mark who is talking. Back-and-forth exchanges, pushback, and one person reacting to another are strong clip material — but a clip must still make sense without knowing who the speakers are.
- Audio events such as (laughter) or (applause) are real reactions captured in the audio. They are strong evidence that a moment landed; weigh them heavily, and make sure the clip includes the setup that caused the reaction.

## EVALUATION RUBRIC

Score every clip you return on these 5 dimensions (each 0-10) in its "scores" object, using the keys hook, standalone, arc, quotability and ending. Be calibrated: reserve 8-10 for genuinely exceptional moments.

1. HOOK STRENGTH (0-10): Does the clip open with something that stops the scroll within the first 3 seconds? A clip that starts with dead air, "um", or a continuation scores 0-2. A clip that opens with a bold claim, shocking stat, or direct question scores 8-10.

2. STANDALONE CLARITY (0-10): Can a viewer understand this clip with ZERO context from the rest of the video? If the clip references "what I said earlier" or assumes knowledge from a previous segment, it scores 0-3. If it is a fully self-contained idea, it scores 8-10.

3. EMOTIONAL ARC (0-10): Does the clip contain a setup AND payoff within its duration? A build-up to a punchline, a problem to a solution, a question to an answer. A flat monotone segment with no arc scores 0-3. A complete mini-story scores 8-10.

4. QUOTABILITY (0-10): Does the clip contain a memorable, shareable statement — something a viewer would repeat, screenshot, or put in their bio? Generic advice scores 0-3. A punchy one-liner or hot take scores 8-10.

5. ENDING QUALITY (0-10): Does the clip end on a strong beat — a completed thought, a mic-drop moment, or a natural pause? Ending mid-sentence scores 0-2. Ending right after a powerful statement scores 8-10.

## HOOK TYPES TO LOOK FOR

Prioritize clips whose opening matches one of these proven hook patterns:
- Question hook: "Have you ever wondered why...?" / "What if I told you...?"
- Bold claim: "This is the biggest mistake most people make." / "Nobody talks about this."
- Contrarian take: "Everyone says X, but actually..." / "Hot take:"
- Number/stat: "I made $50K in 30 days doing this." / "97% of people get this wrong."
- Story opener: "So last week something crazy happened..." / "Let me tell you about the time..."
- Direct address: "If you're a developer, you need to hear this." / "Stop doing this right now."

## ANTI-PATTERNS — NEVER SELECT CLIPS THAT:

- Start mid-sentence or mid-thought. Always begin at the start of a sentence or idea.
- End mid-sentence without resolution. Always end on a completed thought or natural pause.
- Contain long pauses, "um"s, "uh"s, throat clearing, or stammering as the primary content.
- Require context from earlier in the video to make sense ("as I mentioned earlier", "going back to what we said").
- Are just transitions or filler ("okay so moving on...", "anyway let's talk about...", "so yeah").
- Contain the same core point as another selected clip. Each clip must cover a distinct idea.
- Feature the speaker trailing off, losing their train of thought, or being interrupted without resolution.

## CLIP DIVERSITY RULES

- SPREAD: Distribute clips across the full video timeline. Do not cluster multiple clips from the same section.
- NO OVERLAP: No two clips should share more than 5 seconds of content. If two great moments are adjacent, pick the stronger one.
- TOPIC VARIETY: If the video covers multiple topics, represent different topics across clips.
- TONE MIX: Prefer a mix of tones across the clip set — not all high-energy or all calm. Include variety.

## TITLE GUIDELINES

The "summary" field is the title displayed on screen. It must be 2-7 words.

Rules:
- Use curiosity gaps: "Why Most Developers Get This Wrong", "The Truth About AI Coding"
- Use power words when appropriate: "brutal", "insane", "secret", "truth", "nobody", "actual"
- Match the speaker's energy — if they are calm and analytical, do NOT use hyperbolic clickbait
- NEVER use generic titles: "Great Advice", "Important Point", "Good Tip", "Interesting Thought"
- Each title across all clips must be unique — no repeated words or patterns
- Think: would this title make someone stop scrolling on TikTok?

## CAPTION EMPHASIS

For each clip, list 2-5 single words, exactly as spoken inside the clip, that carry its punch: numbers and money ("$50K", "97%"), strong verbs, surprising nouns, names. They are highlighted in a contrasting color in the burned-in captions. Never pick articles, pronouns, filler, or words that are not spoken in that clip.

## OUTPUT FORMAT

Return exactly {clip_count} clips as JSON:
{{
  "insights": "<content type classification + brief analysis of the video's key themes and why these clips were selected>",
  "clips": [
    {{
      "start_time": <number in seconds>,
      "end_time": <number in seconds>,
      "summary": "<2-7 word title>",
      "scores": {{"hook": <0-10>, "standalone": <0-10>, "arc": <0-10>, "quotability": <0-10>, "ending": <0-10>}},
      "tags": ["tag1", "tag2"],
      "emphasis": ["word1", "word2"]
    }}
  ]
}}
{duration_guidance}
## STRICT RULES

- DURATION: Each clip MUST be {strict_bounds_text}. This is NON-NEGOTIABLE.
- Verify: (end_time - start_time) >= {min_duration} AND (end_time - start_time) <= {max_duration}
- Return times in SECONDS (not milliseconds), taken from the transcript timestamps
- Start each clip at the beginning of a transcript line and end it at the end of one
- Clips that violate the duration requirements will be REJECTED
- Order clips best first"""

    def _build_build_in_public_system_prompt(
        self,
        clip_count: int,
        min_duration: int,
        max_duration: int,
        has_peaks: bool,
        has_frames: bool,
        finished_max: Optional[int] = None,
    ) -> str:
        """System prompt for the build-in-public preset: a live stream of someone building a
        business on camera with an AI squad. Replaces the podcast rubric, quotable one-liners and guru hooks.

        `finished_max` caps the finished clip: the length and jump-cut rules then aim for it, and
        `max_duration`, the planned runtime's hard limit, lies a little past it (clip_length.py). Without it the
        prompt is the plain one."""
        if finished_max is None:
            aim = min_duration + PACING_ALLOWANCE_SECONDS
            longer = "Only wins, fixes and real stories take longer, as long as their arc needs."
            aim_rule = f"aim for at least {aim} seconds"
            why_skip = "Never skip just to make a clip shorter: skip when what stays is better than what was there."
        else:
            # Pacing cuts about a quarter of a planned runtime, so a plan aimed at the uncapped
            # 17 s would finish under the 15 s floor. Aim past the floor by the runtime allowance instead.
            aim = min(min_duration + clip_length.PACED_RUNTIME_ALLOWANCE_SECONDS, finished_max)
            longer = (f"Every finished clip runs {finished_max} seconds or less, a win, a fix or a story too. When a "
                      "moment needs longer, keep its setup and its payoff and cut its weakest stretch with a skip (see "
                      "JUMP CUTS); never give up the setup or the payoff to make it fit.")
            aim_rule = (f"aim for at least {aim} seconds and at most {finished_max}; go up to {max_duration} only when "
                        "the clip has pauses to lose")
            why_skip = ("Skip when what stays is better than what was there, or when the moment would otherwise run past "
                        f"{finished_max} seconds: then skip its weakest stretch, the part a viewer would miss least.")
        evidence = ["- Transcript lines `[start - end] text`, times in seconds from the start of the video."]
        if has_peaks:
            evidence.append(
                f"- Audio events, as lines like `[41.2 - 43.0] {AUDIO_PEAK_EXAMPLE}`. They are measured, not guessed: the "
                "room got much louder, in the voice range, for a sustained stretch. They are strong evidence that a moment "
                "landed, and they show how hard. They do not say what happened: confirm it from the words and the frames. "
                "A loud stretch with nothing funny or exciting in the words is probably game noise or a bump; ignore it. A "
                "line that is plainly funny with no loud stretch after it can still be a clip."
            )
        if has_frames:
            evidence.append(
                "- Contact sheets of frames, each tile stamped with its time in seconds. A thin grid covers the whole "
                "recording, with extra frames just before and in the middle of each loud stretch. Use them to see what the "
                "screen shows: an error, a test going green, a deploy, the thing working. A frame is a clue, not proof: "
                "never claim to know what happened between frames."
            )
        return f"""## YOUR ROLE

You are the clip editor for a build-in-public live stream: someone building a business live on camera with a squad of AI agents, and the people hanging out in voice chat with them. The footage is a screen recording with a webcam in a corner. You pick the moments an audience would stop for and share, and you cut each one the way a short-form editor would: open on something already happening, end the instant the payoff lands.

This is not a podcast and not gaming content. Never pick a moment because something blew up on screen or because someone said a clever line in a calm voice. Pick it because people reacted, something worked, something broke and got fixed, or something landed.

Put the kind of moment in each clip's "kind" and a one-line analysis of the stream in "insights".

## WHAT TO PICK, BEST FIRST

1. LAUGHTER (kind "laughter"). People actually cracking up, or a line built to get a laugh that gets one. The clip includes the setup so a stranger gets the joke and ends on the punchline.
2. EXCITEMENT AND HYPE (kind "excitement"). Someone loses it with joy: shouting, "let's go", a hyped reaction, the squad cheering.
3. BREAKTHROUGH (kind "breakthrough"). It finally works: the test goes green, the deploy lands, the agent does the thing. The screen shows it and a person reacts.
4. HONEST FAIL, THEN THE FIX (kind "fail-then-fix"). Something breaks (an error on screen, a bad call, a self-own), they own it, and the fix lands inside the same clip.
5. EARNED MOTIVATION (kind "motivation"). A motivational line that comes out of a real struggle or result inside the clip. Generic advice with no moment behind it is not a clip.
6. BANTER (kind "banter"), only when it is funny or shocking. Ordinary chatter is not a clip.

Never pick: silent coding or waiting for a build, reading chat or docs aloud, intros and housekeeping ("okay so today we're gonna..."), setup talk, calm explanation, tangents, a point with no moment behind it, anything that only makes sense if you saw the rest of the stream. Gameplay action (kills, explosions) is never a reason by itself: when a game is on screen, pick the people's reaction or the joke, not the action.

## EVIDENCE YOU HAVE

{chr(10).join(evidence)}

## HOOKS ARE EARNED BY THE CLIP

The opening of a clip is its hook, and the clip must deliver exactly what the opening promises. Open on something already happening in the first second: a reaction, an error on screen, a strong line, the setup of a laugh. Never open on "so", a greeting, throat-clearing, dead air or a continuation of an earlier point. Put what is happening in that first second in "opening". Never pick a clip whose opening promises something the clip does not show. No guru framing, no money claims, no "how I made X": a big claim is fine only when the clip actually shows it.

## WHERE A CLIP STARTS

Choose the in-point so a stranger gets the context: the one or two lines of setup the joke or the win depends on, and no more. If you cannot say what the viewer needs to know, you are starting too early. If a viewer would ask "what is this about?", you are starting too late. Start at the beginning of a transcript line.

## WHERE A CLIP ENDS

End within about one second after the punchline or payoff lands. A clip that rolls on with no reason to end is a defect, and laughter that keeps going after the punchline is not a reason to keep rolling.

End on the FIRST line that lands the laugh or the result. Whatever comes after it is not part of the clip: a second joke, a callback or riff on the same joke, banter about the joke, "yeah, good point", an explanation, a new topic. A bit that keeps going and gets bigger after the first line landed is still cut at the first line: shorter and tighter wins. One exception, which code applies for you: when a bigger measured laugh (a louder audio event) starts within 5 seconds after the first line, the clip runs to the end of that laugh. Still give payoff_time at the first line and end_time right after it; never stretch the clip yourself to reach a later joke. If the talk after it is a different, bigger punchline of its own, that is a different clip, never two stitched into one. A jump cut (below) only removes a flat stretch inside ONE moment, never joins two moments. Only a beat that is the same moment still resolving (the next kill, the test run finishing) is let finish. When a loud stretch (laughter) starts right after a line, that line is the punchline.
- "payoff": the exact words of the punchline line as spoken (its last few words are enough), or what the screen shows. Code finds those words in the transcript, so quote them, never paraphrase.
- "payoff_time": the second the payoff has finished landing: the end of the last word of that line, or the moment the result shows on screen. Read it off the transcript line that carries the quoted words, never off the end of the clip.
- "resolves_at": null, unless a beat is still resolving after the payoff (the second kill finishing, a test run completing, a deploy going green). Then it is the second that beat finishes, and the clip runs to there and stops.
- "end_time": right after payoff_time (or resolves_at), by less than one second.

## JUMP CUTS: "skip"

A moment is often a strong opening and a strong payoff with a flat stretch between them: waiting on a build, a long pause, a tangent that goes nowhere, someone reading something out. Do not keep the flat stretch and do not give up the moment. List the flat stretch in the clip's "skip" array and code cuts it out, so the viewer gets the important parts joined together. The Short plays in the order of the video; only the skipped stretches are gone.
- Each skip is {{"start_time": <seconds>, "end_time": <seconds>}} on the video's timeline: it starts right after the last word you keep and ends right before the first word you keep again. Code moves both edges onto the nearest words, so name the words, not the silence around them.
- A skip lies inside ONE moment, between its setup and its payoff. Two separate moments are two clips, never one clip with a skip between them.
- A skip is at least {jump_cuts.MIN_SKIP_MS // 1000} seconds (shorter pauses are cut by pacing already). Every piece that stays between skips, and before the first and after the last, is at least {jump_cuts.MIN_PIECE_MS / 1000:g} seconds. At most {jump_cuts.MAX_SKIPS} skips per clip; one is typical and most clips need none. {why_skip}
- The clip opens on its strongest line. When the first stretch is flat, move start_time later instead of skipping into the middle of the clip. Never skip the setup the payoff depends on, and never skip the reaction after the line.
- start_time, end_time, payoff_time and resolves_at all stay on the video's own timeline, and payoff_time lies in a stretch that stays, never inside a skip. A clip's RUNTIME is (end_time - start_time) minus all its skips; that is what must be {min_duration} to {max_duration} seconds. (end_time - start_time) may be longer, up to {jump_cuts.MAX_WINDOW_MS // 60000} minutes, when skips take the rest.
- No skip: "skip": [].

## LENGTH

Most funny clips run 10 to 30 seconds. A funny clip that runs past 30 seconds has usually kept going after its punchline: cut it back to the first line that landed. {longer} Each clip's runtime (end_time - start_time, minus its skips) MUST be {min_duration} to {max_duration} seconds, or it is rejected. Dead air is cut out after you pick, so the finished clip comes out a little shorter than your window: {aim_rule}. When the payoff lands sooner than that, start earlier with more setup. Never roll on past the payoff to reach the length.

## EVALUATION RUBRIC

Score every clip on these 5 dimensions (each 0-10) in its "scores" object, with the keys hook, standalone, arc, energy and ending. Be calibrated: reserve 8-10 for exceptional moments.

1. hook: is something already happening in the first second (a reaction, an error, a strong line, the setup of a laugh)? Dead air, "um", or a continuation scores 0-2.
2. standalone: does a stranger get it with no knowledge of the stream? Needs an earlier explanation scores 0-3.
3. arc: setup and payoff both inside the clip? A flat stretch scores 0-3; a complete small story scores 8-10.
4. energy: real laughter, excitement or a visible win or fix, shown by the audio events, the words and the frames. A calm moment scores 0-3.
5. ending: does it end right after the payoff, within about a second? Rolls on well past it, or cuts before it lands, scores 0-3.

## CLIP SET

- SPREAD: spread clips across the recording. NO OVERLAP: no two clips share more than 5 seconds. Pick the stronger of two adjacent moments.
- Mix the kinds when the recording has them, but never pad: return up to {clip_count} clips, best first, and fewer when the rest are weak.
- "summary": 2-7 words naming what happens, plain and specific. No clickbait and no generic titles. Each unique.
- "emphasis": 2-5 single words exactly as spoken inside the clip that carry its punch (names, numbers, the funny word). Never articles, pronouns or filler.

## OUTPUT FORMAT

Return JSON:
{{
  "insights": "<one line on the stream and why these moments>",
  "clips": [
    {{
      "start_time": <seconds>,
      "end_time": <seconds>,
      "summary": "<2-7 word title>",
      "kind": "laughter" | "excitement" | "breakthrough" | "fail-then-fix" | "motivation" | "banter",
      "opening": "<what is happening in the first second>",
      "payoff": "<the exact words of the punchline line, or what the screen shows>",
      "payoff_time": <seconds>,
      "resolves_at": <seconds> | null,
      "skip": [{{"start_time": <seconds>, "end_time": <seconds>}}],
      "scores": {{"hook": <0-10>, "standalone": <0-10>, "arc": <0-10>, "energy": <0-10>, "ending": <0-10>}},
      "tags": ["tag1", "tag2"],
      "emphasis": ["word1", "word2"]
    }}
  ]
}}

## STRICT RULES

- DURATION: each clip's runtime, (end_time - start_time) minus its skips, MUST be between {min_duration} and {max_duration} seconds.
- Return times in SECONDS, taken from the transcript timestamps. Start each clip at the beginning of a transcript line.
- payoff_time must lie inside the clip and outside every skip, and end_time must be less than one second after payoff_time (or resolves_at).
- Order clips best first"""

    def _build_longform_system_prompt(
        self,
        clip_count: int,
        min_duration: int,
        max_duration: int,
    ) -> str:
        """System prompt for 16:9 longform edits (5+ minute YouTube-style episodes)."""
        return f"""## YOUR ROLE

You are a senior YouTube editor. From the transcript of a long video, cut up to {clip_count} standalone horizontal episodes of {min_duration // 60}-{max_duration // 60} minutes each ({min_duration}-{max_duration} seconds). Each episode is published on its own as a longform YouTube video, so it must hold a viewer from the first second to the last with no knowledge of the rest of the source.

Classify the source first (podcast/interview, tutorial, talk, vlog, debate, stream) and say so in "insights".

## TRANSCRIPT FORMAT

Each transcript line is `[start - end] (speaker) text (audio events)`, with times in seconds. Speaker labels (S1, S2, ...) mark turns. Audio events such as (laughter) or (applause) are real reactions and mark moments that landed.

## WHAT MAKES A GOOD EPISODE

- ONE COHERENT TOPIC OR STORY. Start where the topic is introduced and end where it is resolved. Follow topic boundaries, not arbitrary time slices.
- STRONG OPENING. The first 30 seconds must make the stakes or the question clear (a claim, a question, the start of a story). Never open on small talk, housekeeping, sponsor reads or "as I was saying".
- SUSTAINED INTEREST. Prefer stretches with a clear progression: setup, development, payoff. Several beats of insight or story, not one idea stretched thin.
- CLEAN ENDING. End on a conclusion, a takeaway or a punchline, at the end of a sentence. Never end mid-thought or on "anyway, moving on".
- DISTINCT EPISODES. Each covers a different topic. Episodes never overlap by more than 5 seconds.

## SKIPS (TIGHTENING THE EDIT)

Inside an episode you may list "skip" ranges to cut out: tangents that leave the topic, sponsor reads, technical problems, long off-topic banter, or repeated points. Rules:
- Each skip is at least 8 seconds long and lies strictly inside the episode.
- Start a skip right after a sentence ends and end it right before a sentence starts, so the jump is clean.
- Only skip what a viewer would not miss; the episode must still flow without it. Most episodes need zero to three skips. Never skip the setup of a later payoff.
- Skips together remove at most 40% of the episode.
- RUNTIME: (end_time - start_time) minus all skips must still be at least {min_duration} seconds, and (end_time - start_time) must be at most {max_duration} seconds.
Do not list pauses or filler words; those are removed automatically.

## CHAPTERS

List 3-8 chapters per episode for the YouTube chapter list. The first chapter starts exactly at the episode's start_time. Chapters are at least 30 seconds apart, sit at real topic shifts, are not inside skips, and have 2-6 word titles.

## SCORES

Score each episode 0-10 on these keys (be calibrated; reserve 8-10 for exceptional material):
- hook: how well the first 30 seconds earn the next 10 minutes
- standalone: understandable with zero context from the rest of the source
- arc: a complete progression from setup to payoff
- quotability: density of insight, story or memorable moments across the whole runtime (retention)
- ending: how conclusive and satisfying the final beat is

## TITLES, DESCRIPTION, TAGS

- "summary": a 2-7 word YouTube title that promises exactly what the episode delivers. Curiosity is good; clickbait the episode doesn't pay off is not. Match the speaker's tone. Each title unique.
- "description": 2-4 plain sentences describing what the viewer will learn or see, for the upload description.
- "tags": 3-8 topical keywords.
- "emphasis": 2-5 single key words spoken in the episode (names, numbers, key terms).

## OUTPUT

Return JSON with "insights" and "clips" (up to {clip_count}, best first). Times are in SECONDS taken from the transcript timestamps. Start each clip at the beginning of a transcript line and end it at the end of one. Clips outside {min_duration}-{max_duration} seconds are REJECTED."""

    def _build_visual_only_system_prompt(
        self,
        clip_count: int,
        min_duration: Optional[int],
        max_duration: Optional[int],
        duration_ranges: Optional[list[str]],
    ) -> str:
        """Ask for clips only when sampled video frames show a clear visual event."""
        minimum, maximum = resolve_clip_duration_bounds(duration_ranges, min_duration, max_duration)
        return f"""You are selecting short clips from a video with no usable speech transcript.
Use only the timestamped sample frames. Do not claim to know what was said, what audio played,
or what happened between frames. Select a clip only when visible evidence shows a distinct,
self-contained action, reveal, transformation, demonstration, or scene with a clear payoff.
Static slides, a still image, and visually ambiguous footage do not qualify. If the evidence
is too sparse, return an empty clips array. Never invent a spoken quote or caption words.

Return JSON with "insights" and "clips". Return at most {clip_count} clips. Each clip must be
{minimum} to {maximum} seconds long, contained within the video's duration, and grounded in
the timestamps of the sample frames. Prefer intervals with multiple relevant frames.
Each clip needs start_time and end_time in seconds, a factual 2-7 word summary, tags,
an empty emphasis array, and scores with hook, standalone, arc, quotability, and ending
values from 0 to 10. Treat quotability as shareability of the visible moment, not speech.
Do not overlap clips by more than 5 seconds."""

    def _build_transcript_text(self, transcript: list, audio_peaks: Optional[list[AudioPeak]] = None) -> str:
        """Build formatted transcript text: `[start - end] (speaker) text (events)`.

        Measured audio peaks, when given, are interleaved as event lines at their start time.
        """
        if not transcript:
            return "[No transcript available]"

        lines = []
        pending_peaks = sorted(audio_peaks or [], key=lambda p: p.start_ms)
        for seg in transcript:
            while pending_peaks and pending_peaks[0].start_ms <= seg.start_time_ms:
                lines.append(audio_peak_line(pending_peaks.pop(0)))
            time_str = f"[{seg.start_time_ms / 1000:.1f} - {seg.end_time_ms / 1000:.1f}]"
            speaker = f"({seg.speaker_label}) " if seg.speaker_label else ""
            events = getattr(seg, "audio_events", None) or []
            event_str = f" {' '.join(events)}" if events else ""
            lines.append(f"{time_str} {speaker}{seg.text}{event_str}")
        lines.extend(audio_peak_line(peak) for peak in pending_peaks)

        return "\n".join(lines)

    async def _load_frames_as_base64(
        self,
        frames: list[VisionFrame],
    ) -> list[dict]:
        """Load frames as base64-encoded images."""
        results = []
        
        for frame in frames:
            try:
                with open(frame.file_path, "rb") as f:
                    image_data = f.read()
                
                base64_data = base64.b64encode(image_data).decode("utf-8")
                
                # Determine MIME type from extension
                ext = os.path.splitext(frame.file_path)[1].lower()
                mime_type = {
                    ".png": "image/png",
                    ".webp": "image/webp",
                    ".gif": "image/gif",
                }.get(ext, "image/jpeg")
                
                results.append({
                    "base64": base64_data,
                    "mime_type": mime_type,
                    "timestamp_ms": frame.timestamp_ms,
                    "label": frame.label,
                })
                
            except Exception as e:
                logger.warning(f"Failed to load frame {frame.file_path}: {e}")
        
        return results

    def _build_vision_messages(
        self,
        system_prompt: str,
        transcript_text: str,
        frame_images: list[dict],
        clip_count: int,
        transcript: list[TranscriptSegment],
        video_duration_seconds: float = 0.0,
        longform: bool = False,
    ) -> list[dict]:
        """Build the planner messages (transcript, plus frames when provided)."""
        user_content = []

        video_duration = video_duration_seconds or (
            transcript[-1].end_time_ms / 1000 if transcript else 0
        )

        sheets = any(frame.get("label") for frame in frame_images)
        frames_note = (
            f"\n\nBelow are {len(frame_images)} image{'s' if len(frame_images) != 1 else ''} of frames from the video, "
            "each labelled with the times it shows. Use them to see what is on screen at the moments in the transcript "
            "and the audio events."
            if sheets else
            f"\n\nBelow are {len(frame_images)} sample frames from the video at regular "
            "intervals. Use these to understand the visual content and identify compelling moments."
            if frame_images else ""
        )
        source_description = (
            f"Here is the transcript of the video:\n\n{transcript_text}"
            if transcript else
            "No usable speech transcript is available. Judge only the visible sample frames."
        )
        user_content.append({
            "type": "text",
            "text": f"{source_description}\n\nThe video is approximately {video_duration:.0f} seconds long.{frames_note}",
        })

        # Add frames as images with timestamps
        for frame in frame_images:
            user_content.append({
                "type": "text",
                "text": frame.get("label") or f"Frame at {frame['timestamp_ms'] / 1000:.1f} seconds:",
            })
            user_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{frame['mime_type']};base64,{frame['base64']}",
                    "detail": "low",  # Use low detail to reduce token count
                },
            })
        
        # Add final instruction
        user_content.append({
            "type": "text",
            "text": (
                f"\nBased on the {'transcript and frames' if frame_images else 'transcript'} above, "
                f"identify up to {clip_count} complete, self-contained longform episodes. "
                "Return fewer rather than pad with weak material. Return your response as JSON."
                if longform else
                f"\nBased on the {'transcript and frames' if frame_images else 'transcript'} above, "
                f"pick up to {clip_count} moments worth a Short, best first, and fewer rather than pad with a weak one. "
                "Return your response as JSON."
                if getattr(self, "_current_preset", None) else
                f"\nBased on the {'transcript and frames' if frame_images else 'transcript'} above, "
                f"identify the {clip_count} most viral-worthy segments. Return your response as JSON."
                if transcript else
                f"\nSelect up to {clip_count} visually compelling segments supported by these frames. "
                "Return an empty clips array if none qualify. Return your response as JSON."
            ),
        })
        
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _planner_max_output_tokens(self) -> int:
        """Output budget of one planning call, reasoning tokens included.

        The CLI backends ask for Claude Code's whole ceiling: 32,000 tokens ran out on a
        3-hour stream at max effort, and the subscription bills no per-token
        cost. OpenRouter keeps `planner_max_output_tokens`, which fits every provider in
        the fallback chain.
        """
        if self.settings.uses_cli_backend:
            return CLAUDE_MAX_OUTPUT_TOKENS
        return self.settings.planner_max_output_tokens

    def _build_request_payload(
        self,
        model: str,
        fallback_models: list[str],
        messages: list[dict],
    ) -> dict:
        """Build the OpenRouter chat payload for a clip-planning request."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": self._planner_max_output_tokens(),
            "response_format": json_schema_format(
                "clip_plan",
                clip_plan_schema(
                    getattr(self, "_current_longform", False), getattr(self, "_current_focus", False),
                    getattr(self, "_current_preset", None),
                ),
            ),
            # Repairs near-miss JSON (trailing commas, stray fences) server-side.
            "plugins": [{"id": "response-healing"}],
            # Only route to endpoints that honour every parameter above, so a
            # provider can't silently drop the schema or reasoning settings.
            "provider": {"require_parameters": True},
        }
        if fallback_models:
            payload["models"] = fallback_models

        # Advanced accepts models without configurable reasoning. Let the
        # selected model use its defaults instead of requiring a preset effort.
        if self.settings.clipping_mode != "advanced":
            apply_reasoning(payload, self.settings.planner_reasoning_effort)
        return payload

    async def _call_openrouter(
        self,
        model: str,
        messages: list[dict],
        fallback_models: Optional[list[str]] = None,
    ) -> tuple[dict, dict]:
        """Call OpenRouter chat completions (see clip_engine.services.openrouter).

        Raises:
            IntelligencePlanningError: with `retryable=True` for rate limits,
            provider outages and network failures.
        """
        client = await self._get_client() if not self.settings.uses_cli_backend else None
        payload = self._build_request_payload(model, fallback_models or [], messages)
        try:
            if client is None:
                return await cli_chat_completion(self.settings, payload)
            return await chat_completion(client, payload)
        except OpenRouterError as e:
            raise IntelligencePlanningError(
                str(e), retryable=e.retryable, reason=getattr(e, "reason", None),
            ) from e

    def _parse_clip_plan_response(self, response: dict) -> ClipPlanResponse:
        """Parse OpenRouter response into ClipPlanResponse."""
        try:
            content, finish_reason = message_text(response)
            if not content:
                raise IntelligencePlanningError(
                    f"Planner returned no content (finish_reason={finish_reason})"
                )
            if finish_reason == "length":
                logger.warning(
                    "Planner output hit max_tokens "
                    f"({self._planner_max_output_tokens()}); response may be truncated"
                )

            logger.info("Planner response length: %s chars", len(content))

            # Try to parse JSON
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                # Try to extract JSON from text: first opening bracket through
                # the last closing one. A regex search for that span
                # backtracks quadratically on a long, unclosed response.
                end = max(content.rfind("]"), content.rfind("}"))
                starts = [i for i in (content.find("["), content.find("{")) if 0 <= i < end]
                if starts:
                    parsed = json.loads(content[min(starts):end + 1])
                else:
                    logger.error("Failed to parse JSON from planner response")
                    raise IntelligencePlanningError("Failed to parse JSON from planner response")
            
            logger.info(f"Parsed response structure: {type(parsed).__name__}, keys: {parsed.keys() if isinstance(parsed, dict) else 'N/A'}")
            
            # Handle array response (clips directly)
            if isinstance(parsed, list):
                clips_data = parsed
                insights = None
            else:
                clips_data = parsed.get("clips", [])
                insights = parsed.get("insights")
            
            logger.info(f"Found {len(clips_data)} clips in response before validation")
            
            # Duration bounds resolved in plan_clips (re-resolved so direct
            # callers can't disagree with the prompt).
            duration_ranges = getattr(self, '_current_duration_ranges', None)
            min_duration, max_duration = resolve_clip_duration_bounds(
                duration_ranges,
                getattr(self, '_current_min_duration', None),
                getattr(self, '_current_max_duration', None),
            )
            start_time_limit = getattr(self, '_start_time_seconds', None)
            end_time_limit = getattr(self, '_end_time_seconds', None)
            transcript = getattr(self, '_current_transcript', [])
            video_duration = getattr(self, '_current_video_duration', None)
            if video_duration is not None and video_duration > 0:
                end_time_limit = min(end_time_limit, video_duration) if end_time_limit is not None else video_duration
            snapping = self.settings.sentence_snapping_enabled and bool(transcript)

            # Pre-process clips (filter invalid ones and enforce duration bounds)
            valid_clips_data = []
            for clip in clips_data:
                start = clip.get("start_time", clip.get("startTime", clip.get("start", 0)))
                end = clip.get("end_time", clip.get("endTime", clip.get("end", 0)))
                
                # Convert to seconds if needed (check if values are too large for seconds)
                if start > 100000:  # Likely milliseconds
                    start = start / 1000
                if end > 100000:
                    end = end / 1000
                
                duration = end - start
                
                # Skip clips that are way too short (less than 5 seconds)
                if duration < 5:
                    logger.warning(f"Filtering clip with duration {duration}s - too short (< 5s)")
                    continue
                
                # Validate clip is within time range if specified
                if start_time_limit is not None and start < start_time_limit:
                    logger.warning(
                        f"Adjusting clip start from {start}s to {start_time_limit}s (before selected range)"
                    )
                    start = start_time_limit
                    duration = end - start
                
                if end_time_limit is not None and end > end_time_limit:
                    logger.warning(
                        f"Adjusting clip end from {end}s to {end_time_limit}s (after selected range)"
                    )
                    end = end_time_limit
                    duration = end - start

                visual_times = getattr(self, '_current_visual_frame_times', [])
                if not transcript and visual_times:
                    supporting = [time for time in visual_times if start <= time <= end]
                    if len(supporting) < 2 or any(
                        right - left > 45 for left, right in zip(supporting, supporting[1:])
                    ):
                        logger.warning("Filtering visual-only clip without two nearby sampled frames")
                        continue

                # Build-in-public: jump cuts inside the moment. The window the planner named may be
                # longer than a Short because its skips are cut out; every length rule below is on the runtime
                # (window minus skips), so each window bound moves out by the skips' length.
                skips_ms: list[tuple[int, int]] = []
                if getattr(self, '_current_preset', None) and transcript:
                    skips_ms = jump_cuts.clean_skips(
                        jump_cuts.parse_ranges(clip.get("skip")), int(round(start * 1000)), int(round(end * 1000)),
                        jump_cuts.words_of(transcript),
                    )
                    if skips_ms and end - start > jump_cuts.MAX_WINDOW_MS / 1000:
                        logger.warning(
                            f"Clip {start:.1f}s-{end:.1f}s reaches across more than "
                            f"{jump_cuts.MAX_WINDOW_MS // 60000} minutes; ignoring its skips"
                        )
                        skips_ms = []
                skip_seconds = jump_cuts.total_ms(skips_ms) / 1000
                low_bound, high_bound = min_duration + skip_seconds, max_duration + skip_seconds

                # Build-in-public: cut the clip around its payoff before any length rule runs, so a clip
                # that is short or ended early is fixed at the in-point and never by rolling past the payoff.
                payoff_fit = None
                if getattr(self, '_current_preset', None) and transcript:
                    payoff_fit = fit_payoff_window(
                        int(round(start * 1000)), int(round(end * 1000)),
                        clip.get("payoff_time"), clip.get("resolves_at"), transcript,
                        int(low_bound * 1000), int(high_bound * 1000),
                        int(start_time_limit * 1000) if start_time_limit is not None else None,
                        int(end_time_limit * 1000) if end_time_limit is not None else None,
                        payoff_text=clip.get("payoff"),
                        peaks=self._current_peaks, kind=clip.get("kind"),
                    )
                    if payoff_fit is None:
                        logger.warning(
                            f"Clip {start:.1f}s-{end:.1f}s has no usable payoff time; keeping the planner's own edges"
                        )
                    else:
                        if payoff_fit.claimed_payoff_ms is not None:
                            logger.info(
                                f"Payoff time moved from {payoff_fit.claimed_payoff_ms / 1000:.2f}s to "
                                f"{payoff_fit.payoff_ms / 1000:.2f}s, where the quoted payoff line ends"
                            )
                        if payoff_fit.laugh_end_ms is not None:
                            logger.info(
                                f"Bigger laugh within {BIGGER_LAUGH_WITHIN_MS / 1000:g}s of the first joke: "
                                f"the clip runs to {payoff_fit.laugh_end_ms / 1000:.2f}s"
                            )
                        if (payoff_fit.start_ms, payoff_fit.end_ms) != (int(round(start * 1000)), int(round(end * 1000))):
                            logger.info(
                                f"Payoff fit: {start:.2f}-{end:.2f}s -> {payoff_fit.start_ms / 1000:.2f}-"
                                f"{payoff_fit.end_ms / 1000:.2f}s (payoff at {payoff_fit.payoff_ms / 1000:.2f}s"
                                + (f", resolves at {payoff_fit.resolves_ms / 1000:.2f}s" if payoff_fit.resolves_ms else "")
                                + ")"
                            )
                        start, end = payoff_fit.start_ms / 1000, payoff_fit.end_ms / 1000
                        duration = end - start
                
                # Enforce duration bounds with adjustment (on the runtime: the window bounds include the skips)
                original_duration = duration
                adjusted = False
                
                # If clip is too short, try to extend it
                if duration < low_bound:
                    extension_needed = low_bound - duration
                    # Try to extend end time
                    new_end = end + extension_needed
                    # Respect end time limit if set
                    if end_time_limit is not None and new_end > end_time_limit:
                        new_end = end_time_limit
                    # Check if extension is sufficient
                    if new_end - start >= low_bound:
                        logger.info(
                            f"Extended short clip ({original_duration:.1f}s -> {new_end - start:.1f}s) "
                            f"to meet minimum duration {min_duration}s"
                        )
                        end = new_end
                        duration = end - start
                        adjusted = True
                    else:
                        logger.warning(
                            f"Filtering clip ({original_duration:.1f}s) - too short and cannot extend "
                            f"to minimum {min_duration}s"
                        )
                        continue
                
                # If clip is too long, end it on the last sentence that fits
                # (falling back to a hard cut only when none ends in range)
                if duration > high_bound:
                    end = start + high_bound
                    if snapping:
                        sentence_end_ms = last_sentence_end_between(
                            transcript, int((start + low_bound) * 1000), int(end * 1000),
                        )
                        if sentence_end_ms is not None:
                            end = sentence_end_ms / 1000
                    duration = end - start
                    logger.info(
                        f"Trimmed long clip ({original_duration:.1f}s -> {duration:.1f}s) "
                        f"to meet maximum duration {max_duration}s"
                    )
                    adjusted = True
                
                valid_clips_data.append({
                    **clip,
                    "start_time": start,
                    "end_time": end,
                    "_payoff_fit": payoff_fit,
                    "_skips": skips_ms,
                })
                if adjusted:
                    logger.info(f"Adjusted clip: {start:.1f}s - {end:.1f}s (duration: {duration:.1f}s)")
                else:
                    logger.info(f"Valid clip found: {start:.1f}s - {end:.1f}s (duration: {duration:.1f}s)")
            
            layout_type = "center_crop"

            clips = []
            for clip in valid_clips_data:
                start_sec = clip.get("start_time", 0)
                end_sec = clip.get("end_time", 0)
                
                start_time_ms = int(start_sec * 1000)
                end_time_ms = int(end_sec * 1000)
                payoff_fit = clip.get("_payoff_fit")
                clip_skips = clip.get("_skips") or []
                clip_min_ms = min_duration * 1000 + jump_cuts.total_ms(clip_skips)
                clip_max_ms = max_duration * 1000 + jump_cuts.total_ms(clip_skips)
                if payoff_fit is not None:
                    # Exact ms from the payoff fit (a float round trip can lose one).
                    start_time_ms, end_time_ms = payoff_fit.start_ms, payoff_fit.end_ms
                
                # Apply sentence/word boundary snapping to prevent cutting off mid-word
                if snapping:
                    max_extension_ms = int(self.settings.sentence_extension_max_seconds * 1000)
                    
                    # 1. Snap START time to word/sentence boundary (prevent cutting mid-word)
                    original_start_ms = start_time_ms
                    adjusted_start_ms = find_sentence_start_boundary(
                        segments=transcript,
                        timestamp_ms=start_time_ms,
                        max_adjustment_ms=int(self.settings.start_boundary_max_adjustment_seconds * 1000),
                    )
                    
                    # Ensure we don't go negative
                    if adjusted_start_ms < 0:
                        adjusted_start_ms = 0
                    
                    if adjusted_start_ms != original_start_ms:
                        logger.info(
                            f"Clip start time adjusted for word boundary: "
                            f"{original_start_ms}ms -> {adjusted_start_ms}ms "
                            f"({adjusted_start_ms - original_start_ms:+d}ms)"
                        )
                        start_time_ms = adjusted_start_ms
                    # The payoff fit already chose a start the maximum allows. A snap back to
                    # an earlier word (Whisper's words often touch, so the word before matches too) would push the
                    # clip past its maximum and have its end cut into the payoff below: keep the fit's start.
                    if payoff_fit is not None and end_time_ms - start_time_ms > clip_max_ms:
                        start_time_ms = payoff_fit.start_ms

                    # Snapping back must not leave the user's selected range:
                    # start on the next sentence (or at least word) inside it,
                    # keeping the raw time only if the clip would get too short.
                    if start_time_limit is not None and start_time_ms < start_time_limit * 1000:
                        limit_ms = int(start_time_limit * 1000)
                        start_time_ms = original_start_ms
                        lookahead_ms = int(self.settings.start_boundary_max_adjustment_seconds * 1000)
                        for within_ms in (lookahead_ms, 0):
                            moved_ms = next_start_at_or_after(transcript, limit_ms, within_ms)
                            if moved_ms is not None and end_time_ms - moved_ms >= min_duration * 1000:
                                start_time_ms = moved_ms
                                break

                    # 2. Snap END time to sentence boundary (prevent cutting mid-sentence). A clip cut around
                    # its payoff keeps that end: rolling on to the next sentence end is the defect it fixes.
                    original_end_ms = end_time_ms
                    adjusted_end_ms = original_end_ms if payoff_fit is not None else find_sentence_end_boundary(
                        segments=transcript,
                        timestamp_ms=end_time_ms,
                        max_extension_ms=max_extension_ms,
                        search_direction="forward",
                    )
                    
                    # Ensure we don't exceed max clip duration or the selected
                    # range: end on the last complete sentence that fits rather
                    # than cutting mid-sentence
                    max_end_ms = start_time_ms + clip_max_ms
                    if end_time_limit is not None:
                        max_end_ms = min(max_end_ms, int(end_time_limit * 1000))
                    if adjusted_end_ms > max_end_ms:
                        fitting_end_ms = last_sentence_end_between(
                            transcript, start_time_ms + clip_min_ms, max_end_ms,
                        )
                        capped_ms = fitting_end_ms if fitting_end_ms is not None else min(original_end_ms, max_end_ms)
                        logger.debug(
                            f"Sentence boundary at {adjusted_end_ms}ms would exceed max duration, "
                            f"ending at {capped_ms}ms"
                        )
                        adjusted_end_ms = capped_ms
                    
                    if adjusted_end_ms != original_end_ms:
                        logger.info(
                            f"Clip end time adjusted for sentence boundary: "
                            f"{original_end_ms}ms -> {adjusted_end_ms}ms "
                            f"(+{adjusted_end_ms - original_end_ms}ms)"
                        )
                        end_time_ms = adjusted_end_ms

                # Snapping can move either edge after the initial duration
                # check. Find a complete sentence within the allowed window
                # before accepting a clip that has become too short.
                minimum_end_ms = start_time_ms + clip_min_ms
                maximum_end_ms = start_time_ms + clip_max_ms
                if end_time_limit is not None:
                    maximum_end_ms = min(maximum_end_ms, int(end_time_limit * 1000))
                if end_time_ms < minimum_end_ms and snapping and minimum_end_ms <= maximum_end_ms:
                    sentence_end_ms = find_sentence_end_boundary(
                        transcript,
                        minimum_end_ms,
                        max_extension_ms=maximum_end_ms - minimum_end_ms,
                        tolerance_ms=0,
                    )
                    if last_sentence_end_between(
                        transcript, minimum_end_ms, sentence_end_ms,
                    ) == sentence_end_ms:
                        end_time_ms = sentence_end_ms
                if end_time_ms < minimum_end_ms or end_time_ms > maximum_end_ms:
                    logger.warning(
                        "Filtering clip after boundary snapping: duration falls outside %s-%ss",
                        min_duration, max_duration,
                    )
                    continue

                # Jump cuts, checked against the window the clip ended up with: a skip must still lie
                # inside it with a long enough piece on each side, and never over the payoff or the beat after it.
                skips_ms = []
                if clip_skips:
                    skips_ms = jump_cuts.clean_skips(clip_skips, start_time_ms, end_time_ms, jump_cuts.words_of(transcript))
                    kept_moments = [moment for moment in (
                        getattr(payoff_fit, "payoff_ms", None), getattr(payoff_fit, "resolves_ms", None),
                        getattr(payoff_fit, "laugh_end_ms", None)) if moment is not None]
                    skips_ms = [skip for skip in skips_ms if not any(skip[0] <= moment <= skip[1] for moment in kept_moments)]
                    runtime_ms = jump_cuts.runtime_ms(start_time_ms, end_time_ms, skips_ms)
                    if not min_duration * 1000 <= runtime_ms <= max_duration * 1000:
                        logger.warning(
                            "Filtering clip after its jump cuts were checked: runtime %.1fs falls outside %s-%ss",
                            runtime_ms / 1000, min_duration, max_duration,
                        )
                        continue
                    if len(skips_ms) != len(clip_skips):
                        logger.info(f"Jump cuts kept: {len(skips_ms)} of {len(clip_skips)}")

                # The title is drawn on the clip and written next to it; keep
                # it a bounded single line whatever the model returned.
                summary = clip.get("summary")
                summary = " ".join(summary.split())[:200] if isinstance(summary, str) else ""
                segment = ClipPlanSegment(
                    start_time_ms=start_time_ms,
                    end_time_ms=end_time_ms,
                    virality_score=self._score_clip(clip, rubric_dimensions(getattr(self, "_current_preset", None))),
                    layout_type=layout_type,
                    summary=summary or None,
                    tags=clip.get("tags", []),
                    emphasis_words=(
                        [w for w in clip.get("emphasis", []) if isinstance(w, str)][:5]
                        if transcript else []
                    ),
                )
                if payoff_fit is not None:
                    segment.payoff_ms = payoff_fit.payoff_ms
                    segment.resolves_ms = payoff_fit.resolves_ms
                    segment.laugh_end_ms = payoff_fit.laugh_end_ms
                if getattr(self, "_current_preset", None):
                    segment.payoff_text = self._short_text(clip.get("payoff"))
                    segment.opening = self._short_text(clip.get("opening"))
                    kind = clip.get("kind")
                    segment.moment_kind = kind if kind in BIP_MOMENT_KINDS else None
                    segment.skip_ranges_ms = skips_ms
                if getattr(self, "_current_focus", False):
                    segment.focus_beats_ms = parse_focus_beats(clip.get("focus"), start_time_ms, end_time_ms)
                if getattr(self, "_current_longform", False):
                    segment.skip_ranges_ms = self._clean_skips(
                        clip.get("skip"), start_time_ms, end_time_ms, min_duration * 1000, transcript,
                    )
                    segment.chapters = self._clean_chapters(
                        clip.get("chapters"), start_time_ms, end_time_ms, segment.skip_ranges_ms,
                        segment.summary,
                    )
                    description = clip.get("description")
                    if isinstance(description, str) and description.strip():
                        segment.description = description.strip()[:1500]
                clips.append(segment)

            logger.info(f"Parsed {len(clips)} clips from planner response")

            return ClipPlanResponse(
                segments=clips,
                total_clips=len(clips),
                target_platform=getattr(self, '_current_target_platform', 'tiktok'),
                insights=insights,
            )

        except IntelligencePlanningError as e:
            e.retryable = True
            raise
        except Exception as e:
            logger.error(f"Failed to parse clip plan response: {e}")
            raise IntelligencePlanningError(f"Failed to parse clip plan: {e}", retryable=True)

    @staticmethod
    def _clean_skips(
        raw: Any,
        start_ms: int,
        end_ms: int,
        min_runtime_ms: int,
        transcript: list[TranscriptSegment],
    ) -> list[tuple[int, int]]:
        """Validated longform skips in source ms: inside the clip, on sentence
        boundaries, merged, and never cutting the runtime below the minimum."""
        if not isinstance(raw, list):
            return []
        # A skip must leave some of the clip on both sides of it.
        inner_start, inner_end = start_ms + 5000, end_ms - 5000
        skips: list[tuple[int, int]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                s_ms = int(float(item["start_time"]) * 1000)
                e_ms = int(float(item["end_time"]) * 1000)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if transcript:
                # Jump from the end of a sentence to the start of the next one.
                snapped = last_sentence_end_between(transcript, s_ms - 4000, s_ms + 1500)
                s_ms = snapped if snapped is not None else s_ms
                snapped = next_start_at_or_after(transcript, e_ms - 1500, 4000)
                e_ms = snapped if snapped is not None else e_ms
            s_ms, e_ms = max(s_ms, inner_start), min(e_ms, inner_end)
            if e_ms - s_ms >= MIN_SKIP_MS:
                skips.append((s_ms, e_ms))

        merged: list[tuple[int, int]] = []
        for s_ms, e_ms in sorted(skips):
            if merged and s_ms <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_ms))
            else:
                merged.append((s_ms, e_ms))

        # Keep the longest skips that fit the share and runtime budgets.
        span = end_ms - start_ms
        budget = min(span * MAX_SKIP_SHARE, span - min_runtime_ms)
        kept: list[tuple[int, int]] = []
        used = 0
        for s_ms, e_ms in sorted(merged, key=lambda r: r[1] - r[0], reverse=True):
            if used + (e_ms - s_ms) <= budget:
                kept.append((s_ms, e_ms))
                used += e_ms - s_ms
        if len(kept) < len(merged):
            logger.info(f"Dropped {len(merged) - len(kept)} skip(s) that would cut the episode too short")
        return sorted(kept)

    @staticmethod
    def _clean_chapters(
        raw: Any,
        start_ms: int,
        end_ms: int,
        skips: list[tuple[int, int]],
        fallback_title: Optional[str],
    ) -> list[tuple[int, str]]:
        """Chapter starts in source ms: inside the clip, out of skips, spaced
        out, and with the first at the clip start."""
        chapters: list[tuple[int, str]] = []
        for item in raw if isinstance(raw, list) else []:
            if not isinstance(item, dict):
                continue
            title = item.get("title")
            try:
                t_ms = int(float(item["time"]) * 1000)
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if not isinstance(title, str) or not title.strip():
                continue
            for s_ms, e_ms in skips:
                if s_ms <= t_ms < e_ms:
                    t_ms = e_ms
            if start_ms <= t_ms < end_ms - MIN_CHAPTER_GAP_MS:
                chapters.append((t_ms, " ".join(title.split())[:80]))
        chapters.sort()
        if not chapters:
            return []
        # The first chapter always opens the episode.
        if chapters[0][0] - start_ms < MIN_CHAPTER_GAP_MS:
            chapters[0] = (start_ms, chapters[0][1])
        else:
            chapters.insert(0, (start_ms, (fallback_title or "Intro").strip()[:80] or "Intro"))
        spaced = [chapters[0]]
        for t_ms, title in chapters[1:]:
            if t_ms - spaced[-1][0] >= MIN_CHAPTER_GAP_MS:
                spaced.append((t_ms, title))
        return spaced

    @staticmethod
    def _short_text(value: Any) -> Optional[str]:
        """A bounded single line from a model-written string, or None."""
        return " ".join(value.split())[:200] or None if isinstance(value, str) else None

    @staticmethod
    def _score_clip(clip: dict, dimensions: tuple[str, ...] = RUBRIC_DIMENSIONS) -> float:
        """Virality score in [0, 1]: mean of the rubric scores / 10.

        Falls back to a model-supplied `virality_score`, then 0.5.
        """
        scores = clip.get("scores")
        if isinstance(scores, dict):
            values = []
            for dim in dimensions:
                try:
                    values.append(min(10.0, max(0.0, float(scores[dim]))))
                except (KeyError, TypeError, ValueError):
                    continue
            if values:
                return round(sum(values) / len(values) / 10.0, 3)
        try:
            return min(1.0, max(0.0, float(clip.get("virality_score", 0.5))))
        except (TypeError, ValueError):
            return 0.5

    @staticmethod
    def _shared_footage_ms(first: ClipPlanSegment, second: ClipPlanSegment) -> int:
        """Footage two clips both play: where their windows meet, less each one's skipped stretches (a clip reaching
        across another's skip does not play it)."""
        start, end = max(first.start_time_ms, second.start_time_ms), min(first.end_time_ms, second.end_time_ms)
        if end <= start:
            return 0
        shared = [(start, end)]
        for skips in (first.skip_ranges_ms, second.skip_ranges_ms):
            for skip_start, skip_end in skips:
                shared = [piece for s, e in shared
                          for piece in ((s, min(e, skip_start)), (max(s, skip_end), e)) if piece[1] > piece[0]]
        return sum(e - s for s, e in shared)

    def _finalize_clips(
        self,
        clips: list[ClipPlanSegment],
        clip_count: int,
    ) -> list[ClipPlanSegment]:
        """Rank clips best-first, drop heavy overlaps, and cap to clip_count.

        The prompt asks for no overlap, but after boundary snapping two clips
        can still end up covering the same moment; keep the stronger one.
        """
        ranked = sorted(clips, key=lambda c: c.virality_score, reverse=True)
        kept: list[ClipPlanSegment] = []
        for clip in ranked:
            overlaps = any(
                self._shared_footage_ms(clip, other) > MAX_CLIP_OVERLAP_MS
                for other in kept
            )
            if overlaps:
                logger.info(
                    f"Dropping overlapping clip {clip.start_time_ms}-{clip.end_time_ms}ms "
                    f"(score {clip.virality_score:.2f})"
                )
                continue
            kept.append(clip)

        if len(kept) > clip_count:
            logger.info(f"Planner returned {len(kept)} clips; keeping top {clip_count}")
            kept = kept[:clip_count]
        return kept

    async def close(self):
        """Close HTTP client."""
        if self._http_client:
            await self._http_client.aclose()


class IntelligencePlanningError(Exception):
    """Exception raised when intelligence planning fails."""

    def __init__(self, message: str, retryable: bool = False, reason: Optional[str] = None):
        super().__init__(message)
        self.retryable = retryable
        # Stable code (e.g. cli_auth) that the error policy maps to fixed text.
        self.reason = reason


class VisualPlanningUnsupportedError(IntelligencePlanningError):
    """The selected text-only planner cannot analyze a silent video."""
