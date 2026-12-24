"""Bleeps, sound effects and emoji pops for the stream Shorts.

Pure planning and ffmpeg filter building; clip_job.py owns the stages and the ledger. Runs in the job's own Python
(standard library only). Rules:

  * A word from the hard-words list is covered over its own timing, like a proper bleep: the cover sits in the
    middle of the word and leaves its first and last bit audible (about a fifth each, at least 40 ms). When the word
    is a curse root plus another word (shitstorm, motherfuckers, dumbass) only the curse part is covered and the other
    word stays audible.
  * A word or phrase from the algorithm-flagged list is the exception: covered in full, no syllable left, padded a
    little each side, because the point is keeping it out of the audio. Code enforces that whatever the model says.
  * One cover mode per clip, picked by the model from the clip's energy: `silent` (every cover is a silent cut) or
    `sound` (every cover is a comedy sound from the fixed pack, `use: bleep`, each cover may use a different one).
    Silent and sounded covers are never mixed in one clip. An unknown or missing mode is `silent`; an unknown sound
    name in `sound` mode is the plain `bleep`.
  * Sound effects and emoji go only where they drive a point home. Zero is a valid answer. Both come from fixed lists
    made once: the pack in `effects.packDir` (read from config, swapped without code) and `emoji/emoji.json`.
  * Effects are ducked under speech and levelled below the clip's own voice, never louder than it.
  * The model labels moments and picks times in the same copy call that writes the titles: no extra call. Code
    checks every pick (known names, counts, spacing, clear of the hook card) and drops what fails.

Word times come from the engine's own local Whisper worker run on the rendered clip's audio, so they sit on the
clip's own timeline whatever pacing cut (the engine's transcript is on the source's). Whisper only runs for a clip
whose transcript contains a listed word.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# ---- word matching (the same split as the titles' hard-word check and the engine's caption masking)
WORD_TOKEN = re.compile(r"[^\W_]+")
VOWELS = re.compile(r"[aeiou]", re.I)

# ---- cover windows (seconds unless named otherwise)
COVER_PAD_BEFORE_S = 0.05   # FLAGGED words only: Whisper starts can sit a little late, and a flagged word must not leak
COVER_PAD_AFTER_S = 0.08
AUDIBLE_EDGE_SHARE = 0.2    # a hard word's cover leaves this share of its span audible at each end (the lead-in and the tail)...
MIN_AUDIBLE_EDGE_S = 0.04   # ...and never less than this, so even a short word still reads as bleeped, not just muted
MIN_COVER_S = 0.08          # a hard word's cover is never shorter than this (or than the span, when that is shorter)
MIN_WORD_SPAN_S = 0.35      # Whisper sometimes gives a word an end 0.04 s after its start; assume it is at least this long...
COVER_RAMP_S = 0.012        # the voice fades down and up over this much outside the window (no clicks)
COVER_SOUND_FADE_IN_S = 0.004
COVER_SOUND_FADE_OUT_S = 0.02
MIN_COVER_SOUND_S = 0.1

# ---- picks: how many and how far apart
MAX_EFFECT_PICKS = 3
MAX_EMOJI_PICKS = 3
EFFECT_EDGE_S = 0.3               # no effect this close to the start or the end of the clip
EFFECT_MIN_GAP_S = 2.5
EFFECT_COVER_CLEARANCE_S = 0.4    # an effect never lands on or right beside a covered word
EMOJI_HOLD_S = 1.4
EMOJI_AFTER_HOOK_S = 0.3          # emoji appear only once the hook card has gone
EMOJI_MIN_GAP_S = 2.0
COVER_MODES = ("silent", "sound")
DEFAULT_COVER_MODE = "silent"     # an unknown or missing mode: a clown horn over a serious beat is the costly mistake
PLAIN_BLEEP = "bleep"             # the sound an unknown sound name falls back to in `sound` mode

# ---- compound words: the curse roots code looks for inside a hard word. Only a word already on the hard-words
# list is ever split; a word with none of these is covered whole. The rest of the word stays audible unless it is a
# short inflection (fucking, shitty, motherfuckers: the -ing, -y and -ers belong to the curse).
CURSE_ROOTS = ("fuck", "shit", "cunt", "bitch", "ass", "arse", "dick", "cock", "twat", "wank", "whore", "slut", "piss")
CURSE_INFLECTIONS = frozenset({"s", "es", "ed", "er", "ers", "ing", "ings", "in", "ier", "iest", "tier", "tiest", "ish", "y",
                               "ie", "ies", "est", "ly", "ted", "ting", "tin", "ty", "ter", "ters"})
SHORT_LEFTOVER_CHARS = 2          # a leftover this short is part of the curse, not another word

# ---- mix
SAMPLE_RATE = 48000
EFFECT_BELOW_VOICE_DB = 3.0       # a sound is levelled this far under the clip's own loudness
MAX_BOOST_DB = 30.0               # the plain bleep is a quiet sine file: it needs about 20 dB to sit under the voice
MAX_CUT_DB = 30.0
DUCK_THRESHOLD = 0.03             # sidechain level (linear, about -30 dBFS) above which the voice ducks the effects
DUCK_RATIO = 4
DUCK_ATTACK_MS = 10
DUCK_RELEASE_MS = 300
PEAK_LIMIT = 0.97
# The peak limiter's default 5 ms look-ahead delays the whole mix by 5 ms against the picture (measured: +5.00 ms on a
# real clip); a 0.1 ms attack keeps the audio on the clip's own timeline. level=0: it only limits, it never re-levels.
LIMITER = f"alimiter=limit={PEAK_LIMIT}:attack=0.1:release=20:level=0"
AUDIO_BITRATE = "192k"
ASSUMED_CLIP_LUFS = -14.0         # the engine normalizes every clip to this; used only when a clip's loudness can't be measured
ASSUMED_PACK_LUFS = -18.0         # the level the pack is made to; used only when a sound states none and cannot be measured
LUFS_FLOOR = -69.5                # ffmpeg's ebur128 reports -70 for audio under 400 ms or silence

# ---- emoji pop-ins: one lane in the upper right, below the platform header and clear of every other overlay. The
# captions never go above y 650 (stacked shots centre them on a seam at 780 or lower) and the watermark is at the
# left; the hook card reaches this lane, so emoji start only after it has gone.
EMOJI_PX = 192                    # the PNG's own size; it is shown at this size once the pop settles
EMOJI_CENTER = (820, 470)
EMOJI_OVERSHOOT = 1.15
EMOJI_POP_IN_S = 0.12
EMOJI_SETTLE_S = 0.22
EMOJI_POP_OUT_S = 0.12
EMOJI_FPS = 30

PACK_FILE = "pack.json"
EMOJI_FILE = "emoji.json"
USES = ("bleep", "effect")
LUFS_LINE = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", re.M)


class FxError(Exception):
    """The effects pack, the emoji set or a helper tool is unusable. `reason` is plain English."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# The fixed lists
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sound:
    name: str
    file: Path
    duration: float
    tone: str
    use: str
    lufs: float | None


@dataclass(frozen=True)
class Emoji:
    char: str
    name: str
    file: Path
    feel: str


@dataclass(frozen=True)
class Assets:
    sounds: dict[str, Sound]
    emoji: dict[str, Emoji]

    def bleeps(self) -> list[Sound]:
        return [sound for sound in self.sounds.values() if sound.use == "bleep"]

    def effects(self) -> list[Sound]:
        return [sound for sound in self.sounds.values() if sound.use == "effect"]


def _plain_file(folder: Path, name: object, what: str) -> Path:
    if not isinstance(name, str) or not name or "/" in name or "\\" in name or name.startswith("."):
        raise FxError(f"{what}: file name {name!r} is not a plain file name")
    path = folder / name
    if not path.is_file():
        raise FxError(f"{what}: {name} is missing from {folder}")
    return path


def load_pack(pack_dir: str | Path) -> dict[str, Sound]:
    """The fixed effects pack: `pack.json` next to its WAVs (name, file, duration, tone, use, lufs). A bad pack is an
    error, never a partly loaded one, so a swapped file cannot half-work."""
    folder = Path(pack_dir)
    try:
        data = json.loads((folder / PACK_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise FxError(f"the effects pack {folder / PACK_FILE} can't be read") from None
    entries = data.get("effects") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise FxError(f"the effects pack {folder / PACK_FILE} lists no effects")
    sounds: dict[str, Sound] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise FxError("the effects pack has an entry that is not an object")
        name = entry.get("name")
        what = f"effects pack entry {name!r}"
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name) or name in sounds:
            raise FxError(f"{what}: the name must be unique lowercase words joined by hyphens")
        if entry.get("use") not in USES:
            raise FxError(f"{what}: use must be one of {', '.join(USES)}")
        duration, lufs = entry.get("duration"), entry.get("lufs")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 0 < duration <= 30:
            raise FxError(f"{what}: duration must be a number of seconds up to 30")
        if lufs is not None and (isinstance(lufs, bool) or not isinstance(lufs, (int, float)) or not -70 <= lufs <= 0):
            raise FxError(f"{what}: lufs must be a loudness between -70 and 0, or null")
        sounds[name] = Sound(name, _plain_file(folder, entry.get("file"), what), float(duration),
                             str(entry.get("tone") or ""), entry["use"], None if lufs is None else float(lufs))
    if not any(sound.use == "bleep" for sound in sounds.values()):
        raise FxError("the effects pack has no sound with use: bleep")
    return sounds


def load_emoji(emoji_dir: str | Path) -> dict[str, Emoji]:
    """The fixed emoji set: `emoji.json` next to its PNGs ({emoji, name, file, feel}), keyed by the character."""
    folder = Path(emoji_dir)
    try:
        data = json.loads((folder / EMOJI_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise FxError(f"the emoji set {folder / EMOJI_FILE} can't be read") from None
    entries = data.get("emoji") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise FxError(f"the emoji set {folder / EMOJI_FILE} lists no emoji")
    found: dict[str, Emoji] = {}
    for entry in entries:
        char = entry.get("emoji") if isinstance(entry, dict) else None
        if not isinstance(char, str) or not char or char in found or not isinstance(entry.get("name"), str):
            raise FxError(f"the emoji set has a bad or repeated entry ({char!r})")
        found[char] = Emoji(char, entry["name"], _plain_file(folder, entry.get("file"), f"emoji {char}"),
                            str(entry.get("feel") or ""))
    return found


def load_assets(pack_dir: str | Path | None, emoji_dir: str | Path | None) -> tuple[Assets, list[str]]:
    """Whatever loads. A bad pack or emoji set is reported in the second value and that part is simply absent: the
    clip job never fails over effects, and with no pack every covered word is a silent cut (the safe default)."""
    problems: list[str] = []
    sounds: dict[str, Sound] = {}
    emoji: dict[str, Emoji] = {}
    if pack_dir:
        try:
            sounds = load_pack(pack_dir)
        except FxError as error:
            problems.append(error.reason)
    else:
        problems.append("no effects pack folder is configured")
    if emoji_dir:
        try:
            emoji = load_emoji(emoji_dir)
        except FxError as error:
            problems.append(error.reason)
    else:
        problems.append("no emoji folder is configured")
    return Assets(sounds, emoji), problems


# ---------------------------------------------------------------------------
# Finding the words to cover
# ---------------------------------------------------------------------------

def mask_vowels(word: str) -> str:
    return VOWELS.sub("*", word)


def match_listed(words: list[str], hard: frozenset[str], flagged: frozenset[str]) -> list[dict]:
    """Listed words and phrases in a run of spoken words (each item one transcript word, possibly with punctuation or a
    hyphen). Returns [{kind, first, last}] with item indexes. The matching is the titles' and the caption mask's:
    whole words, case-insensitive, split at anything that is not a letter or digit (so `fuck'em` and `cunt's` are
    hits and `class` is not); a flagged line of several words is a phrase over adjacent words, and `self-harm` as
    one item or `self` `harm` as two is the same. A flagged hit wins over a hard word."""
    tokens: list[tuple[str, int, int]] = []  # (token, item index, token position inside its item)
    for index, word in enumerate(words):
        tokens += [(token.lower(), index, place) for place, token in enumerate(WORD_TOKEN.findall(word))]
    phrases = sorted({tuple(WORD_TOKEN.findall(entry.lower())) for entry in flagged} - {()}, key=len, reverse=True)
    singles = {token for entry in hard for token in [entry.lower()] if WORD_TOKEN.fullmatch(token)}
    found: list[dict] = []
    position = 0
    while position < len(tokens):
        for phrase in phrases:
            window = tokens[position:position + len(phrase)]
            if len(window) == len(phrase) and tuple(token for token, _, _ in window) == phrase:
                found.append({"kind": "flagged", "first": window[0][1], "last": window[-1][1]})
                position += len(phrase)
                break
        else:
            if tokens[position][0] in singles:
                found.append({"kind": "hard", "first": tokens[position][1], "last": tokens[position][1],
                              "token": tokens[position][2]})
            position += 1
    return found


def count_listed(text: str, hard: frozenset[str], flagged: frozenset[str]) -> int:
    """How many listed hits a plain transcript has (the engine's words, no times)."""
    return len(match_listed(text.split(), hard, flagged))


def curse_span(token: str) -> tuple[int, int]:
    """The character range [start, end) of the curse part of one hard-list token: from the first curse root in it to
    the end of the last one, plus a leftover of two letters or less or a plain inflection (-ing, -ers, -y) at either
    end. `shitstorm` is (0, 4), `motherfuckers` (6, 13), `dumbass` (4, 7); a token with no root (goddamn) is all of it."""
    token = token.lower()
    spans = [(at, at + len(root)) for root in CURSE_ROOTS for at in range(len(token)) if token.startswith(root, at)]
    if not spans:
        return 0, len(token)
    start, end = min(first for first, _ in spans), max(last for _, last in spans)
    if start <= SHORT_LEFTOVER_CHARS:
        start = 0
    if len(token) - end <= SHORT_LEFTOVER_CHARS or token[end:] in CURSE_INFLECTIONS:
        end = len(token)
    return start, end


def centred_cover(start_ms: int, end_ms: int) -> tuple[int, int]:
    """The cover for a hard word or root span: centred on it, with about a fifth of the span (at least
    MIN_AUDIBLE_EDGE_S) left audible at each end, like a proper bleep. The cover is never shorter than MIN_COVER_S, or
    than the whole span when that is shorter, so a very short word loses its edges before it loses its cover."""
    length = end_ms - start_ms
    edge = max(round(MIN_AUDIBLE_EDGE_S * 1000), round(AUDIBLE_EDGE_SHARE * length))
    covered = length - 2 * edge
    minimum = min(length, round(MIN_COVER_S * 1000))
    if covered < minimum:
        covered = minimum
    middle = (start_ms + end_ms) / 2
    return round(middle - covered / 2), round(middle + covered / 2)


def find_covers(words: list[dict], hard: frozenset[str], flagged: frozenset[str], duration_ms: int) -> list[dict]:
    """The words to cover, from timed words [{word, startMs, endMs}] on the clip's own timeline: one candidate per
    hit with its cover window, in time order, numbered from 1 (`n`, what the model names a sound for). A hard word's
    cover is centred on the word, or on its curse root when the word is a compound, leaving a lead-in and a tail
    audible (`centred_cover`); the root's place in the word's timing is its share of the word's letters. A flagged
    word or phrase is covered in full, padded each side. Overlapping windows (two hits in a row) merge; a merged
    window is flagged when any part is, and keeps both words in `word`. `spanStartMs`/`spanEndMs` is the word or
    curse part the cover sits on."""
    matches = match_listed([str(item["word"]) for item in words], hard, flagged)
    windows = []
    for match in matches:
        first, last = words[match["first"]], words[match["last"]]
        next_start = words[match["last"] + 1]["startMs"] if match["last"] + 1 < len(words) else None
        span_end = last["startMs"] + round(MIN_WORD_SPAN_S * 1000)
        if next_start is not None:
            span_end = min(span_end, next_start)
        end = max(last["endMs"], span_end)
        spoken = " ".join(str(item["word"]).strip(" \t.,!?;:\"“”()[]") for item in words[match["first"]:match["last"] + 1])
        if match["kind"] == "flagged":
            span = (first["startMs"], end)
            window = (max(0, first["startMs"] - round(COVER_PAD_BEFORE_S * 1000)), min(duration_ms, end + round(COVER_PAD_AFTER_S * 1000)))
        else:
            letters = WORD_TOKEN.findall(str(first["word"]).lower())
            total = sum(len(letter) for letter in letters) or 1
            before = sum(len(letter) for letter in letters[:match["token"]])
            low, high = curse_span(letters[match["token"]]) if letters else (0, 1)
            length = end - first["startMs"]
            span = (first["startMs"] + round(length * (before + low) / total), first["startMs"] + round(length * (before + high) / total))
            window = tuple(min(max(0, point), duration_ms) for point in centred_cover(*span))
        windows.append({"kind": match["kind"], "word": mask_vowels(spoken), "startMs": window[0], "endMs": window[1],
                        "spanStartMs": span[0], "spanEndMs": span[1], "index": match["first"], "after": match["last"]})
    windows.sort(key=lambda window: window["startMs"])
    merged: list[dict] = []
    for window in windows:
        if merged and window["startMs"] <= merged[-1]["endMs"]:
            previous = merged[-1]
            previous["endMs"] = max(previous["endMs"], window["endMs"])
            previous["spanStartMs"] = min(previous["spanStartMs"], window["spanStartMs"])
            previous["spanEndMs"] = max(previous["spanEndMs"], window["spanEndMs"])
            previous["word"] += " " + window["word"]
            previous["after"] = max(previous["after"], window["after"])
            if window["kind"] == "flagged":
                previous["kind"] = "flagged"
        else:
            merged.append(dict(window))
    covers = []
    for number, window in enumerate(merged, 1):
        before = " ".join(str(item["word"]) for item in words[max(0, window["index"] - 6):window["index"]])
        after = " ".join(str(item["word"]) for item in words[window["after"] + 1:window["after"] + 4])
        context = re.sub(r"\s+", " ", f"{before} [{window['word']}] {after}").strip()
        covers.append({"n": number, "kind": window["kind"], "word": window["word"], "startMs": window["startMs"],
                       "endMs": window["endMs"], "spanStartMs": window["spanStartMs"], "spanEndMs": window["spanEndMs"],
                       "context": mask_listed_context(context, hard, flagged)})
    return covers


def mask_listed_context(text: str, hard: frozenset[str], flagged: frozenset[str]) -> str:
    """The context line shown to the model with every other listed word starred as well."""
    words = text.split()
    for match in match_listed(words, hard, flagged):
        for index in range(match["first"], match["last"] + 1):
            words[index] = mask_vowels(words[index]) if "*" not in words[index] else words[index]
    return " ".join(words)


# ---------------------------------------------------------------------------
# The plan: the model's labels and picks, checked
# ---------------------------------------------------------------------------

def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def plain_bleep(assets: Assets) -> Sound | None:
    """The sound an unknown name falls back to in `sound` mode: the pack's `bleep` when it is a bleep-use sound, else its
    first bleep-use sound, else None (no pack: every cover is a silent cut)."""
    named = assets.sounds.get(PLAIN_BLEEP)
    if named is not None and named.use == "bleep":
        return named
    return next(iter(assets.bleeps()), None)


def build_plan(covers: list[dict], picks: dict | None, assets: Assets, duration_s: float, hook_s: float) -> tuple[dict, list[str]]:
    """The ledger's `fx` plan and what was dropped (plain English, for the copy log).

    `covers` are find_covers candidates; `picks` is the model's {cover_mode, bleeps, effects, emoji} (any part may be
    missing or malformed). The clip gets ONE cover mode, `silent` or `sound`, never a mix: `sound` only when the model
    asked for exactly that and the pack has a bleep-use sound, else `silent`. In `sound` mode every cover, flagged or
    not, is a sound: the one the model named for its number when it is a bleep-use sound in the pack, else the plain
    bleep. Which words are covered, and a flagged word's full coverage, are decided by find_covers, never by a pick.
    Effects and emoji that break a rule are dropped one by one; the rest stay."""
    picks = picks if isinstance(picks, dict) else {}
    dropped: list[str] = []
    plain = plain_bleep(assets)
    asked = picks.get("cover_mode")
    mode = "sound" if asked == "sound" and plain is not None else DEFAULT_COVER_MODE
    if covers and asked not in COVER_MODES:
        dropped.append(f"cover_mode {asked!r}: not silent or sound, so the covers are silent")
    elif covers and asked == "sound" and plain is None:
        dropped.append("cover_mode sound: the pack has no bleep sound, so the covers are silent")
    labels: dict[int, dict] = {}
    for item in picks.get("bleeps") if isinstance(picks.get("bleeps"), list) else []:
        if isinstance(item, dict) and isinstance(item.get("n"), int) and not isinstance(item.get("n"), bool):
            labels.setdefault(item["n"], item)
    planned_covers = []
    for cover in covers:
        named = assets.sounds.get(str((labels.get(cover["n"]) or {}).get("sound") or ""))
        sound = (named if named is not None and named.use == "bleep" else plain) if mode == "sound" else None
        planned_covers.append({"startMs": cover["startMs"], "endMs": cover["endMs"], "kind": cover["kind"],
                               "word": cover["word"], "spanStartMs": cover.get("spanStartMs"), "spanEndMs": cover.get("spanEndMs"),
                               "mode": mode, "sound": sound.name if sound else None})

    def clear_of_covers(at_ms: int, margin_s: float) -> bool:
        margin = round(margin_s * 1000)
        return all(at_ms + margin < cover["startMs"] or at_ms - margin > cover["endMs"] for cover in planned_covers)

    effects: list[dict] = []
    for item in picks.get("effects") if isinstance(picks.get("effects"), list) else []:
        at, name = (_number(item.get("time")), item.get("effect")) if isinstance(item, dict) else (None, None)
        sound = assets.sounds.get(name) if isinstance(name, str) else None
        if at is None or sound is None or sound.use != "effect":
            dropped.append(f"effect {name!r} at {item.get('time') if isinstance(item, dict) else item!r}: not a time and a sound from the pack")
        elif not EFFECT_EDGE_S <= at <= duration_s - EFFECT_EDGE_S:
            dropped.append(f"effect {name} at {at:.1f} s: too close to the start or the end of the clip")
        elif not clear_of_covers(round(at * 1000), EFFECT_COVER_CLEARANCE_S):
            dropped.append(f"effect {name} at {at:.1f} s: lands on a covered word")
        elif any(abs(at - other["atMs"] / 1000) < EFFECT_MIN_GAP_S for other in effects):
            dropped.append(f"effect {name} at {at:.1f} s: too close to another effect")
        elif len(effects) >= MAX_EFFECT_PICKS:
            dropped.append(f"effect {name} at {at:.1f} s: more than {MAX_EFFECT_PICKS} effects")
        else:
            effects.append({"atMs": round(at * 1000), "name": name})
    emoji: list[dict] = []
    for item in picks.get("emoji") if isinstance(picks.get("emoji"), list) else []:
        at, char = (_number(item.get("time")), item.get("emoji")) if isinstance(item, dict) else (None, None)
        if at is None or not isinstance(char, str) or char not in assets.emoji:
            dropped.append(f"emoji {char!r} at {item.get('time') if isinstance(item, dict) else item!r}: not a time and an emoji from the set")
        elif at < hook_s + EMOJI_AFTER_HOOK_S:
            dropped.append(f"emoji {char} at {at:.1f} s: the hook card is still up (until {hook_s:.1f} s)")
        elif at > duration_s - EMOJI_HOLD_S:
            dropped.append(f"emoji {char} at {at:.1f} s: too close to the end of the clip")
        elif any(abs(at - other["atMs"] / 1000) < EMOJI_MIN_GAP_S for other in emoji):
            dropped.append(f"emoji {char} at {at:.1f} s: too close to another emoji")
        elif len(emoji) >= MAX_EMOJI_PICKS:
            dropped.append(f"emoji {char} at {at:.1f} s: more than {MAX_EMOJI_PICKS} emoji")
        else:
            emoji.append({"atMs": round(at * 1000), "emoji": char})
    effects.sort(key=lambda effect: effect["atMs"])
    emoji.sort(key=lambda pop: pop["atMs"])
    plan: dict = {"covers": planned_covers, "effects": effects, "emoji": emoji}
    if planned_covers:
        plan["coverMode"] = mode
    return plan, dropped


def plan_is_empty(plan: dict | None) -> bool:
    return not plan or not (plan.get("covers") or plan.get("effects") or plan.get("emoji"))


def plan_summary(plan: dict | None) -> str:
    """One line for the copy log."""
    if plan_is_empty(plan):
        return "nothing"
    covers = plan.get("covers") or []
    used = sorted({str(cover["sound"]) for cover in covers if cover.get("sound")})
    how = f"{plan.get('coverMode') or DEFAULT_COVER_MODE} mode" + (f": {', '.join(used)}" if used else "")
    return (f"{len(covers)} covered ({how}), {len(plan.get('effects') or [])} effect(s), "
            f"{len(plan.get('emoji') or [])} emoji")


# ---------------------------------------------------------------------------
# Rendering: audio
# ---------------------------------------------------------------------------

def gate_expression(windows: list[tuple[float, float]]) -> str:
    """Per-sample gain for aeval: 0 inside every window, ramping to 1 over COVER_RAMP_S either side."""
    ramp = COVER_RAMP_S
    terms = [f"clip((t-{start - ramp:.4f})/{ramp},0,1)*clip(({end + ramp:.4f}-t)/{ramp},0,1)" for start, end in windows]
    inside = terms[0]
    for term in terms[1:]:
        inside = f"max({inside},{term})"
    return f"(1-{inside})"


def sound_gain_db(sound_lufs: float, clip_lufs: float) -> float:
    """What brings a pack sound to EFFECT_BELOW_VOICE_DB under the clip's own loudness, within sane limits."""
    return max(-MAX_CUT_DB, min(MAX_BOOST_DB, (clip_lufs - EFFECT_BELOW_VOICE_DB) - sound_lufs))


def resolve_plan(plan: dict | None, assets: Assets, duration_s: float, hook_s: float) -> dict:
    """The plan against the pack and emoji set as they are now. One cover mode for the whole clip, whatever the saved
    plan holds: sounds only when the plan's `coverMode` is `sound` (an older plan with none: when every cover is a
    sound) and no cover is silent, else every cover is a silent cut; in `sound` mode a cover whose sound left the pack
    plays the plain bleep, and with no bleep sound at all every cover is silent. An effect or emoji that vanished from
    its list is dropped; an emoji before the hook card has gone is dropped. Nothing here fails a render."""
    plan = plan or {}
    planned = plan.get("covers") or []
    asked = plan.get("coverMode") if "coverMode" in plan else ("sound" if all(c.get("mode") == "sound" for c in planned) else DEFAULT_COVER_MODE)
    plain = plain_bleep(assets)
    sound_mode = asked == "sound" and plain is not None and all(c.get("mode") == "sound" for c in planned)
    covers = []
    for cover in planned:
        sound = None
        if sound_mode:
            named = assets.sounds.get(cover.get("sound") or "")
            sound = named if named is not None and named.use == "bleep" else plain
        covers.append({"start": cover["startMs"] / 1000, "end": cover["endMs"] / 1000, "sound": sound})
    effects = []
    for effect in plan.get("effects") or []:
        sound = assets.sounds.get(effect.get("name") or "")
        if sound is not None and sound.use == "effect" and 0 <= effect["atMs"] / 1000 < duration_s:
            effects.append({"at": effect["atMs"] / 1000, "sound": sound})
    emoji = []
    for pop in plan.get("emoji") or []:
        item = assets.emoji.get(pop.get("emoji") or "")
        if item is not None and pop["atMs"] / 1000 >= hook_s + EMOJI_AFTER_HOOK_S and pop["atMs"] / 1000 <= duration_s - EMOJI_HOLD_S:
            emoji.append({"at": pop["atMs"] / 1000, "emoji": item})
    return {"covers": covers, "effects": effects, "emoji": emoji}


def has_audio_work(resolved: dict) -> bool:
    return bool(resolved["covers"] or resolved["effects"])


def audio_graph(resolved: dict, clip_lufs: float, pack_lufs: dict[Path, float], first_input: int,
                duration_s: float) -> tuple[list[Path], str]:
    """(sound files in input order, filter graph ending in [aout]) for the clip's audio.

    `first_input` is the ffmpeg input number of the first sound file; the clip itself is input 0. The voice (the
    clip's audio) is gated to silence over every cover window; a covered word with a sound gets that sound over
    exactly its window; effects go through a sidechain compressor keyed on the voice, so speech ducks them; the sum is
    peak-limited. A clip with no covers and no effects never reaches here (its audio is stream-copied)."""
    files: list[Path] = []
    steps: list[str] = []
    voice = "[0:a]aformat=sample_fmts=fltp:sample_rates={rate}:channel_layouts=stereo".format(rate=SAMPLE_RATE)
    covers, effects = resolved["covers"], resolved["effects"]
    if covers:
        gate = gate_expression([(cover["start"], cover["end"]) for cover in covers])
        voice += f",aeval=exprs='val(0)*{gate}|val(1)*{gate}':c=stereo,aformat=channel_layouts=stereo"
    steps.append(voice + "[voice]")

    def sound_branch(sound: Sound, at: float, length: float | None) -> str:
        index = first_input + len(files)
        files.append(sound.file)
        play = min(sound.duration, length) if length is not None else min(sound.duration, max(0.0, duration_s - at))
        play = max(MIN_COVER_SOUND_S, play)
        gain = sound_gain_db(sound.lufs if sound.lufs is not None else pack_lufs.get(sound.file, ASSUMED_PACK_LUFS), clip_lufs)
        delay = round(at * SAMPLE_RATE)
        label = f"s{index}"
        steps.append(f"[{index}:a]aformat=sample_fmts=fltp:sample_rates={SAMPLE_RATE}:channel_layouts=stereo,"
                     f"atrim=duration={play:.3f},asetpts=PTS-STARTPTS,afade=t=in:d={COVER_SOUND_FADE_IN_S},"
                     f"afade=t=out:st={max(0.0, play - COVER_SOUND_FADE_OUT_S):.3f}:d={COVER_SOUND_FADE_OUT_S},"
                     f"volume={gain:.2f}dB,adelay={delay}S|{delay}S[{label}]")
        return f"[{label}]"

    cover_labels = [sound_branch(cover["sound"], cover["start"], cover["end"] - cover["start"])
                    for cover in covers if cover["sound"] is not None]
    effect_labels = [sound_branch(effect["sound"], effect["at"], None) for effect in effects]
    mix_inputs = ["[voice]"]
    if effect_labels:
        steps.append("[voice]asplit=2[vmix][vkey]")
        mix_inputs = ["[vmix]"]
        bus = effect_labels[0]
        if len(effect_labels) > 1:
            steps.append(f"{''.join(effect_labels)}amix=inputs={len(effect_labels)}:normalize=0:dropout_transition=0:duration=longest[ebus]")
            bus = "[ebus]"
        steps.append(f"{bus}[vkey]sidechaincompress=threshold={DUCK_THRESHOLD}:ratio={DUCK_RATIO}:attack={DUCK_ATTACK_MS}:"
                     f"release={DUCK_RELEASE_MS}:makeup=1[educk]")
        mix_inputs.append("[educk]")
    mix_inputs += cover_labels
    if len(mix_inputs) > 1:
        steps.append(f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:normalize=0:dropout_transition=0:duration=first[mixed]")
        steps.append(f"[mixed]{LIMITER}[aout]")
    else:
        steps.append(f"[voice]{LIMITER}[aout]")
    return files, ";".join(steps)


def measure_lufs(ffmpeg: Path, path: Path, env: dict, timeout: int = 300) -> float:
    """Integrated loudness of a file's audio (EBU R128), through ffmpeg's ebur128."""
    done = subprocess.run([str(ffmpeg), "-nostdin", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=none", "-f", "null", "-"],
                          env=env, capture_output=True, text=True, timeout=timeout)
    summary = done.stderr.rsplit("Summary:", 1)[-1] if "Summary:" in done.stderr else ""
    found = LUFS_LINE.search(summary)
    if done.returncode != 0 or not found or float(found.group(1)) <= LUFS_FLOOR:  # ebur128 says -70 when under 400 ms
        raise FxError(f"couldn't measure the loudness of {path.name}")
    return float(found.group(1))


def pack_loudness(ffmpeg: Path, assets: Assets, env: dict) -> dict[Path, float]:
    """Loudness of the pack sounds that do not state one (the plain bleep). A sound too short to measure is assumed
    to be at the level the pack is made to (ASSUMED_PACK_LUFS)."""
    levels: dict[Path, float] = {}
    for sound in assets.sounds.values():
        if sound.lufs is None:
            try:
                levels[sound.file] = measure_lufs(ffmpeg, sound.file, env)
            except (FxError, OSError, subprocess.TimeoutExpired):
                levels[sound.file] = ASSUMED_PACK_LUFS
    return levels


# ---------------------------------------------------------------------------
# Rendering: emoji pop-ins
# ---------------------------------------------------------------------------

def pop_scale_expression(since: str, hold: float = EMOJI_HOLD_S) -> str:
    """Scale factor over the pop's own time, the expression `since` (seconds since it appeared): overshoot in,
    settle, shrink out."""
    u = f"({since})"
    return (f"if(lt({u},{EMOJI_POP_IN_S}),{EMOJI_OVERSHOOT}*{u}/{EMOJI_POP_IN_S},"
            f"if(lt({u},{EMOJI_SETTLE_S}),{EMOJI_OVERSHOOT}-({EMOJI_OVERSHOOT}-1)*({u}-{EMOJI_POP_IN_S})/({EMOJI_SETTLE_S}-{EMOJI_POP_IN_S}),"
            f"if(gt({u},{hold - EMOJI_POP_OUT_S}),max(0,({hold}-{u})/{EMOJI_POP_OUT_S}),1)))")


def emoji_inputs(resolved: dict) -> list[list[str]]:
    """ffmpeg input arguments (one list per emoji pop): a looped PNG for the pop's length."""
    return [["-loop", "1", "-framerate", str(EMOJI_FPS), "-t", f"{EMOJI_HOLD_S:.3f}", "-i", str(pop["emoji"].file)]
            for pop in resolved["emoji"]]


def emoji_chain(resolved: dict, source: str, first_input: int, final: str) -> str:
    """Filter steps that lay each emoji over `source` (a stream label like `carded`) and end in `[final]`. Each pop's
    own clock starts when it appears (setpts), so its scale is a function of the time since it came in; it is
    centred on EMOJI_CENTER and enabled only for its hold, so nothing is drawn outside it."""
    steps: list[str] = []
    current = source
    for offset, pop in enumerate(resolved["emoji"]):
        start = pop["at"]
        peak = f"{EMOJI_PX}*({pop_scale_expression(f't-{start:.3f}')})"
        scale = f"w='max(2,trunc({peak}/2)*2)':h=-2:eval=frame"
        steps.append(f"[{first_input + offset}:v]setpts=PTS+{start:.3f}/TB,format=rgba,scale={scale},format=yuva420p[em{offset}]")
        out = final if offset == len(resolved["emoji"]) - 1 else f"emo{offset}"
        steps.append(f"[{current}][em{offset}]overlay=x='{EMOJI_CENTER[0]}-w/2':y='{EMOJI_CENTER[1]}-h/2':format=yuv420:"
                     f"enable='between(t,{start:.3f},{start + EMOJI_HOLD_S:.3f})':eof_action=pass[{out}]")
        current = out
    return ";".join(steps)


# ---------------------------------------------------------------------------
# Word times: the engine's local Whisper on the clip's own audio
# ---------------------------------------------------------------------------

def parse_whisper_words(raw: object) -> list[dict]:
    """[{word, startMs, endMs}] from the worker's output; anything malformed is an error, never a guess."""
    words = raw.get("words") if isinstance(raw, dict) else None
    if not isinstance(words, list):
        raise FxError("the speech check returned no word list")
    found = []
    for item in words:
        start, end = (_number(item.get("start")), _number(item.get("end"))) if isinstance(item, dict) else (None, None)
        if start is None or end is None or not isinstance(item.get("word"), str) or end < start or start < 0:
            raise FxError("the speech check returned a word without usable times")
        found.append({"word": item["word"].strip(), "startMs": round(start * 1000), "endMs": round(end * 1000)})
    return found


def transcribe_words(ffmpeg: Path, whisper_python: Path, worker: Path, video: Path, work: Path, ffmpeg_env: dict,
                     whisper_env: dict, model: str, timeout: int) -> list[dict]:
    """Timed words on `video`'s own timeline: its audio to a 16 kHz mono WAV, then the engine's whisper worker (the
    same model the engine transcribes with). `whisper_env` is the worker's clean environment plus its CUDA library path."""
    work.mkdir(parents=True, exist_ok=True)
    wav, out = work / f"{video.stem}.wav", work / f"{video.stem}.words.json"
    try:
        done = subprocess.run([str(ffmpeg), "-nostdin", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
                               "-c:a", "pcm_s16le", str(wav)], env=ffmpeg_env, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        raise FxError("the clip's audio couldn't be extracted for the speech check") from None
    if done.returncode != 0:
        raise FxError("the clip's audio couldn't be extracted for the speech check")
    if not whisper_python.is_file():
        raise FxError("local Whisper isn't set up, so the speech check couldn't run")
    try:
        done = subprocess.run([str(whisper_python), "-B", str(worker), "--audio", str(wav), "--output", str(out), "--model", model,
                               "--device", "auto"], env=whisper_env, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        raise FxError("the speech check couldn't be run or took too long") from None
    if done.returncode != 0:
        raise FxError("the speech check failed: " + ((done.stderr.strip().splitlines() or ["no message"])[-1][:200]))
    try:
        return parse_whisper_words(json.loads(out.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        raise FxError("the speech check wrote no readable result") from None


def main(argv: list[str]) -> int:
    """`python3 clip_fx.py <pack folder>` checks a sound pack the way a job loads it: one line per sound, or one plain
    sentence about what is wrong (exit 1)."""
    if len(argv) != 1:
        print("Give the pack folder: python3 clip_fx.py <pack folder>")
        return 2
    try:
        sounds = load_pack(argv[0])
    except FxError as problem:
        print(f"The pack can't be used: {problem.reason}.")
        return 1
    for sound in sounds.values():
        print(f"  {sound.name}: {sound.use}, {sound.duration:g} s")
    print(f"The pack loads: {len(sounds)} sound{'' if len(sounds) == 1 else 's'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
