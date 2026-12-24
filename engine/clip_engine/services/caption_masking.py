"""Mask chosen words in the burned captions.

A caller that must keep certain words off the screen (swear words, words that get a Short suppressed)
passes them as `caption_mask_words`. Each match has every vowel replaced by `*`, case kept (f*ck, S**C*D*).

Matching is whole word and case-insensitive. A word is a run of letters and digits, so an apostrophe
(straight or curly) or a hyphen ends it: `fuck'em` and `fuck-up` mask `fuck`, while `class` never trips `ass`.
A list entry of several words (`self harm`, `self-harm`) is a phrase: a hyphen, a space or an apostrophe between its
words are the same, and it matches across adjacent caption words, which arrive as separate timed tokens. The
joined form (`selfharm`) is its own entry. `myself harmless` never trips `self harm`.
The spoken audio is not touched here.
"""

import dataclasses
import re
from typing import Callable, Iterable, Optional

from clip_engine.services.transcription_service import TranscriptSegment, TranscriptWord

WORD_TOKEN = re.compile(r"[^\W_]+")
VOWELS = re.compile(r"[aeiou]", re.I)
# Between the words of a phrase: whitespace, hyphens (ASCII and U+2010-2015) and apostrophes count as one separator.
PHRASE_SEPARATOR = r"[\s\-\u2010-\u2015'\u2019]+"
WORD_EDGE_BEFORE = r"(?<![^\W_])"
WORD_EDGE_AFTER = r"(?![^\W_])"


def mask_vowels(text: str) -> str:
    return VOWELS.sub("*", text)


def normalize_words(words: Iterable[str] | None) -> frozenset[str]:
    """The entries as written, trimmed and lowercased; junk (non-strings, blanks) is dropped."""
    return frozenset(word.strip().lower() for word in (words or ()) if isinstance(word, str) and word.strip())


def phrase_pattern(words: Iterable[str] | None) -> Optional[re.Pattern]:
    """One regex that finds any listed word or phrase as whole words, or None for an empty list."""
    entries = set()
    for entry in normalize_words(words):
        parts = WORD_TOKEN.findall(entry)
        if parts:
            entries.add(tuple(parts))
    if not entries:
        return None
    alternatives = sorted((PHRASE_SEPARATOR.join(re.escape(part) for part in parts) for parts in entries), key=len, reverse=True)
    return re.compile(WORD_EDGE_BEFORE + "(?:" + "|".join(alternatives) + ")" + WORD_EDGE_AFTER, re.I)


def mask_text(text: str, words: Iterable[str] | re.Pattern | None) -> str:
    """`text` with every listed word or phrase starred; everything else is returned unchanged."""
    pattern = words if isinstance(words, re.Pattern) else phrase_pattern(words)
    if pattern is None or not text:
        return text
    return pattern.sub(lambda found: mask_vowels(found.group(0)), text)


def _mask_units(units: list[str], pattern: re.Pattern) -> list[str]:
    """Mask a run of adjacent strings as one text, so a phrase can span them. Masking keeps every length, so the
    result is cut back into the same pieces."""
    masked = mask_text(" ".join(units), pattern)
    pieces, position = [], 0
    for unit in units:
        pieces.append(masked[position:position + len(unit)])
        position += len(unit) + 1
    return pieces


def _mask_tokens(tokens: list[str], pattern: re.Pattern, display: Callable[[str], str], tail: str) -> list[str]:
    """`tokens` with the listed words starred, matched on how each token is drawn (`display(token)`). A token the
    mask leaves alone comes back exactly as given; a masked token is the masked drawn text plus the trailing
    `tail` characters of the original (punctuation that the drawn text drops but caption grouping still reads)."""
    shown = [display(token) for token in tokens]
    return [
        token if masked == drawn else masked + token[len(token.rstrip(tail)):]
        for token, drawn, masked in zip(tokens, shown, _mask_units(shown, pattern))
    ]


def mask_caption_words(
    segments: list[TranscriptSegment],
    words: Iterable[str] | re.Pattern | None,
    display: Optional[Callable[[str], str]] = None,
    tail: str = "",
) -> list[TranscriptSegment]:
    """Copies of `segments` whose text and word timings carry the masked words. The input is never changed:
    pacing and planning keep reading the real words; only the caption writer sees the masked copy.

    `display` is how the caption writer draws a token (its punctuation and ASS-character clean-up). Matching runs
    on that drawn text, so `self,` + `harm` or `fu{ck` cannot turn back into a listed word after the mask; without
    it tokens are matched as given. The timed words are masked as one run across all segments, and so are the
    segment texts (split into tokens), so a phrase that the engine split over two words or two segments is still
    found. Timings are copied as they are."""
    pattern = words if isinstance(words, re.Pattern) else phrase_pattern(words)
    if pattern is None:
        return segments
    show = display or (lambda token: token)
    all_words = [w for segment in segments for w in segment.words]
    masked_words = iter(_mask_tokens([w.word for w in all_words], pattern, show, tail))
    text_tokens = [segment.text.split() for segment in segments]
    masked_texts = iter(_mask_tokens([token for tokens in text_tokens for token in tokens], pattern, show, tail))
    result = []
    for segment, tokens in zip(segments, text_tokens):
        masked_tokens = [next(masked_texts) for _ in tokens]
        result.append(dataclasses.replace(
            segment,
            text=" ".join(masked_tokens) if masked_tokens != tokens else segment.text,
            words=[TranscriptWord(word=next(masked_words), start_time_ms=w.start_time_ms, end_time_ms=w.end_time_ms)
                   for w in segment.words],
        ))
    return result
