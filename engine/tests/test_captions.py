"""Unit tests for caption generation timing and reveal behavior."""

import pytest

from clip_engine.config import CaptionStyle
from clip_engine.services.caption_generator import CaptionGeneratorService
from clip_engine.services.rendering_service import RenderingService
from clip_engine.services.transcription_service import TranscriptWord


def _events(style, words, emphasis=None, tmp_path=None):
    import asyncio

    from clip_engine.services.transcription_service import TranscriptSegment

    out = tmp_path / "c.ass"
    asyncio.run(CaptionGeneratorService().generate_captions(
        transcript_segments=[TranscriptSegment(
            words[0].start_time_ms, words[-1].end_time_ms,
            " ".join(w.word for w in words), words=words,
        )],
        clip_start_ms=0, clip_end_ms=words[-1].end_time_ms + 2000, output_path=str(out),
        caption_style=style, emphasis_words=emphasis,
    ))
    return [l for l in out.read_text().splitlines() if l.startswith("Dialogue:")]


WORDS = [
    TranscriptWord(word="We", start_time_ms=0, end_time_ms=300),
    TranscriptWord(word="made", start_time_ms=300, end_time_ms=600),
    TranscriptWord(word="$14,500.", start_time_ms=600, end_time_ms=1200),
]


def test_every_preset_renders_layered_events(tmp_path):
    from clip_engine.config import get_available_presets, get_caption_preset

    for preset in get_available_presets():
        events = _events(get_caption_preset(preset["id"]), WORDS, tmp_path=tmp_path)
        assert events, preset["id"]
        # The crisp face is always the top layer.
        assert any(e.startswith("Dialogue: 4,") for e in events), preset["id"]


def test_hide_mode_hides_future_words_on_the_face(tmp_path):
    style = CaptionStyle()
    style.future_words = "hide"
    style.uppercase = False
    face = [e for e in _events(style, WORDS, tmp_path=tmp_path) if e.startswith("Dialogue: 4,")]
    assert "\\alpha&HFF&" in face[0].split("}made")[0].rsplit("{", 1)[1]
    assert "\\alpha&HFF&" not in face[-1]


def test_group_pops_in_once(tmp_path):
    style = CaptionStyle()
    face = [e for e in _events(style, WORDS, tmp_path=tmp_path) if e.startswith("Dialogue: 4,")]
    assert "\\fscx82" in face[0]
    assert not any("\\fscx82" in e for e in face[1:])


def test_group_clears_after_linger(tmp_path):
    from clip_engine.services.caption_generator import MAX_LINGER_MS

    events = _events(CaptionStyle(), WORDS, tmp_path=tmp_path)
    last_end = max(CaptionGeneratorService._parse_ass_time(e.split(",")[2]) for e in events)
    assert last_end == WORDS[-1].end_time_ms + MAX_LINGER_MS


def test_trailing_punctuation_dropped():
    service = CaptionGeneratorService()
    style = CaptionStyle()
    assert service._display_word("business.", style) == "BUSINESS"
    assert service._display_word("really?", style) == "REALLY?"
    assert service._display_word("{bad}", style) == "BAD"


def test_provider_line_breaks_cannot_inject_subtitle_script_lines(tmp_path):
    from clip_engine.config import get_caption_preset
    from clip_engine.services.transcription_service import TranscriptSegment

    injected = ("hi\r\n[V4+ Styles]\nStyle: Default,Arial,400,&H000000FF,&H000000FF,&H0,&H0,0,0,0,0,"
                "100,100,0,0,1,0,0,5,0,0,0,1\n[Events]\nDialogue: 9,0:00:00.00,9:00:00.00,Default,,0,0,0,,INJECTED")
    words = [WORDS[0], TranscriptWord(word=injected, start_time_ms=300, end_time_ms=600), WORDS[2]]
    events = _events(get_caption_preset("editorial"), words, tmp_path=tmp_path)
    lines = (tmp_path / "c.ass").read_text().splitlines()
    assert sum(line.startswith("Style:") for line in lines) == 1
    assert sum(line.startswith("[") for line in lines) == 3
    assert not any(line.startswith("Dialogue: 9,") for line in lines)
    assert all(line.startswith("Dialogue: ") for line in lines[lines.index("[Events]") + 2:])
    assert events

    cue = TranscriptWord(word="hi\n\n2\n00:00:00,000 --> 09:00:00,000\nFAKE", start_time_ms=300, end_time_ms=600)
    srt = CaptionGeneratorService().generate_srt(
        [TranscriptSegment(0, 1200, "x", words=[WORDS[0], cue, WORDS[2]])], 0, 2000, str(tmp_path / "c.srt"))
    blocks = open(srt, encoding="utf-8").read().strip().split("\n\n")
    assert len(blocks) == 1 and len(blocks[0].splitlines()) <= 4


def test_karaoke_sweep_spans_gaps_between_words(tmp_path):
    from clip_engine.config import get_caption_preset

    words = [
        TranscriptWord(word="one", start_time_ms=0, end_time_ms=200),
        TranscriptWord(word="two", start_time_ms=500, end_time_ms=700),
    ]
    face = [e for e in _events(get_caption_preset("sweep"), words, tmp_path=tmp_path)
            if e.startswith("Dialogue: 4,")]
    assert len(face) == 1
    assert "\\kf50" in face[0] and "\\kf20" in face[0]


def test_emphasis_words_get_accent_color(tmp_path):
    from clip_engine.config import get_caption_preset

    style = get_caption_preset("pop")
    events = [e for e in _events(style, WORDS, ["14,500"], tmp_path) if e.startswith("Dialogue: 4,")]
    accent = CaptionGeneratorService()._hex_to_ass(style.emphasis_color)
    # Emphasized before it's spoken and while spoken, never for other words.
    assert all(f"\\1c{accent}}}$14,500" in e for e in events)
    assert not any(f"{accent}}}WE" in e or f"{accent}}}MADE" in e for e in events)


def test_caption_timebase_includes_audio_padding(monkeypatch, tmp_path):
    """Captions are timed against the padded render window and end with the edited output."""
    import asyncio

    from clip_engine.services.clip_editor import TimeMap
    from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout
    from clip_engine.services.rendering_service import RenderRequest
    from clip_engine.services.transcription_service import TranscriptSegment

    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    service = RenderingService()
    captured = {}

    async def fake_generate(**kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(service.caption_generator, "generate_captions", fake_generate)

    start_ms, duration_ms = 1000, 2000
    window_start_ms, window_ms = service._compute_padded_range(start_ms, duration_ms)
    words = [TranscriptWord(word="hello", start_time_ms=1200, end_time_ms=1600)]
    request = RenderRequest(
        video_path="in.mp4", output_path=str(tmp_path / "out.mp4"),
        start_time_ms=start_ms, end_time_ms=start_ms + duration_ms,
        source_width=1920, source_height=1080,
        transcript_segments=[TranscriptSegment(1200, 1600, "hello", words=words)],
    )
    plan = ClipLayoutPlan([ShotLayout(0, window_ms, LayoutType.SCREEN)], 1920, 1080)
    asyncio.run(service._generate_captions(
        request, 1080, 1920, window_start_ms, TimeMap([(0, window_ms)]), plan, False,
    ))

    pad_ms = service.settings.audio_padding_ms
    assert captured["clip_start_ms"] == start_ms - pad_ms
    assert captured["clip_end_ms"] == start_ms + duration_ms + pad_ms


# The clip's own end. The render plays 150 ms past it (audio padding), long enough for the next sentence's first word to
# start there. That word is not part of the clip, so no caption shows it. The numbers are measured on a real Short: the
# clip ends at 118190 ms, its padded window at 118340 ms, and Whisper starts the next sentence's "what" exactly on the
# clip's end, in the same transcript segment. Pacing cut two pauses; the file runs 24307 ms.
CLIP_START_MS, CLIP_END_MS, WINDOW_END_MS = 93_550, 118_190, 118_340
KEEPS_MS = [(0, 5_600), (5_900, 23_967), (24_300, 24_940)]
FILE_MS = 24_307
LAST_WORDS = [("none", 117_110, 117_930), ("of", 117_930, 118_050), ("it", 118_050, 118_190)]
NEXT_WORDS = [("what", 118_190, 119_450), ("you", 119_450, 119_590)]


def _clip_render(monkeypatch, tmp_path, segments, keeps=KEEPS_MS, **fields):
    """The renderer, the clip's request and its edited timeline, as render_clip hands them to the caption writers."""
    from clip_engine.services.clip_editor import TimeMap
    from clip_engine.services.rendering_service import RenderRequest

    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    service = RenderingService()
    window_start_ms, window_ms = service._compute_padded_range(CLIP_START_MS, CLIP_END_MS - CLIP_START_MS)
    assert window_start_ms + window_ms == WINDOW_END_MS
    request = RenderRequest(
        video_path="in.mp4", output_path=str(tmp_path / "out.mp4"), start_time_ms=CLIP_START_MS, end_time_ms=CLIP_END_MS,
        source_width=1920, source_height=1080, transcript_segments=segments, **fields,
    )
    return service, request, window_start_ms, TimeMap(keeps, window_ms)


def _burned(monkeypatch, tmp_path, segments, keeps=KEEPS_MS, style=None):
    """What the burned captions draw, as (start ms, end ms, words) per event, from the ASS file the render burns in."""
    import asyncio
    import re

    from clip_engine.services.clip_editor import remap_plan
    from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout

    service, request, window_start_ms, time_map = _clip_render(monkeypatch, tmp_path, segments, keeps, caption_style=style)
    plan = ClipLayoutPlan([ShotLayout(0, time_map.window_ms, LayoutType.SCREEN)], 1920, 1080)
    path = asyncio.run(service._generate_captions(
        request, 1080, 1920, window_start_ms, time_map, remap_plan(plan, time_map), False,
    ))
    if path is None:
        return []
    with open(path, encoding="utf-8") as file:
        faces = [line.split(",", 9) for line in file.read().splitlines() if line.startswith("Dialogue: 4,")]
    parse = CaptionGeneratorService._parse_ass_time
    return [(parse(f[1]), parse(f[2]), " ".join(re.sub(r"\{[^}]*\}|\\[hN]", " ", f[9]).split())) for f in faces]


def _segment(words):
    from clip_engine.services.transcription_service import TranscriptSegment

    return TranscriptSegment(words[0][1], words[-1][2], " ".join(word for word, *_ in words),
                             words=[TranscriptWord(*word) for word in words])


def test_the_next_sentences_first_word_is_not_captioned_in_the_padding(monkeypatch, tmp_path):
    events = _burned(monkeypatch, tmp_path, [_segment(LAST_WORDS + NEXT_WORDS)])
    assert [text for *_, text in events] == ["NONE OF IT"] * 3
    assert events[-1][1] >= FILE_MS, "the clip's last caption stays up to the last frame"


@pytest.mark.parametrize("before", [LAST_WORDS, LAST_WORDS[1:]], ids=["own-caption", "same-caption-as-the-last-word"])
@pytest.mark.parametrize("starts_ms, shown", [
    (CLIP_END_MS - 1, True), (CLIP_END_MS, False), (CLIP_END_MS + 1, False), (WINDOW_END_MS - 1, False),
])
def test_a_word_is_captioned_only_when_it_starts_before_the_clips_end(monkeypatch, tmp_path, before, starts_ms, shown):
    words = before[:-1] + [("it", 118_050, min(starts_ms, 118_190)), ("what", starts_ms, 119_450)]
    drawn = " ".join(text for *_, text in _burned(monkeypatch, tmp_path, [_segment(words)]))
    assert "OF IT" in drawn
    assert ("WHAT" in drawn) is shown, drawn


def test_whole_line_captions_leave_the_next_sentences_word_out(monkeypatch, tmp_path):
    # Without the word highlight a line is drawn at once, so the word would stand there for the whole line
    style = CaptionStyle()
    style.word_by_word_highlight = False
    events = _burned(monkeypatch, tmp_path, [_segment(LAST_WORDS + NEXT_WORDS)], style=style)
    assert [text for *_, text in events] == ["NONE OF IT"]


def test_a_word_that_runs_past_the_clips_end_is_captioned_as_before(monkeypatch, tmp_path):
    from clip_engine.services.caption_generator import MAX_LINGER_MS

    running_on = LAST_WORDS[:-1] + [("it", 118_050, 118_300)]
    events = _burned(monkeypatch, tmp_path, [_segment(running_on)])
    # 118050 and 118300 on the edited timeline, 633 ms of pauses cut before them (ASS times are in 10 ms steps)
    assert events[-1] == (24_020, 24_270 + MAX_LINGER_MS, "NONE OF IT")


def test_the_sources_clock_decides_not_the_edited_one(monkeypatch, tmp_path):
    # Pacing cut the pause Whisper stretched "it" over, up to the clip's end: what is left of the word plays from there,
    # but it was said inside the clip
    keeps = [(0, 24_000), (24_790, 24_940)]
    events = _burned(monkeypatch, tmp_path, [_segment([("of", 117_100, 117_300), ("it", 118_050, 118_300)])], keeps)
    assert [text for *_, text in events] == ["OF IT"] * 2


@pytest.mark.parametrize("starts_ms, shown", [(CLIP_END_MS - 1, True), (CLIP_END_MS, False)])
def test_a_line_without_word_timings_goes_by_its_start(monkeypatch, tmp_path, starts_ms, shown):
    # Which of its words come after the clip's end is unknown, so a line that starts inside the clip stays whole
    from clip_engine.services.transcription_service import TranscriptSegment

    segments = [TranscriptSegment(117_110, 118_180, "none of it"), TranscriptSegment(starts_ms, 119_590, "what you")]
    drawn = [text for *_, text in _burned(monkeypatch, tmp_path, segments)]
    assert drawn == ["NONE OF IT"] + ["WHAT YOU"] * shown


@pytest.mark.parametrize("starts_ms, shown", [(CLIP_END_MS - 1, True), (CLIP_END_MS, False)])
def test_the_subtitle_file_ends_with_the_clips_last_word_too(monkeypatch, tmp_path, starts_ms, shown):
    import asyncio

    words = LAST_WORDS[:-1] + [("it", 118_050, starts_ms), ("what", starts_ms, 119_450)]
    service, request, window_start_ms, time_map = _clip_render(monkeypatch, tmp_path, [_segment(words)], longform=True)
    with open(asyncio.run(service._write_subtitles(request, window_start_ms, time_map)), encoding="utf-8") as file:
        assert file.read().splitlines()[2] == ("none of it what" if shown else "none of it")
