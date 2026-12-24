"""Words the burned captions must not show (swear words, words a platform suppresses) are starred
out through the optional `caption_mask_words` job field. Spoken audio and pacing keep the real words."""

import asyncio
import os
import re
from types import SimpleNamespace

import pytest

from clip_engine.config import get_caption_preset
from clip_engine.services import ai_clipping_pipeline as pipeline_module
from clip_engine.services.ai_clipping_pipeline import AIClippingPipeline, ClippingJobRequest, JobStatus
from clip_engine.services.caption_masking import mask_caption_words, mask_text, normalize_words
from clip_engine.services.clip_editor import TimeMap, remap_plan
from clip_engine.services.intelligence_planner import ClipPlanResponse, ClipPlanSegment
from clip_engine.services.layout_analyzer import ClipLayoutPlan, LayoutType, ShotLayout
from clip_engine.services.rendering_service import RenderingService, RenderRequest, RenderResult
from clip_engine.services.transcription_service import TranscriptionResult, TranscriptSegment, TranscriptWord

SRC_W, SRC_H, OUT_W, OUT_H = 1920, 1080, 1080, 1920
WORDS = frozenset({"suicide", "fuck"})


class TestMaskText:
    def test_a_listed_word_loses_every_vowel_and_keeps_its_case(self):
        assert mask_text("It was suicide", WORDS) == "It was s**c*d*"
        assert mask_text("SUICIDE", WORDS) == "S**C*D*"
        assert mask_text("Fuck.", WORDS) == "F*ck."

    def test_whole_words_only_so_look_alikes_pass(self):
        assert mask_text("class assassin Scunthorpe suicidal", frozenset({"ass", "cunt", "suicide"})) == \
            "class assassin Scunthorpe suicidal"

    def test_an_apostrophe_or_hyphen_splits_a_word(self):
        assert mask_text("fuck'em", WORDS) == "f*ck'em"
        assert mask_text("fuck\u2019em", WORDS) == "f*ck\u2019em"
        assert mask_text("suicide's", WORDS) == "s**c*d*'s"
        assert mask_text("fuck-up", WORDS) == "f*ck-up"

    def test_an_empty_list_or_text_changes_nothing(self):
        assert mask_text("suicide", frozenset()) == "suicide"
        assert mask_text("", WORDS) == ""

    def test_the_list_is_trimmed_lowercased_and_junk_is_dropped(self):
        assert normalize_words([" Suicide ", "", "  ", 5, "FUCK"]) == WORDS
        assert normalize_words(None) == frozenset()


FLAGGED = ["suicide", "suicides", "suicidal", "self-harm", "self harm", "selfharm", "self-harming", "self harming",
           "self-injury", "self injury", "hatemyself"]  # a platform's flagged-words list


class TestPhrases:
    def test_a_space_a_hyphen_and_the_joined_form_all_match_and_keep_their_separator(self):
        for text, masked in (("self harm", "s*lf h*rm"), ("self-harm", "s*lf-h*rm"), ("Self Harm", "S*lf H*rm"),
                             ("SELF-HARM", "S*LF-H*RM"), ("self  harm", "s*lf  h*rm"), ("selfharm", "s*lfh*rm"),
                             ("self\u2013harm", "s*lf\u2013h*rm"), ("self\nharm", "s*lf\nh*rm"),
                             ("self-harming", "s*lf-h*rm*ng"), ("self injury", "s*lf *nj*ry"), ("hatemyself", "h*t*mys*lf")):
            assert mask_text(f"it was {text} again", FLAGGED) == f"it was {masked} again", text

    def test_look_alikes_never_trip_a_phrase(self):
        for text in ("myself harmless", "self harmless", "himself harm", "self, harm", "self. Harm", "selfharmony",
                     "shelf harm", "self harmony", "I hate myself", "my self injured toe"):
            assert mask_text(text, FLAGGED) == text, text

    def test_the_words_of_a_phrase_arrive_as_separate_timed_tokens(self):
        words = [TranscriptWord(w, i * 300, i * 300 + 250) for i, w in enumerate(["no", "self", "harm", "intended"])]
        (masked,) = mask_caption_words([TranscriptSegment(0, 1200, "no self harm intended", words=words)], FLAGGED)
        assert [w.word for w in masked.words] == ["no", "s*lf", "h*rm", "intended"]
        assert masked.text == "no s*lf h*rm intended"
        assert [(w.start_time_ms, w.end_time_ms) for w in masked.words] == [(w.start_time_ms, w.end_time_ms) for w in words]

    def test_a_phrase_split_over_two_segments_is_masked_too(self):
        first = TranscriptSegment(0, 300, "so self", words=[TranscriptWord("so", 0, 100), TranscriptWord("self", 100, 300)])
        second = TranscriptSegment(300, 600, "harm it", words=[TranscriptWord("harm", 300, 450), TranscriptWord("it", 450, 600)])
        one, two = mask_caption_words([first, second], FLAGGED)
        assert [w.word for w in one.words + two.words] == ["so", "s*lf", "h*rm", "it"]
        assert (one.text, two.text) == ("so s*lf", "h*rm it")

    def test_myself_harmless_across_timed_tokens_is_untouched(self):
        words = [TranscriptWord(w, i * 300, i * 300 + 250) for i, w in enumerate(["myself", "harmless"])]
        (masked,) = mask_caption_words([TranscriptSegment(0, 600, "myself harmless", words=words)], FLAGGED)
        assert [w.word for w in masked.words] == ["myself", "harmless"]

    def test_a_hyphenated_word_from_the_engine_is_one_token_and_still_masks(self):
        (masked,) = mask_caption_words(
            [TranscriptSegment(0, 500, "a self-harm gag", words=[TranscriptWord("self-harm", 100, 400)])], FLAGGED)
        assert masked.words[0].word == "s*lf-h*rm"


class TestMaskCaptionWords:
    def segments(self):
        words = [TranscriptWord("It", 0, 200), TranscriptWord("was", 200, 400), TranscriptWord("suicide,", 400, 900)]
        return [TranscriptSegment(0, 900, "It was suicide,", words=words)]

    def test_words_and_text_are_masked_and_timings_are_kept(self):
        (masked,) = mask_caption_words(self.segments(), ["suicide"])
        assert masked.text == "It was s**c*d*,"
        assert [w.word for w in masked.words] == ["It", "was", "s**c*d*,"]
        assert [(w.start_time_ms, w.end_time_ms) for w in masked.words] == [(0, 200), (200, 400), (400, 900)]

    def test_the_input_is_never_changed(self):
        original = self.segments()
        mask_caption_words(original, ["suicide"])
        assert original[0].text == "It was suicide," and original[0].words[2].word == "suicide,"

    def test_no_words_means_the_same_segments(self):
        original = self.segments()
        assert mask_caption_words(original, None) is original
        assert mask_caption_words(original, []) is original


class TestBurnedCaptions:
    @pytest.fixture
    def service(self, monkeypatch):
        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        return RenderingService()

    def dialogue(self, service, tmp_path, mask_words, preset="impact"):
        words = [TranscriptWord("That", 1000, 1300), TranscriptWord("was", 1300, 1500),
                 TranscriptWord("suicide.", 1500, 1900), TranscriptWord("Class", 1900, 2200)]
        request = RenderRequest(
            video_path="in.mp4", output_path=str(tmp_path / "out.mp4"), start_time_ms=0, end_time_ms=10_000,
            source_width=SRC_W, source_height=SRC_H, apply_padding=False,
            caption_style=get_caption_preset(preset), caption_mask_words=mask_words,
            transcript_segments=[TranscriptSegment(1000, 2200, "That was suicide. Class", words=words)],
        )
        plan = ClipLayoutPlan([ShotLayout(0, 10_000, LayoutType.SCREEN)], SRC_W, SRC_H)
        time_map = TimeMap([(0, 10_000)])
        path = asyncio.run(service._generate_captions(request, OUT_W, OUT_H, 0, time_map, remap_plan(plan, time_map), False, plan))
        with open(path, encoding="utf-8") as handle:
            return "\n".join(line for line in handle.read().splitlines() if line.startswith("Dialogue:")).upper()

    def test_a_flagged_word_in_the_transcript_is_starred_in_the_ass_file(self, service, tmp_path):
        text = self.dialogue(service, tmp_path, ["suicide"])
        assert "S**C*D*" in text
        assert "SUICIDE" not in text
        assert "CLASS" in text

    def test_without_the_field_the_captions_are_unchanged(self, service, tmp_path):
        text = self.dialogue(service, tmp_path, [])
        assert "SUICIDE" in text and "S**C*D*" not in text


def test_caption_mask_words_travel_from_the_job_request_to_the_renderer(monkeypatch, tmp_path):
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    settings = pipeline_module.get_settings()
    monkeypatch.setattr(settings, "local_mode", True)
    monkeypatch.setattr(settings, "local_output_dir", str(tmp_path / "out"))
    pipeline = AIClippingPipeline()
    pipeline.local_mode = True
    seen = []

    async def download(url, output_dir):
        meta = SimpleNamespace(title="Test", duration_seconds=300.0, width=1920, height=1080)
        return SimpleNamespace(video_path=str(tmp_path / "src.mp4"), metadata=meta, file_size_bytes=1)

    async def transcribe(video_path, work_dir, keyterms=None, **_range):
        words = [TranscriptWord("hi", 0, 500)]
        return TranscriptionResult(segments=[TranscriptSegment(0, 500, "hi", words=words)], full_text="hi")

    async def plan(**kwargs):
        return ClipPlanResponse(segments=[ClipPlanSegment(0, 30_000, 0.9)], total_clips=1)

    async def render(request: RenderRequest):
        seen.append(request.caption_mask_words)
        open(request.output_path, "wb").write(b"mp4")
        return RenderResult(output_path=request.output_path, file_size_bytes=3, duration_ms=28_000, layout_type="screen")

    monkeypatch.setattr(pipeline.video_downloader, "download_video", download)
    monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
    monkeypatch.setattr(pipeline.intelligence_planner, "plan_clips", plan)
    monkeypatch.setattr(pipeline.rendering_service, "render_clip", render)
    monkeypatch.setattr(settings.__class__, "temp_directory", property(lambda self: str(tmp_path / "work")))
    monkeypatch.setattr(pipeline, "_update_progress", lambda *args, **kwargs: None)

    masked = asyncio.run(pipeline.process_video(ClippingJobRequest(
        video_url="local.mp4", job_id="job-mask", caption_mask_words=["suicide", "fuck"])))
    plain = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="job-plain")))
    assert masked.status == plain.status == JobStatus.COMPLETED
    assert seen == [["suicide", "fuck"], []]


class TestDrawnTextIsWhatGetsMasked:
    """The caption writer strips punctuation and ASS characters; that must not rebuild a listed word."""

    LISTED = FLAGGED + ["fuck"]

    @pytest.fixture
    def service(self, monkeypatch):
        monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
        return RenderingService()

    def drawn(self, service, tmp_path, tokens, preset="impact", with_words=True):
        """Every distinct caption line as drawn (override tags removed, ASS hard spaces read as spaces). Also checks
        that the source transcript and its timings come out untouched."""
        words = [TranscriptWord(token, i * 300, (i + 1) * 300) for i, token in enumerate(tokens)]
        segments = [TranscriptSegment(0, len(words) * 300, " ".join(tokens), words=words if with_words else [])]
        before = [(w.word, w.start_time_ms, w.end_time_ms) for w in words], segments[0].text
        request = RenderRequest(
            video_path="in.mp4", output_path=str(tmp_path / "out.mp4"), start_time_ms=0, end_time_ms=10_000,
            source_width=SRC_W, source_height=SRC_H, apply_padding=False,
            caption_style=get_caption_preset(preset), caption_mask_words=self.LISTED, transcript_segments=segments,
        )
        plan = ClipLayoutPlan([ShotLayout(0, 10_000, LayoutType.SCREEN)], SRC_W, SRC_H)
        time_map = TimeMap([(0, 10_000)])
        path = asyncio.run(service._generate_captions(request, OUT_W, OUT_H, 0, time_map, remap_plan(plan, time_map), False, plan))
        with open(path, encoding="utf-8") as handle:
            events = [line.split(",", 9)[9] for line in handle.read().splitlines() if line.startswith("Dialogue:")]
        assert ([(w.word, w.start_time_ms, w.end_time_ms) for w in words], segments[0].text) == before
        return sorted({" ".join(re.sub(r"\{[^}]*\}", "", text).replace(r"\h", " ").split()) for text in events})

    def test_punctuation_inside_a_phrase_cannot_rebuild_it(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["self,", "harm"]) == ["S*LF H*RM"]
        assert self.drawn(service, tmp_path, ["self;", "harm."]) == ["S*LF H*RM"]

    def test_ass_characters_inside_a_word_cannot_rebuild_it(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["fu{ck"]) == ["F*CK"]
        assert self.drawn(service, tmp_path, ["fu}ck"]) == ["F*CK"]
        assert self.drawn(service, tmp_path, ["sui{cide"]) == ["S**C*D*"]
        assert self.drawn(service, tmp_path, ["su\\icide"]) == ["S**C*D*"]

    def test_ass_characters_standing_between_the_words_of_a_phrase(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["self", "{}", "harm"]) == ["H*RM", "S*LF"]  # two words a caption line

    def test_a_segment_without_word_timing_is_masked_on_what_is_drawn_too(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["self,", "harm"], with_words=False) == ["S*LF H*RM"]
        assert self.drawn(service, tmp_path, ["fu{ck"], with_words=False) == ["F*CK"]

    def test_a_sentence_case_style_and_a_karaoke_style_mask_the_same_way(self, service, tmp_path):
        assert not get_caption_preset("editorial").uppercase
        assert self.drawn(service, tmp_path, ["self,", "harm"], preset="editorial") == ["s*lf h*rm"]
        assert self.drawn(service, tmp_path, ["fu{ck"], preset="sweep") == ["F*CK"]

    def test_an_ordinary_phrase_still_masks(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["no", "self", "harm"]) == ["H*RM", "NO S*LF"]  # two words a caption line
        assert self.drawn(service, tmp_path, ["self-harm"]) == ["S*LF-H*RM"]

    def test_a_masked_word_still_ends_its_caption_line_where_it_did(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["fuck.", "ok", "go"]) == ["F*CK", "OK GO"]
        assert self.drawn(service, tmp_path, ["fine.", "ok", "go"]) == ["FINE", "OK GO"]

    def test_look_alikes_and_plain_punctuation_still_pass(self, service, tmp_path):
        assert self.drawn(service, tmp_path, ["myself", "harmless"]) == ["MYSELF HARMLESS"]
        assert self.drawn(service, tmp_path, ["shelf,", "harm"]) == ["SHELF HARM"]
        assert self.drawn(service, tmp_path, ["class"]) == ["CLASS"]
        assert self.drawn(service, tmp_path, ["hello,", "{world}."]) == ["HELLO WORLD"]


class TestMaskDisplayedTokens:
    @staticmethod
    def drawn(token):
        return token.replace("{", "").replace("}", "").rstrip(",.;:")

    def test_a_masked_token_keeps_its_trailing_punctuation_and_the_timings(self):
        words = [TranscriptWord(w, i * 300, i * 300 + 250) for i, w in enumerate(["self,", "harm.", "ok,"])]
        segment = TranscriptSegment(0, 900, "self, harm. ok,", words=words)
        (masked,) = mask_caption_words([segment], FLAGGED, display=self.drawn, tail=",.;:")
        assert [w.word for w in masked.words] == ["s*lf,", "h*rm.", "ok,"]
        assert masked.text == "s*lf, h*rm. ok,"
        assert [(w.start_time_ms, w.end_time_ms) for w in masked.words] == [(w.start_time_ms, w.end_time_ms) for w in words]
        assert [w.word for w in segment.words] == ["self,", "harm.", "ok,"] and segment.text == "self, harm. ok,"

    def test_a_token_the_mask_leaves_alone_is_returned_exactly(self):
        words = [TranscriptWord(w, i * 300, i * 300 + 250) for i, w in enumerate(["{keep},", "it;"])]
        segment = TranscriptSegment(0, 600, "{keep},  it;", words=words)
        (masked,) = mask_caption_words([segment], FLAGGED, display=self.drawn, tail=",.;:")
        assert [w.word for w in masked.words] == ["{keep},", "it;"]
        assert masked.text == "{keep},  it;"

    def test_without_a_display_function_tokens_are_matched_as_given(self):
        words = [TranscriptWord("self,", 0, 250), TranscriptWord("harm", 300, 550)]
        (masked,) = mask_caption_words([TranscriptSegment(0, 600, "self, harm", words=words)], FLAGGED)
        assert [w.word for w in masked.words] == ["self,", "harm"]
