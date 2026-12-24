"""The Night Plate example theme (engine/assets/themes/night-plate), the Shorts Sans faces it uses, caption placement
that clears a hook card and watermark, the `title_card` bridge option, and the per-shot footage position that
overlays follow.

One test renders a real frame with the engine's own FFmpeg/libass to prove the static face is the
one libass draws and that the plate and the marigold pill land where the theme says.
"""

import asyncio
import os
import re
import struct
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image, ImageFont

from clip_engine.config import CaptionStyle, get_available_presets, get_caption_preset
from clip_engine.services import ai_clipping_pipeline as pipeline_module
from clip_engine.services.ai_clipping_pipeline import AIClippingPipeline, ClippingJobRequest, JobStatus
from clip_engine.services.caption_generator import CaptionGeneratorService, _caption_font
from clip_engine.services.clip_editor import TimeMap
from clip_engine.services.intelligence_planner import ClipPlanResponse, ClipPlanSegment
from clip_engine.services.layout_analyzer import Box, ClipLayoutPlan, LayoutType, ShotLayout
from clip_engine.services.layout_renderer import (
    CaptionPlacer,
    FaceZone,
    caption_anchor,
    footage_top,
)
from clip_engine.services.rendering_service import RenderingService, RenderRequest, RenderResult
from clip_engine.services.transcription_service import TranscriptionResult, TranscriptSegment, TranscriptWord

ENGINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FONTS = os.path.join(ENGINE, "assets", "fonts")
FFMPEG = os.path.join(ENGINE, "..", "engine-bin", "ffmpeg")
SRC_W, SRC_H = 1920, 1080
OUT_W, OUT_H = 1080, 1920
SPARK, NIGHT, CHALK, INK = (0xFB, 0xA1, 0x02), (0x11, 0x0F, 0x2E), (0xF2, 0xF3, 0xF1), (0x0E, 0x0E, 0x12)


def name_table(path: str) -> dict[int, str]:
    """Windows-platform name records of a TrueType file (no fontTools in the engine venv)."""
    data = open(path, "rb").read()
    tables = {}
    for i in range(struct.unpack(">H", data[4:6])[0]):
        tag, _, offset, length = struct.unpack(">4sIII", data[12 + 16 * i: 28 + 16 * i])
        tables[tag] = (offset, length)
    offset, _ = tables[b"name"]
    _, count, string_offset = struct.unpack(">HHH", data[offset: offset + 6])
    names = {}
    for i in range(count):
        platform, _, _, name_id, length, start = struct.unpack(">HHHHHH", data[offset + 6 + 12 * i: offset + 18 + 12 * i])
        if platform == 3:
            begin = offset + string_offset + start
            names[name_id] = data[begin: begin + length].decode("utf-16-be")
    return names


def has_table(path: str, tag: bytes) -> bool:
    data = open(path, "rb").read()
    return any(data[12 + 16 * i: 16 + 16 * i] == tag for i in range(struct.unpack(">H", data[4:6])[0]))


class TestNightPlatePreset:
    def test_matches_the_picked_look(self):
        s = get_caption_preset("night-plate")
        assert (s.font_name, s.max_words_per_line, s.uppercase, s.outline_width) == ("Shorts Sans Caption", 2, True, 0)
        assert (s.primary_color, s.highlight_color) == ("#F2F3F1", "#0E0E12")  # chalk words, ink on the pill
        assert (s.line_box_color, s.line_box_opacity) == ("#110F2E", 0.8)       # Night plate at 80%
        assert s.highlight_box_color == "#FBA102"                                # Spark pill
        assert (s.anchor_y, s.top_limit) == (1380, 0.45)

    def test_is_listed_and_other_presets_keep_their_own_anchors(self):
        assert "night-plate" in [p["id"] for p in get_available_presets()]
        for name in ("pop", "boxed", "spotlight"):
            style = get_caption_preset(name)
            assert (style.anchor_y, style.top_limit) == (None, None)

    def test_bridge_runner_resolves_the_name(self):
        assert isinstance(get_caption_preset("night-plate"), CaptionStyle)
        with pytest.raises(ValueError):
            get_caption_preset("night plate")


class TestShortsSansFaces:
    FACES = {"ShortsSans-Card.ttf": "Shorts Sans Card", "ShortsSans-Caption.ttf": "Shorts Sans Caption"}

    def test_faces_are_static_and_do_not_use_the_reserved_font_name(self):
        for file_name, family in self.FACES.items():
            path = os.path.join(FONTS, file_name)
            assert not has_table(path, b"fvar"), "a variable font: libass would only read its default instance"
            names = name_table(path)
            for name_id in (1, 3, 4, 6):
                assert names[name_id].startswith(family.replace(" ", "")) or family in names[name_id]
            for name_id in (1, 2, 3, 4, 6, 16, 17):
                assert "hubot" not in names.get(name_id, "").lower(), (file_name, name_id)

    def test_licence_ships_with_the_reserved_font_name_notice_and_the_rename(self):
        text = open(os.path.join(FONTS, "ShortsSans-OFL.txt"), encoding="utf-8").read()
        assert 'Reserved Font Name "Hubot"' in text and "SIL OPEN FONT LICENSE Version 1.1" in text
        assert "Shorts Sans Card" in text and "Modified Versions" in text
        # The copyright notice survives in the font files themselves.
        for file_name in self.FACES:
            assert "Hubot Sans Project Authors" in name_table(os.path.join(FONTS, file_name))[0]

    def test_the_caption_generator_finds_both_faces_by_name(self):
        for family in self.FACES.values():
            metrics = _caption_font(family)
            assert metrics is not None and metrics.font.getname()[0] == family

    def test_the_static_face_measures_like_the_variable_font_at_the_same_axes(self):
        # The variable Hubot Sans the faces were cut from is not in this repository: point the test at your copy.
        vf = os.environ.get("THE_CLIPPER_HUBOT_VF", "")
        if not os.path.isfile(vf):
            pytest.skip("set THE_CLIPPER_HUBOT_VF to a HubotSans-VF.ttf to compare the static faces with it")
        for file_name, axes in (("ShortsSans-Card.ttf", [75, 900]), ("ShortsSans-Caption.ttf", [100, 800])):
            static = ImageFont.truetype(os.path.join(FONTS, file_name), 100)
            variable = ImageFont.truetype(vf, 100)
            variable.set_variation_by_axes(axes)
            text = "WHY OUR DINOS EAT JERKY"
            assert abs(static.getlength(text) - variable.getlength(text)) < 0.01 * variable.getlength(text)


@pytest.mark.skipif(not os.path.isfile(FFMPEG), reason="engine-bin/ffmpeg is not staged in this checkout")
def test_libass_draws_the_static_face_on_a_night_plate_with_a_spark_pill(tmp_path):
    style = get_caption_preset("night-plate")
    words = [TranscriptWord("EGG", 0, 600), TranscriptWord("RUN", 600, 1200)]
    segments = [TranscriptSegment(0, 1200, "egg run", words=words)]
    ass = tmp_path / "caption.ass"
    service = CaptionGeneratorService()
    asyncio.run(service.generate_captions(
        segments, 0, 1200, str(ass), caption_style=style, anchors=[(10**9, 5, style.anchor_y)],
    ))
    frame = tmp_path / "frame.png"
    subprocess.run(
        [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x808080:s=1080x1920:r=10:d=2",
         # Read the frame back the way a player does: libass wrote BT.709 colours, and swscale's default
         # for untagged video is BT.601, which would turn the marigold orange-brown.
         "-vf", f"ass={ass}:fontsdir={FONTS},scale=in_color_matrix=bt709,format=rgb24",
         "-ss", "0.35", "-frames:v", "1", str(frame)],
        check=True, capture_output=True, timeout=120,
    )
    image = Image.open(frame).convert("RGB")

    def box_of(color, tolerance=8):
        xs, ys = [], []
        for y in range(1100, 1700):
            for x in range(60, 1020):
                p = image.getpixel((x, y))
                if all(abs(p[i] - color[i]) <= tolerance for i in range(3)):
                    xs.append(x)
                    ys.append(y)
        assert xs, f"no pixels of {color} drawn"
        return min(xs), min(ys), max(xs), max(ys)

    spark = box_of(SPARK)
    plate = box_of((39, 38, 62), tolerance=10)   # Night at 80% over the grey test plate
    assert abs((spark[1] + spark[3]) / 2 - 1380) < 45, "the pill is not centred on the 1380 anchor"
    assert plate[0] < spark[0] and plate[2] > spark[2] and plate[1] < spark[1] and plate[3] > spark[3]
    assert abs((plate[0] + plate[2]) / 2 - 540) < 25
    assert plate[2] - plate[0] < 936 - 144 + 80, "the plate runs past the caption column"
    # RUN is the waiting word: chalk. Its ink width must match the static face at the preset's size,
    # which a libass fallback to another family would not.
    chalk = box_of(CHALK, tolerance=12)
    em = style.font_size * 100 / _caption_font(style.font_name).height
    expected = ImageFont.truetype(os.path.join(FONTS, "ShortsSans-Caption.ttf"), round(em)).getlength("RUN")
    assert abs((chalk[2] - chalk[0]) - expected) < 0.10 * expected, (chalk, expected)


class TestCaptionAnchorAndPlacerLimit:
    def test_anchor_y_centres_full_frame_and_letterbox_shots_only(self):
        for layout in (LayoutType.TALKING_HEAD, LayoutType.SCREEN):
            assert caption_anchor(ShotLayout(0, 1, layout), SRC_W, SRC_H, OUT_W, OUT_H, 1380) == (5, 1380)
        seam = ShotLayout(0, 1, LayoutType.TWO_SHOT, people=[Box(0.2, 0.3, 0.1, 0.2), Box(0.7, 0.3, 0.1, 0.2)])
        assert caption_anchor(seam, SRC_W, SRC_H, OUT_W, OUT_H, 1380) == (5, 960)
        cam = ShotLayout(0, 1, LayoutType.SCREEN_CAM, cam_box=Box(0.75, 0.72, 0.22, 0.22))
        assert caption_anchor(cam, SRC_W, SRC_H, OUT_W, OUT_H, 1380)[0] == 5
        assert caption_anchor(cam, SRC_W, SRC_H, OUT_W, OUT_H, 1380)[1] == caption_anchor(cam, SRC_W, SRC_H, OUT_W, OUT_H)[1]

    def test_without_anchor_y_every_layout_keeps_the_engines_own_anchor(self):
        assert caption_anchor(ShotLayout(0, 1, LayoutType.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H) == (2, 1560)

    def test_a_moved_caption_never_climbs_into_the_card_and_watermark_zone(self):
        # A face filling the lower frame pushes the caption off its anchor; the default band would let it
        # go up to y=288 (inside the hook card's rows). The Night Plate limit keeps it below y=864.
        zone = FaceZone(0, 5000, ((300, 880, 780, 1900),))
        block = (700, 140)
        loose = CaptionPlacer([(10**9, 5, 1380)], [zone], OUT_W, OUT_H)
        tight = CaptionPlacer([(10**9, 5, 1380)], [zone], OUT_W, OUT_H, top_limit=0.45)
        _, loose_y = loose(1000, 2000, *block)
        _, tight_y = tight(1000, 2000, *block)
        assert loose_y - block[1] / 2 < 0.45 * OUT_H, "precondition: without the limit this caption climbs into the card rows"
        assert tight_y - block[1] / 2 >= 0.45 * OUT_H - 1

    def test_the_tight_limit_still_lets_a_stacked_seam_stay_put(self):
        placer = CaptionPlacer([(10**9, 5, 960)], [], OUT_W, OUT_H, top_limit=0.45)
        assert placer(0, 1000, 700, 140) == (5, 960)


class TestFootageTop:
    BAND_TOP = 656  # a 16:9 source letterboxed into 1080x1920

    def test_full_frame_and_stacked_footage_starts_at_the_top(self):
        people = [Box(0.2, 0.3, 0.1, 0.2), Box(0.7, 0.3, 0.1, 0.2)]
        assert footage_top(ShotLayout(0, 1, LayoutType.TALKING_HEAD), SRC_W, SRC_H, OUT_W, OUT_H) == 0
        assert footage_top(ShotLayout(0, 1, LayoutType.TWO_SHOT, people=people), SRC_W, SRC_H, OUT_W, OUT_H) == 0
        assert footage_top(ShotLayout(0, 1, LayoutType.SCREEN_CAM, cam_box=Box(0.7, 0.7, 0.2, 0.2)),
                           SRC_W, SRC_H, OUT_W, OUT_H) == 0

    def test_letterboxed_footage_starts_at_the_band(self):
        assert footage_top(ShotLayout(0, 1, LayoutType.SCREEN), SRC_W, SRC_H, OUT_W, OUT_H) == self.BAND_TOP

    def test_stacked_layouts_that_render_as_fit_report_the_band_not_the_top(self):
        # shot_chain falls through to the fit layout without two people / without a webcam box.
        assert footage_top(ShotLayout(0, 1, LayoutType.TWO_SHOT, people=[Box(0.2, 0.3, 0.1, 0.2)]),
                           SRC_W, SRC_H, OUT_W, OUT_H) == self.BAND_TOP
        assert footage_top(ShotLayout(0, 1, LayoutType.SCREEN_CAM), SRC_W, SRC_H, OUT_W, OUT_H) == self.BAND_TOP

    def test_a_4_3_source_has_a_higher_band_and_a_portrait_one_fills_the_frame(self):
        assert footage_top(ShotLayout(0, 1, LayoutType.SCREEN), 1440, 1080, OUT_W, OUT_H) == 555
        assert footage_top(ShotLayout(0, 1, LayoutType.SCREEN), 1080, 1920, OUT_W, OUT_H) == 0


def _service(monkeypatch, plan_for):
    monkeypatch.setattr(RenderingService, "_verify_ffmpeg", lambda self: None)
    svc = RenderingService()

    async def dims(_path):
        return SRC_W, SRC_H

    async def plan_layout(request, src_w, src_h, window_start_ms, window_ms):
        return plan_for(window_ms)

    monkeypatch.setattr(svc, "_get_video_dimensions", dims)
    monkeypatch.setattr(svc, "_plan_layout", plan_layout)
    return svc


def _stub_render(monkeypatch, svc, calls):
    async def render_edit(request, plan, time_map, *args):
        calls.append(plan)
        with open(request.output_path, "wb") as f:
            f.write(b"\0" * 64)

    monkeypatch.setattr(svc, "_render_edit", render_edit)


class TestRenderResultFootageShots:
    def request(self, tmp_path):
        return RenderRequest(video_path="src.mp4", output_path=str(tmp_path / "clip.mp4"), start_time_ms=0,
                             end_time_ms=10_000, source_width=SRC_W, source_height=SRC_H, pacing="natural")

    def test_shots_follow_the_layout_that_rendered(self, monkeypatch, tmp_path):
        def plan_for(window_ms):
            half = window_ms // 2
            return ClipLayoutPlan(shots=[
                ShotLayout(0, half, LayoutType.TALKING_HEAD),
                ShotLayout(half, window_ms, LayoutType.SCREEN),
            ], source_width=SRC_W, source_height=SRC_H)

        svc = _service(monkeypatch, plan_for)
        _stub_render(monkeypatch, svc, [])
        result = asyncio.run(svc.render_clip(self.request(tmp_path)))
        assert [(s["layout"], s["footage_top"]) for s in result.footage_shots] == [
            (LayoutType.TALKING_HEAD, 0), (LayoutType.SCREEN, 656)]
        assert result.footage_shots[0]["start_ms"] == 0
        assert result.footage_shots[0]["end_ms"] == result.footage_shots[1]["start_ms"]
        assert result.footage_shots[-1]["end_ms"] == result.duration_ms

    def test_a_letterbox_fallback_reports_the_band_for_the_whole_clip(self, monkeypatch, tmp_path):
        def plan_for(window_ms):
            return ClipLayoutPlan(shots=[ShotLayout(0, window_ms, LayoutType.TALKING_HEAD)],
                                  source_width=SRC_W, source_height=SRC_H)

        svc = _service(monkeypatch, plan_for)
        calls = []

        async def render_edit(request, plan, time_map, *args):
            calls.append(plan.is_letterbox_only)
            if len(calls) == 1:
                raise RuntimeError("smart framing failed")
            with open(request.output_path, "wb") as f:
                f.write(b"\0" * 64)

        monkeypatch.setattr(svc, "_render_edit", render_edit)
        result = asyncio.run(svc.render_clip(self.request(tmp_path)))
        assert calls == [False, True] and result.render_fallback == "letterbox"
        assert [(s["layout"], s["footage_top"]) for s in result.footage_shots] == [(LayoutType.SCREEN, 656)]

    def test_pacing_cuts_move_the_shot_boundaries_onto_the_rendered_timeline(self, monkeypatch, tmp_path):
        def plan_for(window_ms):
            return ClipLayoutPlan(shots=[
                ShotLayout(0, 5000, LayoutType.TALKING_HEAD), ShotLayout(5000, window_ms, LayoutType.SCREEN),
            ], source_width=SRC_W, source_height=SRC_H)

        svc = _service(monkeypatch, plan_for)
        _stub_render(monkeypatch, svc, [])
        # Cut 1 s out of the first shot: the second shot must start 1 s earlier on the output timeline.
        monkeypatch.setattr(RenderingService, "_keep_intervals",
                            staticmethod(lambda request, plan, window_start_ms, window_ms, measured=None:
                                         [(0, 2000), (3000, window_ms)]))
        request = self.request(tmp_path)
        request.pacing = "tight"
        request.transcript_segments = [TranscriptSegment(0, 500, "x", words=[TranscriptWord("x", 0, 500)])]
        result = asyncio.run(svc.render_clip(request))
        boundary = result.footage_shots[0]["end_ms"]
        assert result.footage_shots[1]["start_ms"] == boundary
        assert boundary == 4000  # the planned 5 s boundary minus the 1 s cut before it


def test_title_card_false_reaches_the_renderer_and_the_layout_record_carries_the_shots(monkeypatch, tmp_path):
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
        segment = ClipPlanSegment(0, 30_000, 0.9)
        segment.summary = "Planner words nobody should burn in"
        return ClipPlanResponse(segments=[segment], total_clips=1)

    shots = [{"start_ms": 0, "end_ms": 28_000, "layout": "screen", "footage_top": 656}]

    async def render(request: RenderRequest):
        seen.append(request.title_text)
        open(request.output_path, "wb").write(b"mp4")
        return RenderResult(output_path=request.output_path, file_size_bytes=3, duration_ms=28_000,
                            layout_type="screen", footage_shots=shots)

    monkeypatch.setattr(pipeline.video_downloader, "download_video", download)
    monkeypatch.setattr(pipeline.transcription_service, "transcribe", transcribe)
    monkeypatch.setattr(pipeline.intelligence_planner, "plan_clips", plan)
    monkeypatch.setattr(pipeline.rendering_service, "render_clip", render)
    monkeypatch.setattr(settings.__class__, "temp_directory", property(lambda self: str(tmp_path / "work")))
    monkeypatch.setattr(pipeline, "_update_progress", lambda *args, **kwargs: None)

    off = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="job-off", title_card=False)))
    on = asyncio.run(pipeline.process_video(ClippingJobRequest(video_url="local.mp4", job_id="job-on")))
    assert off.status == on.status == JobStatus.COMPLETED
    assert seen == [None, "Planner words nobody should burn in"], "title_card defaults to the old behaviour"
    assert off.output.metrics["clip_layouts"][0]["footage_shots"] == shots
    assert off.output.clips[0].summary == "Planner words nobody should burn in", "the planner summary is still reported"
