# Themes and caption options

The engine's own look is neutral: the built-in caption presets, a dark seam between stacked panels and a white border on an inset webcam. A **theme** is an optional look you add as data, without touching engine code.

## Bridge job options (contract version stays 2; all are optional)

| Field | Meaning |
|---|---|
| `title_card` (boolean, default `true`) | `false` stops the engine burning the planner's summary in as a title card. The planner still writes the summary and it is still reported in `clips[].summary`, so a caller can draw its own card. |
| `caption_preset` | A built-in preset id (`pop`, `paper`, ...) or the id of a theme (below). |
| `caption_mask_words` (list of strings, default none) | Words the burned captions star out: every vowel becomes `*`, case kept (`suicide` → `s**c*d*`). Whole words, case-insensitive; an apostrophe (straight or curly) or hyphen ends a word, so `fuck'em` masks `fuck` and `class` never trips `ass`. An entry of several words (`self harm`, `self-harm`) is a phrase: space, hyphen and apostrophe between its words are the same, and it matches across adjacent timed caption words and across segments (`myself harmless` never trips it); the joined form (`selfharm`) is its own entry. At most 5000 entries of at most 64 characters. Matching runs on the words exactly as drawn (after the caption writer drops trailing commas and periods and strips `{`, `}` and `\`), so `self,` + `harm` or `fu{ck` cannot turn back into a listed word; the original timings stay. Only the caption file the renderer writes sees the masked copy (`clip_engine/services/caption_masking.py`); pacing, planning and the audio keep the real words. |

## A theme is a folder

`engine/assets/themes/<id>/theme.json` (or the folder named by `THE_CLIPPER_THEMES_DIR`):

```json
{
  "id": "my-look",
  "name": "My look",
  "description": "One line for the preset list.",
  "preview_colors": {"primary": "#FFFFFF", "highlight": "#FFE234"},
  "seam_color": "#1C1C1E",
  "inset_border_color": "#FFFFFF",
  "caption": {"font_size": 100, "max_words_per_line": 2, "highlight_color": "#FFE234", "anchor_y": 1380}
}
```

- `id` equals the folder name: lower-case words joined by hyphens. A built-in preset with the same id wins.
- `caption` overrides fields of `CaptionStyle` (`clip_engine/config.py`); the rest keep the engine defaults. An unknown field, a wrong type or a colour that is not `#RRGGBB` is refused with a message naming the file, so a typo never reaches a render. `font_name` must be a face shipped in `engine/assets/fonts`.
- `seam_color` is the line between stacked panels and `inset_border_color` the border of an inset webcam. Both are optional; they reach the render through the caption style (`ShotLook` in `layout_renderer.py`) and are checked as `#RRGGBB` because they land in an FFmpeg filter graph.
- Two `CaptionStyle` placement fields are meant for themes: `anchor_y` (px of a 1920 px frame; the caption centre on full-frame and letterboxed shots; stacked layouts keep their seam anchor) and `top_limit` (share of the frame height that a caption moved off a face never goes above, so captions stay clear of a hook card or watermark).

## The example theme: Night Plate

`engine/assets/themes/night-plate/theme.json`: chalk `#F2F3F1` words on a night `#110F2E` plate at 80%; the spoken word is ink `#0E0E12` on a marigold `#FBA102` pill; uppercase, two words a line, soft shadow, no outline; the seam is the plate colour and the inset border the pill colour. The face is **Shorts Sans Caption** at libass size 118. It is an example to copy, not a default: delete the folder and the engine falls back to its neutral look.

## Footage position for overlays (`RenderResult.footage_shots`)

Each rendered clip reports, per shot on the clip's own (edited, speed-adjusted) timeline, where its footage starts on screen: `{"start_ms", "end_ms", "layout", "footage_top"}` in `metrics.clip_layouts[].footage_shots`. `footage_top` is `0` when footage fills the top of the frame (full-frame crop, stacked panels) and the letterbox offset (656 for a 16:9 source) when it sits in a band over blurred bars. It mirrors `shot_chain`, including its fall-through to the fit layout when a two-shot has fewer than two people or a screen + webcam shot has no webcam box. A caller that adds an overlay later reads it so the overlay stays on the footage's corner.

## Fonts (`engine/assets/fonts`)

`ShortsSans-Card.ttf` (Hubot Sans wdth 75 / wght 900) and `ShortsSans-Caption.ttf` (wdth 100 / wght 800) are **static instances** of the Hubot Sans variable font. Static, because libass reads one default instance of a variable font and an ASS style cannot ask for a width/weight pair. **Renamed**, because Hubot Sans carries the OFL Reserved Font Name "Hubot" and a static instance is a Modified Version; the families are "Shorts Sans Card" and "Shorts Sans Caption". The copyright notice is untouched, `ShortsSans-OFL.txt` ships the licence, and `scripts/build_shorts_sans.py` rebuilds both files (fontTools, build-time only). `engine/tests/test_theme_night_plate.py` checks that the files are static, that no name field carries "Hubot", that the licence ships, and, when `THE_CLIPPER_HUBOT_VF` points at a copy of the variable font, that Pillow measures them like it at the same axes.

## Tests

`engine/tests/test_theme_loader.py` (loading, every refusal, listing, the colours in the filter graph), `engine/tests/test_theme_night_plate.py` (the example theme, fonts, a real libass render of the plate and pill, caption anchor and placer limit, `footage_top`, `footage_shots` through `render_clip`, `title_card` through the pipeline), `bridge/test_bridge_runner.py` (`title_card` and `caption_mask_words` validation and delivery) and `engine/tests/test_caption_masking.py` (masking rules, the real ASS captions, delivery through the pipeline).
