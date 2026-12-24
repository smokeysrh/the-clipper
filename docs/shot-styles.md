# Shot styles for screen + webcam footage

Build-in-public footage is a screen with a webcam overlay. With `shot_styles: true` each screen + webcam shot is composed in the way that fits its moment instead of the classic screen-over-webcam stack. Upstream behaviour is unchanged unless a job asks.

## Bridge job option (contract version stays 2; optional)

| Field | Meaning |
|---|---|
| `shot_styles` (boolean, default `false`) | Compose each screen + webcam shot as CUT (camera or screen), STACK or INSET, chosen from labels the planner call returns. Talking-head, two-shot and letterbox shots keep their framing. Only 9:16 output; a 16:9 longform edit ignores it. |

## The chooser (`clip_engine/services/shot_styles.py`)

The planner (the call that already picks the clips) also returns `focus` for every clip: consecutive beats `{start_time, end_time, on}` with `on` one of `face`, `screen`, `both`, from the transcript and its audio events (laughter, speaker turns). Asked only when `shot_styles` is on; same single call, a longer answer. **No new model calls**: layout vision is untouched, and the render step makes none.

`parse_focus_beats` cleans the answer (malformed entries dropped, ranges clipped to the clip, overlaps cut, gaps filled with `both`, beats under 1.5 s absorbed by a neighbour, equal neighbours joined). A screen + webcam shot is split where the label changes (never leaving a piece under 1.5 s) and each piece is styled:

| Label | Style |
|---|---|
| `face` | CUT, camera |
| `screen`, a face visible in the webcam panel | INSET (a small face still helps) |
| `screen`, nobody visible | CUT, screen |
| `both`, missing, unrecognised, or no beats at all | STACK (the default) |

## Geometry (`layout_renderer.style_layout`, px of a 1080x1920 frame, scaled with the output height)

- Panels, faces and insets live between y 300 and y 1330 (`STYLE_TOP_Y`, `FACE_SAFE_BOTTOM_Y`). The apps' own UI covers the frame below it. A hook card may cover the top of the screen panel.
- **CUT:** one 1080x680 band at y 640-1320. The camera fills it (face crop from `cam_crop`) or the punched-in screen does (`screen_crop`).
- **STACK:** screen over camera from y 300 to 1330, a 6 px Night seam, the seam by emphasis: screen 600/430, both 540/490, face 480/550 (screen/camera px). A small webcam keeps at least 30% and letterboxes (`panel_fit`) rather than blowing up past `MAX_UPSCALE`.
- **INSET:** the screen fills 300-1330; a square camera hugs the bottom-left corner (400 px when the screen matters, 620 px otherwise), rounded (radius 28) inside a 6 px Spark border. The rounding is two masks made once and looped, so it costs no per-frame work. A webcam too small for the inset shrinks the inset instead.
- Every styled shot sits on the engine's blurred, darkened fill of the frame. Captions are at y 1380 for all four styles.
- A directed shot is not drawn in this band: it fills the vertical frame (the camera fills it on a face beat, the camera above a screen that runs to the bottom on a screen beat). See `shot-direction.md`, "Filling the vertical frame".

## The zoom floor

`screen_crop` used to refuse a crop narrower than 60% of the screen height, which on a wide panel kept the zoom near x1 (16-18 px text). It now refuses one narrower than `MIN_SCREEN_SOURCE_W` = 620 source px (scaled with the source width, so 4K does not zoom twice as hard): x1.74 on a 1080 frame, 17.5 px text becomes about 30 px. The tall classic stack panel moves from x1.88 to x1.74 with it.

Shot styles also pass `readable=True`: the crop is capped at 670 source px (x1.61, 28 px text), punches in on the middle of the screen when the vision call gave no `screen_focus`, and when the focus box is wider than that slice the slice starts at the box's left edge, where lines of text begin.

## What a caller can read (`RenderResult.footage_shots`)

Per shot, on the rendered clip's own timeline: `start_ms`, `end_ms`, `layout`, `footage_top` (as before) plus `footage_bottom`, `shot_style` (or `null`), `panels` (each picture's `[x, y, w, h]`), `inset` (`[x, y, w, h]` with its border, or `null`) and `faces` (`[x0, y0, x1, y1]` mid-shot). The watermark card reads these to keep clear of the card, captions, faces and the inset. `metrics.clip_layouts[].shots` also carries `emphasis` and `shot_style` for styled shots.

## Known limits

- The face-vs-screen label is the planner's reading of the transcript and audio events, per clip. It cannot see a smile. An unlabeled or wrongly labelled moment costs a STACK or a missed cut, never a wrong crop.
- The INSET covers the lower-left of the screen panel; CUT screen is the answer when nobody is in the camera panel. Whether INSET hides something that matters depends on `screen_focus`.
- Screen text size is measured against 17.5 px source text (dashboard rows); real phone legibility is not measured on a device.
- A screen shot without a webcam box (the person stepped away) stays a letterbox, as before.
- A planner beat shorter than 1.5 s is merged into its neighbour even when its label is unknown or missing: this is the intended anti-flicker rule, so a sub-1.5 s unclear gap takes the neighbouring label instead of forcing a STACK.
- The 620 px zoom floor (and the 670 px readable cap) scale with the source width and are set against a 1080p stream, which is what the example streams record; 4K sources are out of scope (their 17.5 px UI text is not enlarged to the 28 px target).
- A bad focus beat (non-finite, huge, out-of-range or wrong-type time) is dropped and never rejects the clip plan; the shot falls back to STACK. Every styled crop goes through one clamp (`clamp_crop`) that keeps it inside the source, so 320x180 and 321x181 sources render.

## Tests

`engine/tests/test_shot_styles.py` (zoom floor and text size, chooser mapping including unclear meaning STACK, beat cleaning and shot splitting, the face safe zone for every style and emphasis on two output sizes with a negative control, captions at 1380, the footage record, real FFmpeg renders of every style with pixel checks on the engine FFmpeg and the system one, the planner schema, prompt and parse, no model call at render time, one planner call with or without the option, pipeline plumbing) and `bridge/test_bridge_runner.py` (option validation and delivery).
