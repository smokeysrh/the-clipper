# Shot direction

With shot styles alone the picture sticks to one screen, never cuts to the speaker's face or zooms onto what is being talked
about, and the hook card covers the top of the footage for much of the clip. Shot styles
picked one composition per moment and held it. Shot direction makes the picture follow the words.

Off by default, like every option of this fork: a job with no `director` and no `card_safe_seconds` renders exactly as
before. Contract version stays 2; both fields are optional.

## Job fields

| Field | Type | Meaning |
|---|---|---|
| `director` | bool | Edit each Short's picture to its words (needs `shot_styles` and the layout vision route). |
| `card_safe_seconds` | number, 0 to 30 | Compose the first N seconds of the finished Short below the hook card's rows. 0 = off. The caller draws the card, so it asks for the span its card can reach. |

`RenderResult.direction` (`{source, beats}`) records what the picture was edited to; `footage_shots` reports each shot's
real geometry, which the pipeline's watermark rule already follows.

## What it does

1. **The director call** (`director.py`), one per clip with a webcam box (a clip with no screen + webcam shot makes no
   call and reports no `direction`: nothing in it would be edited), on the layout-vision route (same model
   and effort as every other
   call: `claude-opus-5-5`, `max`). It sees an even grid of 4 to 10 frames (1280 px, so a number can be read), the words
   with their times, the laugh/applause events and where the planned jump cuts land, and answers beats
   `{start, end, on: face|screen|both, look_at: {what, frame, box}}` on the clock of the clip with its jump cuts taken
   out (`KeptClock`). The editing brief (`shot_direction.EDITING_BRIEF`) is the same text the planner's focus prompt
   restates, so a planner-only run edits the same way.
2. **Rhythm is enforced in code** (`shot_direction.enforce_rhythm`), whatever the model says: no framing is held longer
   than `MAX_HOLD_MS` (6 s), a later part of a long hold is re-framed (calm push, tight punch-in, pull-out in turn), and
   a jump cut is always a change of framing, so it reads as an edit.
3. **Fallbacks never cost the clip.** Director answer, else the planner's focus labels, else a words-only edit
   (`heuristic_directions`: "look / this / here / it says" go to the screen, opinions, "you", laughter and the closing
   phrase to the face). A flat answer ("both", the answer for "I cannot tell", over half the clip) counts as unusable;
   one view throughout is an edit (a monologue to camera is all face; the rhythm re-frames it), not a flat answer
   (throwing it away for the words-only edit, which cut a face Short to the desktop). The render
   ladder has one more rung than before: as planned, then the same edit with its moves held still
   (`render_fallback: "no_moves"`, direction still reported), then the letterbox. A move FFmpeg refuses costs the move,
   not the cuts.
4. **Moves** (`layout_renderer`): FFmpeg only. The panel's crop is the union of its start, middle and end framing, scaled
   with `scale=eval=frame` by a smoothstep of frame time and cropped with a time-driven origin, on a 2x supersampled
   canvas so the pixel rounding does not shimmer. The scale always covers the canvas (the larger of the width and height
   ratios) and the canvas is centred on the crop, so a crop of another shape than the panel (a thin text line, a box at
   the screen's edge) never scales to less than the canvas, which FFmpeg refuses. A `look_at` box becomes a move onto
   that thing (ramp 0.9 s, then a little further), never past the engine's upscale cap (`MAX_UPSCALE`), and never onto the
   webcam (`_clear_of`). With no target the shot pushes in 7% over its length. The clock runs across the pieces tight
   pacing cuts a shot into, so a move does not restart.
5. **The card does not hide the footage** (`shot_styles.apply_card_safe`). Styled shots that start before the boundary
   are composed below the card's rows (`CARD_CLEAR_Y`, 640). The boundary is `card_safe_seconds` of the finished clip,
   mapped back through pacing with `TimeMap.to_window`; a shot that runs past it is split there when both halves are
   long enough. A shot that starts less than 0.6 s before the boundary (`CARD_SLIVER_MS`) and runs on past it starts at
   the boundary instead: its first moments go to the shot before it when that is the same footage (the cut lands as the
   card goes), else to a short piece below the card. No shot that starts before the boundary is composed as after the
   card (otherwise such a shot would fill the frame under a card still up, the speaker's eyes behind it). How a
   directed shot is composed under the card is in the next section; an undirected styled shot keeps
   the band: a CUT already sits there, a STACK becomes an inset in the lower band (`INSET_BAND_SIZE`).

## Filling the vertical frame

The first round composed directed shots in the 300-1330 band of shot styles: on a phone the face sat in a 16:9 strip a
third of the frame tall, the bottom third was blurred fill on nearly every frame, zoomed screen text was cut on both
sides with the face inset on top of it, and the watermark floated over empty fill. A directed shot
(`ShotLayout.fill_frame`, set with the direction; the `no_moves` rung keeps it) now uses the whole 1080x1920
(`layout_renderer._fill_style_layout`):

| Beat | After the card | While the card is up |
|---|---|---|
| face (CUT camera) | the camera fills the frame; the face's bottom edge above 1330 (`fill_cam_crop` tightens rather than drop it lower; a webcam box too short keeps the tallest picture down to 1560 or lower, `_fill_face`) | the same picture started lower (`_face_below_card`) so the card covers at most the top quarter of the face box (the forehead) in every key framing of its move (a push or punch-in anchored on the chin grows the face upward); a face no start clears with its move keeps the picture still, and one no start clears at all (big in the webcam) keeps the 640-1320 band below the card for the card's seconds, never the card over the eyes; the strip above is the blurred fill the card lies on |
| screen, a face in the webcam (STACK) | the camera on top (`FILL_FACE_TOP_H`: 620 for a screen beat, 820 for a both beat; a webcam too short for 820 within `MAX_UPSCALE` gets the tallest picture it can fill in 40 px steps, down to 620), a seam, the screen under it to the bottom of the frame | the screen from 640 with a 300 px camera inset in the first corner clear of the thing talked about (INSET; none when no corner is clear) |
| screen, nobody in the webcam (CUT screen) | the screen from the top | the screen from 640 |

The screen picture (`fill_screen`): with a thing to look at, the scale shows it whole with 4% margin each side
(`FILL_LINE_PAD`), never wider than 1200 source px (`FILL_WIDEST_SOURCE_W`, x0.9; a wider thing starts at its left edge
and its right end is cut) nor tighter than `MAX_UPSCALE`, and it lands as low as it may, its bottom at 1230
(`FILL_LINE_BOTTOM_Y`, above a two-line caption plate), so the screen below it reaches the bottom of the frame. Across,
the crop stays on the screen, widened to take in the whole thing (the vision call's screen box is rough and limits
nothing named: a thing whose middle lies past it, partly under the stream's own panels, is still the thing, and is
shown whole); up and down it may use the whole source (the stream's own bars and ticker), never the
webcam's rows: a crop first slides sideways off the webcam's columns if the thing stays whole. Where the screen still
runs out before the bottom (a line low on the screen under the webcam, a wide thing shown small), the camera picture
grows in 40 px steps up to 900 (`FILL_FACE_TOP_MAX_H`) while the thing stays above 1230; what is left is the blurred
fill, below the captions where the app's own UI lies. The move onto the thing comes in from 10% wider over 0.9 s
(`FILL_PULL_SCALE`) when the source has the rows, then drifts in, never so far that the thing is cut
(`FILL_DRIFT_SCALE`); later framings of the beat drift in or back out on it. Without a thing: the readable slice, the
calm moves of every hold.

The face that fills the frame is the stream's webcam overlay (about 620x345 px on a 1080p test stream) upscaled about
x5.6-5.9 (`FILL_FACE_MAX_UPSCALE` 6.2, its pushes included, anchored on the chin so a push never lowers the face; the
overlay's own border is trimmed off, `FILL_CAM_BORDER_TRIM`). Softer than the band's x2.2, chosen because a vertical
Short shows a face big. The vision call's webcam box is rough and a chin often sits low in a webcam, so the whole
height does not always fit the cap with the chin above 1330: the face beat then keeps the tallest picture that does,
down to no higher than y 1560 (`FILL_FACE_MIN_BOTTOM_Y`), and the blurred strip under it lies behind the captions and
the app's controls (`_fill_face`). Only a webcam too small even for that keeps the band. The
director's brief now asks for boxes that fit this frame: the line, phrase or item, not the whole message (a box under
about 350 of 1000 wide reads at full size).

`footage_shots` reports the real geometry: `footage_top` 0 after the card (the watermark then sits at its full-frame
spot, y 200, on the footage), panels screen first and camera second like a classic stack, `faces` where the face is.

## Limits worth knowing

- Which seconds the card covers is the caller's `hookSeconds`, known only after the render for a planned run. The caller
  passes the longest span it will draw, and must not draw the card past it: after the card the footage fills the frame,
  the speaker's face from the top. A caller might send 10 s for a planned run and cap a planned hook at 9.9 s, and send
  exactly the hook plus 0.1 s (frame rounding; the card has no fade) for a re-cut, which knows it.
- Check `render_fallback` on a result before judging a render: `letterbox` means the directed edit did not render at all
  and the file is the plain fallback.
- A `look_at` box is the model's reading of a frame; a wrong box is a wrong zoom. Boxes covering over 45% of the frame,
  under 3% on a side, or on the webcam are dropped and the shot pushes in calmly instead.
- The director call is one more call per clip. It is bounded (`DIRECTOR_MAX_TOKENS` is Claude Code's 128,000 ceiling, as
  the planner's: at max effort the CLI counts thinking against it, and 32,000 ran out on a 50 s Short; a ceiling, not a
  spend) and never retried: a failed call falls back, it does not loop. Measured on test-stream Shorts: a 15 s Short took
  4 to 8 minutes, so a long Short can take much longer than that.

## Tests

`engine/tests/test_shot_direction.py`: the clock, answer parsing, rhythm, the words-only edit, shot splitting, card-safe
composition for every style, moves (geometry and real FFmpeg renders measured on pixels, with the engine's own FFmpeg
and the system one), the director call with the model faked, the render service end to end, and the bridge fields
(`bridge/test_bridge_runner.py`). `engine/tests/test_fill_frame.py`: which shots fill the frame, the face
beat (fills the frame within the cap, face above 1330 through every framing of its move, below the card while it is
up through every framing of its move (with a sweep of face boxes) or the band when it cannot clear, a shorter picture for a short webcam box over a low chin, the band for a webcam too small), the screen beat (camera on top, the thing whole and above the captions through
every framing, a wide thing from its left edge, a thing past the screen box's edge whole, the screen to the bottom of the frame, the camera growing where it runs
out, a both beat on a short measured webcam box still filled, never the webcam twice, the inset clear of the thing under the card), two output sizes, and real renders.
