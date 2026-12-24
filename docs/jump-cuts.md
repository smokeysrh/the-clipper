# Jump cuts inside one Short, and re-cuts

A Short used to be one unbroken stretch of the stream. It can now be several: the flat middle between a setup and its payoff is cut out and the important parts play joined together. Upstream behaviour is unchanged unless a job asks (build-in-public preset, or the `recut` field). Contract version stays 2.

Code: `clip_engine/services/jump_cuts.py` (pure part, no model call), `intelligence_planner.py` (the `skip` field), `ai_clipping_pipeline.py` (`RecutSpec`, the re-cut path), `bridge/bridge_runner.py` (`validate_recut`). Tests: `engine/tests/test_jump_cuts.py`, `test_shorts_jump_cuts.py`, `test_layout_vision_limit.py`.

## 1. Planned jump cuts (build-in-public preset only)

The one planner call may return `skip: [{start_time, end_time}]` per clip. Rules, all enforced in code, never trusted from the model:

| Rule | Value |
|---|---|
| Skips per Short | at most `MAX_SKIPS` (3) |
| One skip | at least `MIN_SKIP_MS` (3 s); shorter pauses are tight pacing's job |
| A piece that stays (before, between, after) | at least `MIN_PIECE_MS` (2.5 s) |
| Window the pieces and skips reach across | at most `MAX_WINDOW_MS` (15 min) |
| Never | over the payoff, the resolving beat or the measured laugh end |

Length rules (`min_duration`, `max_duration`) count the runtime, `window - skips` (`runtime_ms`), so a window may be longer than 90 s by what it skips. Cut points sit on whole words (`cut_out`, `cut_in`: `CUT_LEAD_MS` before the first word, `CUT_TAIL_MS` after the last, never into the neighbouring word), then move into the pause beside the word by the audio's level curve (`refine_*`: 10 ms hops, speech onset = `ONSET_RISE_DB` over the local floor after `QUIET_RUN_MS` of quiet). A skip the checks cannot keep is dropped; a clip whose runtime falls outside the length rules after that is filtered.

The picker record in `metrics.clip_layouts[].picker` gains `skip_source_ms` (the kept skips, source ms, in order). The pipeline's `keeps_ms`/`speed`/`window_start_source_ms` already say how the file's time comes from the source's; skips are part of that map.

## 2. Re-cut: one Short from pieces a person chose

Bridge job field `recut` (optional): `{pieces_ms: [[start, end], ...], payoff_ms?, summary?, focus?, end_ceiling_ms?}`, source milliseconds, one to six pieces (`MAX_RECUT_PIECES`), each at least `MIN_RECUT_PIECE_MS` (1 s), in the order they play, reaching across at most 15 minutes. With `recut` the engine makes **no planner call**: `plan_recut` turns the gaps between pieces into skips (cut out of the nearest words, a gap under `MIN_SKIP_MS` is not a jump), the transcript supplies word boundaries, and the same render, captions and layout steps as any Short run. The caller sets `max_clips` to 1. `payoff_ms` defaults to the last spoken word's end. Anything the engine refuses raises `RecutError`, which the bridge reports as `The chosen pieces can't make a Short` (the job log has the exact reason).

### Cut points follow the person's times

Whisper stretches a word across a pause, so the word-based cut can land a second or more into the silence. For a re-cut the plan keeps the times the person gave (`RecutPlan.anchors`); `refine_plan` moves each cut to the speech edge nearest to the given time within `RECUT_RADIUS_MS` (600 ms) and falls back to the word-based point when the audio has no edge there. A piece never ends inside the next word (`_not_into_next_word`, needs `words=` passed; the pipeline passes them), so the captions do not flash a word the audio barely has. The render plays every clip 150 ms past its end (`Settings.audio_padding_ms`), which can reach into the next word, so the burned captions and the SRT file leave out any word that starts at or after the clip's own end (`clip_editor.remap_segments`).

### End ceiling

`recut.end_ceiling_ms` (optional, source ms, a non-negative int) is the latest source time the Short may reach. The words said right after the last piece (a spoken cue such as "clip that") must never be in it, and the steps that can push a piece's end later each stop there: `plan_recut` refuses a last piece that ends past it (`RecutError`) and stops `cut_out`'s tail at it; `refine_plan` never moves the end past it (`RecutPlan.end_ceiling_ms`); the render (`RenderRequest.end_ceiling_ms`) ends its padded window there, or earlier at the start of a word said between the clip's end and the ceiling (`jump_cuts.next_word_start`: the padding never plays into a word the plan stopped before), so the sound, the picture, pacing's keeps and the picker record's `keeps_ms` end by it. Before captions and pacing see the transcript it keeps only the words whose midpoint is before the ceiling, ends each kept word and segment by it, and drops a segment without word timings that ends after it (`jump_cuts.said_before`). Without the field the engine behaves exactly as before. Tests: `engine/tests/test_end_ceiling.py`.

## 3. Layout vision limit

`layout_analyzer.LAYOUT_VISION_MAX_TOKENS = 32_000` (was a literal 4000 in the vision payload). The vision answer is one small JSON object, but at `max` reasoning effort the Claude CLI counts its thinking against the output limit, and 4000 ran out on real stream clips: the answer was refused, the shot fell back to the heuristic layout (screen only, no webcam, no pause cuts) and the same clip rendered differently from one run to the next. The limit is a ceiling, not a spend. Test: `engine/tests/test_layout_vision_limit.py`.
