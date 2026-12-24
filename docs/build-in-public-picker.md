# Build-in-public clip picker

An opt-in content preset for the clip planner. With `content_preset: "build-in-public"` the one planner call judges the
footage as a live-building stream (laughter, excitement, a breakthrough, an honest fail then the fix, earned
motivation, banter only when it is funny or shocking) instead of as a podcast, reads measured audio peaks and sampled
frames next to the words, and cuts every clip around its punchline or payoff. No preset keeps the upstream prompt and
behavior exactly as they were.

The desktop app is unchanged. The preset travels through the bridge job (`bridge/bridge_runner.py`), which refuses an
unknown preset (`Invalid content preset`) before the engine loads. The preset is ignored for 16:9 longform and for
visual-only planning (no transcript to find a payoff in).

## Bridge job fields (all optional, no contract bump)

| Field | Values | Effect |
|---|---|---|
| `content_preset` | `"build-in-public"` | the rubric, the audio-peak and frame evidence, the payoff rules below |
| `max_pause_ms` | integer 300 to 5000 | tight pacing cuts a pause in speech longer than this (see Pacing) |
| `max_finished_seconds` | integer 20 to 90, never with `duration_ranges` | the planner aims for a finished clip this long or less (see Finished length) |

The result's clip metadata gains a `picker` record (`metrics.clip_layouts[].picker` in the bridge output): `kind`,
`opening`, `payoff_text`, `payoff_ms` (the payoff time **on the rendered clip's own timeline**, after dead-air cuts and
speed), `payoff_source_ms`, `resolves_source_ms`, `laugh_end_source_ms` (set when the joke ending rule ran the clip
on to a bigger laugh, see Boundaries). The record also says how the file's time comes from the source's, so a caller can put
source-time word timings on the file's own clock: `window_start_source_ms` (where the rendered window starts in the
source, padding included), `keeps_ms` (the kept intervals of that window, ms from its start; everything else was cut)
and `speed`. A source instant maps to the file's time by summing the kept lengths before it (a cut instant maps to the
next kept moment), then dividing by `speed`; the workspace's `short_clock` does exactly that for the copy prompt. The
record is `null` without a preset.

## One planner call, more evidence

Still one call to the planner model. What changes is what is in it:

- **Audio peaks** (`services/audio_peaks.py`): ffmpeg band-limits the audio to the voice range (250 to 3800 Hz, so
  explosions and music mostly drop out), numpy measures the level every 100 ms, and a stretch counts as a peak when it
  stays at least 7 dB above the median of the surrounding minute, above a -48 dB floor, for at least 0.5 s (a clap or
  bump is shorter). The strongest 1.5 peaks per minute (at least 12) are kept. Deterministic, local, no model. They
  appear in the transcript the planner reads as events, in time order, e.g.
  `[41.2 - 43.0] (loud moment, strong, +12 dB over the room: likely laughter, cheering or shouting)`. A peak says
  "loud and sustained", not "laughter": the prompt tells the planner to confirm it from the words and the frames.
- **Frames** (`services/planner_frames.py`): an even grid over the recording (6 to 12 frames) plus two frames around
  each of the strongest 8 peaks (1.5 s before, and mid-peak), at most 27, at least 2 s apart. They travel as
  3x3 labelled contact sheets (each label is the second of that frame), because the CLI backend reads one image file per
  tool step and a sheet is one step for nine frames.
- **Never fails the job.** Peaks and frames are optional evidence. `detect_audio_peaks` and
  `sample_planner_frames` each catch `Exception` around their whole body (the ffmpeg run, the numpy analysis, the frame
  folder, the grabs, the contact sheets), and the pipeline wraps both calls once more (`_optional_signal`), so a
  directory collision, a numpy or ffmpeg error or odd audio gives the planner the words alone. The failure is visible:
  the empty result carries a `.note` (`audio peaks unavailable (ValueError); planned from the words alone`), the job's
  progress step shows it, it is written to `plan.json` as `planning_signals.notes`, and the log has a warning. A
  cancelled job is not swallowed (`CancelledError` is not an `Exception`). The prompt only claims audio events or frames
  when it actually has them.

## Boundaries: what the code makes true, not just what the prompt asks

The planner returns `payoff` (the exact words of the punchline line), `payoff_time` and `resolves_at` per clip.
`fit_payoff_window` (in `intelligence_planner.py`) then cuts the clip, before any length rule:

1. **The quoted line is evidence for the time.** Models read `payoff_time` off the end of the window instead of off the
   line. `locate_payoff_text` finds the quoted words in the transcript (case, punctuation and apostrophes ignored, at
   least 2 words and 60 % of them back to back, nearest the claimed time). When the line ends earlier than the claimed
   time with at least 3 other words spoken in between, the line's end wins, and the clip ends after the line, not after
   what was said next. Fewer words in between (a laugh landing) keep the planner's time.
2. **End within about a second.** The end is the payoff (or `resolves_at`, a beat still resolving: the second kill, a
   test run finishing, within 15 s after the payoff; not for joke clips, see rule 5) plus 0.7 s, never more than 1 s, never inside a word, and never
   within 210 ms of the next word (the renderer pads audio 150 ms). A clip that ended before the payoff finished is
   extended to it.
3. **Length by the in-point, never the end.** A clip under 15 s moves its in-point earlier (to a transcript line start),
   so a stranger gets more setup; the end is never rolled on past the payoff to reach the length. Over 90 s loses its
   start. If the minimum cannot be reached inside the planned range the payoff fit is given up and the planner's own
   edges stand.
4. The sentence-end snap does not apply to a clip that has a payoff (it would roll the end on to the next sentence).
5. **Ending rule: the first joke that lands, unless a bigger laugh follows
   within 5 s.** For a joke clip (`kind` `laughter` or `banter`) the clip ends at the first joke, the planner's payoff
   time. If a measured laugh that is bigger (strictly more dB over its surroundings) than the first joke's own
   reaction starts within 5 s after the payoff, the clip runs on to the end of that laugh instead, then ends within
   about a second of it (same tail, same next-word guard). `bigger_laugh_after_payoff` is pure and deterministic:
   the joke's own reaction is the first peak still going at the payoff that starts within 2 s of it (none when the
   joke drew no measured laugh, and then any laugh in the window counts); a bigger laugh is a LATER peak (it starts
   after the payoff and after that reaction began) within 5 s of the payoff and louder than it; the strongest wins,
   the earliest on a tie. The punchline time stays the first joke's (the copy call's hook) and `laugh_end_source_ms`
   reports the laugh. The planner's `resolves_at` is ignored for joke clips (rule 2's resolving beat applies to the
   other kinds only), so it never pushes the end past the first joke or that laugh. Other kinds (excitement,
   breakthrough, fail-then-fix, motivation) and clips without peaks are
   unchanged. A chosen range that ends inside the laugh falls back to ending at the first joke. Not built, by
   choice: option 2 (end at the last measured laughter peak) and option 1 (always the first joke).

The prompt asks for the same things (end on the first line that lands, quote the exact words), and says that a bigger
follow-up punchline is its own clip, never two stitched into one, with the one exception above that code applies. The
code does not decide what is the first line that lands: that is the planner's judgement, checked against the wording.

## Pacing

`pacing: "tight"` cuts pauses in speech longer than a per-layout limit and keeps 260 ms of each cut pause:

| Layout | Limit |
|---|---|
| talking head, two-shot | 700 ms |
| screen + webcam (also an unknown layout) | 2000 ms |
| screen only | never cut (with `max_pause_ms`: pauses between words only, see below) |

On a screen recording the usual layout is screen + webcam, so a 2 s pause stayed in. `max_pause_ms` lowers a layout's
limit to at most that value (it never loosens one). With it, a pause between two spoken words on a screen-only shot is
cut too (the speaker is talking, so it is dead air); a screen-only shot's lead-in and tail are still never cut. The
bridge job sends 400 for a Short. The audio peaks are protected ranges: laughter inside a pause is kept, not cut
as dead air.

**With `max_pause_ms`, pauses are measured from the audio.** Whisper stretches a word's timing over the
pause next to it (a test stream: "my last [1.3 s] six" came back as six[9.66-11.14]), so a thinking pause in the middle of a
sentence showed no gap between word timings and stayed in. The renderer measures the pieces of the clip's window that
play (a jump cut's skip is not decoded), each extracted on the render's own audio clock (`-accurate_seek`, `-ss`/`-t`
on the input, `aresample=…:async=1:first_pts=0`, so late audio and dropped packets stay silence in the right place).
`services/speech_activity.py` runs `whisper_worker.py --speech-only` in the local Whisper environment: Silero VAD's
speech, and sound, where the voice band's level (true dBFS) is 10 dB over the room's floor. The floor is the quietest
200 ms of the audio, never below -60 dBFS (a noise gate's digital silence must not make the room's hum read as sound).
Pacing then cuts each measured silence between the first and the last word that is longer than the limit, down to
260 ms. Speech is Silero's speech, the sound joined to it (Silero is late for soft starts) and the sound inside the
timing of a word Silero did not hear. Such a word with no sound in it either is a pause Whisper stretched a word over
only when its timing is longer than 500 ms; a shorter one, or any unheard word when no sound was measured at all, is
kept whole, so a missed measurement never deletes a word. Fillers, lead-in and tail still go by the words; a filler that
is cut is taken out of the measured speech first, so it and the pause beside it go as one cut. A caption on a word
whose stretched timing lost an end to a cut runs for the part of the word that is left. Without a local Whisper
environment, or when the measurement fails or takes over 60 s (both children are stopped, and so are they when the job
is cancelled), pacing uses the word timings: `Measured speech skipped (<error>: <exit code and stderr tail>)` in the
log. Longform, a render without audio and a transcript without word timings are not measured.

**Pauses are measured between spans of speech, not between words.** Words that overlap or nest (a sustained
word under two short ones, as Whisper and diarization can return) are merged into one speech span before any pause is
measured, so a "gap" between two words that lies inside a third word is never cut. Lead-in and tail silence are
measured from the first span's start and the last span's end, and the words are ordered by start first.

## Finished length

Short-form clips often have to run 30 seconds or less. `max_finished_seconds` caps the finished clip: the
length after pacing has cut the dead air, which only the caller can measure (a caller reads the rendered file
and drops a longer one). The planner aims for it (`services/clip_length.py`):

- The planned maximum (the runtime, `window - skips`) becomes the cap, plus `PACED_RUNTIME_ALLOWANCE_SECONDS` (5 s)
  with the build-in-public preset, whose prompt says pacing comes after it: in simulated windows,
  pacing cut 23 to 34 % of the runtime. Never above the job's maximum nor below its minimum (15 s); the minimum is
  unchanged. The upstream prompt, which says nothing about pacing, is held to the cap itself.
- The preset's LENGTH rule says every finished clip runs the cap or less, a win, a fix or a story too; it aims for at
  least `min + PACED_RUNTIME_ALLOWANCE_SECONDS` (20 s; never past the cap) and at most the cap, up to the planned
  maximum only when the clip has pauses to lose. Without a cap the aim stays `min + 2`: a capped plan aimed at 17 s
  would finish at about 11-13 s after pacing, under the 15 s floor. A moment that needs longer keeps its setup and its
  payoff and skips its weakest stretch (JUMP CUTS); the skip rule's "never skip just to make a clip shorter" gives way
  to "or when the moment would otherwise run past the cap".
- A clip over the maximum loses its start, never its payoff. Tight caps make this common, and two things keep the
  payoff's end:
  - `fit_payoff_window` starts it on the first word at or after the latest start the maximum allows, when the clip
    keeps its minimum from that word; otherwise (a wordless stretch, such as a silent screen demo, after the latest
    start) at the latest start itself, so the clip is not lost.
  - The parser's start snap (`find_sentence_start_boundary`) matches a word whose end equals the time it is given.
    Whisper's words usually touch, so a start on a word's first millisecond snaps back to the word before, which put
    the clip over its maximum and had its end cut into the payoff. After the snap, a payoff-fit clip that runs past its
    maximum keeps the fit's start.
- The cap leaves `duration_ranges` out of the parser's re-resolve, so a range's maximum cannot come back, and a
  longform (16:9) edit ignores it. A cap at or over the job's maximum changes nothing (the prompt is byte-identical).

## Tests and controls

- `engine/tests/test_picker.py`: peaks (pure and through real FFmpeg), frames and contact sheets, the preset prompt path
  and that no preset leaves the upstream prompt untouched, payoff boundary rules, the quoted-line evidence, dead-air
  pacing, the render's payoff time on the output timeline, the plumbing and the bridge contract. Offline.
- `engine/tests/picker_controls.py`: negative controls. It removes each guard in a throwaway copy and shows that a
  covering test fails for the expected reason. Exit 0 only when every control is caught.
- `engine/tests/test_speech_pacing.py` and `engine/tests/speech_pacing_controls.py`: measured-speech
  pacing, the measurement and its fallbacks, the worker's `--speech-only`, and their negative controls.
- `engine/tests/test_clip_length.py` and `engine/tests/clip_length_controls.py`: the finished-length cap
  through the planner, the prompt, the pipeline and the bridge, and their negative controls.

Run both from `engine/` with the engine venv's python (see the command in `picker_controls.py`'s header).
