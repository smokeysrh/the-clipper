# Sound packs: bring your own sounds

Bleeps over swear words, sound effects and emoji pops are optional. The pipeline reads one **pack folder** you point it at
with `effects.packDir` in the config. Put sounds in it from any source you like: a sound library you have a licence for,
a generator service, your own recordings, or the example pack in this folder. **No pack at all is fine**: with
`effects.packDir` empty (or the folder missing or broken) every covered word becomes a silent cut, the writer is not
offered any sound effects, and nothing else changes. A bad pack never stops a job; the job notes why and runs without it.

## The folder

```
my-pack/
  pack.json
  bleep.wav
  rimshot.wav
  ...
```

`pack.json`:

```json
{
  "version": 1,
  "license": "who owns these sounds and what you may do with them",
  "effects": [
    {"name": "bleep",   "file": "bleep.wav",   "duration": 0.8, "use": "bleep",  "tone": "neutral", "lufs": null,
     "license": "CC0, from <where you got it>"},
    {"name": "rimshot", "file": "rimshot.wav", "duration": 0.5, "use": "effect", "tone": "funny",   "lufs": -17.5,
     "license": "licensed for video use, order no. 1234"}
  ]
}
```

| Field | Needed | Meaning |
|---|---|---|
| `name` | yes | Lowercase words joined by hyphens, unique in the pack. The writer picks sounds by this name. |
| `file` | yes | A plain file name in this folder (no folders, no `..`). WAV is the safe choice; anything FFmpeg can read works. |
| `duration` | yes | Seconds, above 0 and at most 30. |
| `use` | yes | `bleep` (plays over a covered word) or `effect` (plays at a moment the writer picks). At least one `bleep` is needed for the pack to load. |
| `tone` | no | A word or two that tells the writer when it fits (`funny`, `neutral`, `dramatic`). |
| `lufs` | no | The sound's integrated loudness, from -70 to 0. `null` means the job measures it with FFmpeg when it first uses the pack. Every sound is levelled against the clip's own loudness, so the pack does not have to be mastered. |
| `license` | by convention | One line saying where the sound came from and what you may do with it. The loader ignores it; this repository's tests require it for every sound that ships here, and you should keep it for yours. |

The job picks the cover mode per clip: `sound` (every covered word gets a bleep) or `silent` (every covered word is cut to
silence). Effects are rare and never on a covered word. The name `bleep` is what the writer is told to use by default for
covered words; any other `bleep` sound is for chaotic moments only.

## Making a pack from sounds you have

1. Put the files in a new folder and convert anything odd to WAV (FFmpeg ships with the engine):
   `ffmpeg -i source.mp3 -ac 2 -ar 44100 bleep.wav`
2. Write `pack.json` as above, one entry per file. Use short sounds (a bleep under a second, effects under 2 seconds).
3. Set `effects.packDir` in the config to the folder (an absolute path).
4. Check it loads: `python3 clip_fx.py my-pack`, run from the `shorts/` folder, prints the sounds, or one plain
   sentence about what is wrong.

Do not put sounds in this repository's `packs/` folder unless you made them or they are CC0, and write the source on the
`license` line. Sounds you buy or generate under a personal licence belong in your own folder outside the repository.

## The example pack

`packs/example/` holds four small sounds (`bleep`, `ding`, `whoosh`, `pop`) synthesised from plain maths by
`packs/make_example_pack.py`, under this repository's MIT licence. They exist so a first run can show the whole effects
path working; swap them for something you like. Rebuild them with `python3 packs/make_example_pack.py`.
