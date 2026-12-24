# Themes: the look of the hook card, the watermark and the captions

A theme is a folder with a `theme.json`. The `theme` setting in the config points at one; empty means the neutral
`themes/default`. Nothing here needs code: copy a folder, edit its `theme.json`, point the setting at it.

| Folder | What it is |
|---|---|
| `default/` | Neutral: white bars with near-black text, no logo, the engine's `pop` captions. Uses Anton (a condensed face, so titles of about 65 characters fit) from the engine's own fonts folder. |
| `night-plate/` | An example look: marigold bars with ink text, the Shorts Sans face (shipped here with its OFL licence), the engine's `night-plate` captions. No logo. |

## `theme.json`

```json
{
  "name": "my-brand",
  "description": "free text",
  "license": "free text: who may use the files in this folder",
  "colors": {"accent": "#FFFFFF", "ink": "#111111"},
  "font": "MyFont-Bold.ttf",
  "logo": "logo.png",
  "captionPreset": "pop"
}
```

| Key | Needed | Meaning |
|---|---|---|
| `colors.accent` | yes | The hook card's bars, as `#RRGGBB`. |
| `colors.ink` | yes | The text on the bars, the card's soft shadow and the watermark's halo, as `#RRGGBB`. Pick a colour that reads on the accent. |
| `font` | yes | A `.ttf` or `.otf` file name. It is looked for in the theme folder first, then in the engine's fonts folder. It needs a glyph for every character of a title: a title the face cannot draw is rejected before it is queued. |
| `logo` | no | A transparent PNG in the theme folder, drawn as the watermark (270 px wide, 75% opacity, a soft halo in the ink colour). Empty or missing means no watermark. Use a logo you own. |
| `captionPreset` | no | The engine's caption preset for the burned word captions (for example `pop`, `neon`, `night-plate`). Presets live in the engine, not here. |
| `name`, `description`, `license` | no | For people. Put the licence of any font or logo you add in `license`. |

An unknown key, a bad colour, a missing font or a `logo` that is not in the folder stops the job before any model call,
with a sentence saying which file and what to change. Check a theme by hand:

    echo '{"op": "theme", "themeDir": "themes/my-brand", "fontsDir": "<engine>/engine/assets/fonts"}' | <engine>/engine/.venv/bin/python brand_card.py

The geometry (where the card sits, how big it can be, where the watermark may go) is fixed, because the engine composes
the footage around it. A theme changes colours, the face and the logo.
