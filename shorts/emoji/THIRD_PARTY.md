# Third-party notices: Shorts emoji pop-ins

The 23 PNGs in this folder are **Twemoji** graphics, rasterised from the project's SVGs.

| | |
|---|---|
| Project | Twemoji, community-maintained fork `jdecked/twemoji` (successor of Twitter's `twitter/twemoji`) |
| Version | v17.0.3 (tag, 2026-06-01), commit `b6b55fef1e8636b540a6d016a4729ca8cdf2e60b` |
| Graphics licence | **CC BY 4.0** (`LICENSE-GRAPHICS` in this folder, copied from the commit above). The project's code is MIT; none of it is used here. |
| Credit | Twemoji graphics by Twitter, Inc and contributors (maintained by the jdecked/twemoji project), licensed under CC BY 4.0: https://github.com/jdecked/twemoji and https://creativecommons.org/licenses/by/4.0/ |
| Changes | Converted from SVG to 192 x 192 PNG. No other edit. |
| Where it ships | Rendered into the Shorts videos as pop-in overlays (`shorts/clip_fx.py`). |

**Attribution.** The project's own README ("Attribution Requirements") says it accepts a mention in a project README, an About section or a site footer, and does not ask for on-screen credit. This file is that mention. A credit anywhere else (a channel's About text, for example) is optional.

## Why Twemoji

Noto Emoji (the other open set) ships its repository under the SIL OFL, its README names Apache 2.0 for "most image resources", and the repository's own `LICENSE` file holds only the OFL text, so the image licence is not unambiguous from the files. Twemoji's graphics licence is one clear file.

## Rebuilding a PNG

```
curl -sf https://raw.githubusercontent.com/jdecked/twemoji/b6b55fef1e8636b540a6d016a4729ca8cdf2e60b/assets/svg/<codepoint>.svg -o <codepoint>.svg
ffmpeg -y -i <codepoint>.svg -vf scale=192:192 <codepoint>.png     # an ffmpeg built with librsvg (Ubuntu's is)
```

then add a line to `emoji.json` (`emoji`, `name`, `file`, `feel`). The copy call is offered whatever `emoji.json` lists.
