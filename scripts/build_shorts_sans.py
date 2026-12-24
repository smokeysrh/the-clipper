"""Cut the two static Shorts Sans faces from the Hubot Sans variable font (OFL 1.1).

Why static instances: libass reads one default instance of a variable font, so a width/weight
pair like wdth 100 / wght 800 cannot be requested through an ASS style. Static files are also what
The Clipper's other bundled faces are, and what Pillow measures for the hook card.

Why renamed: Hubot Sans carries the OFL Reserved Font Name "Hubot", and a static instance is a
Modified Version. Modified Versions may not use that name, so the faces are called "Shorts Sans".
The copyright notice (name ID 0) is kept untouched; the licence text ships as ShortsSans-OFL.txt.

Run from any folder (fontTools is a build-time tool only, nothing ships it):

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        PYTHONPATH=<a fontTools 4.x folder> /usr/bin/python3 -B build_shorts_sans.py <HubotSans-VF.ttf> <engine/assets/fonts>

The output is deterministic apart from the head.modified timestamp (pinned below).
"""

from __future__ import annotations

import sys
from pathlib import Path

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

# (file, family, weight class, width class, axis location)
FACES = (
    ("ShortsSans-Card.ttf", "Shorts Sans Card", 900, 3, {"wght": 900, "wdth": 75}),
    ("ShortsSans-Caption.ttf", "Shorts Sans Caption", 800, 5, {"wght": 800, "wdth": 100}),
)
PINNED_MODIFIED = 3_800_000_000  # seconds since 1904, fixed so a rebuild is byte-identical
NAME_IDS_TO_DROP = (16, 17, 21, 22, 25)  # typographic names and variations prefix point at the old family


def build(source: Path, out_dir: Path) -> None:
    for file_name, family, weight, width, location in FACES:
        font = TTFont(str(source))
        axes = {axis.axisTag: (axis.minValue, axis.maxValue) for axis in font["fvar"].axes}
        for tag, value in location.items():
            low, high = axes[tag]
            if not low <= value <= high:
                raise SystemExit(f"{tag}={value} is outside the font's range {low}-{high}")
        static = instantiateVariableFont(font, location, inplace=False)
        names = static["name"]
        names.names = [n for n in names.names if n.nameID not in NAME_IDS_TO_DROP]
        for platform, enc, lang in ((3, 1, 0x409), (1, 0, 0)):
            names.setName(family, 1, platform, enc, lang)
            names.setName("Regular", 2, platform, enc, lang)
            names.setName(f"{family};static", 3, platform, enc, lang)
            names.setName(family, 4, platform, enc, lang)
            names.setName(family.replace(" ", ""), 6, platform, enc, lang)
        os2 = static["OS/2"]
        os2.usWeightClass, os2.usWidthClass = weight, width
        os2.fsSelection = (os2.fsSelection & ~0b1100001) | 0b1000000  # REGULAR only: not bold, not italic
        static["head"].macStyle = 0
        static["head"].modified = PINNED_MODIFIED
        for table in ("STAT", "avar", "fvar", "gvar", "HVAR", "MVAR"):
            if table in static:
                del static[table]
        static.save(str(out_dir / file_name))
        print(f"wrote {out_dir / file_name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    build(Path(sys.argv[1]), Path(sys.argv[2]))
