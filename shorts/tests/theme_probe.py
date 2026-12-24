"""Counts the pixels of a PNG that are exactly each given colour (opaque). Runs in the engine venv, where Pillow is.

usage: theme_probe.py <png> <#rrggbb> [<#rrggbb> ...]    prints a JSON list of counts
"""

import json
import sys

from PIL import Image

sys.dont_write_bytecode = True


def main() -> int:
    image = Image.open(sys.argv[1]).convert("RGBA")
    wanted = [tuple(int(colour[index:index + 2], 16) for index in (1, 3, 5)) + (255,) for colour in sys.argv[2:]]
    counts = [0] * len(wanted)
    for pixel in image.getdata():
        for position, colour in enumerate(wanted):
            if pixel == colour:
                counts[position] += 1
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
