"""Probe for test_shot_styles.py: ask the engine's real `shot_footage` (engine venv) what a STACK, an INSET and a
CUT camera shot report, so the watermark rule's reading of `panels` is checked against the fork and not only a fixture.

stdin: {"engine": <engine dir>}. stdout: {style: footage_shots record fields} for each style.
"""

import json
import sys

request = json.load(sys.stdin)
sys.path.insert(0, request["engine"])

from clip_engine.services.layout_analyzer import Box, LayoutType, ShotLayout, ShotStyle  # noqa: E402
from clip_engine.services.layout_renderer import shot_footage  # noqa: E402

SRC_W, SRC_H, OUT_W, OUT_H = 1920, 1080, 1080, 1920
out = {}
for style in (ShotStyle.STACK, ShotStyle.INSET, ShotStyle.CUT_CAMERA):
    shot = ShotLayout(0, 5000, LayoutType.SCREEN_CAM, source="vision", screen_box=Box(0, 0, 1, 1), screen_focus=Box(0.02, 0.27, 0.58, 0.7),
                      cam_box=Box(0.7375, 0.0222, 0.25, 0.25), cam_face=Box(0.8, 0.05, 0.1, 0.15), emphasis="both", shot_style=style)
    out[style] = shot_footage(shot, SRC_W, SRC_H, OUT_W, OUT_H)
print(json.dumps(out))
