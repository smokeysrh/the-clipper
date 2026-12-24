"""Theme fixtures for the tests that need a visible watermark.

The shipped themes have no logo, so nothing is drawn as a watermark. A test that measures the mark (where it sits, that it
fades, that it is drawn at all) makes a throwaway theme: a copy of a shipped one plus a generated logo, and points the job
at it the way a config's `theme` setting does (clip_job.configure_theme).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from stream_fixtures import SHORTS, make_config, state

import clip_job

LOGO_SIZE = "1900x302"  # 270 px wide and 43 px high once the card renderer scales it: the shape the placement tests measure
LOGO_COLOR = "white"


def make_logo_theme(folder: Path, base: str = "night-plate", logo: bool = True) -> Path:
    """A copy of the shipped theme `base` in `folder/theme`, with a solid logo.png named in its theme.json."""
    source = SHORTS / "themes" / base
    theme = folder / "theme"
    shutil.copytree(source, theme)
    data = json.loads((theme / "theme.json").read_text(encoding="utf-8"))
    if logo:
        subprocess.run([str(clip_job.ENGINE_BIN / "ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                        f"color=c={LOGO_COLOR}:s={LOGO_SIZE}", "-frames:v", "1", str(theme / "logo.png")],
                       check=True, env=state.child_env(), capture_output=True)
        data["logo"] = "logo.png"
    (theme / "theme.json").write_text(json.dumps(data), encoding="utf-8")
    return theme


def use_theme(case: unittest.TestCase, cfg: dict) -> None:
    """Point the job at the config's theme for this test, and put the default back afterwards."""
    clip_job.configure_theme(cfg)

    def restore() -> None:
        clip_job.THEME_DIR = ""
        clip_job.THEME_CAPTION_PRESET = "pop"

    case.addCleanup(restore)


def themed_config(case: unittest.TestCase, folder: Path, base: str = "night-plate", **overrides) -> dict:
    """make_config with a logo theme (a copy of `base`) in force for the test."""
    theme = make_logo_theme(folder, base)
    cfg = make_config(folder, theme=str(theme), **overrides)[0]
    use_theme(case, cfg)
    return cfg
