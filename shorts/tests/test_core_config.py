"""The config contract: config.example.json loads as shipped, each required key is refused with a plain sentence when it
is missing or wrong, the paths come out absolute, and (once AGENTS.md carries its config reference) every key is explained
there. No network."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_fixtures import SHORTS, make_config, state

import copy_prompt
import recordings
import replay_cleanup

REQUIRED = ("maxShortsPerStream", "shortTargets", "slotTimes", "slotTimeZone", "retryDelaysMinutes", "ai")


class ConfigContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-config-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.example = json.loads((SHORTS / "config.example.json").read_text(encoding="utf-8"))

    def write(self, raw: dict) -> Path:
        path = self.tmp / "config.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_the_example_loads_as_shipped_with_every_path_absolute_and_nothing_of_ours_in_it(self) -> None:
        cfg = state.load_config(self.write(self.example))
        for key in ("dataDir", "mediaRoot", "hashtagLibraryPath", "hardWordsPath", "flaggedWordsPath"):
            self.assertTrue(Path(cfg[key]).is_absolute(), key)
        self.assertEqual(Path(cfg["dataDir"]).parent.name, state.APP_NAME)
        self.assertEqual((cfg["copy"]["engine"], cfg["queue"]["kind"], cfg["effects"]["enabled"], cfg["replayCleanup"]["enabled"]),
                         ("bare", "local", False, False))
        self.assertEqual(Path(cfg["queue"]["path"]), Path(cfg["dataDir"]) / state.QUEUE_FILE)
        self.assertNotRegex(json.dumps(self.example), r"/home/|~/\.|@|https?://")

    def test_each_required_key_missing_is_a_plain_sentence_naming_it(self) -> None:
        said = {"maxShortsPerStream": "maxShortsPerStream must be", "shortTargets": "shortTargets must be",
                "slotTimes": "slotTimes must be", "slotTimeZone": "slotTimeZone is missing", "retryDelaysMinutes": "retryDelaysMinutes must be",
                "ai": 'the "ai" block is missing'}
        for key in REQUIRED:
            with self.subTest(key=key):
                raw = {k: v for k, v in self.example.items() if k != key}
                with self.assertRaises(state.ConfigError) as caught:
                    state.load_config(self.write(raw))
                self.assertIn(said[key], str(caught.exception))
                self.assertNotIn("Traceback", str(caught.exception))

    def test_wrong_values_are_named_with_what_to_do(self) -> None:
        cases = {
            "maxShortsPerStream": (0, "maxShortsPerStream must be a whole number from 1 to 20"),
            "shortTargets": (["instagram"], "shortTargets must be a non-empty list drawn from youtube, tiktok"),
            "slotTimes": (["noon"], "slotTimes must be a non-empty list of HH:MM times"),
            "slotTimeZone": ("Mars/Olympus", "slotTimeZone is not a known time zone"),
            "retryDelaysMinutes": ([0], "retryDelaysMinutes must be a list of whole minutes"),
            "ai": ({"cli": "claude", "model": "", "effort": "high"}, "ai.model is missing"),
        }
        for key, (value, sentence) in cases.items():
            with self.subTest(key=key), self.assertRaises(state.ConfigError) as caught:
                state.load_config(self.write({**self.example, key: value}))
            self.assertIn(sentence, str(caught.exception))

    def test_an_unknown_key_is_refused_so_a_typo_never_passes_silently(self) -> None:
        with self.assertRaisesRegex(state.ConfigError, r"unknown key\(s\): slotTimez"):
            state.load_config(self.write({**self.example, "slotTimez": ["12:00"]}))
        with self.assertRaisesRegex(state.ConfigError, r"copy has unknown key\(s\): engin"):
            state.load_config(self.write({**self.example, "copy": {"engin": "bare"}}))
        with self.assertRaisesRegex(state.ConfigError, r"effects has unknown key\(s\): packdir"):
            state.load_config(self.write({**self.example, "effects": {**self.example["effects"], "packdir": "/srv/pack"}}))
        self.assertTrue(state.load_config(self.write(self.example))["effects"], "every shipped effects key is known")

    def test_the_copy_and_queue_blocks_are_checked(self) -> None:
        with self.assertRaisesRegex(state.ConfigError, r'copy.engine must be one of bare, command, not "persona"'):
            state.load_config(self.write({**self.example, "copy": {"engine": "persona"}}))
        with self.assertRaisesRegex(state.ConfigError, "copy.command is empty: name the writer program"):
            state.load_config(self.write({**self.example, "copy": {"engine": "command", "command": ""}}))
        with self.assertRaisesRegex(state.ConfigError, "queue.url is not an http"):
            state.load_config(self.write({**self.example, "queue": {"kind": "http", "url": "not a url"}}))
        with self.assertRaisesRegex(state.ConfigError, "copy.timeoutSeconds must be a positive whole number"):
            state.load_config(self.write({**self.example, "copy": {"timeoutSeconds": 0}}))

    def test_a_missing_file_says_to_copy_the_example(self) -> None:
        with self.assertRaisesRegex(state.ConfigError, r"copy config.example.json to config.json"):
            state.load_config(self.tmp / "absent.json")

    def test_tokens_and_home_expand_in_paths_and_a_relative_path_is_refused(self) -> None:
        cfg = state.load_config(self.write({**self.example, "dataDir": "${SHORTS_HOME}/d", "mediaRoot": "~/clips-here"}))
        self.assertEqual(cfg["dataDir"], str(state.HOME_DIR / "d"))
        self.assertEqual(cfg["mediaRoot"], str(Path("~/clips-here").expanduser()))
        with self.assertRaisesRegex(state.ConfigError, "dataDir must be an absolute path"):
            state.load_config(self.write({**self.example, "dataDir": "relative/dir"}))

    def test_the_tokens_and_home_expand_in_the_recordings_replay_and_hook_guide_paths_too(self) -> None:
        raw = {**self.example,
               "copy": {**self.example["copy"], "hookGuidePath": "${SHORTS_DIR}/guides/hooks.md"},
               "recordings": {**self.example["recordings"], "baseUrl": "http://127.0.0.1:8788/",
                              "localDir": "${SHORTS_HOME}/recordings-here", "ffprobe": "~/tools/ffprobe"},
               "replayCleanup": {**self.example["replayCleanup"], "enabled": True, "thumbnailRoot": "~/thumbs"}}
        try:
            cfg = state.load_config(self.write(raw))
            share = recordings.settings(cfg)
            replay = replay_cleanup.settings(cfg)
            guide = copy_prompt.load_hook_guide(cfg["copy"], SHORTS)
        except (state.ConfigError, replay_cleanup.ReplayConfigError, copy_prompt.HookGuideError) as problem:
            self.fail(f"a path written like the shipped ones was refused: {problem}")
        self.assertEqual(cfg["copy"]["hookGuidePath"], str(SHORTS / "guides/hooks.md"))
        self.assertEqual(guide, (SHORTS / "guides/hooks.md").read_text(encoding="utf-8").strip())
        self.assertEqual((share.local_dir, share.ffprobe), (state.HOME_DIR / "recordings-here", Path.home() / "tools/ffprobe"))
        self.assertEqual(replay.thumbnail_root, Path.home() / "thumbs")

    def test_empty_word_lists_switch_those_checks_off_and_empty_data_folders_use_the_products_own(self) -> None:
        cfg = state.load_config(self.write({**self.example, "hardWordsPath": "", "flaggedWordsPath": "", "dataDir": "", "mediaRoot": ""}))
        self.assertEqual((cfg["hardWordsPath"], cfg["flaggedWordsPath"]), ("", ""))
        self.assertEqual((cfg["dataDir"], cfg["mediaRoot"]), (str(state.HOME_DIR / "data"), str(state.HOME_DIR / "clips")))

    def test_the_test_fixture_builds_its_config_from_the_example(self) -> None:
        cfg, _path = make_config(self.tmp)
        self.assertTrue(cfg["mediaRoot"].startswith(str(self.tmp)))
        self.assertEqual(cfg["copy"]["engine"], "bare")

    def test_the_hook_guide_setting_is_passed_on_as_written_and_never_switched_off_by_a_wrong_value(self) -> None:
        def loaded(copy: dict) -> dict:
            return state.load_config(self.write({**self.example, "copy": copy}))["copy"]
        self.assertEqual(self.example["copy"]["hookGuidePath"], "guides/hooks.md")
        self.assertNotIn("hookGuidePath", loaded({}), "absent stays absent: the copy step then uses the shipped guide")
        self.assertEqual(loaded({"hookGuidePath": ""})["hookGuidePath"], "", "empty: the guide is off")
        self.assertEqual(loaded({"hookGuidePath": " my/guide.md "})["hookGuidePath"], "my/guide.md", "kept as written")
        for bad in (None, 7, ["guides/hooks.md"]):
            with self.subTest(bad=bad), self.assertRaisesRegex(state.ConfigError, "copy.hookGuidePath must be the path of a text file"):
                loaded({"hookGuidePath": bad})

    def test_every_config_key_is_explained_in_the_agents_guide_once_it_has_its_reference(self) -> None:
        # SHORTS_AGENTS_MD points at another guide file: the integrated tree before the proposed AGENTS.md is applied
        guide = Path(os.environ.get("SHORTS_AGENTS_MD") or SHORTS / "AGENTS.md").read_text(encoding="utf-8")
        if "## Config reference" not in guide:
            self.skipTest("AGENTS.md has not been rewritten with the config reference yet")
        names = set(state.KNOWN_KEYS) | {f"{block}.{key}" for block, keys in (
            ("ai", state.AI_KEYS), ("copy", state.COPY_KEYS), ("queue", state.QUEUE_KEYS), ("effects", state.EFFECTS_KEYS))
            for key in keys}
        missing = sorted(name for name in names if name.split(".")[-1] not in guide)
        self.assertEqual(missing, [], "keys the guide never names")


class EngineToolsTest(unittest.TestCase):
    """Where the engine's Python and FFmpeg come from: the app's install (engine/.venv, FFmpeg on PATH), the
    checkout's engine-bin/ when it has one, or the SHORTS_ENGINE_PYTHON / SHORTS_FFMPEG_DIR settings."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-engine-tools-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def tool(self, folder: Path, name: str, text: str = "") -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_text(f"#!/bin/sh\nprintf '%s\\n' '{text}'\n", encoding="utf-8")
        path.chmod(0o755)
        return path

    def test_the_engine_python_is_the_apps_venv_unless_set(self) -> None:
        if os.environ.get("SHORTS_ENGINE_PYTHON"):
            self.skipTest("SHORTS_ENGINE_PYTHON is set for this run")
        self.assertEqual(state.ENGINE_PYTHON, state.ENGINE_DIR / "engine/.venv/bin/python")
        self.assertIn("SHORTS_ENGINE_PYTHON", state.PASSED_ENV)
        self.assertIn("SHORTS_FFMPEG_DIR", state.PASSED_ENV)

    def test_ffmpeg_comes_from_the_setting_then_engine_bin_then_path(self) -> None:
        engine, on_path = self.tmp / "engine", self.tmp / "bin"
        self.tool(engine / "engine-bin", "ffmpeg")
        self.tool(on_path, "ffmpeg")
        environ = {key: value for key, value in os.environ.items() if key != "SHORTS_FFMPEG_DIR"}
        with mock.patch.object(state, "ENGINE_DIR", engine):
            with mock.patch.dict(os.environ, {**environ, "SHORTS_FFMPEG_DIR": "/opt/my-ffmpeg", "PATH": str(on_path)},
                                 clear=True):
                self.assertEqual(state.ffmpeg_dir(), Path("/opt/my-ffmpeg"))
            with mock.patch.dict(os.environ, {**environ, "PATH": str(on_path)}, clear=True):
                self.assertEqual(state.ffmpeg_dir(), engine / "engine-bin")
                (engine / "engine-bin" / "ffmpeg").unlink()
                self.assertEqual(state.ffmpeg_dir(), on_path)
            with mock.patch.dict(os.environ, {**environ, "PATH": str(self.tmp / "nothing")}, clear=True):
                self.assertEqual(state.ffmpeg_dir(), Path("/usr/bin"))

    def test_the_overlay_pass_uses_openh264_when_ffmpeg_has_it_else_x264(self) -> None:
        import clip_job  # the module under test reads the engine checkout when it loads
        for name, listing, codec in (
            ("both", " V....D libopenh264  OpenH264|| V....D libx264  x264", clip_job.BRAND_VIDEO_CODEC),
            ("openh264", " V....D libopenh264  OpenH264", clip_job.BRAND_VIDEO_CODEC),
            ("x264", " V....D libx264  libx264 H.264", clip_job.BRAND_VIDEO_CODEC_X264),
        ):
            with self.subTest(name=name):
                folder = self.tmp / name
                self.tool(folder, "ffmpeg", listing.replace("||", "\n"))
                clip_job.h264_encoder.cache_clear()
                self.addCleanup(clip_job.h264_encoder.cache_clear)
                with mock.patch.object(clip_job, "ENGINE_BIN", folder):
                    self.assertEqual(clip_job.brand_video_codec(), codec)
        clip_job.h264_encoder.cache_clear()
        self.assertEqual(clip_job.h264_encoder(self.tmp / "missing" / "ffmpeg"), "libopenh264")

    def test_the_engine_gets_its_work_root_under_the_name_it_reads(self) -> None:
        import re

        import clip_job
        config = (state.ENGINE_DIR / "engine/clip_engine/config.py").read_text(encoding="utf-8")
        names = set(re.findall(r'os\.environ\["([A-Z_]+_WORK_ROOT)"\]', config))
        self.assertEqual(len(names), 1, names)
        self.assertIn(names.pop(), clip_job.bridge_env(self.tmp))


if __name__ == "__main__":
    unittest.main()
