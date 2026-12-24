"""stream_state tests: the shared yt-dlp argument builder that gives watch.py's
channel/video lookups and clip_job.py's download the rig's cookies and JS runtime from
config.json, plus the config validation that guards it.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 -m unittest discover -s shorts/tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from stream_fixtures import fake_node, make_config, state

COOKIES = "firefox:/home/user/.mozilla/firefox/abc123.default"


class YtdlpExtraArgsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-state-test-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def config(self, ytdlp=None, **overrides) -> dict:
        cfg, _path = make_config(self.tmp, ytdlp=ytdlp, **overrides)
        return cfg

    def test_no_ytdlp_block_means_no_extra_flags(self):
        self.assertEqual(state.ytdlp_extra_args(self.config(ytdlp=None)), [])

    def test_cookies_present_when_configured(self):
        args = state.ytdlp_extra_args(self.config(ytdlp={"cookiesFromBrowser": COOKIES}))
        self.assertEqual(args, ["--cookies-from-browser", COOKIES])

    def test_js_runtime_present_when_configured(self):
        node = fake_node(self.tmp)
        args = state.ytdlp_extra_args(self.config(ytdlp={"jsRuntimeNode": node}))
        self.assertEqual(args, ["--js-runtimes", f"node:{node}"])

    def test_both_present_when_both_configured(self):
        node = fake_node(self.tmp)
        args = state.ytdlp_extra_args(self.config(ytdlp={"cookiesFromBrowser": COOKIES, "jsRuntimeNode": node}))
        self.assertEqual(args, ["--cookies-from-browser", COOKIES, "--js-runtimes", f"node:{node}"])

    def test_both_absent_when_ytdlp_block_is_empty(self):
        self.assertEqual(state.ytdlp_extra_args(self.config(ytdlp={})), [])

    def test_ytdlp_extra_args_passes_the_configured_value_through_unchanged(self):
        # The builder returns the configured string verbatim (it never redacts it). This only pins that the
        # value travels unchanged into the argv; it is not proof that no caller logs it (see watch.py and
        # clip_job.py, which never log their yt-dlp argv or stderr — checked by code inspection, not this test).
        args = state.ytdlp_extra_args(self.config(ytdlp={"cookiesFromBrowser": COOKIES}))
        self.assertIn(COOKIES, args)


class YtdlpConfigValidationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-state-cfgtest-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))

    def write(self, ytdlp) -> Path:
        base, path = make_config(self.tmp)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["ytdlp"] = ytdlp
        path.write_text(json.dumps(raw), encoding="utf-8")
        return path

    def test_ytdlp_must_be_an_object(self):
        with self.assertRaisesRegex(state.ConfigError, "ytdlp must be an object"):
            state.load_config(self.write("firefox:/x"))

    def test_cookies_from_browser_must_be_a_non_empty_string(self):
        with self.assertRaisesRegex(state.ConfigError, "cookiesFromBrowser must be a non-empty string"):
            state.load_config(self.write({"cookiesFromBrowser": ""}))

    def test_js_runtime_node_must_be_an_absolute_path(self):
        with self.assertRaisesRegex(state.ConfigError, "jsRuntimeNode must be an absolute path"):
            state.load_config(self.write({"jsRuntimeNode": "node"}))

    def test_an_empty_ytdlp_block_is_valid(self):
        state.load_config(self.write({}))  # does not raise

    def test_ytdlp_rejects_an_unknown_key(self):
        with self.assertRaisesRegex(state.ConfigError, "ytdlp has unknown key\\(s\\): cookiesFromBrowsers"):
            state.load_config(self.write({"cookiesFromBrowsers": COOKIES}))

    def test_cookies_from_browser_rejects_surrounding_whitespace(self):
        with self.assertRaisesRegex(state.ConfigError, "must not have surrounding whitespace"):
            state.load_config(self.write({"cookiesFromBrowser": f" {COOKIES} "}))

    def test_js_runtime_node_must_be_executable(self):
        not_executable = self.tmp / "not-a-binary"
        not_executable.write_text("not a real binary", encoding="utf-8")  # default mode has no execute bit
        cfg = state.load_config(self.write({"jsRuntimeNode": str(not_executable)}))  # loading never needs yt-dlp's runtime
        with self.assertRaisesRegex(state.ConfigError, "must be an executable file"):
            state.check_ytdlp_runtime(cfg)

    def test_js_runtime_node_must_be_a_regular_file(self):
        # -3: a directory with the search bit set passes os.access(X_OK), so the check also
        # requires os.path.isfile; otherwise a config pointing jsRuntimeNode at e.g. ".../node/bin" (an easy
        # slip) would reach yt-dlp as a broken --js-runtimes value.
        cfg = state.load_config(self.write({"jsRuntimeNode": str(self.tmp)}))  # a directory, not a file
        with self.assertRaisesRegex(state.ConfigError, "must be an executable file"):
            state.check_ytdlp_runtime(cfg)

    def test_a_retired_js_runtime_path_does_not_stop_the_watcher_or_copy_job_from_loading_the_config(self):
        """The watcher and pull_recording call load_config and never yt-dlp."""
        cfg = state.load_config(self.write({"jsRuntimeNode": str(self.tmp / "retired" / "node")}))
        self.assertEqual(cfg["ytdlp"]["jsRuntimeNode"], str(self.tmp / "retired" / "node"))

    def test_js_runtime_node_executable_passes(self):
        node = fake_node(self.tmp)
        state.check_ytdlp_runtime(state.load_config(self.write({"jsRuntimeNode": node})))  # does not raise: node is a real executable file

    def test_no_runtime_configured_is_nothing_to_check(self):
        state.check_ytdlp_runtime(state.load_config(self.write({})))
        state.check_ytdlp_runtime({})


if __name__ == "__main__":
    unittest.main()
