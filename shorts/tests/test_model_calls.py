"""Model-call tests (no metered API key is ever used).

Every Claude call a clip job makes - the engine's clip planning, its layout vision and the batched
copy call - must run as `claude -p ... --model claude-opus-5-5 --effort max`, with no provider key
in the CLI's environment. These tests run the engine's real code in its venv
(bridge_runner.run, IntelligencePlannerService, LayoutAnalyzer, cli_llm) through the clip job's
generated Claude wrapper, in front of a fake CLI that records arguments and environment variable
names. No real model call is made.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_fixtures import FAKE_KEYS, GOOD_WORDS, TESTS, make_config, read_calls, secret_names, state, write_fake_claude

import clip_job

SID = "yt-AAAAAAAAAAA"
PROBE = TESTS / "probe_bridge_calls.py"


def option(argv: list[str], name: str) -> str:
    return argv[argv.index(name) + 1]


class ModelCallTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-model-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg, _ = make_config(self.tmp)
        self.fake, self.record = write_fake_claude(self.tmp)
        patcher = mock.patch.object(clip_job, "CLAUDE_BIN", str(self.fake))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.audit = clip_job.claude_log(self.cfg, SID)

    def assert_locked(self, calls: list[dict]) -> None:
        self.assertTrue(calls, "no model call reached the CLI")
        for call in calls:
            argv = call["argv"]
            self.assertEqual(argv[0], "-p")
            self.assertEqual(option(argv, "--model"), "claude-opus-5-5")
            self.assertEqual(option(argv, "--effort"), "max")
            self.assertEqual(secret_names(call["env"]), [], f"provider key reached the CLI: {call['env']}")

    def test_the_copy_call_is_opus_5_5_at_max_without_provider_keys(self):
        prompt = "Short k-01 (30 seconds). What is said in it (data):\n<<<DATA x>>>\nhello\n<<<END x>>>"
        with mock.patch.dict(os.environ, FAKE_KEYS):
            try:
                reply = clip_job.call_copy_model(self.cfg, SID, "system rules", prompt)
            except clip_job.JobError as error:  # e.g. the wrapper refused a call without --effort max
                self.fail(f"the copy call did not go through: {error.reason}")
        # the candidates are titles only; the short's own words for each platform come back as the fake CLI
        # gave them (stream_fixtures.GOOD_WORDS), for write_copy to check, and no old top-level field was there
        self.assertEqual(reply, {"k-01": {"candidates": ["The dodo pen finally keeps up"], "hookSeconds": 4, **GOOD_WORDS,
                                          "oldFields": []}})
        calls = read_calls(self.record)
        self.assertEqual(len(calls), 1, "one batched copy call")
        self.assert_locked(calls)
        self.assertIn('"shorts"', option(calls[0]["argv"], "--json-schema"))
        self.assertEqual(option(calls[0]["argv"], "--tools"), "")
        self.assertRegex(self.audit.read_text(encoding="utf-8"), r"allowed claude '-p' .*'--model' 'claude-opus-5-5' '--effort' 'max'")

    def test_engine_planning_and_layout_vision_calls_are_opus_5_5_at_max(self):
        work = state.work_dir(self.cfg, SID)
        for name in ("out", "bc", "tmp"):
            (work / name).mkdir(parents=True)
        video = work / "source.mp4"
        video.write_bytes(b"probe")  # the bridge only checks that the source is a file before planning
        config = clip_job.bridge_config(f"{SID}-p0", video, work / "out", clip_job.write_claude_wrapper(self.cfg, SID), 8)
        with mock.patch.dict(os.environ, FAKE_KEYS):
            env = clip_job.bridge_env(work)
        done = subprocess.run([str(clip_job.ENGINE_PYTHON), str(PROBE), str(clip_job.BRIDGE_RUNNER.parent)],
                              input=json.dumps(config), env=env, cwd=str(clip_job.ENGINE_DIR / "engine"),
                              capture_output=True, text=True, timeout=300)
        calls = read_calls(self.record)
        planning = [c for c in calls if '"clips"' in option(c["argv"], "--json-schema")]
        vision = [c for c in calls if option(c["argv"], "--tools") == "Read"]
        self.assertTrue(planning and vision, f"planning={len(planning)} vision={len(vision)}\n{done.stderr[-3000:]}")
        self.assert_locked(calls)
        self.assertNotIn("REFUSED", self.audit.read_text(encoding="utf-8"))

    def test_the_wrapper_refuses_any_other_model_or_effort(self):
        wrapper = clip_job.write_claude_wrapper(self.cfg, SID)
        for args in (["-p", "--model", "claude-opus-5-5", "--effort", "medium"],
                     ["-p", "--model", "claude-opus-5-5", "--effort", "xhigh"],  # the old level is refused too
                     ["-p", "--model", "opus", "--effort", "xhigh"],
                     ["-p"]):
            done = subprocess.run([str(wrapper), *args], input="", capture_output=True, text=True, env=state.child_env())
            self.assertEqual(done.returncode, 64, args)
        self.assertEqual(read_calls(self.record), [], "a refused call must never reach the CLI")
        self.assertEqual(self.audit.read_text(encoding="utf-8").count(" REFUSED "), 4)
        allowed = subprocess.run([str(wrapper), "-p", "--model", "claude-opus-5-5", "--effort", "max"], input="",
                                 capture_output=True, text=True, env=state.child_env())
        self.assertEqual(allowed.returncode, 0)
        self.assertEqual(len(read_calls(self.record)), 1)


if __name__ == "__main__":
    unittest.main()
