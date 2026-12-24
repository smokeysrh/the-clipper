"""Tests for the two copy engines' plumbing: the `command` engine's external writer (copy_llm.run_external_writer), the
config's `copy` block (engine, voice file), the built-in prompt, and the helper's request checks.

The writer here is a real child process (a small Python script written into a temp folder), so the stdin/stdout/exit
code contract is exercised for real. No network, no model.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from command_writer import GOOD_TITLE, CommandJobCase, ScriptedWriter, reply_of, short
from stream_fixtures import make_config, state
from test_clip_job import LIBRARY, SID, SOURCE

import clip_job
import copy_llm
import copy_prompt

HERE = Path(__file__).resolve().parent


def writer_script(folder: Path, body: str) -> str:
    """A command line that runs `body` (Python source) as a writer program."""
    script = folder / f"one-off-writer-{len(list(folder.glob('one-off-writer-*.py')))}.py"
    script.write_text(body, encoding="utf-8")
    return f"{sys.executable} -B {script}"


class RunExternalWriterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-writer-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def run_body(self, body: str, request: dict | None = None, timeout: int = 30) -> dict:
        return copy_llm.run_external_writer(writer_script(self.tmp, body), request or {"version": 1}, timeout)

    def test_a_writer_gets_the_request_on_stdin_and_its_reply_comes_back(self):
        request = {"version": 1, "system": "rules ✓", "prompt": "Short k-01 (30 seconds)", "frames": {"k-01": ["/a.jpg"]},
                   "schema": {"required": ["shorts"]}}
        reply = self.run_body("import json, sys\nrequest = json.load(sys.stdin)\n"
                              "json.dump({'shorts': [{'key': 'k-01', 'echo': request}]}, sys.stdout)\n", request)
        self.assertEqual(reply["shorts"][0]["echo"], request, "the request arrives whole, non-ASCII text included")

    def test_the_writer_runs_with_a_clean_environment(self):
        with mock.patch.dict("os.environ", {"ANTHROPIC_API_KEY": "sk-test-not-real", "OPENROUTER_API_KEY": "x"}):
            reply = self.run_body("import json, os, sys\njson.dump({'shorts': [], 'env': sorted(os.environ)}, sys.stdout)\n")
        self.assertEqual(sorted(set(reply["env"]) - {"LC_CTYPE"}), sorted(set(reply["env"]) & {"PATH", "HOME", "LANG", "PYTHONDONTWRITEBYTECODE"}))
        self.assertFalse([name for name in reply["env"] if "KEY" in name], "no provider key reaches the writer")

    def test_a_command_with_quotes_is_split_like_a_shell_line_but_never_run_by_a_shell(self):
        spaced = self.tmp / "folder with spaces"
        spaced.mkdir()
        script = spaced / "writer.py"
        script.write_text("import json, sys\njson.dump({'shorts': []}, sys.stdout)\n", encoding="utf-8")
        self.assertEqual(copy_llm.run_external_writer(f'{sys.executable} -B "{script}"', {}, 30), {"shorts": []})
        marker = self.tmp / "injected"
        command = f"{sys.executable} -B -c pass ; touch {marker}"
        try:
            copy_llm.run_external_writer(command, {}, 30)
        except copy_llm.WriterError:
            pass
        self.assertFalse(marker.exists(), "`;` is an argument, not a second command")

    def test_every_way_a_writer_can_fail_is_a_plain_sentence_naming_the_setting(self):
        cases = {
            "empty": ("", r'copy\.command is empty: name the writer program'),
            "unbalanced quote": ('writer "unclosed', r"copy\.command can't be read: check its quotes"),
            "not found": ("/nonexistent/writer-program", r"was not found: check copy\.command"),
            "exit code": (writer_script(self.tmp, "import sys\nsys.stderr.write('first\\nthe real reason\\n')\nsys.exit(3)\n"),
                          r"stopped with exit 3: the real reason"),
            "not json": (writer_script(self.tmp, "print('hello')\n"), r"did not print one JSON object"),
            "no shorts": (writer_script(self.tmp, "import json, sys\njson.dump({'moments': []}, sys.stdout)\n"),
                          r'JSON without a "shorts" list'),
            "list at the top": (writer_script(self.tmp, "import json, sys\njson.dump([], sys.stdout)\n"),
                                r'JSON without a "shorts" list'),
            "entry without a key": (writer_script(self.tmp, "import json, sys\njson.dump({'shorts': [{'title': 'x'}]}, sys.stdout)\n"),
                                    r'not an object with a text "key"'),
        }
        for name, (command, pattern) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(copy_llm.WriterError, pattern):
                    copy_llm.run_external_writer(command, {"version": 1}, 30)

    def test_a_writer_that_never_answers_is_stopped_at_the_timeout(self):
        command = writer_script(self.tmp, "import time\ntime.sleep(60)\n")
        with self.assertRaisesRegex(copy_llm.WriterError, r"did not answer within 1 seconds"):
            copy_llm.run_external_writer(command, {}, 1)

    def test_only_the_last_stderr_line_is_ever_quoted_and_it_is_cut(self):
        command = writer_script(self.tmp, "import sys\nsys.stderr.write('x' * 5000 + '\\n')\nsys.exit(1)\n")
        with self.assertRaises(copy_llm.WriterError) as caught:
            copy_llm.run_external_writer(command, {}, 30)
        self.assertLess(len(str(caught.exception)), copy_llm.STDERR_QUOTE_CHARS + 120)

    def test_a_request_that_cannot_be_written_as_json_is_a_bug_message_not_a_traceback(self):
        with self.assertRaisesRegex(copy_llm.WriterError, "could not be written as JSON"):
            copy_llm.run_external_writer(sys.executable, {"bad": object()}, 30)


class CommandEngineJobTest(CommandJobCase):
    def test_the_request_has_the_documented_shape(self):
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            (request,) = self.run_writer(cfg, reply_of(short(key)))
        self.assertEqual(sorted(request), ["frames", "prompt", "schema", "system", "version"])
        self.assertEqual(request["version"], copy_llm.EXTERNAL_REQUEST_VERSION)
        self.assertEqual(request["frames"], {}, "this fake clip has no frames")
        self.assertIn(f"Short {key} (", request["prompt"])
        self.assertEqual(request["schema"]["properties"]["shorts"]["items"]["required"][:2], ["key", "candidates"])

    def test_frame_paths_in_the_prompt_reach_the_writer_by_short_key(self):
        prompt = ("Write.\n\nShort k-01 (30.0 seconds long)\n<<<FRAME abcdef012345 /w/frames/k-01-01.jpg>>>\n<<<FRAME abcdef012345 /w/frames/k-01-02.jpg>>>\n"
                  "Short k-02 (20.0 seconds long)\n<<<FRAME abcdef012345 /w/frames/k-02-01.jpg>>>\n")
        self.assertEqual(clip_job.frame_paths(prompt), {"k-01": ["/w/frames/k-01-01.jpg", "/w/frames/k-01-02.jpg"],
                                                        "k-02": ["/w/frames/k-02-01.jpg"]})

    def test_a_failing_writer_stops_the_copy_step_with_its_message_and_queues_nothing(self):
        cfg = self.config()
        self.seed(cfg, count=1)
        with self.assertRaises(clip_job.JobError) as caught:
            self.run_writer(cfg, {"exit": 4, "stderr": "no credit left"})
        self.assertRegex(caught.exception.reason, r"^writing the titles and captions failed: the copy writer .* stopped with exit 4: no credit left$")
        clip = self.clips(cfg)[0]
        self.assertIsNone(clip["content"])
        self.assertIn("copy writer failed", (state.logs_dir(cfg) / f"{SID}.copy.log").read_text(encoding="utf-8"))

    def test_a_short_the_writer_left_out_is_asked_for_again_and_then_the_step_fails(self):
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])), \
                self.assertRaisesRegex(clip_job.JobError, r"left out 1 of 1 shorts"):
            self.run_writer(cfg, reply_of(short("some-other-key")))
        self.assertEqual(len(self.writer.requests()), clip_job.COPY_ATTEMPTS, key)
        self.assertIsNone(self.clips(cfg)[0]["content"], "nothing was queued for it")

    def test_the_engine_names_are_checked(self):
        for engine, ok in (("bare", True), ("command", True), (None, True), ("persona", False), ("", True)):
            with self.subTest(engine=engine):
                cfg = {"copy": {"engine": engine}} if engine is not None else {}
                if ok:
                    self.assertIn(clip_job.copy_engine(cfg), ("bare", "command"))
                else:
                    with self.assertRaisesRegex(clip_job.JobError, 'copy.engine must be "bare" or "command"'):
                        clip_job.copy_engine(cfg)
        self.assertEqual(clip_job.copy_engine({}), "bare", "bare is the default")

    def test_the_command_engine_never_starts_the_model_helper_or_the_claude_wrapper(self):
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])), \
                mock.patch.object(clip_job.subprocess, "run", wraps=subprocess.run) as run:
            self.run_writer(cfg, reply_of(short(key)))
        helpers = [call.args[0] for call in run.call_args_list if call.args and isinstance(call.args[0], list)
                   and str(clip_job.COPY_HELPER) in call.args[0]]
        self.assertEqual(helpers, [], "no model helper process for a command writer")
        self.assertFalse((state.work_dir(cfg, SID) / "claude").exists())


class VoiceFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-voice-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_no_voice_file_is_fine_and_adds_no_style_section(self):
        self.assertEqual(clip_job.load_voice({}), "")
        self.assertEqual(clip_job.load_voice({"copy": {"voicePath": ""}}), "")
        system, _ = clip_job.copy_prompt("", "Stream", [{"key": "k-01", "durationMs": 30000, "transcript": "w"}], {}, library=LIBRARY)
        self.assertNotIn("style notes", system)

    def test_a_voice_file_is_added_as_the_creators_style_notes(self):
        path = self.tmp / "voice.md"
        path.write_text("Short, dry, a little sarcastic.\n", encoding="utf-8")
        voice = clip_job.load_voice({"copy": {"voicePath": str(path)}})
        system, _ = clip_job.copy_prompt(voice, "Stream", [{"key": "k-01", "durationMs": 30000, "transcript": "w"}], {}, library=LIBRARY)
        self.assertIn("The creator's style notes", system)
        self.assertTrue(system.rstrip().endswith("Short, dry, a little sarcastic."))

    def test_an_unreadable_voice_file_stops_with_a_sentence_naming_the_setting(self):
        with self.assertRaisesRegex(clip_job.JobError, r"copy\.voicePath\) can't be read"):
            clip_job.load_voice({"copy": {"voicePath": str(self.tmp / "missing.md")}})


class BuiltInPromptTest(unittest.TestCase):
    """The shipped prompt is plain: the limits the checks enforce, and none of anyone's taste or names."""

    def test_the_prompt_text_carries_no_card_ids_or_private_paths(self):
        text = copy_prompt.COPY_RULES + copy_prompt.FX_RULES
        self.assertNotRegex(text, r"#\d{4}|/home/|~/\.")

    def test_the_prompt_has_no_craft_formulas(self):
        text = copy_prompt.COPY_RULES + copy_prompt.FX_RULES
        for phrase in ("hook is the punchline", "tricked", "earned-hook", "hookFormat", "Clip Copy Voice", "favourite"):
            self.assertNotIn(phrase, text)

    def test_every_placeholder_is_filled_by_copy_prompt_and_none_is_left_over(self):
        system, _ = clip_job.copy_prompt("", "Stream", [{"key": "k-01", "durationMs": 30000, "transcript": "w"}], {}, library=LIBRARY)
        self.assertNotRegex(system, r"(?<!\{)\{[a-z_]+\}(?!\})")
        self.assertIn("Write 5 candidate titles for each short", system)

    def test_the_prompt_is_short_enough_to_read(self):
        self.assertLess(len(copy_prompt.COPY_RULES), 9000)


class HookGuideTest(unittest.TestCase):
    """The hook guide (`copy.hookGuidePath`): the loader, and where the text lands in the prompt."""

    MARK = "UNIQUE-GUIDE-LINE keep the payoff in the first words"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-hookguide-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.base = self.tmp / "pipeline"
        (self.base / "guides").mkdir(parents=True)

    def guide(self, text: str | None = None, name: str = "mine.md") -> str:
        path = self.tmp / name
        path.write_text(self.MARK + "\n" if text is None else text, encoding="utf-8")
        return str(path)

    def loaded(self, settings: dict, base: Path) -> str:
        """The loader's text; a loader that cannot find the file is a failed assertion, not a crash."""
        try:
            return copy_prompt.load_hook_guide(settings, base)
        except copy_prompt.HookGuideError as error:
            self.fail(f"the hook guide did not load: {error}")

    def test_the_shipped_default_is_the_guide_file_next_to_the_scripts(self):
        self.assertEqual(copy_prompt.DEFAULT_HOOK_GUIDE_PATH, "guides/hooks.md")
        shipped = (clip_job.HERE / "guides" / "hooks.md").read_text(encoding="utf-8").strip()
        self.assertTrue(shipped)
        self.assertEqual(clip_job.load_hook_guide({}), shipped, "no copy block: the shipped guide is on")
        self.assertEqual(clip_job.load_hook_guide({"copy": {"engine": "bare"}}), shipped, "no key: the shipped guide is on")
        self.assertNotRegex(shipped, r"#\d{4}|/home/|~/\.")

    def test_a_relative_path_is_under_the_pipeline_folder_and_an_absolute_path_is_used_as_given(self):
        (self.base / "guides" / "hooks.md").write_text("relative guide\n", encoding="utf-8")
        self.assertEqual(self.loaded({}, self.base), "relative guide")
        self.assertEqual(self.loaded({"hookGuidePath": "guides/hooks.md"}, self.base), "relative guide")
        self.assertEqual(self.loaded({"hookGuidePath": self.guide("absolute guide")}, self.base), "absolute guide")

    def test_an_empty_setting_switches_the_guide_off_even_when_the_default_file_is_missing(self):
        for value in ("", "   "):
            with self.subTest(value=value):
                self.assertEqual(self.loaded({"hookGuidePath": value}, self.base), "")
        self.assertEqual(clip_job.load_hook_guide({"copy": {"hookGuidePath": ""}}), "")

    def test_every_way_the_guide_can_be_unusable_is_a_sentence_naming_the_setting_and_the_fix(self):
        (self.base / "guides" / "folder.md").mkdir()
        binary = self.tmp / "binary.md"
        binary.write_bytes(b"\xff\xfe\x00 not text")
        cases = {
            "missing default": ({}, r"hook guide file .*hooks\.md \(copy\.hookGuidePath\) can't be read", True),
            "missing set path": ({"hookGuidePath": str(self.tmp / "nope.md")}, r"nope\.md \(copy\.hookGuidePath\) can't be read", True),
            "a folder": ({"hookGuidePath": "guides/folder.md"}, r"folder\.md \(copy\.hookGuidePath\) can't be read", True),
            "not text": ({"hookGuidePath": str(binary)}, r"binary\.md \(copy\.hookGuidePath\) can't be read", True),
            "empty file": ({"hookGuidePath": self.guide("", "empty.md")}, r"empty\.md \(copy\.hookGuidePath\) is empty", True),
            "blank file": ({"hookGuidePath": self.guide(" \n\n\t\n", "blank.md")}, r"blank\.md \(copy\.hookGuidePath\) is empty", True),
            "a number": ({"hookGuidePath": 5}, r"copy\.hookGuidePath must be the path of a text file", False),
            "null": ({"hookGuidePath": None}, r"copy\.hookGuidePath must be the path of a text file", False),
        }
        for name, (settings, pattern, says_how_to_turn_it_off) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(copy_prompt.HookGuideError, pattern) as caught:
                    copy_prompt.load_hook_guide(settings, self.base)
                self.assertIn('copy.hookGuidePath to ""' if says_how_to_turn_it_off else 'or "" to leave the hook guide out',
                              str(caught.exception))

    def test_the_job_turns_the_error_into_a_job_failure_with_the_same_sentence(self):
        with self.assertRaisesRegex(clip_job.JobError, r"gone\.md \(copy\.hookGuidePath\) can't be read, so the titles"):
            clip_job.load_hook_guide({"copy": {"hookGuidePath": str(self.tmp / "gone.md")}})
        with self.assertRaisesRegex(clip_job.JobError, r"copy\.hookGuidePath must be the path of a text file"):
            clip_job.load_hook_guide({"copy": {"hookGuidePath": ["guides/hooks.md"]}})

    def test_the_guide_goes_right_after_the_rules_and_before_the_style_notes_and_the_effects(self):
        batch = [{"key": "k-01", "durationMs": 30000, "transcript": "w"}]
        plain, _ = clip_job.copy_prompt("", "Stream", batch, {}, library=LIBRARY)
        with_guide, _ = clip_job.copy_prompt("Dry and short.", "Stream", batch, {}, library=LIBRARY, hook_guide=self.MARK)

        def unfenced(text: str) -> str:  # each call picks its own random data-fence nonce
            return re.sub(r"(DATA|END) [0-9a-f]{12}", r"\1 nonce", text)

        rules, intro, rest = with_guide.partition("\n\n" + copy_prompt.HOOK_GUIDE_INTRO + "\n\n")
        self.assertEqual(unfenced(rules), unfenced(plain), "the rules themselves are unchanged")
        self.assertEqual(rest.split("\n\n", 1)[0], self.MARK, "the guide comes right after its introduction")
        self.assertLess(with_guide.index(self.MARK), with_guide.index("The creator's style notes"))
        self.assertIn("the rule above wins", with_guide)
        no_guide, _ = clip_job.copy_prompt("", "Stream", batch, {}, library=LIBRARY, hook_guide="")
        self.assertEqual(unfenced(no_guide), unfenced(plain))
        self.assertNotIn(copy_prompt.HOOK_GUIDE_INTRO, no_guide)


class HookGuideJobTest(CommandJobCase):
    """The guide in the call the job really makes: the `system` field a command writer is sent and the system message
    of the bare engine's model call; off when empty; a bad path stops the copy step before any call."""

    MARK = HookGuideTest.MARK

    def guide_file(self, text: str | None = None) -> str:
        path = self.tmp / "guide.md"
        path.write_text(self.MARK + "\n" if text is None else text, encoding="utf-8")
        return str(path)

    def command_config(self, **copy_overrides) -> dict:
        cfg = self.config()
        cfg["copy"] = {**cfg["copy"], **copy_overrides}
        return cfg

    def bare_system_text(self, cfg: dict) -> str:
        """Run write_copy on the bare engine with the model helper stubbed; the system message it was sent."""
        key = self.seed(cfg, count=1)[0]["key"]
        sent = []
        real_run = subprocess.run

        def fake_run(argv, *args, **kwargs):
            if isinstance(argv, list) and str(clip_job.COPY_HELPER) in argv:
                sent.append(json.loads(kwargs["input"]))
                reply = {"content": json.dumps(reply_of(short(key)))}
                return subprocess.CompletedProcess(argv, 0, stdout=json.dumps(reply), stderr="")
            return real_run(argv, *args, **kwargs)

        with mock.patch.object(clip_job.subprocess, "run", fake_run), mock.patch.object(clip_job, "score_text", return_value=(4, [])), \
                mock.patch.object(clip_job, "write_claude_wrapper", return_value=self.tmp / "claude"):
            clip_job.write_copy(cfg, SID)
        self.assertEqual(len(sent), 1)
        messages = sent[0]["payload"]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        return messages[0]["content"]

    def test_the_command_writer_is_sent_the_guide_in_the_system_field(self):
        cfg = self.command_config(hookGuidePath=self.guide_file())
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            (request,) = self.run_writer(cfg, reply_of(short(key)))
        self.assertIn(copy_prompt.HOOK_GUIDE_INTRO + "\n\n" + self.MARK, request["system"])
        self.assertTrue(request["system"].startswith("You write the copy for short vertical videos"))

    def test_the_shipped_guide_is_on_by_default_for_the_command_writer(self):
        cfg = self.config()
        self.assertNotIn("hookGuidePath", cfg["copy"])
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            (request,) = self.run_writer(cfg, reply_of(short(key)))
        shipped = (clip_job.HERE / "guides" / "hooks.md").read_text(encoding="utf-8").strip()
        self.assertIn(shipped, request["system"])

    def test_the_bare_engine_system_text_carries_the_guide(self):
        cfg = make_config(self.tmp, copy={"engine": "bare", "hookGuidePath": self.guide_file()})[0]
        system = self.bare_system_text(cfg)
        self.assertIn(copy_prompt.HOOK_GUIDE_INTRO + "\n\n" + self.MARK, system)
        self.assertLess(system.index("You write the copy"), system.index(self.MARK))

    def test_the_bare_engine_has_the_shipped_guide_by_default(self):
        cfg = make_config(self.tmp)[0]
        self.assertEqual(cfg["copy"]["engine"], "bare")
        self.assertNotIn("hookGuidePath", cfg["copy"], "absent in the file stays absent: the shipped guide")
        shipped = (clip_job.HERE / "guides" / "hooks.md").read_text(encoding="utf-8").strip()
        self.assertIn(shipped, self.bare_system_text(cfg))

    def test_an_empty_setting_leaves_the_guide_out_of_the_command_request(self):
        cfg = self.command_config(hookGuidePath="")
        key = self.seed(cfg, count=1)[0]["key"]
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            (request,) = self.run_writer(cfg, reply_of(short(key)))
        self.assertNotIn(copy_prompt.HOOK_GUIDE_INTRO, request["system"])

    def test_an_empty_setting_leaves_the_guide_out_of_the_bare_system_text(self):
        bare = make_config(self.tmp, copy={"engine": "bare", "hookGuidePath": ""})[0]
        system = self.bare_system_text(bare)
        self.assertNotIn(copy_prompt.HOOK_GUIDE_INTRO, system)
        self.assertTrue(system.startswith("You write the copy for short vertical videos"))

    def test_a_missing_or_empty_guide_stops_the_copy_step_before_any_model_call(self):
        for name, text in (("missing", None), ("empty", "")):
            with self.subTest(guide=name):
                cfg = self.command_config(hookGuidePath=str(self.tmp / f"{name}.md"))
                if text is not None:
                    (self.tmp / f"{name}.md").write_text(text, encoding="utf-8")
                self.seed(cfg, count=1)
                with mock.patch.object(clip_job, "score_text", return_value=(4, [])), \
                        mock.patch.object(clip_job, "clip_frames", mock.Mock(return_value={})) as frames, \
                        self.assertRaisesRegex(clip_job.JobError, r"\(copy\.hookGuidePath\) (can't be read|is empty)"):
                    self.run_writer(cfg, reply_of(short("x")))
                self.assertEqual(self.writer.requests(), [], "the writer was never started")
                frames.assert_not_called()

    def test_a_bad_guide_stops_the_bare_engine_before_its_helper_runs(self):
        cfg = make_config(self.tmp, copy={"engine": "bare", "hookGuidePath": str(self.tmp / "gone.md")})[0]
        self.seed(cfg, count=1)
        refused = subprocess.CompletedProcess([], 1, stdout=json.dumps({"error": "helper ran"}), stderr="")
        with mock.patch.object(clip_job.subprocess, "run", return_value=refused) as run, \
                mock.patch.object(clip_job, "clip_frames", mock.Mock(return_value={})), \
                self.assertRaisesRegex(clip_job.JobError, r"gone\.md \(copy\.hookGuidePath\) can't be read"):
            clip_job.write_copy(cfg, SID)
        run.assert_not_called()

    def test_a_fresh_job_checks_the_guide_before_the_download(self):
        cfg = make_config(self.tmp, copy={"engine": "bare", "hookGuidePath": str(self.tmp / "gone.md")})[0]
        obtain, bridge = mock.Mock(), mock.Mock()
        with mock.patch.object(clip_job, "obtain_source", obtain), mock.patch.object(clip_job, "run_bridge", bridge):
            self.assertEqual(clip_job.run(cfg, SOURCE, out=lambda _line: None), 1, "a retryable failure, not a skip")
        obtain.assert_not_called()
        bridge.assert_not_called()
        entry = state.read_ledger(cfg)["sources"][SID]
        self.assertEqual(entry["state"], "retry")
        self.assertRegex(entry["error"], r"\(copy\.hookGuidePath\) can't be read")
        self.assertFalse(state.work_dir(cfg, SID).exists(), "nothing was downloaded or created")


class HelperRequestChecksTest(unittest.TestCase):
    """copy_llm.py as the job runs it, in the engine venv: a bad request is a plain message and exit 2, no model call."""

    def run_helper(self, request: dict) -> tuple[int, dict]:
        env = state.child_env(PYTHONPATH=str(clip_job.ENGINE_DIR / "engine"))
        done = subprocess.run([str(clip_job.ENGINE_PYTHON), str(clip_job.COPY_HELPER)], input=json.dumps(request), env=env,
                              capture_output=True, text=True, timeout=120)
        return done.returncode, json.loads(done.stdout)

    def test_each_bad_request_is_named(self):
        for request, text in (({"backend": "gemini-cli", "cliPath": "x", "model": "m", "payload": {}}, "backend must be one of claude-cli, codex-cli"),
                              ({"cliPath": "", "model": "m", "payload": {}}, "cliPath is missing"),
                              ({"cliPath": "x", "model": " ", "payload": {}}, "model is missing")):
            with self.subTest(text=text):
                code, reply = self.run_helper(request)
                self.assertEqual((code, reply["reason"]), (2, "bad_request"))
                self.assertIn(text, reply["error"])

    def test_the_helper_module_imports_without_the_engine(self):
        """clip_job imports copy_llm in its own Python, which has no engine: the engine imports are inside the functions."""
        done = subprocess.run([sys.executable, "-B", "-c", "import copy_llm; print(copy_llm.DEFAULT_BACKEND)"], cwd=HERE.parent,
                              env=state.child_env(), capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "claude-cli"), done.stderr)


if __name__ == "__main__":
    unittest.main()
