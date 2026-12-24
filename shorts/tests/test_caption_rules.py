"""Tests for the description as the hook, the title rules in the prompt, and algorithm-flagged words.

Rules:
  - the caption is the title word for word, then a new line with the hashtags; code builds it, the model returns
    the title (and the short's clip type and library hashtags, checked by hashtag_problems);
  - the prompt's title rule: understandable alone and true to the short, with no writing formula;
  - the flagged-words list (`flaggedWordsPath`) is loaded in the job's preflight like the hard-words list; a
    flagged word or phrase in the title or caption fails the copy check and goes back for a rewrite, and the engine
    stars it out of the burned captions like a hard word.

Each platform gets its own words. The title stays the YouTube title and the
hook card; YouTube's post text is the short's own description, a new line, its tags; TikTok's is its hook line and its
tags (the optional question is a comment, not caption). A flagged word in any of those texts goes back for a rewrite the same way.

The model and the humanizer are replaced by fakes, as in test_copy_rules.py. The title-fit check runs the real Pillow
helper and the caption masking runs in the real engine venv, so run these with an engine checkout that has caption
masking (see AGENTS.md).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from stream_fixtures import FIXTURES, make_config, state, tiktok_post, words, youtube_post
from test_clip_job import CODING, LIBRARY, SID, SOURCE, fake_copy_writer, tag_line, tagged, tags_for, youtube_content

import clip_job

HARD = clip_job.load_hard_words(FIXTURES / "hard-words.txt")
FLAGGED = clip_job.load_flagged_words(FIXTURES / "algo-flagged-words.txt")
DESCRIPTION = "Three tries and it works."  # a YouTube description that passes, for the bare engine's tuples
MASK_PROBE = Path(__file__).resolve().parent / "engine_mask_probe.py"
REAL_RUN = subprocess.run

CAUGHT = ("suicide", "Suicide.", "SUICIDE", "suicides", "suicidal", "It was suicide's fault", "a self harm gag", "self-harm",
          "Self-Harm", "SELF HARM", "selfharm", "self  harm", "self\nharm", "self\u2013harm", "self harming", "self-harming",
          "self injury", "self-injury", "hatemyself", "self\u2019harm")
LOOK_ALIKES = ("myself harmless", "self harmless", "himself harm", "self, harm", "self. Harm", "selfharmony", "shelf harm",
               "self harmony", "I hate myself", "my self injured toe", "suicidally", "pesticide", "the class")


def flagged(text: str, kind: str = "title", words=FLAGGED) -> list[str]:
    return clip_job.flagged_word_problems(text, kind, words)


class CaptionIsTheHookTest(unittest.TestCase):
    def test_the_caption_is_the_title_word_for_word_then_the_hashtag_line(self):  # the line is code's
        self.assertEqual(clip_job.build_caption("We're like pitbulls on kittens!", "#AICoding #Debugging #BuildInPublic"),
                         "We're like pitbulls on kittens!\n#AICoding #Debugging #BuildInPublic")
        self.assertEqual(clip_job.build_caption("Fix landed", clip_job.hashtag_line(["#AIHumor", "#TechHumor", "#BuildInPublic"])),
                         "Fix landed\n#AIHumor #TechHumor #BuildInPublic")
        self.assertEqual(clip_job.build_caption("Fix landed", ""), "Fix landed", "no tags, no line: the check fails it")

    def test_a_built_caption_passes_every_caption_rule(self):
        for clip_type in LIBRARY["types"]:
            for also_business in (False, True):
                with self.subTest(clip_type=clip_type, also_business=also_business):
                    caption = clip_job.build_caption("It works. Finally.", tag_line(clip_type, also_business))
                    tags = tags_for(clip_type, also_business)
                    self.assertEqual(clip_job.copy_rule_problems(caption, "caption", tags=tags), [])
                    self.assertEqual(clip_job.check_copy("It works. Finally.", caption, None, HARD, FLAGGED, tags)["problems"], [])

    def test_a_missing_or_unlisted_hashtag_line_fails_the_hashtag_rule(self):
        for line in ("", "   ", "#Shorts", "#AICoding #Debugging", "#BuildInPublic #AICoding #Debugging",
                     "#AICoding #Debugging #BuildInPublic #AIAgents", "#AICoding #Debugging #buildinpublic"):
            with self.subTest(line=line):
                result = clip_job.check_copy("Fix landed", clip_job.build_caption("Fix landed", line), None, HARD, FLAGGED, CODING)
                self.assertTrue(any("hashtag" in p for p in result["problems"]), result["problems"])
                self.assertGreater(result["hard"], 0)

    def test_the_reply_carries_titles_and_the_shorts_own_words_for_each_platform(self):
        # candidates are titles only; the short's words for each platform come once, kept as given
        # (clip_job.moment_words), and an old top-level field is noted, never read
        given = words(clipType="agents", alsoBusiness=True,
                      youtube={"hashtags": ["#StartupLife", "#BuildInPublic", "#AIAgents"]})
        reply = {"shorts": [{"key": "k-01", "candidates": [{"title": "  We're like pitbulls on kittens!  "}, {"title": "Behind you"}],
                             "hookSeconds": 8.5, **given, "hashtags": ["#AICoding"]}]}
        done = mock.Mock(returncode=0, stdout=json.dumps({"content": json.dumps(reply)}), stderr="")
        with tempfile.TemporaryDirectory(prefix="shorts-flagged-") as folder:
            cfg = make_config(Path(folder))[0]
            with mock.patch.object(clip_job.subprocess, "run", return_value=done) as run:
                result = clip_job.call_copy_model(cfg, SID, "system", "prompt")
        self.assertEqual(result["k-01"], {"candidates": ["We're like pitbulls on kittens!", "Behind you"], "hookSeconds": 8.5,
                                          **given, "oldFields": ["hashtags"]})
        payload = json.loads(run.call_args.kwargs["input"])["payload"]
        item = payload["response_format"]["json_schema"]["schema"]["properties"]["shorts"]["items"]
        self.assertEqual(sorted(item["properties"]),
                         ["alsoBusiness", "awayPremise", "candidates", "clipType", "hookSeconds", "key", "tiktok", "youtube"],
                         "no caption, top-level description or top-level hashtags to write")
        self.assertEqual(item["required"], ["key", "candidates", "awayPremise", "clipType", "alsoBusiness", "youtube", "tiktok"])
        youtube, tiktok = item["properties"]["youtube"], item["properties"]["tiktok"]
        self.assertEqual((sorted(youtube["properties"]), youtube["required"]),
                         (["description", "hashtags", "pinnedComment"], ["description", "hashtags"]))
        self.assertEqual((sorted(tiktok["properties"]), tiktok["required"]), (["hashtags", "hook", "question"], ["hook", "hashtags"]))
        self.assertFalse(youtube["additionalProperties"] or tiktok["additionalProperties"] or item["additionalProperties"])
        self.assertEqual(item["properties"]["candidates"]["items"]["properties"], {"title": {"type": "string"}})
        self.assertEqual(payload["messages"][1]["content"], "prompt", "no frames: the user message is plain text")

    def test_the_stored_texts_are_each_platforms_own_words_plus_its_hashtags(self):
        with tempfile.TemporaryDirectory(prefix="shorts-flagged-") as folder:
            tmp = Path(folder)
            (tmp / "voice.md").write_text("voice\n", encoding="utf-8")
            cfg = make_config(tmp)[0]
            media = Path(cfg["mediaRoot"]) / SID
            media.mkdir(parents=True)
            clip = {"key": "k-01", "videoPath": str(media / "k-01.mp4"), "startMs": 0, "endMs": 40000, "durationMs": 40000,
                    "score": 80, "transcript": "words", "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                    "copyNote": None, "copyAttempts": 0, "scheduledFor": None, "recordId": None, "hookSeconds": None,
                    "brand": {"state": "pending"}, "held": None}
            with state.ledger_update(cfg) as ledger:
                state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
            reply = {"shorts": [{"key": "k-01", "candidates": [{"title": "We're like pitbulls on kittens!"}], "hookSeconds": 9,
                                 **words()}]}
            done = mock.Mock(returncode=0, stdout=json.dumps({"content": json.dumps(reply)}), stderr="")

            def run(command, *args, **kwargs):  # the copy helper is faked; the title-fit helper stays real
                return done if Path(command[1]).name == "copy_llm.py" else REAL_RUN(command, *args, **kwargs)

            with mock.patch.object(clip_job.subprocess, "run", side_effect=run), \
                    mock.patch.object(clip_job, "score_text", return_value=(8, [])):
                clip_job.write_copy(cfg, SID)
            saved = state.read_ledger(cfg)["sources"][SID]["clips"][0]
        # the title is the YouTube title and the hook card; each platform's post text is its own words
        self.assertEqual((saved["title"], saved["content"], saved["tiktokContent"], saved["held"], saved["onVideoTitle"]),
                         ("We're like pitbulls on kittens!", youtube_post(words()), tiktok_post(words()), None,
                          "We're like pitbulls on kittens!"))
        self.assertEqual(saved["content"], "One bad push took the whole site down for a minute.\nThe fix was a single missing line.\n"
                                           "#AICoding #Debugging #BuildInPublic")

    def test_the_prompt_asks_for_each_platforms_own_words_and_code_builds_the_post_texts(self):
        system, _prompt = clip_job.copy_prompt("voice", "Stream A", [{"key": "k-01", "durationMs": 35633, "transcript": "x"}], {},
                                               library=LIBRARY)
        lowered = system.lower()
        for gone in ("open with", "same words", "260", "100 to", "caption: at most", "280", "no separate caption to write"):
            self.assertNotIn(gone, lowered)
        self.assertIn("Neither platform ever gets the other's words.", system)
        # the reply example is the reply contract (BRIEF.md): awayPremise, a youtube block with the
        # library set for its clip type and an optional pinned comment, a tiktok block with one more library tag
        example, _end = json.JSONDecoder().raw_decode(system.split("Reply with JSON only:")[1].lstrip())
        (short,) = example["shorts"]
        self.assertEqual(sorted(short), ["alsoBusiness", "awayPremise", "candidates", "clipType", "hookSeconds", "key", "tiktok",
                                         "youtube"])
        self.assertEqual((short["awayPremise"], short["clipType"], short["alsoBusiness"], short["candidates"]),
                         (False, "coding", False, [{"title": "..."}]))
        coding = ["#AICoding", "#Debugging", "#BuildInPublic"]
        self.assertEqual(short["youtube"], {"description": "...", "hashtags": coding, "pinnedComment": "..."})
        self.assertEqual(sorted(short["tiktok"]), ["hashtags", "hook", "question"])
        self.assertEqual(short["tiktok"]["hashtags"][:3], coding)
        self.assertEqual(len(short["tiktok"]["hashtags"]), 4)
        extra = short["tiktok"]["hashtags"][3]
        self.assertIn(extra, clip_job.extra_tags(LIBRARY))
        self.assertNotEqual(extra, LIBRARY["businessTag"], "the away rule: the business tag is never an extra")

    def test_the_title_rules_ask_for_a_title_that_is_true_and_makes_sense_alone_and_carry_no_formula(self):
        system, _prompt = clip_job.copy_prompt("", "Stream A", [{"key": "k-01", "durationMs": 35633, "transcript": "x"}], {},
                                               library=LIBRARY)
        (rule,) = [line for line in system.splitlines() if line.startswith("- A viewer who has not seen the short")]
        self.assertIn("understand the title on its own", rule)
        self.assertIn("never promise what the short does not show", rule)
        self.assertLessEqual(len(re.findall(r"[.!?](?:\s|$)", rule)), 2)
        for formula in ("is its punchline line", "payoff line", "earned-hook", "tricked"):
            self.assertNotIn(formula, system, "the built-in prompt carries no writing formula: taste is the creator's own")

    def test_a_retry_shows_the_model_its_title_and_what_failed_not_a_caption(self):  # the tags are the short's
        # a candidate's own problems come back per title; the short's words' problems come back once
        last = {"k-01": [{"title": "Old title", "caption": "Old title\n#AICoding #Debugging #BuildInPublic",
                          "titleProblems": ["the title has an earnings promise"],
                          "targets": {"problems": ["the TikTok hook is the YouTube description (each platform gets its own words)"]}},
                         {"title": "Other title", "caption": "Other title\n#AICoding #Debugging #BuildInPublic", "titleProblems": [],
                          "targets": {"problems": ["the TikTok hook is the YouTube description (each platform gets its own words)"]}}]}
        _system, prompt = clip_job.copy_prompt("voice", "Stream A", [{"key": "k-01", "durationMs": 35633, "transcript": "x"}], last,
                                               library=LIBRARY)
        self.assertIn("Your last candidate for k-01 failed a check.", prompt, "only the failing title is shown")
        self.assertIn('- "Old title": the title has an earnings promise', prompt)
        self.assertNotIn('"Other title"', prompt)
        self.assertNotIn("Old title\n#", prompt)
        self.assertEqual(prompt.count("the TikTok hook is the YouTube description"), 1)
        self.assertIn("The awayPremise, clip type, YouTube words or TikTok words you gave k-01 failed a check. Write them again, "
                      "fixing this: the TikTok hook is the YouTube description", prompt)


class FlaggedWordMatchingTest(unittest.TestCase):
    def test_every_variant_in_the_list_is_caught_in_a_title_and_a_caption(self):
        for text in CAUGHT:
            for kind in ("title", "caption"):
                with self.subTest(text=text, kind=kind):
                    found = flagged(text, kind)
                    self.assertEqual(len(found), 1, found)
                    self.assertTrue(found[0].startswith(clip_job.FLAGGED_WORD_PROBLEM), found)
                    self.assertTrue(found[0].endswith(f"(in the {kind})"), found)

    def test_look_alikes_do_not_trip_it(self):
        for text in LOOK_ALIKES:
            with self.subTest(text=text):
                self.assertEqual(flagged(text), [])

    def test_a_hyphen_a_space_and_the_joined_form_are_the_same_phrase(self):
        words = frozenset({"frob nicate"})
        for text in ("frob nicate", "frob-nicate", "Frob   Nicate", "frob\u2014nicate", "frob'nicate"):
            self.assertEqual(len(flagged(text, words=words)), 1, text)
        self.assertEqual(flagged("frobnicate", words=words), [], "the joined form is its own line")
        self.assertEqual(len(flagged("frobnicate", words=frozenset({"frobnicate"}))), 1)

    def test_the_message_names_the_word_as_written_so_the_model_can_rewrite(self):
        self.assertEqual(flagged("It was Self-Harm again"),
                         [f"{clip_job.FLAGGED_WORD_PROBLEM}: Self-Harm (in the title)"])
        self.assertEqual(len(flagged("suicide, suicide and SUICIDE")), 1, "one problem per distinct word")
        self.assertEqual(len(flagged("suicide and self harm")), 2)

    def test_a_flagged_word_is_never_fixed_by_starring_it_in_code(self):
        self.assertIn("do not mask", clip_job.FLAGGED_WORD_PROBLEM)
        self.assertEqual(flagged("s**c*d*"), [], "a starred form splits into pieces off the list; the prompt forbids it")

    def test_no_list_means_nothing_to_check_and_the_list_is_data_not_code(self):
        self.assertEqual(clip_job.copy_rule_problems("suicide", "title"), [])
        source = Path(clip_job.__file__).read_text(encoding="utf-8").lower()
        for entry in FLAGGED:
            self.assertNotIn(entry, source, "no flagged word is hard-coded in clip_job.py")

    def test_check_copy_fails_a_flagged_word_in_the_title_or_the_caption(self):
        for title, caption in (("It was suicide", tagged("Fine caption.")), ("Fine title", tagged("It was self-harm.")),
                               ("self harm", tagged("self harm"))):
            with self.subTest(title=title):
                result = clip_job.check_copy(title, caption, None, HARD, FLAGGED, CODING)
                self.assertTrue(any(clip_job.FLAGGED_WORD_PROBLEM in p for p in result["problems"]), result["problems"])
                self.assertGreater(result["hard"], 0, "a hard failure: it holds the clip if it is never rewritten")
        clean = clip_job.check_copy("The fix landed", tagged("Fine caption."), None, HARD, FLAGGED, CODING)
        self.assertEqual(clean["problems"], [])


class WriteCopyFlaggedWordsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-flagged-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        self.cfg = make_config(self.tmp)[0]
        media = Path(self.cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        clip = {"key": "k-01", "videoPath": str(media / "k-01.mp4"), "startMs": 0, "endMs": 40000, "durationMs": 40000,
                "score": 80, "transcript": "words", "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                "copyNote": None, "copyAttempts": 0, "scheduledFor": None, "recordId": None, "hookSeconds": None,
                "brand": {"state": "pending"}, "held": None}
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])

    def run_copy(self, replies, cfg=None):
        writer, calls = fake_copy_writer(replies)
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(cfg or self.cfg, SID)
        return state.read_ledger(cfg or self.cfg)["sources"][SID]["clips"][0], calls

    def test_a_flagged_title_is_sent_back_with_the_reason_and_the_rewrite_is_kept(self):
        clip, calls = self.run_copy([{"*": ("The self-destruct is suicide", DESCRIPTION, 4)},
                                     {"*": ("The self-destruct button", DESCRIPTION, 4)}])
        self.assertEqual(len(calls), 2)
        self.assertIn(f"{clip_job.FLAGGED_WORD_PROBLEM}: suicide (in the title)", calls[1]["prompt"])
        self.assertEqual((clip["title"], clip["content"], clip["copyAttempts"], clip["held"]),
                         ("The self-destruct button", youtube_content(DESCRIPTION), 2, None))
        log = (state.logs_dir(self.cfg) / f"{SID}.copy.log").read_text(encoding="utf-8")
        self.assertIn("k-01: algorithm-flagged word", log)

    def test_a_flagged_word_only_in_the_description_is_rejected_too(self):
        clip, calls = self.run_copy([{"*": ("A fine title", "The joke was self harm, sadly.", 4)},
                                     {"*": ("A fine title", "The joke was fine, sadly enough.", 4)}])
        self.assertEqual(len(calls), 2)
        self.assertIn(f"{clip_job.FLAGGED_WORD_PROBLEM}: self harm (in the description)", calls[1]["prompt"])
        self.assertEqual((clip["content"], clip["held"]), (youtube_content("The joke was fine, sadly enough."), None))

    def test_a_flagged_word_in_the_tiktok_words_is_sent_back_and_then_holds_the_whole_clip(self):
        # TikTok's texts get the same word checks; TikTok has no fallback, so a word never removed holds
        # the clip on both platforms
        bad = {"candidates": ["A fine title"], "hookSeconds": 4,
               **words(tiktok={"hook": "The self harm joke nobody saw coming"})}
        clip, calls = self.run_copy([{"*": bad}] * 3)
        self.assertEqual(len(calls), 3)
        self.assertIn(f"{clip_job.FLAGGED_WORD_PROBLEM}: self harm (in the TikTok hook)", calls[1]["prompt"])
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertIn(f"{clip_job.FLAGGED_WORD_PROBLEM}: self harm (in the TikTok hook)", clip["held"]["why"])
        # kept on the held clip for the creator to see, like its title and YouTube text (a held clip is never queued)
        self.assertEqual((clip["content"], clip["tiktokContent"]), (youtube_post(bad), tiktok_post(bad)))

    def test_a_word_that_is_never_removed_is_held_after_the_third_try(self):
        title = "Selfharm joke"
        clip, calls = self.run_copy([{"*": (title, DESCRIPTION, 4)}] * 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertIn(clip_job.FLAGGED_WORD_PROBLEM, clip["held"]["why"])

    def test_the_list_comes_from_the_configs_flaggedWordsPath(self):
        other = self.tmp / "other-flagged.txt"
        other.write_text("frobnicate\n", encoding="utf-8")
        cfg = make_config(self.tmp, flaggedWordsPath=str(other))[0]
        clip, calls = self.run_copy([{"*": ("Why suicide is not on this list", DESCRIPTION, 4)}], cfg)
        self.assertEqual((len(calls), clip["held"]), (1, None), "suicide is not on this list, so it passes")
        with state.ledger_update(cfg) as ledger:
            ledger["sources"][SID]["clips"][0].update(title=None, content=None, copyAttempts=0, hookSeconds=None)
        clip, calls = self.run_copy([{"*": ("Why I frobnicate", DESCRIPTION, 4)}, {"*": ("Why I tinker", DESCRIPTION, 4)}], cfg)
        self.assertEqual((len(calls), clip["title"]), (2, "Why I tinker"))

    def test_a_missing_or_empty_list_stops_the_copy_step_before_any_model_call(self):
        for content in (None, "\n# nothing\n"):
            path = self.tmp / "flagged.txt"
            path.unlink(missing_ok=True)
            if content is not None:
                path.write_text(content, encoding="utf-8")
            cfg = make_config(self.tmp, flaggedWordsPath=str(path))[0]
            writer, calls = fake_copy_writer([{"*": ("Title", DESCRIPTION, 4)}])
            with mock.patch.object(clip_job, "call_copy_model", writer):
                with self.assertRaisesRegex(clip_job.JobError, "algorithm-flagged words list is (missing|empty)"):
                    clip_job.write_copy(cfg, SID)
            self.assertEqual(calls, [])

    def test_the_config_requires_an_absolute_flaggedWordsPath(self):
        for bad in ("relative/words.txt", 7):  # empty means that check is off
            with self.subTest(bad=bad), self.assertRaises(state.ConfigError):
                make_config(self.tmp, flaggedWordsPath=bad)


class LoadFlaggedWordsTest(unittest.TestCase):
    def test_the_loader_lowercases_keeps_phrases_and_skips_blanks_and_comments(self):
        with tempfile.TemporaryDirectory(prefix="shorts-flagged-") as folder:
            path = Path(folder) / "words.txt"
            path.write_text("# a comment\n\nSelf Harm\n  self-harm  \nSelfHarm\n", encoding="utf-8")
            self.assertEqual(clip_job.load_flagged_words(path), frozenset({"self harm", "self-harm", "selfharm"}))

    def test_a_missing_empty_or_wordless_list_fails_with_a_retryable_error(self):
        with tempfile.TemporaryDirectory(prefix="shorts-flagged-") as folder:
            path = Path(folder) / "words.txt"
            for content in ("", "\n# only a comment\n\n", "---\n***\n"):
                path.write_text(content, encoding="utf-8")
                with self.subTest(content=content), self.assertRaises(clip_job.JobError) as caught:
                    clip_job.load_flagged_words(path)
                self.assertIn("algorithm-flagged words list is empty", caught.exception.reason)
                self.assertFalse(caught.exception.skip)
            with self.assertRaisesRegex(clip_job.JobError, "algorithm-flagged words list is missing"):
                clip_job.load_flagged_words(Path(folder) / "absent.txt")

    def test_an_entry_the_bridge_would_refuse_fails_here_before_any_model_call(self):
        with tempfile.TemporaryDirectory(prefix="shorts-flagged-") as folder:
            path = Path(folder) / "words.txt"
            path.write_text("fine\n" + "x" * (clip_job.MAX_MASK_WORD_CHARS + 1) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(clip_job.JobError, "over 64 characters"):
                clip_job.load_flagged_words(path)

    def test_the_shipped_config_names_the_list_next_to_the_hard_words(self):
        cfg = json.loads((clip_job.HERE / "config.example.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(cfg["flaggedWordsPath"]).name, "flagged-words.txt")
        self.assertEqual(Path(cfg["flaggedWordsPath"]).parent, Path(cfg["hardWordsPath"]).parent)

    def test_the_fixture_is_the_small_example_list(self):
        self.assertEqual(len(FLAGGED), 11)
        self.assertTrue({"suicide", "self harm", "self-harm", "selfharm"} <= FLAGGED)


class PreflightFlaggedWordsTest(unittest.TestCase):
    """A fresh job checks the flagged list before it downloads or clips anything, like the hard-words list."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-preflight-flagged-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")

    def test_a_fresh_job_with_a_missing_or_empty_list_never_reaches_the_download_or_the_bridge(self):
        for mode, content in (("missing", None), ("empty", "\n# nothing\n")):
            with self.subTest(list=mode):
                folder = self.tmp / mode
                folder.mkdir()
                path = folder / "flagged.txt"
                if content is not None:
                    path.write_text(content, encoding="utf-8")
                cfg = make_config(folder, flaggedWordsPath=str(path))[0]
                obtain, bridge, writer = mock.Mock(), mock.Mock(), mock.Mock()
                with mock.patch.object(clip_job, "obtain_source", obtain), mock.patch.object(clip_job, "run_bridge", bridge), \
                        mock.patch.object(clip_job, "call_copy_model", writer), \
                        mock.patch.object(clip_job, "write_claude_wrapper", mock.Mock()) as wrapper, \
                        mock.patch.object(clip_job, "probe", mock.Mock()) as probe:
                    self.assertEqual(clip_job.run(cfg, SOURCE, out=lambda _line: None), 1, "a retryable failure, not a skip")
                for fake in (obtain, bridge, writer, wrapper, probe):
                    fake.assert_not_called()
                entry = state.read_ledger(cfg)["sources"][SID]
                self.assertEqual((entry["state"], entry.get("clips", [])), ("retry", []))
                self.assertRegex(entry["error"], f"algorithm-flagged words list is {mode}")
                self.assertFalse(state.work_dir(cfg, SID).exists(), "nothing was downloaded or created")
                self.assertFalse((state.logs_dir(cfg) / f"{SID}.claude-calls.log").exists())

    def test_a_fresh_job_with_good_lists_still_starts_the_download(self):
        cfg = make_config(self.tmp)[0]
        obtain = mock.Mock(side_effect=clip_job.JobError("stop at the download for this test"))
        with mock.patch.object(clip_job, "obtain_source", obtain):
            self.assertEqual(clip_job.run(cfg, SOURCE, out=lambda _line: None), 1)
        obtain.assert_called_once()


class BurnedCaptionMaskingTest(unittest.TestCase):
    """The job hands both lists to the engine as `caption_mask_words`; the engine stars them out of the burned
    captions. The last test runs the real engine code in the engine's venv with the job's own word list."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-mask-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = make_config(self.tmp)[0]

    def test_the_mask_list_is_both_lists_sorted(self):
        words = clip_job.caption_mask_words(HARD, FLAGGED)
        self.assertEqual(words, sorted(HARD | FLAGGED))
        self.assertTrue({"fuck", "suicide", "self harm", "self-harm", "selfharm"} <= set(words))

    def test_the_bridge_job_carries_caption_mask_words(self):
        config = clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8, ["suicide", "self harm"])
        self.assertEqual(config["caption_mask_words"], ["suicide", "self harm"])
        self.assertEqual(clip_job.bridge_config("yt-x-p0", Path("/v.mp4"), Path("/out"), Path("/claude"), 8)["caption_mask_words"], [])
        self.assertEqual(config["contract_version"], 2, "caption_mask_words is an optional field: no contract bump")

    def test_run_bridge_sends_the_lists_from_the_config(self):
        seen = []

        def stop(*args, **kwargs):
            seen.append(args)
            raise clip_job.JobError("stop here")

        with mock.patch.object(clip_job, "bridge_config", side_effect=stop), self.assertRaises(clip_job.JobError):
            clip_job.run_bridge(self.cfg, SID, 0, self.tmp / "v.mp4", self.tmp / "claude")
        words = seen[0][5]
        self.assertTrue({"fuck", "shit", "suicide", "self-harm", "self harm", "selfharm"} <= set(words), words)

    def test_an_engine_without_caption_masking_stops_the_job_before_any_model_call(self):
        # An older engine would ignore the field and burn hard and flagged words into the captions.
        with tempfile.TemporaryDirectory(prefix="shorts-old-engine-") as empty, \
                mock.patch.object(clip_job, "CAPTION_MASKING", Path(empty) / "caption_masking.py"), \
                mock.patch.object(clip_job, "require_brand_look"), \
                mock.patch.object(clip_job, "probe", side_effect=clip_job.JobError("probe was reached")), \
                self.assertRaises(clip_job.JobError) as caught:
            clip_job.clip_source({"dataDir": "/nonexistent"}, "yt-x", Path("/nonexistent.mp4"))
        self.assertIn("doesn't have caption word masking yet", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry after the fork is installed must work")

    def test_a_flagged_word_in_the_transcript_is_masked_in_the_burned_captions(self):
        words = clip_job.caption_mask_words(HARD, FLAGGED)
        tokens = ["the", "self-destruct", "was", "suicide", "no", "self", "harm", "intended", "myself", "harmless",
                  "and", "selfharm", "oh", "fuck", "it", "class"]
        done = subprocess.run([str(clip_job.ENGINE_PYTHON), str(MASK_PROBE)], capture_output=True, text=True, timeout=120,
                              input=json.dumps({"engine": str(clip_job.ENGINE_DIR / "engine"), "words": words, "tokens": tokens}),
                              env=state.child_env())
        self.assertEqual(done.returncode, 0, done.stderr)
        result = json.loads(done.stdout)
        self.assertEqual(result["words"], ["the", "self-destruct", "was", "s**c*d*", "no", "s*lf", "h*rm", "intended", "myself",
                                           "harmless", "and", "s*lfh*rm", "oh", "f*ck", "it", "class"])
        self.assertEqual(result["text"], "the self-destruct was s**c*d* no s*lf h*rm intended myself harmless and s*lfh*rm oh f*ck it class")
        self.assertEqual(result["untouched"], tokens, "the real words are never changed in place")


if __name__ == "__main__":
    unittest.main()
