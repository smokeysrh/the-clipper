"""Tests for the description every new Short gets of its own.

The rules are R1 to R9 (the description is its own line; its length and lines; no title repeat; the text checks; no
engagement bait; the post text; the fallback; the format; the pass/fail list). Each rule has its own tests below; the
pass/fail fixtures are the R9 list word for word. The pure checks (check_description,
check_targets, check_candidate, description_fallback) run with the humanizer stubbed except where a test says it uses
the real scorer; the job tests run write_copy through a real scripted writer program (command_writer.py). No model, queue, ledger or media is touched.

The description lives in each moment's `youtube` block and has three rules of its own:
rules: 20 to 160 characters (was 120), 1 or 2 lines with a single plain new line between them (was one paragraph),
and no question mark: the viewer's question goes in `youtube.pinnedComment`, which the creator types as the first comment.
The R9 "must pass" questions therefore fail only that rule now, and pass as pinned comments.
"""

from __future__ import annotations

import unittest
import re
from datetime import datetime, timezone
from unittest import mock

import shutil

from command_writer import (GOOD_DESCRIPTION, GOOD_TITLE, NO_DESCRIPTION, PROMISE_TITLE, CommandJobCase, reply_of, short)
from stream_fixtures import FIXTURES, GOOD_WORDS, state, tiktok_post, words
from test_clip_job import LIBRARY, SID

import clip_job

HARD = clip_job.load_hard_words(FIXTURES / "hard-words.txt")
FLAGGED = clip_job.load_flagged_words(FIXTURES / "algo-flagged-words.txt")
OTHER_TITLE = "A title that shares nothing"
TAG_LINE = "#AICoding #Debugging #BuildInPublic"  # the library's "coding" set, what moment() replies
TOO_LONG = clip_job.DESCRIPTION_MAX_CHARS + 14  # a description length over the  ceiling (160)
NO_QUESTION = ("description: no question mark (the viewer's question goes in youtube.pinnedComment, for the creator to type "
               "as the first comment)")

# the writer's R9 "must pass" list (six descriptions, then eight more), with the Short's title where it matters.
MUST_PASS = [
    ("Roasted by my own AI. What would your out-of-office say if it told the truth?", "My AI made me the intern"),
    ("Nothing humbles you like your own AI handing out job titles. What would yours call you?", "My AI made me the intern"),
    ("Caught my AI about to redo 40 minutes of work every night. Do you check your AI's logic or let it cook?",
     "Think AI works it all out on its own? Watch this"),
    ("I've been burned enough times that I always ask. What do you check before you trust AI with a job?",
     "Think AI works it all out on its own? Watch this"),
    ("One stuck thing can freeze every other plan you have. What's the one holding you up?", "Don't let three years pass"),
    ("What's the one thing you're waiting on before you go build the rest?", "Don't let three years pass"),
    ("Roasted by my own AI. Like that old out to lunch sign. What would yours say?", "My AI made me the intern"),
    ("I'd like to see you try this with your own AI. What would you hand it first?", "My AI made me the intern"),
    ("Follow along as I build a business with an AI squad, one fix at a time.", "Shipping day"),
    ("What would your week look like if AI ran it? Be honest.", "Shipping day"),
    ("What would you save if your AI deleted everything?", "Shipping day"),
    ("Who would you follow for advice on building with AI?", "Shipping day"),
    ("My AI CEO said it was DONE. Would you trust that?", "Shipping day"),
    ("I left a comment in the code and my AI ignored it. Ever been ghosted by a tool?", "Shipping day"),
]
# ... and the R9 "must fail" list, each with the rule that has to be the reason.
MUST_FAIL = [
    ("My AI made me the intern", "My AI made me the intern", "repeats the title"),
    ("My AI made me the intern. What would yours make you?", "My AI made me the intern", "repeats the title"),
    ("Comment YES if your AI roasted you too", "Shipping day", "engagement bait"),
    ("Comment below if this happened to you", "Shipping day", "engagement bait"),
    ("Let me know in the comments what you would do", "Shipping day", "engagement bait"),
    ("Like if you check your AI's work every time", "Shipping day", "engagement bait"),
    ("Like this if your AI ever roasted you too", "Shipping day", "engagement bait"),
    ("Follow for part 2 of the build", "Shipping day", "engagement bait"),
    ("Follow me for more of this build", "Shipping day", "engagement bait"),
    ("Tag a friend who needs to hear this one", "Shipping day", "engagement bait"),
    ("Send this to someone who keeps waiting on one thing", "Shipping day", "engagement bait"),
    ("Share this with someone who needs to hear it", "Shipping day", "engagement bait"),
    ("Drop a comment if this was you last week", "Shipping day", "engagement bait"),
    ("Double tap if you check your AI every time", "Shipping day", "engagement bait"),
    ("Full build on my channel, link in bio", "Shipping day", "engagement bait"),
    ("Subscribe for more of the build every week", "Shipping day", "engagement bait"),
    ("Built this at 3am and it still broke on me", "Shipping day", "clock time"),
    ("Shipped it tonight and it finally worked out", "Shipping day", "day word"),
    ("It works \u2014 finally, after all that", "Shipping day", "dash"),
    ("Wait for it... the AI had other plans", "Shipping day", "ellipsis"),
    ("Roasted by my own AI \U0001F602 What would yours say about you?", "Shipping day", "emoji"),
    ("Who else has been here?? Tell me straight up", "Shipping day", "run of ! or ?"),
    ("This was SO BAD and I LOVED every second of it", "Shipping day", "words in capitals"),
    ("Roasted by my own AI.\nWhat would yours say about you?", "Shipping day", "no question mark"),
    ("Roasted by my own AI.\nIt had notes.\nSo many notes.", "Shipping day", "at most 2 lines"),
    ("My #1 rule with AI agents is to ask first", "Shipping day", "has a #"),
    ("Short one?", "Shipping day", "10 characters, min 20"),
    ("a" * 161, "Shipping day", "161 characters, max 160"),  # the ceiling is 160
]


def stub_humanizer(text: str) -> tuple[int, list[str]]:
    """A humanizer that scores a text containing 'slop-marker' 40 and everything else 4."""
    return (40, ["rhythm"]) if "slop-marker" in text else (4, [])


def check(text: object, *titles: str) -> dict:
    return clip_job.check_description(text, list(titles) or [OTHER_TITLE], HARD, FLAGGED)


def pinned(text: object, *titles: str) -> dict:
    """the same text checks on a pinned comment, where the viewer's question lives."""
    return clip_job.check_text(text, clip_job.PINNED_COMMENT_RULE, list(titles) or [OTHER_TITLE], HARD, FLAGGED)


def candidate(title: str, reply: dict | None = None) -> dict:
    """one title with a moment's words (GOOD_WORDS unless given), the way both engines judge it: the
    moment's words once (check_targets), then the title with them (check_candidate)."""
    targets = clip_job.check_targets(clip_job.moment_words(reply or words()), [title], LIBRARY, HARD, FLAGGED)
    return clip_job.check_candidate(title, None, targets, HARD, FLAGGED)


def hard_text(result: dict) -> str:
    return " | ".join(result["hardProblems"])


class StubbedHumanizer(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(clip_job, "score_text", side_effect=stub_humanizer)
        patcher.start()
        self.addCleanup(patcher.stop)


class R9FixturesTest(unittest.TestCase):
    """the writer's own fixtures. The "must pass" list runs on the real humanizer, so it proves the 29 ceiling too."""

    def test_every_must_pass_description_passes_every_check_but_card_2838s_question_rule(self):
        for text, title in MUST_PASS:
            with self.subTest(text=text):
                result = check(text, title)
                # a question no longer goes in the description; that is the only rule the list now fails
                self.assertEqual(result["hardProblems"] + result["softProblems"], [NO_QUESTION] if "?" in text else [])
                self.assertEqual(result["blocking"], "?" in text)
                self.assertLessEqual(result["score"], clip_job.SLOP_MAX)

    def test_every_must_pass_question_passes_as_a_pinned_comment(self):  # where the question lives now
        with mock.patch.object(clip_job, "score_text", side_effect=stub_humanizer):
            for text, title in MUST_PASS:
                with self.subTest(text=text):
                    self.assertEqual(pinned(text, title)["hardProblems"], [])

    def test_every_must_fail_description_fails_for_the_named_rule(self):
        with mock.patch.object(clip_job, "score_text", side_effect=stub_humanizer):
            for text, title, rule in MUST_FAIL:
                with self.subTest(text=text):
                    result = check(text, title)
                    self.assertTrue(result["blocking"])
                    self.assertIn(rule, hard_text(result))

    def test_the_fixture_counts_are_the_ones_in_part_three(self):
        # 11 pass: 3 picks + the 8 extras; the three-line fixture was added to the 27 that fail
        self.assertEqual((len(MUST_FAIL), len(MUST_PASS)), (28, 14))


class R1MissingTest(StubbedHumanizer):
    def test_a_missing_empty_blank_or_non_string_description_is_missing(self):
        for value in (None, "", "   \n ", 42, ["a description"], {"text": "x"}):
            with self.subTest(value=value):
                result = check(value)
                self.assertEqual(result["hardProblems"], ["description missing"])
                self.assertTrue(result["blocking"])
                self.assertIsNone(result["text"])

    def test_the_reply_keeps_the_words_at_short_level_and_never_rejects_a_short_for_them(self):
        parsed = clip_job.replies_from_items([short("k-01"), short("k-02", description=NO_DESCRIPTION),
                                              short("k-03", description=7)])
        self.assertEqual(set(parsed), {"k-01", "k-02", "k-03"})
        self.assertEqual(parsed["k-01"]["youtube"]["description"], GOOD_DESCRIPTION)  # in the youtube block
        self.assertEqual(parsed["k-01"]["candidates"], [GOOD_TITLE])  # titles only: one set of words per short
        self.assertNotIn("description", parsed["k-02"]["youtube"])
        self.assertEqual(parsed["k-03"]["youtube"]["description"], 7, "kept as given; check_targets judges it")


class R3aLengthTest(StubbedHumanizer):
    def test_twenty_to_one_hundred_sixty_characters(self):  # the ceiling moved from 120 to 160
        for length, ok in ((19, False), (20, True), (160, True), (161, False)):
            with self.subTest(length=length):
                result = check("a" * length)
                self.assertEqual(result["hardProblems"] == [], ok)
        self.assertEqual(check("a" * TOO_LONG)["hardProblems"], [f"description: {TOO_LONG} characters, max 160"])
        self.assertEqual(check("a" * 19)["hardProblems"], ["description: 19 characters, min 20"])
        self.assertEqual((clip_job.DESCRIPTION_MIN_CHARS, clip_job.DESCRIPTION_MAX_CHARS), (20, 160))

    def test_length_is_counted_after_trimming(self):
        self.assertEqual(check("  " + "a" * 20 + " \n")["hardProblems"], [])
        self.assertEqual(check(" " * 5 + "a" * 19 + " " * 5)["hardProblems"], ["description: 19 characters, min 20"])
        self.assertEqual(check("a" * 20)["text"], "a" * 20)

    def test_length_is_the_nfc_string(self):
        decomposed = "e\u0301" * 100  # 200 code points, 100 once composed
        result = check(decomposed)
        self.assertEqual(result["hardProblems"], [])
        self.assertEqual(len(result["text"]), 100)

    def test_the_new_line_between_two_lines_counts_in_the_total(self):  # "characters in all"
        self.assertEqual(check("a" * 80 + "\n" + "b" * 79)["hardProblems"], [])
        self.assertEqual(check("a" * 80 + "\n" + "b" * 80)["hardProblems"], ["description: 161 characters, max 160"])


class R3bLinesTest(StubbedHumanizer):
    """1 or 2 lines with a single plain new line between them (it was one paragraph)."""

    def test_two_lines_with_one_plain_new_line_pass(self):
        self.assertEqual(check("a" * 12 + "\n" + "b" * 12)["hardProblems"], [])
        self.assertEqual(check(GOOD_DESCRIPTION)["hardProblems"], [], "the shared fixture is two lines")

    def test_any_other_line_break_a_blank_line_or_a_third_line_fails(self):
        two = "description: at most 2 lines, with a single plain new line between them (no blank line)"
        for separator in ("\r", "\r\n", "\u2028", "\u2029", "\x85", "\x0b", "\n\n", "\n \n"):
            with self.subTest(separator=repr(separator)):
                self.assertIn(two, check("a" * 12 + separator + "b" * 12)["hardProblems"])
        self.assertIn(two, check("a" * 12 + "\n" + "b" * 12 + "\n" + "c" * 12)["hardProblems"])

    def test_a_trailing_line_break_is_trimmed_not_a_second_line(self):
        self.assertEqual(check("I would hand it the boring part first.\n")["hardProblems"], [])


class R3cTitleRepeatTest(StubbedHumanizer):
    def test_a_description_equal_to_a_title_fails_whatever_its_length(self):
        self.assertIn("repeats the title", clip_job.title_repeat_problem("Three tries", ["Three tries"]) or "")
        self.assertIn("repeats the title", hard_text(check("My AI made me the intern", "My AI made me the intern")))

    def test_equal_ignores_case_punctuation_apostrophes_and_spacing(self):
        title = "Don't let three years pass"
        for text in ("dont let three years pass!", "DON\u2019T  LET three-years pass.", "\u201cDon't let three years pass\u201d"):
            with self.subTest(text=text):
                self.assertIn("repeats the title", hard_text(check(text, title)))

    def test_containing_a_title_of_four_or_more_words_fails(self):
        result = check("My AI made me the intern. What would yours make you?", "My AI made me the intern")
        self.assertIn("repeats the title \"My AI made me the intern\"", hard_text(result))
        self.assertIn("repeats the title", hard_text(check("So true: don\u2019t let three years pass, ever.", "Don't let three years pass")))
        self.assertIn("repeats the title", hard_text(check("Roasted by my own AI.\nMy AI made me the intern, again.",
                                                           "My AI made me the intern")), "on either line")

    def test_a_shorter_title_may_sit_inside_a_description_but_never_equal_it(self):
        title = "Three tries"  # two words
        self.assertIsNone(clip_job.title_repeat_problem("It took three tries and then it worked.", [title]))
        self.assertIsNotNone(clip_job.title_repeat_problem("three tries", [title]))
        three_words = "Three more tries"
        self.assertIsNone(clip_job.title_repeat_problem("It took three more tries and then it worked.", [three_words]))

    def test_shared_words_are_fine_and_only_a_whole_title_is_blocked(self):
        self.assertEqual(check("Roasted by my own AI. Yours would be kinder.", "My AI made me the intern")["hardProblems"], [])
        self.assertIsNone(clip_job.title_repeat_problem("the bot rewrote the menus again", ["the bot rewrote the menu"]))  # word edge

    def test_every_candidate_title_is_checked_not_only_the_queued_one(self):
        titles = ["I broke the deploy and fixed it live", "Fixed it live in front of everyone"]
        result = check("Honestly, fixed it live in front of everyone is my worst habit.", *titles)
        self.assertIn("Fixed it live in front of everyone", hard_text(result))

    def test_the_comparison_is_nfkc(self):
        self.assertIn("repeats the title", hard_text(check("My AI made me the intern", "\uff2dy \uff21\uff29 made me the intern")))


class R3dTitleTextChecksTest(StubbedHumanizer):
    """Every text check the title gets today also runs on the description."""

    def test_each_title_check_fails_a_description(self):
        cases = {
            "a link or web address": "Full build lives at example.com for anyone curious",
            "a clock time or a day word": "I shipped that fix around 3:15 and it held up",
            "an earnings promise": "Guaranteed money from this AI build, would you try it?",
            "an ellipsis or an arrow": "Wait for it\u2026 the AI had other plans for me",
            "a dash used as punctuation": "It works - finally, after all that mess",
            "an emoji or symbol": "My AI fixed it and I cried \U0001F602 What about yours?",
            "hard swear word must be masked": "What the fuck did my AI just do to me?",
            "algorithm-flagged word": "Talking about suicide and AI builds, ever been there?",
        }
        for rule, text in cases.items():
            with self.subTest(rule=rule):
                self.assertIn(rule, hard_text(check(text)))
        for day in ("today", "tonight", "yesterday", "midnight", "all night", "while you sleep"):
            with self.subTest(day=day):
                self.assertIn("a clock time or a day word", hard_text(check(f"My AI kept going {day} and I watched it")))
        self.assertIn("a dash used as punctuation", hard_text(check("It works \u2014 finally, after all that mess")))
        self.assertIn("an ellipsis or an arrow", hard_text(check("My AI fixed it -> then broke it again")))

    def test_a_masked_hard_word_and_money_as_a_subject_pass(self):
        self.assertEqual(check("What the f*ck did my AI just do to me.")["hardProblems"], [])
        self.assertEqual(check("My AI cost real money this month. I track mine now.")["hardProblems"], [])

    def test_ai_replacing_people_is_a_warning_and_goes_the_warning_note_path(self):
        result = check("My AI will replace your whole staff someday. I would not hire it.")
        self.assertEqual(result["hardProblems"], [])
        self.assertEqual(result["softProblems"], ["the description says or suggests AI replaces people"])
        self.assertFalse(result["blocking"])

    def test_the_humanizer_runs_on_the_description_alone_without_the_hashtag_line(self):
        seen = []
        with mock.patch.object(clip_job, "score_text", side_effect=lambda text: seen.append(text) or (3, [])):
            check(GOOD_DESCRIPTION)
        self.assertEqual(seen, [GOOD_DESCRIPTION])


class R3eSymbolsTest(StubbedHumanizer):
    def test_hash_at_and_angle_brackets_fail(self):
        for text, rule in (("My #1 rule with AI agents is to ask first", "has a #"),
                           ("Ask me anything @someone about building with AI", "has an @"),
                           ("Does 5 > 3 matter when the AI does the math?", "angle bracket"),
                           ("I wrote a <script> and my AI just ran it. Ever?", "angle bracket")):
            with self.subTest(text=text):
                self.assertIn(rule, hard_text(check(text)))


class R3fPunctuationRunTest(StubbedHumanizer):
    def test_a_run_of_two_or_more_bangs_or_question_marks_fails(self):
        for text in ("Who else has been here?? Tell me straight up", "Wait what!! My AI did that for real?",
                     "Really?! Tell me more about how it went", "Okay that was wild!!! Tell me yours too"):
            with self.subTest(text=text):
                self.assertIn("run of ! or ?", hard_text(check(text)))

    def test_single_marks_pass(self):
        self.assertEqual(check("My AI did that! And then it did it again.")["hardProblems"], [])
        # a single question mark is fine where a question belongs, in the pinned comment
        self.assertEqual(pinned("My AI did that! What would you do about it?")["hardProblems"], [])


class R3gCapitalsTest(StubbedHumanizer):
    def test_two_or_more_words_in_capitals_fail(self):
        self.assertIn("3 words in capitals (SO, BAD, LOVED), at most 1",
                      hard_text(check("This was SO BAD and I LOVED every second of it")))

    def test_one_word_in_capitals_and_listed_acronyms_pass(self):
        for text in ("I SHIPPED it and then the AI said ok, go on", "My AI CEO said it was DONE. I did not trust that.",
                     "The API and the GPU and the LLM all broke at once.", "I am done with this build, and so is my AI."):
            with self.subTest(text=text):
                self.assertEqual(check(text)["hardProblems"], [])

    def test_every_listed_acronym_is_exempt(self):
        for acronym in clip_job.DESCRIPTION_ACRONYMS:
            with self.subTest(acronym=acronym):
                self.assertEqual(check(f"My AI and the {acronym} and DONE, all at once.")["hardProblems"], [])

    def test_an_acronym_off_the_list_counts(self):
        self.assertIn("words in capitals", hard_text(check("The DONE button and the NASA logo, what is yours?")))


class R3hEngagementBaitTest(StubbedHumanizer):
    BAIT = ("Comment YES if your AI roasted you too", "comment yes if this happened", "Comment below if this happened to you",
            "Comment down below what you think", "Let me know in the comments what you would do", "Comment \"me\" for the link",
            "Comment 'me' and I will send it", "Drop a comment if this was you last week", "Leave your answer here for me",
            "Leave a take for the AI to read", "Like if you check your AI's work every time", "Like this if your AI roasted you",
            "Share if you agree with this one", "Repost this for more of them", "Save this for later, you will need it",
            "Honest question. Follow for more AI builds", "Follow me for part three", "Follow if you build with AI",
            "Tag a friend who needs to hear this one", "Tag your business partner who does this", "Send this to someone who waits",
            "Share this with a friend who builds", "Part 2 is coming tomorrow morning", "Part two drops after this build",
            "Full build on my channel, link in bio", "Full build in the bio, link in my bio", "Subscribe for more of the build",
            "Giveaway time for the best answer here", "Double tap if you check your AI every time")
    FINE = ("What would you save if your AI deleted everything?", "Who would you follow for advice on building with AI?",
            "I'd like to see you try this with your own AI. What would you hand it first?",
            "Roasted by my own AI. Like that old out to lunch sign. What would yours say?",
            "I left a comment in the code and my AI ignored it. Ever been ghosted by a tool?",
            "Follow along as I build a business with an AI squad, one fix at a time.",
            "What do you share with your team when the AI breaks the build?",
            "Would you pin a release before or after the AI signs off on it?")

    def test_each_bait_phrase_fails(self):
        for text in self.BAIT:
            with self.subTest(text=text):
                self.assertIn("engagement bait", hard_text(check(text)))

    def test_ordinary_questions_pass(self):
        # the questions are judged where they live now, as a pinned comment; the bait floor is the same
        for text in self.FINE:
            with self.subTest(text=text):
                self.assertEqual(pinned(text)["hardProblems"], [])
                self.assertEqual(check(text)["hardProblems"], [NO_QUESTION] if "?" in text else [])

    def test_the_fourth_pattern_is_case_sensitive_and_the_rest_are_not(self):
        self.assertIn("engagement bait", hard_text(check("COMMENT BELOW if this happened to you")))
        self.assertIn("engagement bait", hard_text(check("Please comment YES if this happened to you")))
        self.assertEqual(clip_job.ENGAGEMENT_BAIT[3].flags & 2, 0)  # re.I is 2: not set on "comment YES"
        for pattern in clip_job.ENGAGEMENT_BAIT[:3] + clip_job.ENGAGEMENT_BAIT[4:]:
            self.assertTrue(pattern.flags & 2, pattern.pattern)

    def test_the_like_share_follow_patterns_only_match_at_the_start_of_a_sentence(self):
        for text in ("Honest take. Like if you build with AI", "Build day! Share for more", "Why though? Follow if you care"):
            with self.subTest(text=text):
                self.assertIn("engagement bait", hard_text(check(text)))


class R3iScoreTest(StubbedHumanizer):
    SLOP = "slop-marker: I would hand my AI the dishes first."

    def test_a_description_over_the_humanizer_ceiling_fails_and_names_itself(self):
        result = check(self.SLOP)
        self.assertEqual(result["score"], 40)
        self.assertTrue(result["blocking"])
        self.assertTrue(any(p.startswith("the description scores 40 on the humanizer") for p in result["softProblems"]))

    def test_slop_score_is_the_higher_of_the_title_and_the_description(self):
        title_high = candidate("slop-marker title for the card")
        desc_high = candidate("A plain title for the card", words(youtube={"description": self.SLOP}))
        self.assertEqual(title_high["score"], 40)
        self.assertEqual(desc_high["score"], 40)
        self.assertEqual(candidate("A plain title for the card")["score"], 4)


class R2PostTextTest(StubbedHumanizer):
    def test_post_text_is_the_description_a_new_line_and_the_hashtag_line(self):
        result = candidate("A plain title for the card")
        self.assertEqual(result["caption"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")
        self.assertEqual(result["problems"], [])
        self.assertEqual(result["caption"].count("#"), clip_job.HASHTAGS_PER_SHORT)
        # TikTok's post text is its own words, built by code the same way
        self.assertEqual(result["targets"]["tiktok"]["content"], tiktok_post(GOOD_WORDS))

    def test_the_trimmed_nfc_description_is_what_goes_in(self):
        funny = list(clip_job.hashtag_set(LIBRARY, "funny", False))
        reply = words(clipType="funny", youtube={"description": "  Ever waited on one thing too long.\n", "hashtags": funny},
                      tiktok={"hashtags": funny})
        self.assertEqual(candidate("A plain title for the card", reply)["caption"],
                         "Ever waited on one thing too long.\n#AIHumor #TechHumor #BuildInPublic")

    def test_a_hashtag_problem_blocks_the_candidate_and_is_not_one_of_its_title_problems(self):
        for bad in ([], ["#AICoding", "#Debugging"], ["#Coding", "#Debugging", "#BuildInPublic"],
                    ["#AICoding", "#Debugging", "#BuildInPublic\n#Evil"], "#AICoding #Debugging #BuildInPublic"):
            with self.subTest(bad=bad):
                expected = clip_job.hashtag_problems(LIBRARY, "coding", False, bad, away_premise=False, target="youtube")
                self.assertTrue(expected)
                result = candidate("A plain title for the card", words(youtube={"hashtags": bad}))
                self.assertEqual(result["titleProblems"], [], "the writer gets them once, as the moment's previousProblem")
                self.assertEqual(result["problems"], expected)
                self.assertEqual(result["hard"], len(expected))
                self.assertTrue(result["titleBlocking"], "a failing tag line is never queued, not even by R4")

    def test_the_caption_builder_for_the_bare_engine_puts_the_tag_line_under_the_title(self):
        self.assertEqual(clip_job.build_caption("My title", TAG_LINE), f"My title\n{TAG_LINE}")


class JobTest(CommandJobCase):
    """write_copy end to end with a scripted external writer (R1, R2, R3 retries, R4, R7)."""

    def setUp(self):
        super().setUp()
        self.cfg = self.config()
        self.key = self.seed(self.cfg, count=1)[0]["key"]
        patcher = mock.patch.object(clip_job, "score_text", side_effect=stub_humanizer)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_one(self, *answers) -> tuple[list[dict], dict]:
        """The writer answers one entry per attempt; returns the requests it was sent and the clip's ledger record."""
        calls = self.run_writer(self.cfg, *(reply_of(answer) for answer in answers))
        return calls, self.clips(self.cfg)[0]

    def test_r2_the_queue_content_is_the_description_and_the_hashtag_line_and_the_title_is_unchanged(self):
        calls, clip = self.run_one(short(self.key))
        self.assertEqual(len(calls), 1)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")
        self.assertEqual((clip["title"], clip["onVideoTitle"]), (GOOD_TITLE, GOOD_TITLE))
        self.assertEqual(clip["content"].count("#"), clip_job.HASHTAGS_PER_SHORT)
        self.assertEqual(clip["slopScore"], 4)
        self.assertEqual(clip["copyNote"], clip_job.NO_FRAMES_NOTE)  # the fake clip has no frames; nothing about a description
        entry = state.read_ledger(self.cfg)["sources"][SID]
        slot = datetime(2026, 12, 14, 15, 0, tzinfo=timezone.utc)
        youtube, tiktok = (clip_job.post_body(entry, clip, target, slot) for target in ("youtube", "tiktok"))
        self.assertEqual((youtube["title"], youtube["content"]), (clip["title"], clip["content"]))
        # TikTok's record has the same title and its own post text, built from the TikTok words
        self.assertEqual((tiktok["title"], tiktok["content"]), (clip["title"], tiktok_post(GOOD_WORDS)))
        self.assertEqual(clip["tiktokContent"], tiktok_post(GOOD_WORDS))
        self.assertNotIn("description", youtube)  # content is the one place the post text lives

    def test_r1_a_missing_description_comes_back_in_the_next_prompt_and_the_fix_is_queued(self):
        for value in (NO_DESCRIPTION, "", "   ", 12):
            with self.subTest(value=repr(value)):
                self.setUp()
                calls, clip = self.run_one(short(self.key, description=value), short(self.key))
                self.assertEqual(len(calls), 2)
                self.assertIn("fixing this: description missing", calls[1]["prompt"])
                self.assertNotIn("failed a check", calls[0]["prompt"])
                self.assertNotIn("Your last candidate", calls[1]["prompt"])  # the title was fine
                self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")
                self.assertEqual(clip["copyAttempts"], 2)

    def test_r3_a_failing_description_is_told_to_the_writer_naming_the_rule(self):
        calls, clip = self.run_one(short(self.key, description="a" * TOO_LONG), short(self.key))
        self.assertEqual(len(calls), 2)
        self.assertIn(f"fixing this: description: {TOO_LONG} characters, max 160", calls[1]["prompt"])
        self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")

    def test_r3c_a_runner_up_titles_repeat_fails_the_moment_not_just_the_queued_title(self):
        runner = "Fixed it live in front of everyone"
        description = "Honestly, fixed it live in front of everyone is my worst habit."
        calls, clip = self.run_one(short(self.key, [GOOD_TITLE, runner], description=description),
                                   short(self.key, [GOOD_TITLE, runner]))
        self.assertEqual(len(calls), 2)
        self.assertIn("Fixed it live in front of everyone", calls[1]["prompt"].split("fixing this:")[-1])
        self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")
        self.assertEqual(clip["runnersUp"], [runner])

    def test_the_titles_problems_and_the_descriptions_problems_come_back_separately(self):
        calls, _clip = self.run_one(short(self.key, [PROMISE_TITLE], description="a" * TOO_LONG), short(self.key))
        self.assertEqual(len(calls), 2)
        prompt = calls[1]["prompt"]
        words_part = prompt.split("fixing this:")[-1]
        self.assertIn(f"description: {TOO_LONG} characters, max 160", words_part)
        title_part = prompt.split("Your last candidate")[1].split("The awayPremise")[0]
        self.assertIn("an earnings promise", title_part)
        self.assertNotIn("description", title_part)

    def test_a_description_fixed_on_the_last_attempt_beats_the_fallback(self):
        calls, clip = self.run_one(short(self.key, description="Short"), short(self.key, description="Short"), short(self.key))
        self.assertEqual(len(calls), 3)
        self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n{TAG_LINE}")
        self.assertEqual(clip["copyNote"], clip_job.NO_FRAMES_NOTE)  # no description note: it was fixed in time

    # -- R4 -------------------------------------------------------------------------------------

    def test_r4_a_moment_whose_only_failing_check_is_its_description_is_queued_with_its_title_and_a_note(self):
        bad = short(self.key, description="Comment below if this happened to you")
        calls, clip = self.run_one(bad, bad, bad)
        self.assertEqual(len(calls), clip_job.COPY_ATTEMPTS)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{GOOD_TITLE}\n{TAG_LINE}")
        self.assertEqual(clip["title"], GOOD_TITLE)
        self.assertIn("description failed: the description has engagement bait", clip["copyNote"])
        self.assertTrue(clip["copyNote"].endswith("; write one before approving"))
        self.assertEqual(clip["copyAttempts"], 3)

    def test_r4_a_missing_description_on_every_attempt_is_queued_the_same_way(self):
        gone = short(self.key, description=NO_DESCRIPTION)
        _calls, clip = self.run_one(gone, gone, gone)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{GOOD_TITLE}\n{TAG_LINE}")
        self.assertIn("description failed: description missing; write one before approving", clip["copyNote"])

    def test_r4_a_description_over_the_humanizer_ceiling_is_queued_the_same_way(self):
        slop = short(self.key, description="slop-marker: I would hand my AI the dishes first.")
        _calls, clip = self.run_one(slop, slop, slop)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{GOOD_TITLE}\n{TAG_LINE}")
        self.assertIn("description failed: the description scores 40 on the humanizer", clip["copyNote"])

    def test_r4_the_reason_in_the_note_is_cut_to_a_short_length(self):
        long_bad = short(self.key, description="Comment YES " + "x" * 200)
        _calls, clip = self.run_one(long_bad, long_bad, long_bad)
        reason = re.search(r"description failed: (.*); write one before approving", clip["copyNote"]).group(1)
        self.assertLessEqual(len(reason), clip_job.MAX_REASON_CHARS)
        self.assertLessEqual(len(clip["copyNote"]), clip_job.NOTES_MAX_CHARS)

    def test_r4_is_not_used_when_the_title_is_failing_too(self):
        bad = short(self.key, [PROMISE_TITLE], description="Short")
        _calls, clip = self.run_one(bad, bad, bad)
        self.assertIsNotNone(clip.get("held"), "a failing title is never queued by the fallback")
        self.assertEqual(clip["held"]["what"], "copy")
        self.assertIn("an earnings promise", clip["held"]["why"])
        self.assertIn("description", clip["held"]["why"])

    def test_a_title_failing_candidate_never_ties_or_beats_a_queueable_one(self):
        """When no candidate passes everything, the kept copy is the queueable one (its title passes, so R4 can queue
        it), never a title-failing one that ties or ranks closer."""
        slop_title = "My slop-marker fix went live"  # stub humanizer: title scores 40
        slop_description = "slop-marker: I would hand my AI the dishes first."
        too_long = "a" * (clip_job.DESCRIPTION_MAX_CHARS + 1)  # over 160
        same_attempt = short(self.key, [slop_title, GOOD_TITLE], description=slop_description)
        title_fixed_later = [short(self.key, [slop_title]), short(self.key, description=too_long),
                             short(self.key, description=too_long)]
        title_broken_later = [short(self.key, description="Comment below!! #1"), short(self.key, [PROMISE_TITLE]),
                              short(self.key, [PROMISE_TITLE])]
        for name, answers in (("same attempt, both rank (True, 0, 40)", [same_attempt] * 3),
                              ("title fixed on attempt 2, description broken", title_fixed_later),
                              ("passing title replaced by a failing one", title_broken_later)):
            with self.subTest(name):
                self.tearDown_writer()
                calls, clip = self.run_one(*answers)
                self.assertEqual(len(calls), clip_job.COPY_ATTEMPTS)
                self.assertIsNone(clip.get("held"))
                self.assertEqual(clip["title"], GOOD_TITLE)
                self.assertEqual(clip["content"], f"{GOOD_TITLE}\n{TAG_LINE}")
                self.assertIn("description failed: ", clip["copyNote"])

    def tearDown_writer(self):
        """Start a subtest from a fresh ledger and a fresh writer log."""
        shutil.rmtree(self.tmp / "writer", ignore_errors=True)
        shutil.rmtree(self.tmp / "data", ignore_errors=True)
        self.cfg = self.config()
        self.key = self.seed(self.cfg, count=1)[0]["key"]

    def test_the_fallback_keeps_the_title_check_and_never_rescores_the_hashtag_line(self):
        """A stub humanizer scores the title exactly SLOP_MAX alone and more with the hashtag line under it. The title
        passed its own check, so the fallback queues it at SLOP_MAX instead of holding it on a re-score. The fixture is
        an alsoBusiness clip, so the fallback's line is the derived business set."""
        title = "My AI leveraged a pivotal, seamless fix. Look at that robust code"
        line = "#StartupLife #BuildInPublic #AIAgents"
        business = words(clipType="agents", alsoBusiness=True, youtube={"hashtags": line.split(" ")},
                         tiktok={"hashtags": line.split(" ")})  # TikTok's list starts with the same set

        def edge_humanizer(text: str) -> tuple[int, list[str]]:
            """The title alone sits on the ceiling; any text carrying the hashtag line goes over it; the rest score low."""
            if line in text:
                return clip_job.SLOP_MAX + 5, ["rhythm"]
            return (clip_job.SLOP_MAX, []) if text == title else (4, [])

        with mock.patch.object(clip_job, "score_text", side_effect=edge_humanizer):
            self.assertEqual(clip_job.score_text(title)[0], clip_job.SLOP_MAX)  # the fixture still sits on the edge
            self.assertGreater(clip_job.score_text(clip_job.build_caption(title, line))[0], clip_job.SLOP_MAX)
            given = short(self.key, [title], description="Short", words=business)
            _calls, clip = self.run_one(given, given, given)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{title}\n{line}")
        self.assertEqual(clip["slopScore"], clip_job.SLOP_MAX)
        self.assertIn("description failed: description: 5 characters, min 20; write one before approving", clip["copyNote"])

    def test_the_ai_replaces_people_warning_keeps_the_description_and_adds_the_warning_note(self):
        warn = short(self.key, description="My AI will replace your whole staff someday. I would not hire it.")
        _calls, clip = self.run_one(warn, warn, warn)
        self.assertIsNone(clip.get("held"))
        self.assertEqual(clip["content"], f"{warn['youtube']['description']}\n{TAG_LINE}")
        self.assertEqual(clip["copyNote"], f"check the copy: it may frame AI as replacing people; {clip_job.NO_FRAMES_NOTE}")

    # -- R7: the rules the writer is told, in words ------------------------------------------------

    def test_r7_the_built_in_rules_state_every_description_rule_in_words(self):
        system, _prompt = clip_job.copy_prompt("", "Stream A", [{"key": "k-01", "durationMs": 30000, "transcript": "words"}], {},
                                               library=LIBRARY)
        for phrase in ("youtube.description: 1 or 2 plain lines", "20 to 160 characters in all",
                       "a single new line between two lines and no blank line", "No question mark in it",
                       "youtube.pinnedComment", "on YouTube your description, a new line, then its 3 hashtags",
                       "No engagement bait", "\"link in bio\"", "\"double tap\"", "giveaway",
                       "at most one word in capitals", "AI and other acronyms don't count", "no emoji"):
            self.assertIn(phrase, system)

    def test_r7_the_request_reaches_an_external_writer_with_the_rules_and_the_data_fenced(self):
        calls, _clip = self.run_one(short(self.key))
        request = calls[0]
        self.assertEqual(request["version"], 1)
        self.assertIn("youtube.description: 1 or 2 plain lines", request["system"])
        self.assertIn(f"Short {self.key} (", request["prompt"])
        self.assertIn("<<<DATA ", request["prompt"])
        self.assertEqual(request["schema"]["required"], ["shorts"])

    def test_r7_every_bait_phrase_the_rules_list_is_caught_by_the_floor(self):
        samples = {"comment below": "Comment below what you think", "in the comments": "Tell me in the comments",
                   "drop a comment": "Drop a comment for me", "like if": "Honest take. Like if you agree",
                   "share if": "Honest take. Share if you agree", "follow for": "Honest take. Follow for more builds",
                   "follow me for": "Honest take. Follow me for more", "tag a": "Tag a friend who builds",
                   "send this to": "Send this to someone who builds", "share this with": "Share this with a friend",
                   "double tap": "Double tap if you agree", "part 2": "Part 2 is the real fix",
                   "link in bio": "Full build, link in bio", "subscribe": "Subscribe to the build",
                   "giveaway": "Giveaway for the best answer", "repost if": "Honest take. Repost if you agree",
                   "save this for": "Honest take. Save this for later"}
        for phrase, sample in samples.items():
            with self.subTest(phrase=phrase):
                self.assertIn("engagement bait", hard_text(check(sample)), sample)
        self.assertIn("engagement bait", hard_text(check("Comment YES if you agree")))


if __name__ == "__main__":
    unittest.main()
