"""Each platform gets its own words, and the clip is held whole when either
platform's words still fail. The TikTok caption is the hook and the tag line; the clip's question
is `tiktok.question`, an optional comment the publisher posts and pins (its tests are in test_publish.py).

Per kept moment the reply carries `awayPremise`, `clipType`, `alsoBusiness`, a `youtube` block (description, exactly 3
library hashtags, an optional pinnedComment) and a `tiktok` block (hook, 3 to 5 library hashtags, an optional question;
a leftover `search` is never read). Code
builds each platform's post text and checks it (check_targets, then each title with it: check_candidate). Here: the
per-platform text rules at their edges, TikTok's words never repeating YouTube's, a missing block, the whole-clip hold
(never one platform queued alone, never the description fallback for TikTok), a failing pinned comment left out with a note, and
both copy engines reaching the same outcome through the same checks. The hashtag rules are in
test_hashtags.py; the description's own rules in test_description.py.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\\\
        python3 -B -m unittest discover -s scripts/shorts/tests -p 'test_platform_copy.py'
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from fake_queue import FakeQueue
from stream_fixtures import FIXTURES, GOOD_WORDS, make_config, state, tiktok_post, words, youtube_post
from test_clip_job import LIBRARY, SID, SOURCE, fake_copy_writer
from command_writer import GOOD_TITLE, CommandJobCase, reply_of, short

import clip_job

HARD = clip_job.load_hard_words(FIXTURES / "hard-words.txt")
FLAGGED = clip_job.load_flagged_words(FIXTURES / "algo-flagged-words.txt")
TITLE = GOOD_TITLE  # "I broke the deploy and fixed it live"
DESCRIPTION = GOOD_WORDS["youtube"]["description"]
PINNED = "Would you have shipped it on a Friday?"
QUESTION = "Would you let an AI deploy for you on a Friday?"  # a tiktok.question that passes every check
SAME_POST = "the TikTok caption is the same as the YouTube post (each platform gets its own words)"


def targets(reply: dict | None = None, titles: list[str] | None = None) -> dict:
    """One moment's words (GOOD_WORDS unless given) through check_targets, as both engines call it."""
    return clip_job.check_targets(clip_job.moment_words(reply or words()), titles or [TITLE], LIBRARY, HARD, FLAGGED)


def problems(reply: dict) -> list[str]:
    return targets(reply)["problems"]


def candidate(reply: dict | None = None, title: str = TITLE) -> dict:
    """One title with the moment's words, as both engines judge it."""
    return clip_job.check_candidate(title, None, targets(reply, [title]), HARD, FLAGGED)


def text_of(length: int) -> str:
    """A plain one-line text of exactly `length` characters that passes every other check."""
    base = ("Waited on the build " * 10)[:length].rstrip()
    return base + "x" * (length - len(base))


class Humanized(unittest.TestCase):
    """The humanizer is stubbed: every text scores 4."""

    def setUp(self):
        patcher = mock.patch.object(clip_job, "score_text", return_value=(4, []))
        patcher.start()
        self.addCleanup(patcher.stop)


class CheckTargetsTest(Humanized):
    def test_good_words_pass_and_code_builds_each_platforms_post_text(self):
        found = targets()
        self.assertEqual(found["problems"], [])
        self.assertEqual(found["tiktok"]["content"], tiktok_post(GOOD_WORDS))
        self.assertEqual(candidate()["caption"], youtube_post(GOOD_WORDS))
        self.assertNotEqual(found["tiktok"]["content"], youtube_post(GOOD_WORDS))

    def check_edges(self, rule: clip_job.TextRule, place: Callable[[str], dict], low: int, high: int) -> None:
        """`place(text)` puts a text where `rule` applies; low - 1 and high + 1 characters fail naming the bound."""
        self.assertEqual((rule.min_chars, rule.max_chars), (low, high))
        for length, expected in ((low - 1, f"{rule.label}: {low - 1} characters, min {low}"), (low, None), (high, None),
                                 (high + 1, f"{rule.label}: {high + 1} characters, max {high}")):
            with self.subTest(rule=rule.label, length=length):
                found = problems(place(text_of(length)))
                if expected:
                    self.assertIn(expected, found)
                else:
                    self.assertEqual(found, [])

    def test_each_text_holds_its_own_length_limits_at_their_edges(self):
        self.check_edges(clip_job.TIKTOK_HOOK_RULE, lambda text: words(tiktok={"hook": text}), 10, 100)
        self.check_edges(clip_job.TIKTOK_QUESTION_RULE, lambda text: words(tiktok={"question": text}), 10, 150)
        self.check_edges(clip_job.PINNED_COMMENT_RULE, lambda text: words(youtube={"pinnedComment": text}), 10, 150)
        self.check_edges(clip_job.DESCRIPTION_RULE, lambda text: words(youtube={"description": text}), 20, 160)

    def test_the_hook_the_question_and_the_pinned_comment_are_one_line(self):
        self.assertIn("TikTok hook: must be one line (no line breaks)",
                      problems(words(tiktok={"hook": "The site went dark\nover one line"})))
        self.assertIn("TikTok question: must be one line (no line breaks)",
                      problems(words(tiktok={"question": "Would you ship it?\nOn a Friday?"})))
        self.assertIn("pinned comment: must be one line (no line breaks)",
                      problems(words(youtube={"pinnedComment": "Would you ship it?\nOn a Friday?"})))

    def test_every_text_gets_the_description_checks(self):
        for place, label in ((lambda text: words(tiktok={"hook": text}), "TikTok hook"),
                             (lambda text: words(tiktok={"question": text + " in a deploy"}), "TikTok question"),
                             (lambda text: words(youtube={"pinnedComment": text}), "pinned comment")):
            for text, sentence in (("My #1 rule for a deploy", f"the {label} has a #"),
                                   ("Ask @someone about the deploy", f"the {label} has an @"),
                                   ("The deploy <script> broke it all", f"the {label} has an angle bracket"),
                                   ("Wait for it... the deploy broke", f"the {label} has an ellipsis")):
                with self.subTest(label=label, text=text):
                    self.assertTrue(any(problem.startswith(sentence) for problem in problems(place(text))),
                                    problems(place(text)))

    def test_a_question_is_fine_in_the_pinned_comment_and_never_in_the_description(self):
        self.assertEqual(problems(words(youtube={"pinnedComment": PINNED})), [])
        self.assertIn("description: no question mark (the viewer's question goes in youtube.pinnedComment, for the creator "
                      "to type as the first comment)", problems(words(youtube={"description": "Would you ship it on a Friday?"})))

    def test_a_tiktok_text_never_repeats_the_youtube_description_or_one_of_its_lines(self):
        first, second = DESCRIPTION.split("\n")
        for name, text in (("hook", first), ("question", second.rstrip(".") + " and a fix"),
                           ("hook", DESCRIPTION.replace("\n", " "))):
            with self.subTest(name=name, text=text):
                label = {"hook": "TikTok hook", "question": "TikTok question"}[name]
                self.assertIn(f"{label}: it repeats the YouTube description (TikTok gets its own words)",
                              problems(words(tiktok={name: text})))

    def test_a_tiktok_text_never_repeats_a_title(self):
        self.assertIn(f'TikTok hook: it repeats the title "{TITLE}" (it must add something the title doesn\'t say)',
                      problems(words(tiktok={"hook": TITLE})))
        self.assertIn(f'TikTok question: it repeats the title "{TITLE}" (it must add something the title doesn\'t say)',
                      problems(words(tiktok={"question": f"why {TITLE.lower()} and lived"})))

    def test_the_tiktok_caption_must_differ_from_the_youtube_post(self):
        hook = GOOD_WORDS["tiktok"]["hook"]
        same = words(youtube={"description": hook}, tiktok={"hashtags": list(GOOD_WORDS["youtube"]["hashtags"])})
        found = problems(same)
        self.assertIn(SAME_POST, found)
        self.assertEqual(targets(same)["tiktok"]["content"], candidate(same)["caption"])
        self.assertNotIn(SAME_POST, problems(words()))

    def test_a_missing_or_non_object_block_names_what_it_must_hold(self):
        youtube_shape = ("description (1 or 2 lines, 20-160 characters, no question mark), hashtags (exactly 3 library "
                         "tags) and, when the clip has a question for viewers, pinnedComment")
        tiktok_shape = ("hook (one line, 10-100 characters), hashtags (3 to 5 library tags, the YouTube set first) and, "
                        "when the clip raises a question, question (one line, 10-150 characters)")
        no_tiktok = words()
        del no_tiktok["tiktok"]
        self.assertIn(f"tiktok is missing: give an object with {tiktok_shape}", problems(no_tiktok))
        self.assertIn(f'youtube is not an object (given: "One line"): give an object with {youtube_shape}',
                      problems(words(youtube=None) | {"youtube": "One line"}))

    def test_a_pinned_comment_that_is_not_text_fails_and_an_empty_one_is_left_out(self):
        self.assertIn("youtube.pinnedComment must be text when given (given: 5); leave it out when there is no question",
                      problems(words(youtube={"pinnedComment": 5})))
        for empty in ("", "   "):
            with self.subTest(empty=repr(empty)):
                found = targets(words(youtube={"pinnedComment": empty}))
                self.assertEqual((found["problems"], "pinnedComment" in found["fields"]), ([], False))

    # -- the TikTok caption is the hook and the tag line; the question is a comment, not caption ---------

    def test_2860_the_tiktok_caption_is_the_hook_and_the_hashtag_line_only(self):
        found = targets()
        hook, tags = GOOD_WORDS["tiktok"]["hook"], " ".join(GOOD_WORDS["tiktok"]["hashtags"])
        self.assertEqual(found["tiktok"]["content"], f"{hook}\n{tags}")
        self.assertEqual(candidate()["targets"]["tiktok"]["content"], f"{hook}\n{tags}")

    def test_2860_a_search_line_is_never_read_or_checked_and_never_reaches_the_caption(self):
        """A reply written before the writer's new brief still carries tiktok.search: whatever it holds, it is ignored."""
        for search in ("how to find the one line that broke a deploy", "x", "", None, 7, "Two sentences. Here #tag @x"):
            with self.subTest(search=search):
                reply = words()
                reply["tiktok"]["search"] = search
                found = targets(reply)
                self.assertEqual(found["problems"], [])
                self.assertNotIn("search", found["fields"])
                self.assertEqual(found["tiktok"]["content"], tiktok_post(GOOD_WORDS))
                if isinstance(search, str) and search:
                    self.assertNotIn(search, found["tiktok"]["content"])

    def test_2860_a_question_passes_stays_out_of_the_caption_and_reaches_the_candidate(self):
        question = "Would you let an AI deploy for you on a Friday?"
        reply = words(tiktok={"question": question})
        found = targets(reply)
        self.assertEqual(found["problems"], [])
        self.assertEqual(found["fields"]["question"]["text"], question)
        self.assertEqual(found["tiktok"]["content"], tiktok_post(GOOD_WORDS))
        self.assertNotIn(question, found["tiktok"]["content"])
        self.assertEqual(candidate(reply)["tiktokQuestion"], question)
        self.assertIsNone(candidate()["tiktokQuestion"])

    def test_2860_a_missing_null_or_empty_question_means_no_comment(self):
        for given in (None, "", "   \n "):
            with self.subTest(given=repr(given)):
                reply = words()
                reply["tiktok"]["question"] = given
                found = targets(reply)
                self.assertEqual((found["problems"], "question" in found["fields"]), ([], False))
                self.assertIsNone(candidate(reply)["tiktokQuestion"])
        self.assertNotIn("question", targets(words())["fields"])

    def test_2860_a_question_that_is_not_text_fails_naming_the_field(self):
        self.assertIn("tiktok.question must be text when given (given: 5); leave it out when there is no question",
                      problems(words(tiktok={"question": 5})))

    def test_2860_a_question_gets_the_same_text_checks_as_the_other_words(self):
        for text, expected in (("Is this the f" + "uck" + "ing fix we need?", "hard swear word must be masked"),
                               ("Would you ship it today?", "a clock time or a day word"),
                               ("Comment below if you would ship it?", "engagement bait"),
                               ("Would an AI replace people on my team?", None)):  # soft: a warning, not a failure
            with self.subTest(text=text):
                found = problems(words(tiktok={"question": text}))
                if expected:
                    self.assertTrue(any(expected in problem for problem in found), found)
                else:
                    self.assertTrue(found and all("replaces people" in problem for problem in found), found)


class WholeClipHoldTest(Humanized):
    """After the last attempt: a failure in the TikTok hook or either platform's tags holds the clip; only a failing
    YouTube description (the title takes its place), pinned comment (left out) or TikTok question (left
    out, no comment is posted) may still be queued, with a note."""

    def test_a_failing_tiktok_text_holds_the_clip_even_when_the_description_fails_too(self):
        for description in (DESCRIPTION, "Too short"):
            with self.subTest(description=description):
                copy = candidate(words(youtube={"description": description}, tiktok={"hook": "a" * 101}))
                self.assertGreater(copy["hard"], 0)
                self.assertTrue(copy["titleBlocking"], "a TikTok failure counts on the side that holds the clip")
                self.assertIs(clip_job.description_fallback(copy), copy, "never the description fallback")

    def test_2860_a_failing_question_alone_is_left_out_with_a_note_and_the_clip_is_queued(self):
        copy = candidate(words(tiktok={"question": "Friday?"}))
        self.assertGreater(copy["hard"], 0, "while attempts remain it goes back to the writer")
        self.assertFalse(copy["titleBlocking"])
        final = clip_job.description_fallback(copy)
        self.assertEqual((final["hard"], final["tiktokQuestion"], final["pinnedComment"]), (0, None, None))
        self.assertEqual(final["targets"]["tiktok"]["content"], tiktok_post(GOOD_WORDS))
        self.assertEqual(final["notes"], ["TikTok question failed: TikTok question: 7 characters, min 10; no comment "
                                          "will be posted on TikTok"])

    def test_2860_a_failing_question_does_not_cost_the_passing_pinned_comment_or_description(self):
        final = clip_job.description_fallback(candidate(words(youtube={"pinnedComment": PINNED},
                                                               tiktok={"question": "Friday?"})))
        self.assertEqual((final["pinnedComment"], final["tiktokQuestion"], final["caption"]),
                         (PINNED, None, youtube_post(GOOD_WORDS)))
        self.assertEqual(len(final["notes"]), 1)

    def test_2860_a_passing_question_is_kept_by_the_fallback_too(self):
        question = "Would you let an AI deploy for you on a Friday?"
        final = clip_job.description_fallback(candidate(words(youtube={"pinnedComment": "Friday?"},
                                                               tiktok={"question": question})))
        self.assertEqual((final["tiktokQuestion"], final["pinnedComment"], len(final["notes"])), (question, None, 1))

    def test_a_failing_pinned_comment_alone_is_left_out_with_a_note(self):
        final = clip_job.description_fallback(candidate(words(youtube={"pinnedComment": "Friday?"})))
        self.assertEqual((final["hard"], final["pinnedComment"], final["caption"]), (0, None, youtube_post(GOOD_WORDS)))
        self.assertEqual(final["notes"], ["pinned comment failed: pinned comment: 7 characters, min 10; type your own "
                                          "question as the first comment"])

    def test_a_failing_description_and_pinned_comment_both_take_the_fallback(self):
        final = clip_job.description_fallback(candidate(words(youtube={"description": "Too short", "pinnedComment": "Friday?"})))
        self.assertEqual((final["hard"], final["caption"], final["description"], final["pinnedComment"]),
                         (0, f"{TITLE}\n{' '.join(GOOD_WORDS['youtube']['hashtags'])}", None, None))
        self.assertEqual([note.split(":")[0] for note in final["notes"]], ["description failed", "pinned comment failed"])

    def test_a_passing_pinned_comment_is_kept(self):
        copy = candidate(words(youtube={"pinnedComment": PINNED}))
        self.assertEqual((copy["problems"], copy["pinnedComment"]), ([], PINNED))

    def test_a_description_failing_for_a_hash_still_takes_the_description_fallback(self):
        """The YouTube caption check judges the post text that would be queued: while the description fails, the
        title's (description_fallback). So a # in a failing description is that description's own problem, never one that holds the clip."""
        copy = candidate(words(youtube={"description": "My #1 rule is to test the deploy first"}))
        self.assertIn("the description has a #", " ".join(copy["problems"]))
        self.assertFalse(copy["titleBlocking"], copy["problems"])
        final = clip_job.description_fallback(copy)
        self.assertEqual((final["hard"], final["caption"], final["description"]),
                         (0, f"{TITLE}\n{' '.join(GOOD_WORDS['youtube']['hashtags'])}", None))


class FakeQueueRulesTest(unittest.TestCase):
    """the fake refuses what an http queue service refuses for a Short: the same content within 5 minutes of another
    post, a video outside the Shorts media root and a PUT whose expectedUpdatedAt is a JSON null; like the service
    it stamps no updatedAt on a new Short. So TikTok's record TARGET_SLOT_GAP after YouTube's would be accepted even
    with the same text, and never is refused for that."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-fake-queue-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "media").mkdir()
        self.video = self.tmp / "media" / "k-01.mp4"
        self.video.write_bytes(b"clip")
        self.queue = FakeQueue(media_root=self.tmp / "media").start()
        self.addCleanup(self.queue.stop)
        self.cfg = {"queue": {"kind": "http", "url": self.queue.url, "path": ""}}
        self.slot = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(days=1)

    def post(self, content: str, minutes: float, video: Path | None = None) -> str:
        return clip_job.queue_post(self.cfg, {
            "platform": "shorts", "postType": "short", "title": TITLE, "content": content, "status": "draft",
            "scheduledFor": state.iso(self.slot + timedelta(minutes=minutes)), "createdBy": "the writer", "slopScore": 4,
            "notes": "", "videoPath": str(video or self.video), "shortTargets": ["youtube"],
            "sourceUrl": clip_job.source_url(SOURCE, 0)})

    def test_the_same_content_within_five_minutes_is_refused_and_ten_minutes_apart_is_not(self):
        text = youtube_post(GOOD_WORDS)
        self.post(text, 0)
        for minutes in (-5, 4.5, 5):
            with self.subTest(minutes=minutes), self.assertRaisesRegex(clip_job.JobError, "HTTP 400"):
                self.post(text, minutes)
        self.post(text, clip_job.TARGET_SLOT_GAP.total_seconds() / 60)
        self.post(tiktok_post(GOOD_WORDS), 1)  # other words: no conflict at any distance
        self.assertEqual([request["status"] for request in self.queue.posts_by_method("POST")],
                         [201, 400, 400, 400, 201, 201])
        self.assertFalse([post for post in self.queue.posts if "updatedAt" in post], "no updatedAt on a Short")

    def test_a_video_outside_the_shorts_media_root_is_refused(self):
        outside = self.tmp / "elsewhere.mp4"
        outside.write_bytes(b"clip")
        with self.assertRaisesRegex(clip_job.JobError, "invalid_short_video_path"):
            self.post(youtube_post(GOOD_WORDS), 0, outside)

    def test_a_put_with_a_null_expected_updated_at_is_refused_and_the_same_put_without_it_lands(self):
        """The service's PUT takes expectedUpdatedAt as a string or not at all, so a JSON null is a 400, not "left out"
        (recut.py sends it only when the post has an updatedAt, and a queued Short has none)."""
        record_id = self.post(youtube_post(GOOD_WORDS), 0)
        answers = []
        for guard in ({"expectedStatus": "draft", "expectedUpdatedAt": None}, {"expectedStatus": "draft"}):
            body = {"id": record_id, **guard, "title": "A new title"}
            request = urllib.request.Request(self.queue.url, data=json.dumps(body).encode("utf-8"), method="PUT",
                                             headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=clip_job.HTTP_TIMEOUT_SECONDS) as answer:
                    answers.append(answer.status)
            except urllib.error.HTTPError as error:
                answers.append(error.code)
                error.close()
        self.assertEqual(answers, [400, 200], "a null guard is refused; the same PUT without it lands")
        self.assertEqual(next(post for post in self.queue.posts if post["id"] == record_id)["title"], "A new title")


class BareEngineCase(unittest.TestCase):
    """write_copy (copyEngine "bare") on one clip, the queue stage through the fake queue."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-platform-copy-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")  # make_config's clipCopyVoicePath
        self.queue = FakeQueue(media_root=self.tmp / "media").start()
        self.addCleanup(self.queue.stop)
        self.cfg = make_config(self.tmp, contentQueueUrl=self.queue.url)[0]
        media = Path(self.cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        (media / "k-01.mp4").write_bytes(b"clip")
        clip = {"key": "k-01", "videoPath": str(media / "k-01.mp4"), "startMs": 0, "endMs": 40000, "durationMs": 40000,
                "score": 80, "transcript": "words", "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                "copyNote": None, "copyAttempts": 0, "scheduledFor": None, "recordId": None, "hookSeconds": None,
                "brand": {"state": "pending"}, "held": None}
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])

    def run_copy(self, replies: list[dict]) -> tuple[dict, list[dict]]:
        writer, calls = fake_copy_writer(replies)
        with mock.patch.object(clip_job, "call_copy_model", writer), \
                mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            clip_job.write_copy(self.cfg, SID)
        clip_job.queue_clips(self.cfg, SID)
        return state.read_ledger(self.cfg)["sources"][SID]["clips"][0], calls


class EnginesShareTheChecksTest(BareEngineCase):
    """The same words reach the same outcome in both engines, through the same functions."""

    def reply(self, **changes) -> dict:
        return {"candidates": [TITLE], "hookSeconds": 8, **words(**changes)}

    def test_bare_engine_a_tiktok_text_still_failing_holds_the_whole_clip(self):
        clip, calls = self.run_copy([{"*": self.reply(tiktok={"hook": "a" * 101})}])
        self.assertEqual(len(calls), clip_job.COPY_ATTEMPTS)
        self.assertIn("TikTok hook: 101 characters, max 100", calls[1]["prompt"])
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertIn("TikTok hook: 101 characters, max 100", clip["held"]["why"])
        self.assertEqual(self.queue.posts_by_method("POST"), [], "neither platform is queued")

    def test_bare_engine_a_failing_pinned_comment_is_left_out_and_both_records_are_queued(self):
        clip, _calls = self.run_copy([{"*": self.reply(youtube={"pinnedComment": "Friday?"})}])
        self.assertIsNone(clip["held"])
        self.assertIsNone(clip["pinnedComment"])
        self.assertIn("pinned comment failed: pinned comment: 7 characters, min 10", clip["copyNote"])
        bodies = [post["body"] for post in self.queue.posts_by_method("POST")]
        self.assertEqual([body["shortTargets"] for body in bodies], [["youtube"], ["tiktok"]])
        self.assertNotIn(clip_job.PINNED_COMMENT_NOTE, bodies[0]["notes"])

    def test_bare_engine_a_passing_pinned_comment_reaches_the_youtube_records_notes_only(self):
        self.run_copy([{"*": self.reply(youtube={"pinnedComment": PINNED})}])
        youtube, tiktok = (post["body"] for post in self.queue.posts_by_method("POST"))
        self.assertIn(f"{clip_job.PINNED_COMMENT_NOTE}{PINNED}", youtube["notes"])
        self.assertNotIn(clip_job.PINNED_COMMENT_NOTE, tiktok["notes"])
        self.assertNotIn(PINNED, youtube["content"] + tiktok["content"], "the job never posts it")

    def test_2860_bare_engine_a_question_reaches_the_ledger_and_the_tiktok_records_notes_only(self):
        clip, _calls = self.run_copy([{"*": self.reply(tiktok={"question": QUESTION})}])
        self.assertEqual((clip["held"], clip["tiktokQuestion"]), (None, QUESTION))
        youtube, tiktok = (post["body"] for post in self.queue.posts_by_method("POST"))
        self.assertIn(f"{clip_job.TIKTOK_QUESTION_NOTE}{QUESTION}", tiktok["notes"])
        self.assertNotIn(clip_job.TIKTOK_QUESTION_NOTE, youtube["notes"])
        self.assertEqual((youtube["content"], tiktok["content"]), (youtube_post(GOOD_WORDS), tiktok_post(GOOD_WORDS)))
        self.assertNotIn(QUESTION, youtube["content"] + tiktok["content"], "the caption never carries the question")

    def test_2860_bare_engine_no_question_means_none_in_the_ledger_and_no_note(self):
        clip, _calls = self.run_copy([{"*": self.reply()}])
        self.assertIsNone(clip["tiktokQuestion"])
        self.assertNotIn(clip_job.TIKTOK_QUESTION_NOTE, " ".join(p["body"]["notes"] for p in self.queue.posts_by_method("POST")))

    def test_2860_bare_engine_a_reply_that_still_has_a_search_line_queues_the_short_caption(self):
        reply = self.reply()
        reply["tiktok"]["search"] = "how to find the one line that broke a deploy"
        clip, _calls = self.run_copy([{"*": reply}])
        self.assertEqual((clip["held"], clip["tiktokContent"]), (None, tiktok_post(GOOD_WORDS)))
        self.assertNotIn("search", clip["tiktokContent"])

    def test_2860_bare_engine_a_failing_question_is_left_out_and_both_records_are_queued(self):
        clip, calls = self.run_copy([{"*": self.reply(tiktok={"question": "Friday?"})}])
        self.assertEqual(len(calls), clip_job.COPY_ATTEMPTS, "it went back to the model first")
        self.assertIn("TikTok question: 7 characters, min 10", calls[1]["prompt"])
        self.assertIsNone(clip["held"])
        self.assertIsNone(clip["tiktokQuestion"])
        self.assertIn("TikTok question failed: TikTok question: 7 characters, min 10", clip["copyNote"])
        bodies = [post["body"] for post in self.queue.posts_by_method("POST")]
        self.assertEqual([body["shortTargets"] for body in bodies], [["youtube"], ["tiktok"]])
        self.assertNotIn(clip_job.TIKTOK_QUESTION_NOTE, bodies[1]["notes"])

    def test_the_bare_engine_judges_the_words_with_check_targets_and_each_title_with_check_candidate(self):
        given = self.reply()
        given["candidates"].append("The deploy went green on the third try")
        with mock.patch.object(clip_job, "check_targets", wraps=clip_job.check_targets) as words_check, \
                mock.patch.object(clip_job, "check_candidate", wraps=clip_job.check_candidate) as title_check:
            clip, _calls = self.run_copy([{"*": given}])
        self.assertEqual((words_check.call_count, title_check.call_count), (1, 2), "the words once, each title once")
        self.assertEqual((clip["content"], clip["tiktokContent"]), (youtube_post(GOOD_WORDS), tiktok_post(GOOD_WORDS)))


class CommandEngineTest(CommandJobCase):
    """The command engine (an external writer program) on one seeded clip, the queue stage through the fake queue."""

    def setUp(self):
        super().setUp()
        self.queue = FakeQueue(media_root=self.tmp / "media").start()
        self.addCleanup(self.queue.stop)
        self.cfg = self.config(contentQueueUrl=self.queue.url)
        self.key = self.seed(self.cfg, count=1)[0]["key"]

    def run_one(self, *answers: dict):
        with mock.patch.object(clip_job, "score_text", return_value=(4, [])):
            calls = self.run_writer(self.cfg, *(reply_of(answer) for answer in answers))
        clip_job.queue_clips(self.cfg, SID)
        return calls, self.clips(self.cfg)[0]

    def test_command_engine_judges_the_words_with_check_targets_and_each_title_with_check_candidate(self):
        two = [GOOD_TITLE, "The deploy went green on the third try"]
        with mock.patch.object(clip_job, "check_targets", wraps=clip_job.check_targets) as words_check, \
                mock.patch.object(clip_job, "check_candidate", wraps=clip_job.check_candidate) as title_check:
            _calls, clip = self.run_one(short(self.key, two))
        self.assertEqual((words_check.call_count, title_check.call_count), (1, 2), "the words once, each title once")
        self.assertEqual((clip["content"], clip["tiktokContent"]), (youtube_post(GOOD_WORDS), tiktok_post(GOOD_WORDS)))

    def test_2860_command_engine_a_question_reaches_the_ledger_and_the_tiktok_records_notes_only(self):
        _calls, clip = self.run_one(short(self.key, words=words(tiktok={"question": QUESTION})))
        self.assertEqual((clip["held"], clip["tiktokQuestion"]), (None, QUESTION))
        youtube, tiktok = (post["body"] for post in self.queue.posts_by_method("POST"))
        self.assertIn(f"{clip_job.TIKTOK_QUESTION_NOTE}{QUESTION}", tiktok["notes"])
        self.assertNotIn(clip_job.TIKTOK_QUESTION_NOTE, youtube["notes"])
        self.assertEqual(tiktok["content"], tiktok_post(GOOD_WORDS))

    def test_2860_command_engine_a_reply_that_still_has_a_search_line_queues_the_short_caption(self):
        old = words()
        old["tiktok"]["search"] = "how to find the one line that broke a deploy"
        _calls, clip = self.run_one(short(self.key, words=old))
        self.assertEqual((clip["held"], clip["tiktokContent"], clip["tiktokQuestion"]),
                         (None, tiktok_post(GOOD_WORDS), None))

    def test_2860_command_engine_a_failing_question_is_left_out_and_both_records_are_queued(self):
        bad = short(self.key, words=words(tiktok={"question": "Friday?"}))
        calls, clip = self.run_one(bad, bad, bad)
        self.assertIn("TikTok question: 7 characters, min 10", calls[1]["prompt"])
        self.assertIsNone(clip["held"])
        self.assertIsNone(clip["tiktokQuestion"])
        self.assertIn("TikTok question failed: TikTok question: 7 characters, min 10", clip["copyNote"])
        self.assertEqual(len(self.queue.posts_by_method("POST")), 2)

    def test_command_engine_a_tiktok_text_still_failing_holds_the_whole_clip(self):
        bad = short(self.key, words=words(tiktok={"hook": "too short"}))
        calls, clip = self.run_one(bad, bad, bad)
        self.assertEqual(len(calls), clip_job.COPY_ATTEMPTS)
        self.assertIn("TikTok hook: 9 characters, min 10", calls[1]["prompt"])
        self.assertNotIn("Your last candidate", calls[1]["prompt"], "the title passed")
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertEqual(self.queue.posts_by_method("POST"), [], "neither platform is queued")

    def test_command_engine_a_failing_pinned_comment_is_left_out_and_both_records_are_queued(self):
        bad = short(self.key, words=words(youtube={"pinnedComment": "Friday?"}))
        _calls, clip = self.run_one(bad, bad, bad)
        self.assertIsNone(clip["held"])
        self.assertIn("pinned comment failed: pinned comment: 7 characters, min 10", clip["copyNote"])
        bodies = [post["body"] for post in self.queue.posts_by_method("POST")]
        self.assertEqual([(body["shortTargets"], body["content"]) for body in bodies],
                         [(["youtube"], youtube_post(GOOD_WORDS)), (["tiktok"], tiktok_post(GOOD_WORDS))])
        self.assertNotIn(clip_job.PINNED_COMMENT_NOTE, bodies[0]["notes"])

    def test_a_fix_on_the_second_attempt_queues_both_platforms_words(self):
        bad = short(self.key, words=words(tiktok={"hook": GOOD_WORDS["youtube"]["description"].split("\n")[0]}))
        calls, clip = self.run_one(bad, short(self.key))
        self.assertEqual(len(calls), 2)
        self.assertIn("TikTok hook: it repeats the YouTube description (TikTok gets its own words)", calls[1]["prompt"])
        self.assertEqual((clip["held"], clip["content"], clip["tiktokContent"]),
                         (None, youtube_post(GOOD_WORDS), tiktok_post(GOOD_WORDS)))
