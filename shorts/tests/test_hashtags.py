"""Tests for a Short's hashtags coming from a library, per clip.

The post text ends with 3 tags from the hashtag library (hashtag-library.json), the set of the clip's type (or its business variant,
derived in code). Here: the library file and its loader, the one check both engines call (hashtag_problems), the line
code builds, the preflight, a resumed job, the re-cut probe, and the queued content through the fake queue.

Each platform has its own list in its own block. YouTube's is exactly the set;
TikTok's starts with the set in the same order, then up to 2 more distinct library tags (never a platform tag). An
away clip (awayPremise true) never carries the business tag, on either platform. Each sentence names the list it is
about (youtube.hashtags, tiktok.hashtags); the one check judges each platform's list once per short in both engines.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        python3 -B -m unittest discover -s scripts/shorts/tests -p 'test_hashtags.py'
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fake_queue import FakeQueue
from stream_fixtures import GOOD_WORDS, SHORTS, make_config, state, tiktok_post, youtube_post
from stream_fixtures import words as reply_words  # a test below has a loop variable named words
from test_clip_job import LIBRARY, SID, SOURCE, fake_copy_writer
from command_writer import GOOD_DESCRIPTION, GOOD_TITLE, CommandJobCase, reply_of, short

import clip_job
import recut

LIBRARY_FILE = SHORTS / "hashtag-library.json"
# The example library's sets, lead tag first, in the library's order.
SETS = {
    "build-the-business": ("#StartupLife", "#BuildInPublic", "#AIAutomation"),
    "coding": ("#AICoding", "#Debugging", "#BuildInPublic"),
    "agents": ("#AIAgents", "#AgenticAI", "#BuildInPublic"),
    "fail-then-fix": ("#Debugging", "#AIFails", "#BuildInPublic"),
    "funny": ("#AIHumor", "#TechHumor", "#BuildInPublic"),
    "earned-motivation": ("#Mindset", "#Perseverance", "#BuildInPublic"),
}
TYPES = "build-the-business, coding, agents, fail-then-fix, funny, earned-motivation"
ABOUT_BUSINESS = "a clip about building the business (clipType build-the-business, or alsoBusiness true)"
MONEY = "#StartupLife"
# the sentence for an away clip that is the business type or alsoBusiness, said once per moment.
AWAY_BUSINESS = (f"an away clip (awayPremise true) never carries {MONEY}, because there it implies earnings: alsoBusiness "
                 "must be false and clipType can't be build-the-business; pick another clip type (coding, agents, "
                 "fail-then-fix, funny, earned-motivation)")
AWAY_MONEY = f"{MONEY} is never used on an away clip (awayPremise true), on either platform"


def raw_library() -> dict:
    return json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))


def problems(clip_type, also_business, hashtags, target: str = "youtube", away: object = False) -> list[str]:
    """The one check on one platform's list (YouTube's unless `target` says otherwise; not away)."""
    return clip_job.hashtag_problems(LIBRARY, clip_type, also_business, hashtags, away_premise=away, target=target)


def expected(clip_type: str, also_business: bool, target: str = "youtube") -> str:
    """The last sentence of every failing check: the set the library gives, so the writer can copy it."""
    line = " ".join(clip_job.hashtag_set(LIBRARY, clip_type, also_business))
    lead = f"for clipType {clip_type} with alsoBusiness {json.dumps(also_business)} the {target}.hashtags"
    if target == "youtube":
        return f"{lead} are {line}, in that order"
    return f"{lead} start with {line}, in that order, then up to 2 more tags from the hashtag library"


def moment_tags(clip_type: str, also_business: bool, youtube: object = None, tiktok: object = None,
                away: object = False) -> dict:
    """A moment's words (stream_fixtures.words) with its clip type and each platform's list: the library set unless
    given."""
    tags = list(clip_job.hashtag_set(LIBRARY, clip_type, also_business))
    return reply_words(awayPremise=away, clipType=clip_type, alsoBusiness=also_business,
                       youtube={"hashtags": tags if youtube is None else youtube},
                       tiktok={"hashtags": tags if tiktok is None else tiktok})


def own_list_calls(check: mock.Mock, given: dict) -> dict[str, int]:
    """How often the one check judged each platform's own list: the reply's list object itself, not a line a caption
    check split again, by Target."""
    counts = {"youtube": 0, "tiktok": 0}
    for call in check.call_args_list:
        target = call.kwargs.get("target")
        if target in counts and call.args[3] is given[target]["hashtags"]:
            counts[target] += 1
    return counts


class TempCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-hashtags-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")

    def write_library(self, content: object, name: str = "library.json") -> Path:
        """A library file under tmp: a dict is written as JSON, a str as is."""
        path = self.tmp / name
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return path


# -- the library file -----------------------------------------------------------------------------------------------

class LibraryFileTest(TempCase):
    def test_the_tracked_library_holds_the_example_sets_lead_tag_first(self):
        raw = raw_library()
        self.assertEqual({key: tuple(value["tags"]) for key, value in raw["types"].items()}, SETS)
        self.assertEqual(list(raw["types"]), list(SETS), "the order the writer and the prompt see")
        self.assertEqual((raw["tagsPerShort"], raw["anchor"], raw["businessTag"]), (3, "#BuildInPublic", "#StartupLife"))
        self.assertEqual((LIBRARY["types"], LIBRARY["businessType"]), (SETS, "build-the-business"))

    def test_every_clip_type_has_a_one_line_about(self):
        for key, about in LIBRARY["about"].items():
            with self.subTest(key):
                self.assertTrue(about and "\n" not in about and len(about) <= 100, about)

    def test_the_platform_tags_are_listed_in_the_library_and_compared_without_capitals(self):
        for tag in ("#Shorts", "#Reels", "#fyp", "#foryou", "#viral", "#FYP", "#ForYou", "#Viral", "#YouTubeShorts",
                    "#Trending", "#Subscribe", "#SHORTS"):
            with self.subTest(tag):
                self.assertIn(tag.casefold(), LIBRARY["banned"])
        self.assertIn("#Shorts", raw_library()["platformTags"])

    def test_the_business_variants_are_derived_in_code_and_never_stored(self):
        raw = raw_library()
        lists = [value["tags"] for value in raw["types"].values()] + [raw["platformTags"]]

        def every_list(value):
            if isinstance(value, dict):
                for inner in value.values():
                    yield from every_list(inner)
            elif isinstance(value, list):
                yield value
        self.assertEqual(list(every_list(raw)), lists, "the six sets and the platform tags are the only lists in the file")
        self.assertEqual(clip_job.hashtag_set(LIBRARY, "coding", True), ("#StartupLife", "#BuildInPublic", "#AICoding"))
        self.assertEqual(clip_job.hashtag_set(LIBRARY, "funny", True), ("#StartupLife", "#BuildInPublic", "#AIHumor"))
        for key, tags in SETS.items():
            with self.subTest(key):
                self.assertEqual(clip_job.hashtag_set(LIBRARY, key, False), tags)
                variant = clip_job.hashtag_set(LIBRARY, key, True)
                self.assertEqual(variant, tags if key == "build-the-business" else ("#StartupLife", "#BuildInPublic", tags[0]))
                self.assertEqual(len(set(variant)), 3)

    def test_the_config_requires_an_absolute_hashtagLibraryPath(self):
        for bad in ("relative/hashtag-library.json", 7):  # empty means the library shipped beside the scripts
            with self.subTest(bad=bad), self.assertRaises(state.ConfigError):
                make_config(self.tmp, hashtagLibraryPath=bad)
        cfg = make_config(self.tmp, hashtagLibraryPath="")[0]
        self.assertEqual(Path(cfg["hashtagLibraryPath"]), clip_job.HERE / "hashtag-library.json")


class LoadLibraryTest(TempCase):
    def refused(self, content: object) -> clip_job.JobError:
        with self.assertRaises(clip_job.JobError) as caught:
            clip_job.load_hashtag_library(self.write_library(content))
        self.assertFalse(caught.exception.skip, "a retryable failure: the usual backoff")
        self.assertTrue(caught.exception.reason.endswith("so the titles and captions weren't written yet"))
        return caught.exception

    def changed(self, change) -> dict:
        raw = raw_library()
        change(raw)
        return raw

    def test_a_missing_or_unreadable_library_is_a_clear_job_failure(self):
        with self.assertRaisesRegex(clip_job.JobError, "the hashtag library is missing") as caught:
            clip_job.load_hashtag_library(self.tmp / "absent.json")
        self.assertFalse(caught.exception.skip)
        (self.tmp / "folder.json").mkdir()
        with self.assertRaisesRegex(clip_job.JobError, "the hashtag library can't be read"):
            clip_job.load_hashtag_library(self.tmp / "folder.json")

    def test_an_empty_library_is_a_clear_job_failure(self):
        for content in ("", " \n", "{}", self.changed(lambda raw: raw.update(types={}))):
            with self.subTest(content=str(content)[:40]):
                self.assertIn("the hashtag library is empty", self.refused(content).reason)

    def test_a_malformed_library_is_a_clear_job_failure(self):
        for content in ("{", '{"types": {"coding": }', "#AICoding #Debugging"):
            with self.subTest(content=content):
                self.assertIn("the hashtag library isn't valid JSON", self.refused(content).reason)

    def test_each_invalid_library_is_refused_and_the_reason_names_the_rule(self):
        def types(raw):
            return raw["types"]

        cases = {
            "tagsPerShort must be 3": [lambda raw: raw.update(tagsPerShort=2), lambda raw: raw.update(tagsPerShort=True),
                                       lambda raw: raw.update(tagsPerShort=3.0), lambda raw: raw.pop("tagsPerShort")],
            "platformTags must be a list of tags": [lambda raw: raw.pop("platformTags"), lambda raw: raw.update(platformTags=[]),
                                                    lambda raw: raw.update(platformTags=["Shorts"])],
            'clip type "coding" must have exactly 3 tags': [lambda raw: types(raw)["coding"].update(tags=["#AICoding", "#Debugging"]),
                                                            lambda raw: types(raw)["coding"]["tags"].append("#AIAgents"),
                                                            lambda raw: types(raw)["coding"].update(tags="#AICoding")],
            'clip type "coding" has a tag twice': [lambda raw: types(raw)["coding"].update(tags=["#AICoding", "#AICoding", "#BuildInPublic"])],
            "is not a CamelCase tag": [lambda raw: types(raw)["coding"].update(tags=["#aicoding", "#Debugging", "#BuildInPublic"]),
                                       lambda raw: types(raw)["coding"].update(tags=["AICoding", "#Debugging", "#BuildInPublic"]),
                                       lambda raw: types(raw)["coding"].update(tags=["#AI-Coding", "#Debugging", "#BuildInPublic"]),
                                       lambda raw: types(raw)["coding"].update(tags=["#AICODING", "#Debugging", "#BuildInPublic"]),
                                       lambda raw: raw.update(anchor="BuildInPublic")],
            "is a platform tag": [lambda raw: types(raw)["coding"].update(tags=["#AICoding", "#Shorts", "#BuildInPublic"]),
                                  lambda raw: types(raw)["funny"].update(tags=["#AIHumor", "#ViRaL", "#BuildInPublic"])],
            "is spelled #BuildInPublic elsewhere in the library": [
                lambda raw: types(raw)["funny"].update(tags=["#AIHumor", "#TechHumor", "#BuildinPublic"])],
            "the businessTag #StartupLife must be in exactly one clip type's set (it is in 2)": [
                lambda raw: types(raw)["coding"].update(tags=["#StartupLife", "#AICoding", "#BuildInPublic"])],
            "the businessTag #StartupLife must be in exactly one clip type's set (it is in 0)": [
                lambda raw: types(raw)["build-the-business"].update(tags=["#AIAutomation", "#BuildInPublic", "#AIAgents"])],
            'clip type "build-the-business": #StartupLife must come first': [
                lambda raw: types(raw)["build-the-business"].update(tags=["#BuildInPublic", "#StartupLife", "#AIAutomation"])],
            "its lead tag can't be the anchor": [lambda raw: types(raw)["coding"].update(tags=["#BuildInPublic", "#AICoding", "#Debugging"])],
            "the anchor and the businessTag must differ": [lambda raw: raw.update(anchor="#StartupLife")],
            'clip type "agents" has no about line': [lambda raw: types(raw)["agents"].update(about=" "),
                                                     lambda raw: types(raw)["agents"].pop("about")],
            'clip type "agents" must be a named object with about and tags': [lambda raw: types(raw).update(agents=["#AIAgents"])],
            "types must hold at least one clip type": [lambda raw: raw.update(types=[["#AICoding"]]), lambda raw: raw.pop("types")],
        }
        for rule, changes in cases.items():
            for index, change in enumerate(changes):
                with self.subTest(rule=rule, case=index):
                    reason = self.refused(self.changed(change)).reason
                    self.assertIn("the hashtag library is invalid", reason)
                    self.assertIn(rule, reason)
        for content in ("[1, 2, 3]", '"#AICoding"', "7"):
            with self.subTest(content=content):
                self.assertIn("is invalid", self.refused(content).reason)
                self.assertIn("it is not a JSON object", self.refused(content).reason)

    def test_the_reason_names_three_problems_and_counts_the_rest(self):
        raw = raw_library()
        for key in raw["types"]:
            raw["types"][key]["about"] = ""
        reason = self.refused(raw).reason
        self.assertEqual(reason.count("has no about line"), 3)
        self.assertIn("; and 3 more)", reason)

    def test_the_loaded_library_carries_every_spelling_once_and_the_banned_list_casefolded(self):
        self.assertEqual(LIBRARY["spellings"], frozenset(tag for tags in SETS.values() for tag in tags))
        self.assertEqual(LIBRARY["banned"], frozenset(tag.casefold() for tag in raw_library()["platformTags"]))
        self.assertEqual(LIBRARY["about"]["agents"], raw_library()["types"]["agents"]["about"])


# -- the one check, and the line code builds --------------------------------------------------------------------------

class HashtagProblemsTest(unittest.TestCase):
    """The  rules on YouTube's list (every sentence names the list, youtube.hashtags)."""

    def test_every_set_and_every_business_variant_passes_for_its_own_clip_type(self):
        for key in SETS:
            for also_business in (False, True):
                for target in ("youtube", "tiktok"):
                    with self.subTest(key=key, also_business=also_business, target=target):
                        self.assertEqual(problems(key, also_business, list(clip_job.hashtag_set(LIBRARY, key, also_business)),
                                                  target), [])

    def test_not_exactly_three_tags(self):
        self.assertEqual(problems("coding", False, ["#AICoding", "#Debugging"]),
                         ["youtube.hashtags must hold exactly 3 tags (given 2)", expected("coding", False)])
        self.assertEqual(problems("coding", False, ["#AICoding", "#Debugging", "#BuildInPublic", "#AIAgents"]),
                         ["youtube.hashtags must hold exactly 3 tags (given 4)", expected("coding", False)])
        self.assertIn("youtube.hashtags must hold exactly 3 tags (given 0)", problems("coding", False, []))

    def test_a_duplicate(self):
        self.assertEqual(problems("coding", False, ["#AICoding", "#AICoding", "#BuildInPublic"]),
                         ['the hashtag "#AICoding" is in youtube.hashtags twice', expected("coding", False)])

    def test_not_camel_case(self):
        for tag in ("#aicoding", "#AICODING", "AICoding", "#AI_Coding", "#AI Coding", "#AICoding\n#Evil", "\uff03AICoding", "#"):
            with self.subTest(tag=tag):
                found = problems("coding", False, [tag, "#Debugging", "#BuildInPublic"])
                self.assertEqual(found, [f"the hashtag {json.dumps(tag, ensure_ascii=False)} in youtube.hashtags is not "
                                         "CamelCase (a # and then words that each start with a capital, letters and digits "
                                         "only)", expected("coding", False)])

    def test_the_typo_guard_takes_only_the_exact_library_spelling(self):
        """No normalising and no near match: one letter, one capital or a stray space away from a library tag fails."""
        for clip_type, also_business, index, near in (("coding", True, 0, "#StartupLiife"),
                                                      ("coding", True, 0, "#StartupLifE"),
                                                      ("coding", True, 0, "#StartupL1fe"), ("coding", False, 0, "#AiCoding"),
                                                      ("coding", False, 0, "#AICodng"), ("agents", False, 1, "#AgenticAi"),
                                                      ("funny", False, 2, "#BuildInPubIic")):
            tags = list(clip_job.hashtag_set(LIBRARY, clip_type, also_business))
            tags[index] = near
            with self.subTest(near=near):
                found = problems(clip_type, also_business, tags)
                self.assertIn(f'the hashtag "{near}" in youtube.hashtags is not in the hashtag library (write each tag '
                              "exactly as the library spells it)", found)
                self.assertEqual(found[-1], expected(clip_type, also_business))
        for spaced in ("#StartupLife ", " #StartupLife"):
            with self.subTest(spaced=spaced):
                self.assertIn(f'the hashtag "{spaced}" in youtube.hashtags is not CamelCase',
                              problems("coding", True, [spaced, "#BuildInPublic", "#AICoding"])[0])

    def test_a_platform_tag_in_any_capitals(self):
        for tag in ("#Shorts", "#shorts", "#FYP", "#fyp", "#ForYou", "#Viral", "#Reels"):
            with self.subTest(tag=tag):
                self.assertEqual(problems("coding", False, ["#AICoding", "#Debugging", tag]),
                                 [f'the hashtag "{tag}" in youtube.hashtags is a platform tag, never used',
                                  expected("coding", False)])

    def test_the_business_tag_only_on_a_business_clip(self):
        self.assertEqual(problems("coding", False, ["#StartupLife", "#BuildInPublic", "#AICoding"]),
                         [f"#StartupLife is only for {ABOUT_BUSINESS}", expected("coding", False)])

    def test_a_business_clip_without_the_business_tag(self):
        self.assertEqual(problems("coding", True, ["#AICoding", "#Debugging", "#BuildInPublic"]),
                         [f"{ABOUT_BUSINESS} leads with #StartupLife", expected("coding", True)])
        self.assertEqual(problems("build-the-business", False, ["#AIAutomation", "#BuildInPublic", "#AICoding"]),
                         [f"{ABOUT_BUSINESS} leads with #StartupLife", expected("build-the-business", False)],
                         "the business clip type is a business clip without the flag")

    def test_the_business_tag_comes_first(self):
        self.assertEqual(problems("coding", True, ["#BuildInPublic", "#StartupLife", "#AICoding"]),
                         ["#StartupLife comes first", expected("coding", True)])

    def test_a_valid_set_for_another_type_or_another_order_fails(self):
        self.assertEqual(problems("coding", False, ["#AIAgents", "#AgenticAI", "#BuildInPublic"]), [expected("coding", False)])
        self.assertEqual(problems("coding", False, ["#Debugging", "#AICoding", "#BuildInPublic"]), [expected("coding", False)])
        self.assertEqual(problems("agents", True, ["#StartupLife", "#BuildInPublic", "#AICoding"]), [expected("agents", True)])

    def test_a_bad_clip_type_or_flag_is_named_with_the_allowed_values(self):
        for clip_type in ("Coding", "", None, 5, "build the business"):
            with self.subTest(clip_type=clip_type):
                self.assertEqual(problems(clip_type, False, ["#AICoding", "#Debugging", "#BuildInPublic"]),
                                 [f"clipType must be one of {TYPES} (given: {json.dumps(clip_type)})"])
        for flag in ("false", 0, 1, None):
            with self.subTest(flag=flag):
                self.assertEqual(problems("coding", flag, ["#AICoding", "#Debugging", "#BuildInPublic"]),
                                 [f"alsoBusiness must be true or false (given: {json.dumps(flag)})"])

    def test_hashtags_that_are_not_a_list_of_tags(self):
        for given in ("#AICoding #Debugging #BuildInPublic", None, ["#AICoding", 5, "#BuildInPublic"], {"tags": []}):
            with self.subTest(given=given):
                self.assertEqual(problems("coding", False, given),
                                 ["youtube.hashtags must be a list of exactly 3 tags, each written in full with its # "
                                  f"(given: {clip_job.shown(given)})"])
                self.assertEqual(problems("coding", False, given, "tiktok"),
                                 ["tiktok.hashtags must be a list of 3 to 5 tags, each written in full with its # "
                                  f"(given: {clip_job.shown(given)})"])

    def test_a_long_value_is_cut_in_the_sentence(self):
        tag = "#" + "Long" * 30
        found = problems("coding", False, ["#AICoding", "#Debugging", tag])
        self.assertIn('the hashtag "#LongLongLongLongLongLongLongLongLon... in youtube.hashtags is not in the hashtag library',
                      found[0])
        self.assertLessEqual(len(clip_job.shown(tag)), clip_job.SHOWN_MAX_CHARS)


class PerPlatformHashtagsTest(unittest.TestCase):
    """YouTube exactly the set; TikTok the set first, then 0 to 2 more library tags; never the
    business tag on an away clip, on either platform, for every clip type."""

    def test_youtube_takes_exactly_three_and_tiktok_three_to_five(self):
        coding = list(SETS["coding"])
        self.assertEqual(problems("coding", False, coding + ["#AIAgents"]),
                         ["youtube.hashtags must hold exactly 3 tags (given 4)", expected("coding", False)])
        for extra in ([], ["#AIAgents"], ["#AIAgents", "#AIHumor"]):
            with self.subTest(extra=extra):
                self.assertEqual(problems("coding", False, coding + extra, "tiktok"), [])
        self.assertEqual(problems("coding", False, coding + ["#AIAgents", "#AIHumor", "#TechHumor"], "tiktok"),
                         ["tiktok.hashtags must hold 3 to 5 tags (given 6)"])
        self.assertEqual(problems("coding", False, coding[:2], "tiktok"),
                         ["tiktok.hashtags must hold 3 to 5 tags (given 2)", expected("coding", False, "tiktok")])
        self.assertEqual((clip_job.HASHTAGS_PER_SHORT, clip_job.TIKTOK_HASHTAGS_MAX), (3, 5))

    def test_a_tiktok_extra_is_a_distinct_camelcase_library_tag_and_never_a_platform_tag(self):
        coding = list(SETS["coding"])
        for extra, sentence in (("#AIStuff", 'the hashtag "#AIStuff" in tiktok.hashtags is not in the hashtag library'),
                                ("#AiAgents", 'the hashtag "#AiAgents" in tiktok.hashtags is not in the hashtag library'),
                                ("#aiagents", 'the hashtag "#aiagents" in tiktok.hashtags is not CamelCase'),
                                ("#Shorts", 'the hashtag "#Shorts" in tiktok.hashtags is a platform tag, never used'),
                                ("#fyp", 'the hashtag "#fyp" in tiktok.hashtags is a platform tag, never used'),
                                ("#Debugging", 'the hashtag "#Debugging" is in tiktok.hashtags twice')):
            with self.subTest(extra=extra):
                found = problems("coding", False, coding + [extra], "tiktok")
                self.assertTrue(any(problem.startswith(sentence) for problem in found), found)

    def test_tiktok_starts_with_the_set_in_its_order(self):
        coding = list(SETS["coding"])
        for tags in (["#AIAgents", *coding], [coding[1], coding[0], coding[2]], [coding[0], "#AIAgents", *coding[1:]]):
            with self.subTest(tags=tags):
                self.assertIn(expected("coding", False, "tiktok"), problems("coding", False, tags, "tiktok"))

    def test_the_business_tag_is_never_a_tiktok_extra_on_a_clip_not_about_the_business(self):
        self.assertIn(f"#StartupLife is only for {ABOUT_BUSINESS}",
                      problems("coding", False, list(SETS["coding"]) + [MONEY], "tiktok"))
        self.assertNotIn(MONEY, clip_job.extra_tags(LIBRARY), "the extras offered to the writer never include it")

    def test_d6_an_away_clip_never_carries_the_business_tag_on_either_platform_whatever_its_clip_type(self):
        for key in SETS:
            for target in ("youtube", "tiktok"):
                with self.subTest(key=key, target=target):
                    # the business type or alsoBusiness on an away clip: the away rule's sentence, whatever the list says
                    business = list(clip_job.hashtag_set(LIBRARY, key, True))
                    self.assertIn(AWAY_BUSINESS, problems(key, True, business, target, away=True))
                    if key == "build-the-business":
                        self.assertIn(AWAY_BUSINESS, problems(key, False, list(SETS[key]), target, away=True))
                        continue
                    # another type, not alsoBusiness: its own set passes, and the business tag anywhere fails
                    self.assertEqual(problems(key, False, list(SETS[key]), target, away=True), [])
                    with_money = [MONEY, *SETS[key][1:]] if target == "youtube" else [*SETS[key], MONEY]
                    found = problems(key, False, with_money, target, away=True)
                    self.assertIn(AWAY_MONEY, found)
                    self.assertNotIn(AWAY_BUSINESS, found)

    def test_d6_when_the_premise_is_not_away_the_business_rules_stand(self):
        for target in ("youtube", "tiktok"):
            with self.subTest(target=target):
                self.assertEqual(problems("build-the-business", False, list(SETS["build-the-business"]), target), [])
                self.assertEqual(problems("agents", True, list(clip_job.hashtag_set(LIBRARY, "agents", True)), target), [])
                self.assertIn(f"{ABOUT_BUSINESS} leads with {MONEY}", problems("agents", True, list(SETS["agents"]), target))
                self.assertIn(f"{MONEY} is only for {ABOUT_BUSINESS}",
                              problems("agents", False, [MONEY, "#BuildInPublic", "#AIAgents"], target))

    def test_away_premise_must_be_true_or_false(self):
        coding = list(SETS["coding"])
        self.assertEqual(problems("coding", False, coding, away=None),
                         [f"awayPremise is missing: true when the clip's premise is {clip_job.AWAY_PREMISE_ABOUT}, else false"])
        for given in ("yes", 1, "true"):
            with self.subTest(given=given):
                self.assertEqual(problems("coding", False, coding, away=given),
                                 [f"awayPremise must be true or false (given: {json.dumps(given)})"])

    def test_a_moment_is_judged_once_per_platform_and_its_own_sentences_are_said_once(self):
        given = moment_tags("build-the-business", False, away=True)
        with mock.patch.object(clip_job, "hashtag_problems", wraps=clip_job.hashtag_problems) as check:
            found = clip_job.moment_hashtag_problems(LIBRARY, given)
        self.assertEqual([call.kwargs["target"] for call in check.call_args_list], ["youtube", "tiktok"])
        self.assertEqual(found.count(AWAY_BUSINESS), 1, "the moment's away-rule sentence is said once, not per platform")
        bare = {key: value for key, value in given.items() if key not in ("youtube", "tiktok")}
        self.assertEqual(clip_job.moment_hashtag_problems(LIBRARY, bare), [AWAY_BUSINESS],
                         "with no block at all, the moment's own fields are still judged")


class TagLineTest(unittest.TestCase):
    def test_code_joins_the_line_in_the_given_order_one_space_apart(self):
        self.assertEqual(clip_job.hashtag_line(["#StartupLife", "#BuildInPublic", "#AIHumor"]),
                         "#StartupLife #BuildInPublic #AIHumor")
        for given in (None, "#AICoding #Debugging #BuildInPublic", ["#AICoding", 5], 3):
            with self.subTest(given=given):
                self.assertEqual(clip_job.hashtag_line(given), "", "no line; the check fails the moment")

    def test_the_post_text_is_the_description_a_new_line_and_the_tag_line(self):
        line = clip_job.hashtag_line(list(SETS["funny"]))
        self.assertEqual(clip_job.build_post_text("Ever waited on one thing too long?", line),
                         "Ever waited on one thing too long?\n#AIHumor #TechHumor #BuildInPublic")

    def test_the_caption_check_takes_only_the_line_built_from_the_set(self):
        """The reply's list is judged on its own, once per short (moment_hashtag_problems); the
        caption check is the second lock and accepts only a line hashtag_line builds from a list the rules allow for
        the moment, for the post text's own platform (`target`, YouTube unless given)."""
        title, tags = "It works. Finally.", {"library": LIBRARY, "clipType": "funny", "alsoBusiness": True}
        line = "#StartupLife #BuildInPublic #AIHumor"
        self.assertEqual(clip_job.copy_rule_problems(clip_job.build_caption(title, line), "caption", tags=tags), [])
        problem = clip_job.CAPTION_TAG_LINE_PROBLEM.format(label="caption")
        for bad in ("#AIHumor #TechHumor #BuildInPublic", "#BuildInPublic #StartupLife #AIHumor",
                    "#StartupLife, #BuildInPublic, #AIHumor", "#StartupLife  #BuildInPublic #AIHumor",
                    "#StartupLife #BuildInPublic", "#StartupLife #BuildInPublic #AIHumor #AIAgents", ""):
            with self.subTest(line=bad):
                self.assertIn(problem, clip_job.copy_rule_problems(clip_job.build_caption(title, bad), "caption", tags=tags))
        # on TikTok the same set may end with up to two more library tags, never more
        tiktok = dict(tags, target="tiktok")
        self.assertEqual(clip_job.caption_problems(f"{title}\n{line} #AIAgents", tiktok), [])
        self.assertIn(problem, clip_job.caption_problems(f"{title}\n{line} #AIAgents #AICoding #Debugging", tiktok))
        good = clip_job.build_caption(title, " ".join(SETS["funny"]))
        for clip_type, also_business in (("comedy", False), (None, False), ("funny", "no"), ("funny", None)):
            with self.subTest(clip_type=clip_type, also_business=also_business):
                self.assertIn(problem, clip_job.copy_rule_problems(
                    good, "caption", tags={"library": LIBRARY, "clipType": clip_type, "alsoBusiness": also_business}))
        with self.assertRaisesRegex(ValueError, "needs the moment's tags"):
            clip_job.copy_rule_problems(good, "caption")


# -- the bare engine (write_copy) ------------------------------------------------------------------------------------

class BareEngineTest(TempCase):
    def setUp(self):
        super().setUp()
        self.cfg = make_config(self.tmp)[0]
        media = Path(self.cfg["mediaRoot"]) / SID
        media.mkdir(parents=True)
        clip = {"key": "k-01", "videoPath": str(media / "k-01.mp4"), "startMs": 0, "endMs": 40000, "durationMs": 40000,
                "score": 80, "transcript": "words", "onVideoTitle": "", "title": None, "content": None, "slopScore": None,
                "copyNote": None, "copyAttempts": 0, "scheduledFor": None, "recordId": None, "hookSeconds": None,
                "brand": {"state": "pending"}, "held": None}
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])

    def run_copy(self, replies):
        writer, calls = fake_copy_writer(replies)
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(self.cfg, SID)
        return state.read_ledger(self.cfg)["sources"][SID]["clips"][0], calls

    @staticmethod
    def reply(title: str, clip_type: str, also_business: bool, tags: object, tiktok: object = None) -> dict:
        """One short's reply: its title and its words, `tags` as YouTube's list and TikTok's the library
        set unless given."""
        return {"candidates": [title], "hookSeconds": 8,
                **moment_tags(clip_type, also_business, youtube=tags, tiktok=tiktok)}

    def test_the_library_tags_for_the_clip_type_end_the_content(self):
        tags = ["#StartupLife", "#BuildInPublic", "#AIAgents"]
        given = self.reply("Mia ran the standup", "agents", True, tags, tiktok=[*tags, "#AICoding"])
        clip, calls = self.run_copy([{"*": given}])
        self.assertEqual(len(calls), 1)
        self.assertEqual((clip["content"], clip["held"]),
                         (f"{GOOD_DESCRIPTION}\n#StartupLife #BuildInPublic #AIAgents", None))
        self.assertEqual(clip["tiktokContent"], tiktok_post(given))  # TikTok's set, then its extra
        self.assertTrue(clip["tiktokContent"].endswith("\n#StartupLife #BuildInPublic #AIAgents #AICoding"))

    def test_a_wrong_set_is_sent_back_with_the_sentence_and_the_rewrite_is_queued(self):
        wrong = self.reply("Mia ran the standup", "agents", False, ["#AICoding", "#Debugging", "#BuildInPublic"])
        right = self.reply("Mia ran the standup", "agents", False, ["#AIAgents", "#AgenticAI", "#BuildInPublic"])
        clip, calls = self.run_copy([{"*": wrong}, {"*": right}])
        self.assertEqual(len(calls), 2)
        self.assertIn("The awayPremise, clip type, YouTube words or TikTok words you gave k-01 failed a check. Write them "
                      f"again, fixing this: {expected('agents', False)}", calls[1]["prompt"])
        self.assertNotIn('- "Mia ran the standup":', calls[1]["prompt"], "the title passed: the tags are the short's")
        self.assertEqual(clip["content"], f"{GOOD_DESCRIPTION}\n#AIAgents #AgenticAI #BuildInPublic")
        log = (state.logs_dir(self.cfg) / f"{SID}.copy.log").read_text(encoding="utf-8")
        self.assertIn(f"k-01: words {expected('agents', False)} ", log)
        self.assertIn('"hashtags": ["#AICoding", "#Debugging", "#BuildInPublic"]', log)

    def test_a_typo_that_is_never_fixed_is_held_after_the_third_try(self):
        typo = self.reply("Mia ran the standup", "coding", True, ["#StartupLiife", "#BuildInPublic", "#AICoding"])
        clip, calls = self.run_copy([{"*": typo}] * 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        self.assertIn('"#StartupLiife" in youtube.hashtags is not in the hashtag library', clip["held"]["why"])

    def test_the_bare_engine_calls_the_one_check_once_per_short_on_each_platforms_list(self):
        """Per platform, the reply's own list for each platform is judged once per short,
        however many candidates it has (the caption check's calls on the lines code built are the second lock)."""
        tags = ["#StartupLife", "#BuildInPublic", "#AIAgents"]
        given = self.reply("Mia ran the standup", "agents", True, tags)
        given["candidates"].append("The standup ran itself")
        with mock.patch.object(clip_job, "hashtag_problems", wraps=clip_job.hashtag_problems) as check:
            clip, _calls = self.run_copy([{"*": given}])
        self.assertEqual(own_list_calls(check, given), {"youtube": 1, "tiktok": 1})
        self.assertEqual((clip["held"], clip["runnersUp"]), (None, ["The standup ran itself"]))

    def test_a_line_not_joined_by_hashtag_line_is_never_queued_even_when_the_lists_pass(self):
        """The caption check is the second lock (on both platforms' post texts): the model
        never types a line, and a line code joined any other way fails, whatever the lists said."""
        given = self.reply("Mia ran the standup", "coding", False, list(SETS["coding"]))
        with mock.patch.object(clip_job, "hashtag_line", lambda tags: ", ".join(tags)):
            clip, calls = self.run_copy([{"*": given}])
        self.assertEqual(len(calls), 3)
        self.assertEqual((clip["held"] or {}).get("what"), "copy")
        for label in ("YouTube post", "TikTok caption"):
            self.assertIn(clip_job.CAPTION_TAG_LINE_PROBLEM.format(label=label), clip["held"]["why"])

    # -- the REAL reply parse (call_copy_model); only the copy helper's subprocess is faked ----------

    def run_real(self, hashtags_per_call: list, target: str = "youtube") -> tuple[dict, list[str], list[dict]]:
        """write_copy with the real call_copy_model: the copy helper's subprocess answers each call with the next reply
        (the last one repeats), whose one short carries that call's list exactly as given as its `target` platform's
        hashtags (; its other words are GOOD_WORDS'). The card-fit helper and the humanizer are faked. Then
        the queue stage, through the fake queue. Returns the ledger clip, the prompt text of each call and the queued
        posts."""
        prompts, real_run = [], subprocess.run

        def fake_run(argv, *args, **kwargs):
            if len(argv) > 1 and argv[1] == str(clip_job.COPY_HELPER):
                request = json.loads(kwargs["input"])
                content = request["payload"]["messages"][1]["content"]  # a string, or text and image parts (frames)
                prompts.append(content if isinstance(content, str)
                               else "".join(part["text"] for part in content if part.get("type") == "text"))
                tags = hashtags_per_call[min(len(prompts), len(hashtags_per_call)) - 1]
                reply = {"shorts": [{"key": "k-01", "hookSeconds": 8, **reply_words(**{target: {"hashtags": tags}}),
                                     "candidates": [{"title": "Mia ran the standup"}]}]}
                return subprocess.CompletedProcess(argv, 0, json.dumps({"content": json.dumps(reply)}), "")
            return real_run(argv, *args, **kwargs)
        queue = FakeQueue().start()
        self.addCleanup(queue.stop)
        cfg = dict(self.cfg, queue={"kind": "http", "url": queue.url, "path": ""})
        with mock.patch.object(clip_job.subprocess, "run", fake_run), \
                mock.patch.object(clip_job, "title_fit_problems", lambda titles: [None] * len(titles)), \
                mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(cfg, SID)
        clip_job.queue_clips(cfg, SID)
        return state.read_ledger(cfg)["sources"][SID]["clips"][0], prompts, queue.posts_by_method("POST")

    def test_the_real_reply_parse_queues_the_right_list_as_code_joins_it(self):
        clip, prompts, posts = self.run_real([list(SETS["coding"])])
        self.assertEqual((len(prompts), clip["held"]), (1, None))
        self.assertEqual([(post["body"]["shortTargets"], post["body"]["content"]) for post in posts],
                         [(["youtube"], f"{GOOD_DESCRIPTION}\n#AICoding #Debugging #BuildInPublic"),
                          (["tiktok"], tiktok_post(GOOD_WORDS))])

    def test_a_reply_list_that_is_not_three_library_tags_is_held_through_the_real_parse_and_never_queued(self):
        """Each of these lists used to reach the caption check only as the caption's re-split last line, so a model-
        typed line or a valid-looking join could be queued. Now the list itself fails, the retry prompt carries the
        sentence once for the short, and after the third try the short is held and nothing is queued, on either
        platform (a bad TikTok list holds the YouTube record too)."""
        cases = {
            "a line typed inside a tag element": ["Watch the end, it gets worse\n#AICoding", "#Debugging", "#BuildInPublic"],
            "a newline inside a tag": ["#AICoding\n#Debugging", "#BuildInPublic"],
            "two tags in one element": ["#AICoding #Debugging", "#BuildInPublic"],
            "an empty element": ["#AICoding", "#Debugging", "#BuildInPublic", ""],
            "two tags in one element and an empty one": ["#AICoding #Debugging", "#BuildInPublic", ""],
            "not a list": "#AICoding #Debugging #BuildInPublic",
        }
        for target in ("youtube", "tiktok"):
            for name, tags in cases.items():
                with self.subTest(name, target=target):
                    self.setUp()  # a fresh ledger per case
                    expected_problems = clip_job.hashtag_problems(LIBRARY, "coding", False, tags, away_premise=False,
                                                                  target=target)
                    self.assertTrue(expected_problems, "the case must break the rule")
                    clip, prompts, posts = self.run_real([tags], target)
                    self.assertEqual(len(prompts), 3, "every attempt is spent")
                    self.assertEqual((clip["held"] or {}).get("what"), "copy")
                    self.assertEqual(posts, [], "a held Short is never queued, on either platform")
                    for problem in expected_problems:
                        self.assertIn(problem, clip["held"]["why"])
                    self.assertIn(f"you gave k-01 failed a check. Write them again, fixing this: {expected_problems[0]}",
                                  prompts[1])

    def test_a_bad_list_fixed_on_the_retry_is_queued_with_the_line_code_joins(self):
        clip, prompts, posts = self.run_real([["#AICoding #Debugging", "#BuildInPublic", ""], list(SETS["coding"])])
        self.assertEqual(len(prompts), 2)
        self.assertIn('the hashtag "#AICoding #Debugging" in youtube.hashtags is not CamelCase', prompts[1])
        self.assertEqual((clip["held"], [post["body"]["content"] for post in posts]),
                         (None, [f"{GOOD_DESCRIPTION}\n#AICoding #Debugging #BuildInPublic", tiktok_post(GOOD_WORDS)]))

    def test_the_prompt_lists_every_clip_type_with_its_sets_from_the_library(self):
        system, _prompt = clip_job.copy_prompt("voice", "Stream A", [{"key": "k-01", "durationMs": 20000, "transcript": "x"}], {},
                                               library=LIBRARY)
        for key, tags in SETS.items():
            with self.subTest(key):
                self.assertIn(f"- {key}: {LIBRARY['about'][key]} hashtags: {' '.join(tags)}; alsoBusiness: "
                              + " ".join(clip_job.hashtag_set(LIBRARY, key, True)), system)
        self.assertNotIn('"hashtag"', system)
        # TikTok's extras never include the business tag, as hashtag_problems and extraTags say
        self.assertIn(f"then 0 to 2 more tags from any list below except {MONEY}, each a different tag", system)

    def test_a_resumed_job_checks_the_library_again_before_any_model_call(self):
        for content in (None, "", "{", json.dumps({**raw_library(), "tagsPerShort": 2})):
            with self.subTest(content=content):
                path = self.tmp / "library.json"
                path.unlink(missing_ok=True)
                if content is not None:
                    path.write_text(content, encoding="utf-8")
                cfg = make_config(self.tmp, hashtagLibraryPath=str(path))[0]
                writer, calls = fake_copy_writer([{"*": self.reply("Fine", "coding", False, list(SETS["coding"]))}])
                with mock.patch.object(clip_job, "call_copy_model", writer), \
                        self.assertRaisesRegex(clip_job.JobError, "the hashtag library is (missing|empty|invalid)|isn't valid JSON"):
                    clip_job.write_copy(cfg, SID)
                self.assertEqual(calls, [])


# -- the command engine (an external writer program), through to the fake queue -----------------------------------------

class CommandEngineTest(CommandJobCase):
    # each platform's list in its own block; TikTok's adds one library tag after the set
    FUNNY = moment_tags("funny", True, tiktok=["#StartupLife", "#BuildInPublic", "#AIHumor", "#TechHumor"])
    BUSINESS = moment_tags("build-the-business", False, tiktok=[*SETS["build-the-business"], "#AIAgents"])

    def run_writer(self, cfg, *replies):
        with mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            return super().run_writer(cfg, *replies)

    def test_library_tags_reach_the_queued_content_through_the_fake_queue(self):
        queue = FakeQueue(media_root=self.tmp / "media").start()
        self.addCleanup(queue.stop)
        cfg = self.config(contentQueueUrl=queue.url)
        keys = [clip["key"] for clip in self.seed(cfg, count=2)]
        other = "We built the dashboard live"
        self.run_writer(cfg, reply_of(short(keys[0], words=self.FUNNY), short(keys[1], [other], words=self.BUSINESS)))
        clip_job.queue_clips(cfg, SID)
        posts = queue.posts_by_method("POST")
        self.assertEqual([post["status"] for post in posts], [201] * 4, "the fake route accepted every record")
        sent = {(post["body"]["title"], *post["body"]["shortTargets"]): post["body"]["content"] for post in posts}
        # one record per Target, each with its own words; YouTube's exactly the set, TikTok's set first
        self.assertEqual(sent, {
            (GOOD_TITLE, "youtube"): f"{GOOD_DESCRIPTION}\n#StartupLife #BuildInPublic #AIHumor",
            (GOOD_TITLE, "tiktok"): tiktok_post(self.FUNNY),
            ("We built the dashboard live", "youtube"): f"{GOOD_DESCRIPTION}\n#StartupLife #BuildInPublic #AIAutomation",
            ("We built the dashboard live", "tiktok"): tiktok_post(self.BUSINESS)})
        self.assertTrue(sent[(GOOD_TITLE, "tiktok")].endswith("\n#StartupLife #BuildInPublic #AIHumor #TechHumor"))

    def test_a_typo_comes_back_in_the_next_prompt_and_the_fix_is_queued(self):
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        typo = moment_tags("coding", True, youtube=["#StartupLiife", "#BuildInPublic", "#AICoding"])
        calls = self.run_writer(cfg, reply_of(short(key, words=typo)), reply_of(short(key, words=moment_tags("coding", True))))
        self.assertEqual(len(calls), 2)
        prompt = calls[1]["prompt"]
        self.assertIn('the hashtag "#StartupLiife" in youtube.hashtags is not in the hashtag library (write each tag '
                      "exactly as the library spells it)", prompt)
        self.assertIn(expected("coding", True), prompt)
        self.assertNotIn("Your last candidate", prompt, "the titles passed: the tag problem is the short's, said once")
        clip = self.clips(cfg)[0]
        self.assertEqual((clip["content"], clip.get("held")), (f"{GOOD_DESCRIPTION}\n#StartupLife #BuildInPublic #AICoding", None))
        log = (state.logs_dir(cfg) / f"{SID}.copy.log").read_text(encoding="utf-8")
        self.assertIn(f"{key}: words pass ", log)

    def test_tags_still_failing_after_the_last_attempt_hold_the_clip_even_when_the_description_fails_too(self):
        """A list still failing on either platform holds the whole clip; the description fallback (a failing description only)
        never queues one record alone or a bad list."""
        bad_lists = {"youtube": (moment_tags("coding", False, youtube=["#AICoding", "#Debugging", "#Shorts"]),
                                 '"#Shorts" in youtube.hashtags is a platform tag'),
                     "tiktok": (moment_tags("coding", False, tiktok=[*SETS["coding"], "#fyp"]),
                                '"#fyp" in tiktok.hashtags is a platform tag')}
        for target, (given, sentence) in bad_lists.items():
            for description in (GOOD_DESCRIPTION, "Short"):  # "Short" fails its length: the description fallback must not queue bad tags
                with self.subTest(target=target, description=description):
                    queue = FakeQueue(media_root=self.tmp / "media").start()
                    self.addCleanup(queue.stop)
                    cfg = self.config(contentQueueUrl=queue.url)
                    key = self.seed(cfg, count=1)[0]["key"]
                    calls = self.run_writer(cfg, reply_of(short(key, description=description, words=given)))
                    self.assertEqual(len(calls), 3)
                    clip = self.clips(cfg)[0]
                    self.assertEqual((clip["held"] or {}).get("what"), "copy")
                    self.assertIn(sentence, clip["held"]["why"])
                    clip_job.queue_clips(cfg, SID)
                    self.assertEqual(queue.posts_by_method("POST"), [], "a held Short is never queued, on either platform")

    def test_an_old_reply_is_refused_with_the_new_fields_named(self):
        """A reply with a hashtag per candidate, and one with a top-level description and hashtags, both fail their
        attempt, and the next prompt names what is missing (the two blocks)."""
        old_top_level = {"clipType": "coding", "alsoBusiness": False, "description": GOOD_DESCRIPTION,
                         "hashtags": list(SETS["coding"])}
        for name, given, old_fields in (("a hashtag per candidate", {}, ""),
                                        ("top-level description and hashtags", old_top_level,
                                         "; the old top-level description and hashtags are no longer read")):
            with self.subTest(name):
                self.setUp()
                cfg = self.config()
                key = self.seed(cfg, count=1)[0]["key"]
                old = {"key": key, "candidates": [{"title": GOOD_TITLE, "hashtag": "Coding"}], "hookSeconds": 8, **given}
                calls = self.run_writer(cfg, reply_of(old), reply_of(short(key)))
                problem = calls[1]["prompt"]
                self.assertIn("awayPremise is missing: true when the clip's premise is", problem)
                self.assertIn(f"youtube is missing: give an object with description (1 or 2 lines, 20-160 characters, no "
                              "question mark), hashtags (exactly 3 library tags) and, when the clip has a question for "
                              f"viewers, pinnedComment{old_fields}", problem)
                self.assertIn("tiktok is missing: give an object with hook (one line, 10-100 characters), hashtags (3 to 5 "
                              "library tags, the YouTube set first) and, when the clip raises a question, question (one "
                              f"line, 10-150 characters){old_fields}", problem)
                if not given:
                    self.assertIn(f"clipType must be one of {TYPES} (given: null)", problem)
                    self.assertIn("alsoBusiness must be true or false (given: null)", problem)
                self.assertEqual(self.clips(cfg)[0]["content"], youtube_post(GOOD_WORDS))

    def test_the_request_carries_the_library_and_the_rules_state_the_hashtag_rule(self):
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        system = self.run_writer(cfg, reply_of(short(key)))[0]["system"]
        for clip_type, tags in SETS.items():
            self.assertIn(f"- {clip_type}: {LIBRARY['about'][clip_type]} hashtags: {' '.join(tags)}", system)
        for words_ in ("youtube.hashtags is the list of exactly 3 tags given for that clip type, in that order",
                       "tiktok.hashtags starts with that same list in the same order, then 0 to 2 more tags from any list "
                       "below except #StartupLife", "An away short (awayPremise true) never carries #StartupLife",
                       "never a platform tag such as #Shorts"):
            with self.subTest(words_):
                self.assertIn(words_, system)
        # the tags TikTok may add after its set: every library tag but the business tag, each once
        extras = clip_job.extra_tags(LIBRARY)
        self.assertEqual(len(extras), len(set(extras)))
        self.assertNotIn(MONEY, extras)
        self.assertTrue({tag for tags in SETS.values() for tag in tags} - {MONEY} <= set(extras))

    def test_a_resumed_job_checks_the_library_again_before_the_writer_is_run(self):
        cfg = self.config(hashtagLibraryPath=str(self.tmp / "absent.json"))
        self.seed(cfg, count=1)
        with mock.patch.object(clip_job.copy_llm, "run_external_writer") as run:
            self.assertEqual(clip_job.run(cfg, SOURCE, out=lambda _line: None), 1)
        run.assert_not_called()
        entry = state.read_ledger(cfg)["sources"][SID]
        self.assertEqual(entry["state"], "retry")
        self.assertRegex(entry["error"], "^the hashtag library is missing")
        self.assertFalse((state.logs_dir(cfg) / f"{SID}.job-error.log").exists(), "a clear job failure, not a traceback")

    def test_command_engine_calls_the_one_check_once_per_moment(self):
        """Each platform's own list is judged once per moment, however many candidates were written."""
        cfg = self.config()
        key = self.seed(cfg, count=1)[0]["key"]
        two = [GOOD_TITLE, "The deploy went green on the third try"]
        given = short(key, two, words=self.FUNNY)
        with mock.patch.object(clip_job, "moment_hashtag_problems", wraps=clip_job.moment_hashtag_problems) as per_moment, \
                mock.patch.object(clip_job, "hashtag_problems", wraps=clip_job.hashtag_problems) as check:
            self.run_writer(cfg, reply_of(given))
        self.assertEqual(per_moment.call_count, 1, "the moment's lists are judged once, not once per candidate")
        library = clip_job.load_hashtag_library(cfg["hashtagLibraryPath"])
        for target in ("youtube", "tiktok"):
            check.assert_any_call(library, "funny", True, given[target]["hashtags"], away_premise=False, target=target)
        self.assertEqual(self.clips(cfg)[0]["runnersUp"], [two[1]])


# -- the preflight and the re-cut probe -------------------------------------------------------------------------------

class PreflightLibraryTest(TempCase):
    """A fresh job checks the hashtag library before it downloads or clips anything, like the writer's word lists."""

    def test_a_missing_empty_malformed_or_invalid_library_never_reaches_the_download_or_the_bridge(self):
        raw = raw_library()
        invalid = json.dumps({**raw, "platformTags": ["#Shorts"], "types": {**raw["types"], "funny": {
            "about": "x", "tags": ["#AIHumor", "#Shorts", "#BuildInPublic"]}}})
        not_an_object = json.dumps({**raw, "types": {**raw["types"], "agents": ["#AIAgents", "#AgenticAI", "#BuildInPublic"]}})
        types_a_list = json.dumps({**raw, "types": [raw["types"]["coding"]]})
        for mode, content, words in (("missing", None, "is missing"), ("empty", "", "is empty"),
                                     ("malformed", "{", "isn't valid JSON"), ("invalid", invalid, "is invalid"),
                                     ("type-not-an-object", not_an_object, "is invalid"), ("types-a-list", types_a_list, "is invalid")):
            with self.subTest(library=mode):
                folder = self.tmp / mode
                folder.mkdir()
                (folder / "voice.md").write_text("voice\n", encoding="utf-8")
                path = folder / "hashtag-library.json"
                if content is not None:
                    path.write_text(content, encoding="utf-8")
                for engine in ("bare", "command"):
                    cfg = make_config(folder, hashtagLibraryPath=str(path), copy={"engine": engine, "command": "unused-writer"}, dataDir=str(folder / engine))[0]
                    obtain, bridge, writer, launch = mock.Mock(), mock.Mock(), mock.Mock(), mock.Mock()
                    lines = []
                    with mock.patch.object(clip_job, "obtain_source", obtain), mock.patch.object(clip_job, "run_bridge", bridge), \
                            mock.patch.object(clip_job, "call_copy_model", writer), \
                            mock.patch.object(clip_job.copy_llm, "run_external_writer", launch), \
                            mock.patch.object(clip_job, "write_claude_wrapper", mock.Mock()) as wrapper, \
                            mock.patch.object(clip_job, "probe", mock.Mock()) as probe:
                        self.assertEqual(clip_job.run(cfg, SOURCE, out=lines.append), 1, "a retryable failure, not a skip")
                    for fake in (obtain, bridge, writer, launch, wrapper, probe):
                        fake.assert_not_called()
                    entry = state.read_ledger(cfg)["sources"][SID]
                    self.assertEqual((entry["state"], entry.get("clips", [])), ("retry", []))
                    self.assertIn(f"the hashtag library {words}", entry["error"])
                    self.assertGreater(entry["nextAttemptAt"], state.iso(state.now()), "the usual backoff")
                    self.assertIn("The watcher retries it at", lines[-1])
                    self.assertFalse(state.work_dir(cfg, SID).exists(), "nothing was downloaded or created")
                    self.assertFalse((state.logs_dir(cfg) / f"{SID}.claude-calls.log").exists())
                    self.assertFalse((state.logs_dir(cfg) / f"{SID}.job-error.log").exists(), "never a traceback")

    def test_the_tracked_library_lets_a_fresh_job_start_the_download(self):
        cfg = make_config(self.tmp)[0]
        obtain = mock.Mock(side_effect=clip_job.JobError("stop at the download for this test"))
        with mock.patch.object(clip_job, "obtain_source", obtain):
            self.assertEqual(clip_job.run(cfg, SOURCE, out=lambda _line: None), 1)
        obtain.assert_called_once()


class RecutProbeTest(TempCase):
    def new_copy(self, cfg, title: str):
        with mock.patch.object(clip_job, "check_copy", wraps=clip_job.check_copy) as check, \
                mock.patch.object(clip_job, "title_fit_problems", return_value=[None]), \
                mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            fields = recut.new_copy(cfg, title)
        return fields, check

    def test_the_title_probe_uses_a_fixed_valid_set_from_the_library(self):
        try:
            fields, check = self.new_copy(make_config(self.tmp)[0], "Can AI one shot a whole business?")
        except clip_job.JobError as error:  # the probe's own tag line must never be what fails a title
            self.fail(f"a good title was refused: {error.reason}")
        self.assertEqual(fields["title"], "Can AI one shot a whole business?")
        (title, caption, _fit, _hard, _flagged, tags), _kwargs = check.call_args
        self.assertEqual(caption, "Can AI one shot a whole business?\n#StartupLife #BuildInPublic #AIAutomation")
        self.assertEqual((tags["clipType"], tags["alsoBusiness"], tags["library"]["types"]), ("build-the-business", False, SETS))
        self.assertEqual(clip_job.copy_rule_problems(caption, "caption", tags=tags), [], "the probe's own line always passes")

    def test_a_missing_library_stops_the_recut_with_a_clear_error(self):
        cfg = make_config(self.tmp, hashtagLibraryPath=str(self.tmp / "absent.json"))[0]
        with self.assertRaisesRegex(clip_job.JobError, "the hashtag library is missing"):
            self.new_copy(cfg, "Can AI one shot a whole business?")


if __name__ == "__main__":
    unittest.main()
