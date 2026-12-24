"""Tests for bleeps, sound effects and emoji pops.

  - which words get covered (the titles' matching, apostrophes, flagged phrases) and the cover window around each: a
    hard word's cover is centred on it with a lead-in and a tail left audible, a compound (shitstorm, motherfuckers)
    covers only its curse part, a flagged word is covered in full;
  - the plan: ONE cover mode per clip (`silent` or `sound`, an unknown or missing mode is silent), each sounded cover
    names its own bleep-use sound or falls back to the plain bleep, silent and sounded covers are never mixed;
    effects and emoji obey their counts, spacing and the hook card;
  - the fixed pack and emoji set load from config files and a bad one is refused whole;
  - the render, measured on the output audio and frames: the cover lands on a known word within 100 ms and hides all
    of it, a sounded cover gets its sound, effects are ducked under speech and under the voice, emoji appear only in
    their lane after the hook card, a clip with no plan (or effects switched off) keeps its stream-copied audio byte
    for byte;
  - the copy call: the same single call carries the mode and picks (schema and prompt), nothing is added when effects
    are off, a failed speech check stops the job before any model call, a flagged word that cannot be placed holds the
    clip and nothing is posted.

The engine's FFmpeg and the real Pillow helper (engine venv) run here; the model, the humanizer and Whisper are fakes.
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

import audio_tools as at
import frame_tools as ft
from fake_queue import FakeQueue
from stream_fixtures import FAKE_KEYS, GOOD_WORDS, SHORTS, fx_pack, make_config, read_calls, state, write_fake_claude
from test_clip_job import SID, SOURCE, fake_copy_writer, tagged
from test_copy_candidates import ledger_clip

import clip_fx
import clip_job

HARD = frozenset({"fuck", "fucking", "shit", "cunt", "bitch"})
FLAGGED = frozenset({"suicide", "self-harm", "self harm", "selfharm"})
FFMPEG = str(clip_job.ENGINE_BIN / "ffmpeg")
TITLE = "The shotgun victory, level eight"
BED_HZ, WORD_A_HZ, WORD_B_HZ = 220, 600, 900
HONK_HZ, BLEEP_HZ, RIMSHOT_HZ = 1500, 1000, 2000   # the fixture pack's sines (stream_fixtures.FX_PACK_SOUNDS)
WORD_A, WORD_B = (2.0, 2.4), (5.0, 5.35)   # where the two "words" really sit in the synthetic source (seconds)
NOISE = (6.0, 6.06)                        # a broadband burst: the one place a cross-correlation has a single sharp peak
EMOJI_LANE = (720, 360, 920, 580)          # EMOJI_CENTER 820,470 and 192 px, with the pop's overshoot


def words(*items: tuple[str, float, float]) -> list[dict]:
    return [{"word": word, "startMs": round(start * 1000), "endMs": round(end * 1000)} for word, start, end in items]


def make_fx_source(path: Path, seconds: float = 20, bed_db: float = 0.0, gap: tuple[float, float] | None = None) -> Path:
    """A vertical H.264 clip whose audio is a steady 220 Hz bed with a 600 Hz 'word' at 2.0-2.4 s and a 900 Hz 'word' at
    5.0-5.35 s, stereo AAC at 48 kHz like the engine's output. `gap` mutes the bed there (so a sound can be heard alone)."""
    bed = f"0.5*sin(2*PI*{BED_HZ}*t)" + (f"*(1-between(t,{gap[0]},{gap[1]}))" if gap else "")
    expression = (f"{bed}+0.3*sin(2*PI*{WORD_A_HZ}*t)*between(t,{WORD_A[0]},{WORD_A[1]})"
                  f"+0.3*sin(2*PI*{WORD_B_HZ}*t)*between(t,{WORD_B[0]},{WORD_B[1]})"
                  f"+0.3*(2*random(0)-1)*between(t,{NOISE[0]},{NOISE[1]})")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=1080x1920:rate=5",
                    "-f", "lavfi", "-i", f"aevalsrc='{expression}|{expression}':s=48000", "-t", str(seconds),
                    "-af", f"volume={bed_db}dB", "-c:v", clip_job.h264_encoder(clip_job.ENGINE_BIN / "ffmpeg"), "-g", "5", "-c:a", "aac", "-b:a", "192k", str(path)],
                   check=True, env=state.child_env(), capture_output=True)
    return path


def fx_config(tmp: Path, **effects) -> dict:
    block = {"enabled": True, "packDir": str(fx_pack()), "emojiDir": str(SHORTS / "emoji"), "whisperModel": "base"}
    block.update(effects)
    return make_config(tmp, effects=block)[0]


def assets() -> clip_fx.Assets:
    found, problems = clip_fx.load_assets(fx_pack(), SHORTS / "emoji")
    assert not problems, problems
    return found


class MatchingTest(unittest.TestCase):
    def hits(self, text: str, hard=HARD, flagged=FLAGGED):
        return [(hit["kind"], text.split()[hit["first"]:hit["last"] + 1]) for hit in clip_fx.match_listed(text.split(), hard, flagged)]

    def test_hard_words_match_whole_words_case_insensitively_with_punctuation_and_apostrophes(self):
        self.assertEqual(self.hits("Oh SHIT, dude."), [("hard", ["SHIT,"])])
        self.assertEqual(self.hits("cunt's like the worst"), [("hard", ["cunt's"])])
        self.assertEqual(self.hits("fuck'em and shit's"), [("hard", ["fuck'em"]), ("hard", ["shit's"])])
        self.assertEqual(self.hits("what the fucking hell"), [("hard", ["fucking"])])

    def test_look_alikes_and_light_words_are_not_covered(self):
        self.assertEqual(self.hits("class assassin Scunthorpe damn hell crap shiitake"), [])

    def test_a_flagged_word_or_phrase_matches_whole_words_and_across_adjacent_items(self):
        self.assertEqual(self.hits("he committed suicide."), [("flagged", ["suicide."])])
        self.assertEqual(self.hits("self harm is bad"), [("flagged", ["self", "harm"])])
        self.assertEqual(self.hits("it was self-harm"), [("flagged", ["self-harm"])])
        self.assertEqual(self.hits("selfharm"), [("flagged", ["selfharm"])])
        self.assertEqual(self.hits("myself harmless suicidally"), [])

    def test_a_flagged_hit_wins_over_a_hard_word_and_each_hit_is_found_once(self):
        both = self.hits("shit suicide", hard=HARD | {"suicide"})
        self.assertEqual(both, [("hard", ["shit"]), ("flagged", ["suicide"])])

    def test_count_listed_counts_hits_in_a_plain_transcript(self):
        self.assertEqual(clip_fx.count_listed("a fucking shit and suicide, then nothing", HARD, FLAGGED), 3)
        self.assertEqual(clip_fx.count_listed("", HARD, FLAGGED), 0)


COMPOUNDS = HARD | {"shitstorm", "motherfuckers", "motherfucker", "fucker", "dumbass", "dumbasses", "bullshitter", "goddamn", "fuckup",
                    "shitty", "shitload", "mindfuck", "shitheads"}


class CoverWindowTest(unittest.TestCase):
    def test_a_hard_words_cover_is_centred_on_it_and_leaves_a_lead_in_and_a_tail_audible(self):
        covers = clip_fx.find_covers(words(("so", 1.0, 1.2), ("fucking", 2.0, 2.4), ("works", 2.5, 3.0)), HARD, FLAGGED, 20000)
        self.assertEqual(len(covers), 1)
        self.assertEqual((covers[0]["n"], covers[0]["kind"], covers[0]["word"]), (1, "hard", "f*ck*ng"))
        self.assertEqual((covers[0]["spanStartMs"], covers[0]["spanEndMs"]), (2000, 2400))
        self.assertEqual((covers[0]["startMs"], covers[0]["endMs"]), (2080, 2320), "a fifth of the word is left at each end")
        self.assertEqual(covers[0]["context"], "so [f*ck*ng] works")

    def test_a_cover_is_centred_with_at_least_the_minimum_edge_audible_on_every_word_length(self):
        for length in (170, 200, 250, 400, 700, 1500):
            with self.subTest(length=length):
                start, end = clip_fx.centred_cover(5000, 5000 + length)
                self.assertEqual(start - 5000, 5000 + length - end, "centred")
                self.assertGreaterEqual(start - 5000, round(clip_fx.MIN_AUDIBLE_EDGE_S * 1000), "a lead-in is audible")
                self.assertGreaterEqual(end - start, round(clip_fx.MIN_COVER_S * 1000), "and the cover is still a bleep, not a click")
        self.assertEqual(clip_fx.centred_cover(1000, 1500), (1100, 1400), "a fifth each side")
        self.assertEqual(clip_fx.centred_cover(1000, 1060), (1000, 1060), "a word shorter than the minimum cover is covered whole")

    def test_a_word_whisper_gave_almost_no_length_is_assumed_to_last_a_third_of_a_second_but_not_into_the_next_word(self):
        covers = clip_fx.find_covers(words(("oh", 18.2, 18.46), ("shit", 18.5, 18.54), ("dude", 18.68, 19.0)), HARD, FLAGGED, 60000)
        self.assertEqual((covers[0]["spanStartMs"], covers[0]["spanEndMs"]), (18500, 18680))
        self.assertEqual((covers[0]["startMs"], covers[0]["endMs"]), (18540, 18680 - 40))
        alone = clip_fx.find_covers(words(("shit", 18.5, 18.54)), HARD, FLAGGED, 60000)
        self.assertEqual((alone[0]["spanStartMs"], alone[0]["spanEndMs"]), (18500, 18500 + 350))
        self.assertEqual((alone[0]["startMs"], alone[0]["endMs"]), (18500 + 70, 18500 + 350 - 70))

    def test_the_window_stays_inside_the_clip(self):
        covers = clip_fx.find_covers(words(("suicide", 0.02, 0.3), ("suicide", 19.8, 20.0)), HARD, FLAGGED, 20000)
        self.assertEqual(covers[0]["startMs"], 0)
        self.assertEqual(covers[1]["endMs"], 20000)
        for cover in clip_fx.find_covers(words(("shit", 0.0, 0.3), ("fuck", 19.75, 20.0)), HARD, FLAGGED, 20000):
            self.assertTrue(0 <= cover["startMs"] < cover["endMs"] <= 20000)

    def test_a_flagged_word_is_covered_in_full_a_little_before_and_after_with_nothing_left_audible(self):
        covers = clip_fx.find_covers(words(("he", 8.0, 8.2), ("committed", 8.2, 8.7), ("suicide.", 8.8, 9.4), ("ok", 12.0, 12.2)), HARD, FLAGGED, 20000)
        self.assertEqual((covers[0]["kind"], covers[0]["startMs"], covers[0]["endMs"]), ("flagged", 8750, 9480))
        self.assertLessEqual(covers[0]["startMs"], 8800, "covers the word's first syllable")
        self.assertGreaterEqual(covers[0]["endMs"], 9400, "and its last")
        quick = clip_fx.find_covers(words(("suicide", 2.0, 2.04)), HARD, FLAGGED, 20000)
        self.assertEqual((quick[0]["startMs"], quick[0]["endMs"]), (1950, 2000 + 350 + 80), "a word Whisper cut short is still covered in full")

    def test_two_hits_in_a_row_merge_and_a_flagged_part_makes_the_whole_window_flagged(self):
        covers = clip_fx.find_covers(words(("shit", 3.0, 3.3), ("suicide", 3.25, 3.9)), HARD, FLAGGED, 20000)
        self.assertEqual(len(covers), 1)
        self.assertEqual((covers[0]["kind"], covers[0]["n"]), ("flagged", 1))
        self.assertEqual((covers[0]["startMs"], covers[0]["endMs"]), (3060, 3980))
        self.assertEqual((covers[0]["spanStartMs"], covers[0]["spanEndMs"]), (3000, 3900))

    def test_a_flagged_phrase_over_two_words_covers_both(self):
        covers = clip_fx.find_covers(words(("no", 1.0, 1.1), ("self", 2.0, 2.3), ("harm", 2.3, 2.7)), HARD, FLAGGED, 20000)
        self.assertEqual((covers[0]["kind"], covers[0]["startMs"], covers[0]["endMs"]), ("flagged", 1950, 2780))

    # -- compound words: only the curse part ------------------------------------------------------------------

    def test_the_curse_part_of_a_word_is_its_root_plus_a_short_inflection(self):
        for token, expected in (("shitstorm", "shit"), ("motherfuckers", "fuckers"), ("motherfucker", "fucker"), ("dumbass", "ass"),
                                ("dumbasses", "asses"), ("bullshitter", "shitter"), ("fucking", "fucking"), ("fuckin", "fuckin"),
                                ("shitty", "shitty"), ("shitheads", "shit"), ("shitload", "shit"), ("mindfuck", "fuck"),
                                ("fuckup", "fuckup"), ("goddamn", "goddamn"), ("shit", "shit"), ("Shitstorm", "shit")):
            with self.subTest(token=token):
                start, end = clip_fx.curse_span(token)
                self.assertEqual(token.lower()[start:end], expected)

    def test_a_compound_is_covered_only_over_its_curse_part_and_the_other_word_stays_audible(self):
        covers = clip_fx.find_covers(words(("a", 23.0, 23.2), ("shitstorm", 24.0, 24.9), ("again", 25.0, 25.4)), COMPOUNDS, FLAGGED, 60000)
        cover = covers[0]
        self.assertEqual((cover["spanStartMs"], cover["spanEndMs"]), (24000, 24400), "shit is 4 of the 9 letters")
        self.assertEqual((cover["startMs"], cover["endMs"]), (24080, 24320))
        self.assertLess(cover["endMs"], 24400, "storm (24.4 s to 24.9 s) is not covered at all")
        self.assertEqual(cover["word"], "sh*tst*rm")

    def test_motherfuckers_keeps_its_mother_and_a_hyphenated_mother_fucker_is_covered_on_the_fucker_half(self):
        one = clip_fx.find_covers(words(("motherfuckers", 38.0, 39.0)), COMPOUNDS, FLAGGED, 60000)[0]
        self.assertEqual(one["spanStartMs"], 38000 + round(1000 * 6 / 13), "mother is the first six of thirteen letters")
        self.assertGreaterEqual(one["startMs"], one["spanStartMs"])
        two = clip_fx.find_covers(words(("mother-fucker,", 2.0, 3.0)), COMPOUNDS, FLAGGED, 20000)[0]
        self.assertEqual((two["spanStartMs"], two["spanEndMs"]), (2500, 3000))
        self.assertEqual((two["startMs"], two["endMs"]), (2600, 2900))
        quote = clip_fx.find_covers(words(("fuck'em", 4.0, 4.6)), COMPOUNDS, FLAGGED, 20000)[0]
        self.assertEqual((quote["spanStartMs"], quote["spanEndMs"]), (4000, 4000 + round(600 * 4 / 6)), "the 'em is not part of the curse")

    def test_the_context_stars_every_listed_word_around_the_one_asked_about(self):
        covers = clip_fx.find_covers(words(("shit", 1.0, 1.3), ("and", 1.4, 1.5), ("fuck", 4.0, 4.3), ("it", 4.4, 4.5)), HARD, FLAGGED, 20000)
        self.assertEqual([c["context"] for c in covers], ["[sh*t] and f*ck it", "sh*t and [f*ck] it"])
        self.assertNotIn("fuck", " ".join(c["context"] for c in covers))
        self.assertNotIn("shit", " ".join(c["context"] for c in covers))

    def test_numbers_follow_time_order(self):
        covers = clip_fx.find_covers(words(("fuck", 9.0, 9.3), ("a", 9.4, 9.5), ("shit", 15.0, 15.3)), HARD, FLAGGED, 20000)
        self.assertEqual([(c["n"], c["word"]) for c in covers], [(1, "f*ck"), (2, "sh*t")])


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.assets = assets()
        self.covers = clip_fx.find_covers(words(("fuck", 4.0, 4.3), ("suicide", 9.0, 9.5)), HARD, FLAGGED, 30000)

    def plan(self, picks, covers=None, hook=7.0, duration=30.0, pack=None):
        return clip_fx.build_plan(self.covers if covers is None else covers, picks, pack or self.assets, duration, hook)

    def test_in_sound_mode_every_cover_flagged_or_not_gets_the_sound_the_model_named_for_it(self):
        plan, dropped = self.plan({"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "honk"}, {"n": 2, "sound": "bleep"}]})
        self.assertEqual([(c["kind"], c["mode"], c["sound"]) for c in plan["covers"]], [("hard", "sound", "honk"), ("flagged", "sound", "bleep")])
        self.assertEqual((plan["coverMode"], dropped), ("sound", []))
        plan, _ = self.plan({"cover_mode": "sound", "bleeps": [{"n": 2, "sound": "honk"}, {"n": 1, "sound": "bleep"}]})
        self.assertEqual([c["sound"] for c in plan["covers"]], ["bleep", "honk"], "sounds follow the cover numbers, not the list order")

    def test_silent_mode_covers_everything_in_silence_even_when_sounds_were_named(self):
        plan, _ = self.plan({"cover_mode": "silent", "bleeps": [{"n": 1, "sound": "honk"}, {"n": 2, "sound": "honk"}]})
        self.assertEqual([(c["mode"], c["sound"]) for c in plan["covers"]], [("silent", None), ("silent", None)])
        self.assertEqual(plan["coverMode"], "silent")

    def test_an_unknown_or_missing_mode_is_silent_for_every_cover(self):
        named = [{"n": 1, "sound": "honk"}, {"n": 2, "sound": "honk"}]
        for picks in ({"bleeps": named}, {"cover_mode": None, "bleeps": named}, {"cover_mode": "Sound", "bleeps": named},
                      {"cover_mode": "funny", "bleeps": named}, {"cover_mode": ["sound"], "bleeps": named}, {"cover_mode": 1},
                      {"cover_mode": "", "bleeps": named}, {}, None):
            with self.subTest(picks=picks):
                plan, dropped = self.plan(picks)
                self.assertEqual([(c["mode"], c["sound"]) for c in plan["covers"]], [("silent", None), ("silent", None)])
                self.assertEqual(plan["coverMode"], "silent")
                self.assertTrue(any("cover_mode" in line for line in dropped), "the log says why")

    def test_an_unknown_sound_name_falls_back_to_the_plain_bleep_and_stays_in_sound_mode(self):
        for named in ([{"n": 1, "sound": "airhorn-9000"}, {"n": 2, "sound": "airhorn-9000"}],      # not in the pack
                      [{"n": 1, "sound": "rimshot"}, {"n": 2, "sound": "whoosh"}],                  # effects, not bleep sounds
                      [{"n": 1}, {"n": 2, "sound": None}], [], "honk", None,
                      [None, 3, {"n": "1", "sound": "honk"}, {"n": True, "sound": "honk"}]):
            with self.subTest(named=named):
                plan, _ = self.plan({"cover_mode": "sound", "bleeps": named})
                self.assertEqual([(c["mode"], c["sound"]) for c in plan["covers"]], [("sound", "bleep"), ("sound", "bleep")])

    def test_the_plain_bleep_is_the_pack_s_first_bleep_sound_when_it_has_none_called_bleep(self):
        pack = clip_fx.Assets({name: sound for name, sound in self.assets.sounds.items() if name != "bleep"}, self.assets.emoji)
        plan, _ = self.plan({"cover_mode": "sound"}, pack=pack)
        self.assertEqual([c["sound"] for c in plan["covers"]], ["honk", "honk"])

    def test_a_clip_never_mixes_silent_and_sounded_covers(self):
        for picks in ({"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "honk"}]}, {"cover_mode": "sound"},
                      {"cover_mode": "silent", "bleeps": [{"n": 1, "sound": "honk"}]}, {"bleeps": [{"n": 2, "sound": "honk"}]},
                      {"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "nope"}, {"n": 2, "sound": "honk"}]}):
            with self.subTest(picks=picks):
                plan, _ = self.plan(picks)
                self.assertEqual(len({c["mode"] for c in plan["covers"]}), 1)
                self.assertEqual({c["mode"] for c in plan["covers"]}, {plan["coverMode"]})

    def test_a_flagged_cover_keeps_its_full_window_whatever_the_model_picks(self):
        for picks in ({"cover_mode": "sound", "bleeps": [{"n": 2, "sound": "honk"}]}, {"cover_mode": "silent"}, {}, None):
            with self.subTest(picks=picks):
                plan, _ = self.plan(picks)
                flagged = plan["covers"][1]
                self.assertEqual((flagged["kind"], flagged["startMs"], flagged["endMs"]), ("flagged", self.covers[1]["startMs"], self.covers[1]["endMs"]))
                self.assertEqual((flagged["startMs"], flagged["endMs"]), (8950, 9580), "50 ms before 9.0 s to 80 ms after the word's 9.5 s")

    def test_with_no_pack_sound_mode_is_still_silent_and_says_so(self):
        plan, dropped = self.plan({"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "honk"}],
                                   "effects": [{"time": 12, "effect": "rimshot"}], "emoji": [{"time": 12, "emoji": "😂"}]},
                                  pack=clip_fx.Assets({}, {}))
        self.assertEqual([c["mode"] for c in plan["covers"]], ["silent", "silent"])
        self.assertEqual((plan["effects"], plan["emoji"]), ([], []))
        self.assertTrue(any("no bleep sound" in line for line in dropped))

    def test_zero_is_a_valid_answer(self):
        plan, dropped = self.plan({"bleeps": [], "effects": [], "emoji": []}, covers=[])
        self.assertEqual((plan, dropped), ({"covers": [], "effects": [], "emoji": []}, []))
        self.assertTrue(clip_fx.plan_is_empty(plan))
        self.assertTrue(clip_fx.plan_is_empty(None))
        self.assertEqual(self.plan({"cover_mode": "sound"}, covers=[])[0], {"covers": [], "effects": [], "emoji": []}, "no covers, no mode")

    def test_at_most_three_effects_and_three_emoji_the_rest_dropped_in_the_models_order(self):
        picks = {"effects": [{"time": 10 + 3 * n, "effect": "rimshot"} for n in range(6)],
                 "emoji": [{"time": 10 + 3 * n, "emoji": "😂"} for n in range(6)]}
        plan, dropped = self.plan(picks, covers=[])
        self.assertEqual([e["atMs"] for e in plan["effects"]], [10000, 13000, 16000])
        self.assertEqual([e["atMs"] for e in plan["emoji"]], [10000, 13000, 16000])
        self.assertEqual(sum("more than 3" in line for line in dropped), 6)

    def test_effects_and_emoji_keep_their_distance(self):
        plan, dropped = self.plan({"effects": [{"time": 10, "effect": "rimshot"}, {"time": 11.5, "effect": "whoosh"}, {"time": 12.6, "effect": "whoosh"}],
                                   "emoji": [{"time": 10, "emoji": "😂"}, {"time": 11, "emoji": "🔥"}, {"time": 12.1, "emoji": "🔥"}]}, covers=[])
        self.assertEqual([e["atMs"] for e in plan["effects"]], [10000, 12600])
        self.assertEqual([e["atMs"] for e in plan["emoji"]], [10000, 12100])
        self.assertEqual(sum("too close to another" in line for line in dropped), 2)

    def test_an_effect_never_lands_on_a_covered_word(self):
        plan, dropped = self.plan({"effects": [{"time": 4.1, "effect": "rimshot"}, {"time": 4.5, "effect": "rimshot"}, {"time": 5.0, "effect": "rimshot"}]})
        self.assertEqual([e["atMs"] for e in plan["effects"]], [5000], "4.1 is on the word, 4.5 is within 0.4 s of it")
        self.assertEqual(sum("covered word" in line for line in dropped), 2)

    def test_emoji_wait_for_the_hook_card_and_the_end_of_the_clip_is_kept_clear(self):
        plan, dropped = self.plan({"emoji": [{"time": 3, "emoji": "😂"}, {"time": 7.2, "emoji": "😂"}, {"time": 7.4, "emoji": "😂"},
                                             {"time": 29.5, "emoji": "😂"}]}, covers=[], hook=7.0)
        self.assertEqual([e["atMs"] for e in plan["emoji"]], [7400])
        self.assertEqual(len(dropped), 3)

    def test_names_outside_the_fixed_lists_and_junk_are_dropped_one_by_one(self):
        plan, dropped = self.plan({"effects": [{"time": 10, "effect": "kazoo"}, {"time": "late", "effect": "rimshot"}, {"time": 12, "effect": "honk"},
                                               {"time": 15, "effect": "whoosh"}, "x"],
                                   "emoji": [{"time": 10, "emoji": "🧨"}, {"time": 12, "emoji": "😂😂"}, {"time": float("nan"), "emoji": "😂"},
                                             {"time": 14, "emoji": "🔥"}]}, covers=[])
        self.assertEqual([e["name"] for e in plan["effects"]], ["whoosh"], "honk is a bleep sound, not an effect")
        self.assertEqual([e["emoji"] for e in plan["emoji"]], ["🔥"])
        self.assertEqual(len(dropped), 7)

    def test_effects_too_near_either_end_of_the_clip_are_dropped(self):
        plan, _ = self.plan({"effects": [{"time": 0.1, "effect": "rimshot"}, {"time": 29.9, "effect": "rimshot"}, {"time": 20, "effect": "rimshot"}]}, covers=[])
        self.assertEqual([e["atMs"] for e in plan["effects"]], [20000])


class PackTest(unittest.TestCase):
    def pack(self, entries, files=("a.wav", "b.wav")):
        folder = Path(tempfile.mkdtemp(prefix="shorts-fx-badpack-"))
        self.addCleanup(shutil.rmtree, folder, True)
        for name in files:
            (folder / name).write_bytes(b"RIFF")
        (folder / "pack.json").write_text(json.dumps({"version": 1, "effects": entries}), encoding="utf-8")
        return folder

    @staticmethod
    def entry(**overrides):
        base = {"name": "bleep", "file": "a.wav", "duration": 1.0, "tone": "funny", "use": "bleep", "lufs": None}
        base.update(overrides)
        return base

    def test_the_pack_and_emoji_set_load_from_their_json_files(self):
        found = assets()
        self.assertEqual(sorted(found.sounds), ["bleep", "honk", "rimshot", "whoosh"])
        self.assertEqual([s.name for s in found.bleeps()], ["bleep", "honk"])
        self.assertEqual([s.name for s in found.effects()], ["rimshot", "whoosh"])
        self.assertEqual(len(found.emoji), 23)
        self.assertTrue(all(item.file.is_file() for item in found.emoji.values()))

    def test_a_bad_pack_is_refused_whole(self):
        bad = [({"name": "Bleep"}, "unique lowercase"), ({"use": "music"}, "use must be"), ({"duration": 0}, "duration"),
               ({"duration": "1"}, "duration"), ({"lufs": 5}, "lufs"), ({"file": "../a.wav"}, "plain file name"),
               ({"file": "/etc/passwd"}, "plain file name"), ({"file": "gone.wav"}, "missing")]
        for change, text in bad:
            with self.subTest(change=change), self.assertRaises(clip_fx.FxError) as caught:
                clip_fx.load_pack(self.pack([self.entry(**change)]))
            self.assertIn(text, caught.exception.reason)

    def test_a_pack_with_a_repeated_name_or_no_bleep_sound_is_refused(self):
        with self.assertRaises(clip_fx.FxError):
            clip_fx.load_pack(self.pack([self.entry(), self.entry(file="b.wav")]))
        with self.assertRaises(clip_fx.FxError) as caught:
            clip_fx.load_pack(self.pack([self.entry(use="effect")]))
        self.assertIn("use: bleep", caught.exception.reason)

    def test_load_assets_reports_what_failed_and_keeps_what_loaded(self):
        found, problems = clip_fx.load_assets("/nonexistent/pack", SHORTS / "emoji")
        self.assertEqual((found.sounds, len(found.emoji)), ({}, 23))
        self.assertEqual(len(problems), 1)
        found, problems = clip_fx.load_assets(fx_pack(), None)
        self.assertEqual((len(found.sounds), found.emoji, len(problems)), (4, {}, 1))

    def test_the_config_block_is_validated(self):
        tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-config-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        for effects, text in (({"enabled": "yes"}, "enabled"), ("on", "object"), ({"enabled": True, "packDir": "relative/dir"}, "packDir"),
                              ({"enabled": True, "emojiDir": 5}, "emojiDir"), ({"enabled": True, "whisperModel": ""}, "whisperModel")):
            with self.subTest(effects=effects), self.assertRaises(state.ConfigError) as caught:
                make_config(tmp, effects=effects)
            self.assertIn(text, str(caught.exception))
        cfg, _ = make_config(tmp, effects={"enabled": False})
        self.assertEqual(clip_job.fx_settings(cfg), {})
        shipped = json.loads((SHORTS / "config.example.json").read_text(encoding="utf-8"))["effects"]
        self.assertIs(shipped["enabled"], False, "sounds are the buyer's to supply: off until a pack is set")


class GraphTest(unittest.TestCase):
    def resolved(self, covers=(), effects=(), emoji=()):
        found = assets()
        return {"covers": [{"start": s, "end": e, "sound": found.sounds[n] if n else None} for s, e, n in covers],
                "effects": [{"at": a, "sound": found.sounds[n]} for a, n in effects],
                "emoji": [{"at": a, "emoji": found.emoji[c]} for a, c in emoji]}

    def test_the_gate_is_zero_inside_every_window_and_ramps_outside(self):
        expression = clip_fx.gate_expression([(2.0, 2.4), (5.0, 5.35)])
        self.assertEqual(expression.count("clip("), 4)
        self.assertIn("max(", expression)

    def test_sound_gain_levels_a_sound_under_the_clip_within_limits(self):
        self.assertAlmostEqual(clip_fx.sound_gain_db(-18.0, -14.0), 1.0)
        self.assertAlmostEqual(clip_fx.sound_gain_db(-18.0, -20.0), -5.0)
        self.assertEqual(clip_fx.sound_gain_db(-90.0, -14.0), clip_fx.MAX_BOOST_DB)
        self.assertEqual(clip_fx.sound_gain_db(-1.0, -50.0), -clip_fx.MAX_CUT_DB)

    def test_a_silent_cut_has_no_sound_input_and_no_sidechain(self):
        files, graph = clip_fx.audio_graph(self.resolved(covers=[(2.0, 2.4, None)]), -14.0, {}, 3, 20.0)
        self.assertEqual(files, [])
        self.assertNotIn("sidechaincompress", graph)
        self.assertTrue(graph.endswith("[aout]"))
        self.assertIn("aeval=", graph)

    def test_a_funny_cover_adds_its_sound_at_the_word_and_effects_go_through_the_duck(self):
        found = assets()
        resolved = self.resolved(covers=[(2.0, 2.5, "honk")], effects=[(8.0, "rimshot")])
        files, graph = clip_fx.audio_graph(resolved, -14.0, {}, 5, 20.0)
        self.assertEqual(files, [found.sounds["honk"].file, found.sounds["rimshot"].file])
        self.assertIn(f"adelay={2 * clip_fx.SAMPLE_RATE}S", graph)
        self.assertIn(f"adelay={8 * clip_fx.SAMPLE_RATE}S", graph)
        self.assertIn("sidechaincompress", graph)
        self.assertIn("[vkey]", graph)

    def test_emoji_chain_ends_in_the_named_output_and_one_pop_is_centred_in_the_lane(self):
        chain = clip_fx.emoji_chain(self.resolved(emoji=[(10.0, "😂"), (14.0, "🔥")]), "carded", 3, "out")
        self.assertTrue(chain.endswith("[out]"))
        self.assertEqual(chain.count("overlay="), 2)
        self.assertIn(f"x='{clip_fx.EMOJI_CENTER[0]}-w/2'", chain)
        self.assertIn("between(t,10.000,11.400)", chain)

    def test_the_overlay_graph_is_unchanged_without_emoji(self):
        card, mark = {"x": 10, "y": 20}, {"logoX": 1, "logoY": 2}
        plain = clip_job.overlay_graph(card, mark, 7.0, "200")
        self.assertEqual(plain, clip_job.overlay_graph(card, mark, 7.0, "200", {"emoji": [], "covers": [], "effects": []}))
        self.assertTrue(plain.endswith("enable='lt(t,7.000)'[out]"))
        self.assertNotIn("carded", plain)


class ResolveTest(unittest.TestCase):
    """resolve_plan is the render's last word: one cover mode per clip whatever the saved plan says."""

    def setUp(self):
        self.assets = assets()

    @staticmethod
    def cover(mode, sound, start=2000):
        return {"startMs": start, "endMs": start + 300, "kind": "hard", "word": "x", "mode": mode, "sound": sound}

    def sounds(self, plan, pack=None):
        return [cover["sound"].name if cover["sound"] else None for cover in clip_fx.resolve_plan(plan, pack or self.assets, 20.0, 7.0)["covers"]]

    def test_a_sound_plan_plays_each_covers_own_sound_and_a_silent_plan_plays_none(self):
        both = [self.cover("sound", "honk"), self.cover("sound", "bleep", 5000)]
        self.assertEqual(self.sounds({"coverMode": "sound", "covers": both}), ["honk", "bleep"])
        self.assertEqual(self.sounds({"coverMode": "silent", "covers": both}), [None, None], "the plan's mode decides")

    def test_a_saved_plan_that_mixes_modes_renders_every_cover_silent(self):
        mixed = [self.cover("sound", "honk"), self.cover("silent", None, 5000)]
        self.assertEqual(self.sounds({"coverMode": "sound", "covers": mixed}), [None, None])
        self.assertEqual(self.sounds({"covers": mixed}), [None, None], "an older plan with no mode field")
        self.assertEqual(self.sounds({"covers": [self.cover("sound", "honk"), self.cover("sound", "bleep", 5000)]}), ["honk", "bleep"])

    def test_a_sound_that_left_the_pack_plays_the_plain_bleep_and_with_no_bleep_at_all_the_clip_is_silent(self):
        plan = {"coverMode": "sound", "covers": [self.cover("sound", "deleted-sound"), self.cover("sound", "rimshot", 5000)]}
        self.assertEqual(self.sounds(plan), ["bleep", "bleep"])
        self.assertEqual(self.sounds(plan, pack=clip_fx.Assets({}, {})), [None, None])


class SpeechCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-speech-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.clip = make_fx_source(self.tmp / "clip.mp4", 6)

    def worker(self, body: str) -> Path:
        path = self.tmp / "worker.py"
        path.write_text("import argparse, json, sys\nparser = argparse.ArgumentParser()\n"
                        "for name in ('--audio', '--output', '--model', '--device'):\n    parser.add_argument(name)\n"
                        "args = parser.parse_args()\n" + body, encoding="utf-8")
        return path

    def run_check(self, body: str):
        return clip_fx.transcribe_words(Path(FFMPEG), Path("/usr/bin/python3"), self.worker(body), self.clip, self.tmp / "fx",
                                        state.child_env(), state.child_env(), "base", 120)

    def test_the_clip_audio_goes_to_the_worker_as_a_wav_and_its_words_come_back_in_milliseconds(self):
        found = self.run_check("import wave\nwith wave.open(args.audio) as w:\n    assert (w.getnchannels(), w.getframerate()) == (1, 16000)\n"
                               "json.dump({'words': [{'word': ' shit,', 'start': 1.234, 'end': 1.6}], 'model': args.model}, open(args.output, 'w'))\n")
        self.assertEqual(found, [{"word": "shit,", "startMs": 1234, "endMs": 1600}])

    def test_a_worker_that_fails_or_writes_nonsense_is_an_error_not_a_guess(self):
        for body, text in (("sys.stderr.write('CUDA exploded\\n'); sys.exit(3)\n", "speech check failed: CUDA exploded"),
                           ("open(args.output, 'w').write('not json')\n", "no readable result"),
                           ("json.dump({'words': [{'word': 'a', 'start': 2, 'end': 1}]}, open(args.output, 'w'))\n", "without usable times"),
                           ("json.dump({'text': 'x'}, open(args.output, 'w'))\n", "no word list")):
            with self.subTest(text=text), self.assertRaises(clip_fx.FxError) as caught:
                self.run_check(body)
            self.assertIn(text, caught.exception.reason)

    def test_missing_whisper_is_an_error(self):
        with self.assertRaises(clip_fx.FxError) as caught:
            clip_fx.transcribe_words(Path(FFMPEG), self.tmp / "no-python", self.tmp / "w.py", self.clip, self.tmp / "fx",
                                     state.child_env(), state.child_env(), "base", 60)
        self.assertIn("isn't set up", caught.exception.reason)


class RenderTest(unittest.TestCase):
    """The branded clip with its plan, measured on the output audio and frames. One real render per scenario."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-fx-videos-"))
        cls.source = make_fx_source(cls.videos / "source.mp4", 20)
        cls.gap_source = make_fx_source(cls.videos / "gap.mp4", 20, gap=(10.0, 10.8))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-render-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg = fx_config(self.tmp)
        self.media = Path(self.cfg["mediaRoot"]) / SID
        self.media.mkdir(parents=True)

    def render(self, plan, source=None, hook=7.0, key="k-01", cfg=None) -> Path:
        video = self.media / f"{key}.mp4"
        shutil.copy(source or self.source, video)
        clip = {"key": key, "videoPath": str(video), "startMs": 0, "endMs": 20000, "durationMs": 20000, "score": 80,
                "transcript": "words", "onVideoTitle": TITLE, "title": TITLE, "content": tagged("Words."), "slopScore": 8,
                "copyNote": None, "copyAttempts": 1, "scheduledFor": None, "recordId": None, "hookSeconds": hook,
                "footageShots": None, "brand": {"state": "pending"}, "held": None}
        if plan is not None:
            clip["fx"] = plan
        with state.ledger_update(cfg or self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
        clip_job.brand_clips(cfg or self.cfg, SID)
        return video

    @staticmethod
    def cover(start, end, mode="silent", sound=None, kind="hard"):
        return {"startMs": round(start * 1000), "endMs": round(end * 1000), "kind": kind, "word": "x", "mode": mode, "sound": sound}

    def covered(self, a, b):
        return self.cover(a[0] - 0.05, a[1] + 0.08), self.cover(b[0] - 0.05, b[1] + 0.08)

    # -- covered words ----------------------------------------------------------------------------------------

    def test_a_silent_cut_hides_the_whole_word_and_starts_within_100_ms_of_it_and_the_rest_is_untouched(self):
        video = self.render({"covers": list(self.covered(WORD_A, WORD_B)), "effects": [], "emoji": []})
        out, original = at.decode(video), at.decode(self.source)
        for hertz, (start, end) in ((WORD_A_HZ, WORD_A), (WORD_B_HZ, WORD_B)):
            # the steady bed under the word is what drops out when the cover begins: its first silent frame is the cover's onset
            cut = at.first_time(at.tone_track(out, BED_HZ, start - 0.3, end + 0.3), lambda level: level < -50)
            self.assertIsNotNone(cut, "the voice drops out")
            self.assertLessEqual(abs(cut - start), 0.1, f"the cover begins within 100 ms of the word at {start} s (began {cut:.3f})")
            self.assertLess(at.tone_db(out, hertz, start + 0.02, end - 0.02), -50, "no part of the word is left audible")
            self.assertGreater(at.tone_db(original, hertz, start + 0.02, end - 0.02), -15, "the word was there in the source")
        for seconds in (0.5, 3.5, 8.0, 15.0):  # the voice bed is untouched everywhere else
            self.assertAlmostEqual(at.tone_db(out, BED_HZ, seconds, seconds + 0.5), at.tone_db(original, BED_HZ, seconds, seconds + 0.5), delta=0.6)

    def test_the_cover_ends_soon_after_the_word_so_speech_comes_back(self):
        video = self.render({"covers": list(self.covered(WORD_A, WORD_B)), "effects": [], "emoji": []})
        out = at.decode(video)
        back = at.first_time(at.tone_track(out, BED_HZ, WORD_A[1], WORD_A[1] + 0.5), lambda level: level > -20)
        self.assertIsNotNone(back)
        self.assertLessEqual(back - WORD_A[1], 0.2)

    def test_a_sounded_cover_plays_its_own_sound_starting_within_100_ms_of_the_word_and_no_voice_under_it(self):
        video = self.render({"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08, "sound", "honk"),
                                        self.cover(WORD_B[0] - 0.05, WORD_B[1] + 0.08, "sound", "bleep")],
                             "effects": [], "emoji": [], "coverMode": "sound"})
        out = at.decode(video)
        sound = at.first_time(at.tone_track(out, HONK_HZ, WORD_A[0] - 0.3, WORD_A[1] + 0.3), lambda level: level > -35)
        self.assertIsNotNone(sound, "the honk plays")
        self.assertLessEqual(abs(sound - WORD_A[0]), 0.1, f"the sound lands within 100 ms of the word (landed {sound:.3f})")
        self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.02, WORD_A[1] - 0.02), -50, "the word itself is gone")
        self.assertGreater(at.tone_db(out, BLEEP_HZ, WORD_B[0] + 0.05, WORD_B[1] - 0.05), -40, "the second cover plays a different sound")
        self.assertLess(at.tone_db(out, HONK_HZ, WORD_B[0], WORD_B[1]), -45, "and not the first one's")
        self.assertLess(at.tone_db(out, WORD_B_HZ, WORD_B[0] + 0.02, WORD_B[1] - 0.02), -50)

    def test_a_plan_that_mixes_a_sound_and_a_silent_cover_renders_both_in_silence(self):
        video = self.render({"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08, "sound", "honk"), self.cover(WORD_B[0] - 0.05, WORD_B[1] + 0.08)],
                             "effects": [], "emoji": []})
        out = at.decode(video)
        for hertz, (start, end) in ((WORD_A_HZ, WORD_A), (WORD_B_HZ, WORD_B)):
            self.assertLess(at.tone_db(out, hertz, start + 0.02, end - 0.02), -50)
        self.assertLess(at.tone_db(out, HONK_HZ, WORD_A[0], WORD_A[1]), -45, "no sound anywhere: the clip is silent-mode")

    def test_a_centred_hard_word_cover_leaves_its_lead_in_and_its_tail_audible_and_hides_the_middle(self):
        covers = clip_fx.find_covers(words(("shit", WORD_A[0], WORD_A[1])), HARD, FLAGGED, 20000)
        plan, _ = clip_fx.build_plan(covers, None, assets(), 20.0, 7.0)
        out, original = at.decode(self.render(plan)), at.decode(self.source)
        self.assertEqual((covers[0]["startMs"], covers[0]["endMs"]), (2080, 2320))
        self.assertAlmostEqual(at.tone_db(out, WORD_A_HZ, 2.0, 2.055), at.tone_db(original, WORD_A_HZ, 2.0, 2.055), delta=1.0, msg="lead-in untouched")
        self.assertAlmostEqual(at.tone_db(out, WORD_A_HZ, 2.345, 2.4), at.tone_db(original, WORD_A_HZ, 2.345, 2.4), delta=1.0, msg="tail untouched")
        self.assertLess(at.tone_db(out, WORD_A_HZ, 2.1, 2.3), -50, "the middle is gone")

    def test_a_flagged_word_is_covered_in_full_with_no_syllable_left(self):
        covers = clip_fx.find_covers(words(("suicide", WORD_A[0], WORD_A[1])), HARD, FLAGGED, 20000)
        plan, _ = clip_fx.build_plan(covers, None, assets(), 20.0, 7.0)
        out = at.decode(self.render(plan))
        self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.005, WORD_A[1] - 0.005), -50, "no part of the word, first syllable to last, is audible")

    def test_the_plain_bleep_measured_at_render_time_sits_under_the_voice(self):
        video = self.render({"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08, "sound", "bleep")], "effects": [], "emoji": [], "coverMode": "sound"})
        out, original = at.decode(video), at.decode(self.source)
        level = at.tone_db(out, BLEEP_HZ, WORD_A[0] + 0.05, WORD_A[1] - 0.05)
        self.assertGreater(level, -40, "the bleep is audible (its file is far quieter than the voice and is levelled up)")
        self.assertLess(level, at.tone_db(original, BED_HZ, 6.0, 7.0), "and never louder than the voice")

    # -- effects ----------------------------------------------------------------------------------------------

    def test_an_effect_is_ducked_under_speech_and_never_louder_than_the_voice(self):
        effect = {"covers": [], "effects": [{"atMs": 10000, "name": "rimshot"}], "emoji": []}
        under_speech = at.decode(self.render(effect, key="speech"))
        alone = at.decode(self.render(effect, source=self.gap_source, key="gap"))
        loud = at.tone_db(alone, RIMSHOT_HZ, 10.0, 10.45)
        ducked = at.tone_db(under_speech, RIMSHOT_HZ, 10.05, 10.45)
        self.assertGreater(loud, -40, "the effect plays")
        self.assertLess(ducked, loud - 6, f"speech ducks it by at least 6 dB (alone {loud:.1f} dB, under speech {ducked:.1f} dB)")
        voice = at.tone_db(at.decode(self.gap_source), BED_HZ, 6.0, 7.0)
        self.assertLess(loud, voice, f"even alone it is quieter than the voice ({loud:.1f} dB against {voice:.1f} dB)")
        self.assertAlmostEqual(at.tone_db(under_speech, BED_HZ, 3.0, 4.0), at.tone_db(at.decode(self.source), BED_HZ, 3.0, 4.0), delta=0.6)

    def test_an_effect_after_a_quiet_start_does_not_move_the_voice(self):
        video = self.render({"covers": [], "effects": [{"atMs": 12000, "name": "whoosh"}], "emoji": []})
        out, original = at.decode(video), at.decode(self.source)
        self.assertAlmostEqual(at.tone_db(out, BED_HZ, 0.5, 1.5), at.tone_db(original, BED_HZ, 0.5, 1.5), delta=0.6)
        self.assertAlmostEqual(at.tone_db(out, WORD_A_HZ, 2.05, 2.35), at.tone_db(original, WORD_A_HZ, 2.05, 2.35), delta=0.6, msg="words are not covered without a cover")

    # -- no plan, no change to the audio -----------------------------------------------------------------------

    def test_a_clip_without_a_plan_keeps_its_stream_copied_audio_byte_for_byte(self):
        video = self.render(None)
        self.assertEqual(ft.audio_md5(video), ft.audio_md5(self.source))

    def test_an_empty_plan_and_an_emoji_only_plan_also_keep_the_copied_audio(self):
        empty = self.render({"covers": [], "effects": [], "emoji": []}, key="empty")
        self.assertEqual(ft.audio_md5(empty), ft.audio_md5(self.source))
        emoji = self.render({"covers": [], "effects": [], "emoji": [{"atMs": 10000, "emoji": "😂"}]}, key="emoji")
        self.assertEqual(ft.audio_md5(emoji), ft.audio_md5(self.source), "emoji change the picture only")

    def test_the_re_encoded_audio_stays_on_the_clips_own_timeline_within_one_millisecond(self):
        # a 5 ms look-ahead in the peak limiter once shifted every re-encoded clip's audio 5 ms against its picture
        original = at.decode(self.source)
        for key, plan in (("effect", {"covers": [], "effects": [{"atMs": 12000, "name": "whoosh"}], "emoji": []}),
                          ("cover", {"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08)], "effects": [], "emoji": []})):
            with self.subTest(plan=key):
                lag = at.lag_ms(original, at.decode(self.render(plan, key=key)), NOISE[0] - 0.03, 0.12)
                self.assertLessEqual(abs(lag), 1.0, f"the audio is {lag:+.2f} ms from where it was")

    def test_a_clip_with_covers_has_re_encoded_aac_audio_and_the_same_picture_size_and_length(self):
        video = self.render({"covers": list(self.covered(WORD_A, WORD_B)), "effects": [], "emoji": []})
        info = clip_job.probe(video)
        self.assertEqual((info["codec"], info["audio"], info["width"], info["height"]), ("h264", "aac", 1080, 1920))
        self.assertAlmostEqual(info["duration"], clip_job.probe(self.source)["duration"], delta=0.1)
        self.assertNotEqual(ft.audio_md5(video), ft.audio_md5(self.source))
        done = state.read_ledger(self.cfg)["sources"][SID]["clips"][0]
        self.assertEqual(done["brand"]["fx"]["covers"], 2)
        self.assertEqual(done["brand"]["state"], "done")

    def test_a_plan_whose_sound_left_the_pack_still_renders_the_plain_bleep_never_a_mix(self):
        plan = {"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08, "sound", "deleted-sound")], "effects": [{"atMs": 12000, "name": "gone"}],
                "emoji": [], "coverMode": "sound"}
        out = at.decode(self.render(plan))
        self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.02, WORD_A[1] - 0.02), -50)
        self.assertLess(at.tone_db(out, HONK_HZ, WORD_A[0], WORD_A[1]), -45)
        self.assertGreater(at.tone_db(out, BLEEP_HZ, WORD_A[0] + 0.05, WORD_A[1] - 0.05), -40, "the plain bleep covers it")

    def test_effects_switched_off_after_the_plan_was_made_means_off_the_saved_plan_is_ignored_and_the_audio_is_stream_copied(self):
        off = make_config(self.tmp, effects={"enabled": False})[0]
        plan = {"covers": [self.cover(WORD_A[0] - 0.05, WORD_A[1] + 0.08, "sound", "honk")], "effects": [{"atMs": 12000, "name": "whoosh"}],
                "emoji": [{"atMs": 10000, "emoji": "😂"}], "coverMode": "sound"}
        video = self.render(plan, cfg=off)
        self.assertEqual(ft.audio_md5(video), ft.audio_md5(self.source), "byte for byte the audio it had before ")
        self.assertEqual(clip_job.probe(video)["audio"], clip_job.probe(self.source)["audio"])
        done = state.read_ledger(off)["sources"][SID]["clips"][0]
        self.assertNotIn("fx", done["brand"], "nothing from the plan was applied")
        self.assertEqual(done["brand"]["state"], "done")
        with_emoji, without = ft.frame_rgb(video, 10.8), ft.frame_rgb(self.render(None, key="plain", cfg=off), 10.8)
        self.assertLess(ft.mean_abs_diff(with_emoji, without, EMOJI_LANE, 2), 3.0, "and no emoji either")

    # -- emoji ------------------------------------------------------------------------------------------------

    def test_an_emoji_pops_in_its_lane_after_the_hook_card_and_leaves_everything_else_alone(self):
        plan = {"covers": [], "effects": [], "emoji": [{"atMs": 10000, "emoji": "😂"}]}
        with_emoji = self.render(plan, key="with")
        without = self.render(None, key="without")
        for seconds, expected in ((9.5, False), (10.45, True), (11.2, True), (12.0, False)):
            frame_with, frame_without = ft.frame_rgb(with_emoji, seconds), ft.frame_rgb(without, seconds)
            lane = ft.mean_abs_diff(frame_with, frame_without, EMOJI_LANE, 2)
            self.assertEqual(lane > 10, expected, f"emoji {'on' if expected else 'off'} at {seconds} s (lane difference {lane:.1f})")
            for name, box in (("hook card zone", (0, 300, 700, 631)), ("caption area", (0, 864, 1080, 1700)), ("watermark", (40, 200, 311, 244)),
                              ("left of the lane", (0, 632, 700, 864))):
                self.assertLess(ft.mean_abs_diff(frame_with, frame_without, box, 3), 3.0, f"nothing changed in the {name} at {seconds} s")

    def test_emoji_keep_clear_of_the_hook_card_even_if_a_plan_asks_for_one_during_it(self):
        plan = {"covers": [], "effects": [], "emoji": [{"atMs": 4000, "emoji": "🔥"}]}
        with_emoji, without = self.render(plan, key="early"), self.render(None, key="plain")
        self.assertLess(ft.mean_abs_diff(ft.frame_rgb(with_emoji, 4.6), ft.frame_rgb(without, 4.6), EMOJI_LANE, 2), 3.0)

    def test_the_emoji_is_the_set_s_own_picture_at_full_size_once_it_settles(self):
        plan = {"covers": [], "effects": [], "emoji": [{"atMs": 10000, "emoji": "🔥"}]}
        frame = ft.frame_rgb(self.render(plan, key="fire"), 10.8)
        base = ft.frame_rgb(self.render(None, key="plain"), 10.8)
        changed = [(x, y) for y in range(360, 580, 2) for x in range(720, 920, 2)
                   if sum(abs(a - b) for a, b in zip(ft.pixel(frame, x, y), ft.pixel(base, x, y))) > 40]
        self.assertGreater(len(changed), 3000, "the picture fills most of its 192 px box")
        xs, ys = [x for x, _ in changed], [y for _, y in changed]
        self.assertLessEqual(max(xs) - min(xs), 200)
        self.assertAlmostEqual((max(xs) + min(xs)) / 2, clip_fx.EMOJI_CENTER[0], delta=20)
        self.assertAlmostEqual((max(ys) + min(ys)) / 2, clip_fx.EMOJI_CENTER[1], delta=20)


class CopyCallTest(unittest.TestCase):
    """write_copy with sound and emoji: the same single call carries the labels and picks; Whisper and the model are fakes."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-fx-copy-videos-"))
        cls.clip = make_fx_source(cls.videos / "clip.mp4", 20)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-copy-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        self.cfg = fx_config(self.tmp)
        self.heard = words(("so", 1.0, 1.2), ("fucking", 3.0, 3.4), ("great", 3.5, 4.0), ("he", 8.0, 8.2), ("committed", 8.2, 8.7),
                           ("suicide.", 8.8, 9.4), ("ok", 12.0, 12.2))

    def seed(self, transcript="so fucking great he committed suicide ok", keys=("k-01",)):
        clips = [ledger_clip(key, self.clip, durationMs=20000, transcript=transcript) for key in keys]
        with state.ledger_update(self.cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=clips)

    def run_copy(self, replies, heard=None, cfg=None, keys=("k-01",), transcript=None):
        self.seed(keys=keys, **({"transcript": transcript} if transcript else {}))
        writer, calls = fake_copy_writer(replies)
        patches = [mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])),
                   mock.patch.object(clip_fx, "transcribe_words", return_value=self.heard if heard is None else heard)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        clip_job.write_copy(cfg or self.cfg, SID)
        return state.read_ledger(cfg or self.cfg)["sources"][SID]["clips"], calls

    @staticmethod
    def reply(**fx):
        return {"candidates": ["Level eight, finally"], "hookSeconds": 7, "fx": fx}  # titles only

    def test_the_mode_and_the_picks_become_the_clips_plan_in_the_ledger(self):
        clips, calls = self.run_copy([{0: self.reply(cover_mode="sound",
                                                      bleeps=[{"n": 1, "sound": "honk"}, {"n": 2, "sound": "bleep"}],
                                                      effects=[{"time": 4.5, "effect": "rimshot"}],
                                                      emoji=[{"time": 14, "emoji": "😂"}])}])
        self.assertEqual(len(calls), 1, "one copy call: the mode and picks ride in it")
        plan = clips[0]["fx"]
        self.assertEqual([(c["mode"], c["sound"], c["kind"]) for c in plan["covers"]], [("sound", "honk", "hard"), ("sound", "bleep", "flagged")])
        self.assertEqual(plan["coverMode"], "sound")
        self.assertEqual((plan["covers"][0]["startMs"], plan["covers"][0]["endMs"]), (3080, 3320), "centred on the word at 3.0-3.4 s")
        self.assertEqual((plan["covers"][1]["startMs"], plan["covers"][1]["endMs"]), (8750, 9480), "the flagged word is covered in full")
        self.assertEqual(plan["effects"], [{"atMs": 4500, "name": "rimshot"}])
        self.assertEqual(plan["emoji"], [{"atMs": 14000, "emoji": "😂"}])
        self.assertNotIn("fuck", json.dumps(plan), "the ledger keeps the masked word only")
        self.assertIn("2 covered (sound mode: bleep, honk), 1 effect(s), 1 emoji", (state.logs_dir(self.cfg) / f"{SID}.copy.log").read_text(encoding="utf-8"))

    def test_the_models_cover_mode_and_sounds_survive_the_real_reply_parse(self):
        """call_copy_model itself (the helper process is faked): cover_mode, bleeps, effects and emoji reach the picks."""
        picks = {"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "honk"}], "effects": [{"time": 4.5, "effect": "rimshot"}],
                 "emoji": [{"time": 14, "emoji": "😂"}]}
        body = {"shorts": [{"key": "k-01", "hookSeconds": 7, "candidates": [{"title": "Level eight, finally"}], **GOOD_WORDS,
                            **picks}]}
        done = mock.Mock(stdout=json.dumps({"content": json.dumps(body)}), stderr="", returncode=0)
        with mock.patch.object(clip_job.subprocess, "run", return_value=done):
            reply = clip_job.call_copy_model(self.cfg, SID, "system", "prompt")
        self.assertEqual(reply["k-01"]["fx"], picks)
        body["shorts"][0].pop("cover_mode")
        done = mock.Mock(stdout=json.dumps({"content": json.dumps(body)}), stderr="", returncode=0)
        with mock.patch.object(clip_job.subprocess, "run", return_value=done):
            self.assertNotIn("cover_mode", clip_job.call_copy_model(self.cfg, SID, "system", "prompt")["k-01"]["fx"])

    def test_the_model_sees_every_covered_word_numbered_and_masked_and_the_lists_and_the_mode_guidance(self):
        _clips, calls = self.run_copy([{0: self.reply()}])
        prompt, system = calls[0]["prompt"], calls[0]["system"]
        self.assertIn("Covered words in short k-01", prompt)
        self.assertIn("1) at 3.0 s: so [f*ck*ng] great", prompt)
        self.assertIn("2) at 8.8 s: ", prompt, "flagged words are covered too, so they are offered a sound as well")
        self.assertNotIn("fucking", prompt.split("Covered words in short")[1])
        self.assertNotIn("suicide", prompt.split("Covered words in short")[1])
        for text in ("honk (funny)", "rimshot (funny)", "whoosh (neutral)", "😂 (funny)", "Most shorts get none", "leave it out",
                     'Choose ONE "cover_mode"', "never mixed", "action-packed", "serious or sensitive"):
            self.assertIn(text, system)
        # the plain censor bleep is the default and a comic sound is for a plainly erupting moment
        self.assertIn("Use the plain censor bleep for every covered word unless the short is plainly erupting", system)
        self.assertNotIn("vary them", system)
        self.assertNotIn('"sound": "clown-horn"', system, "the reply example must not teach the model to reach for a comic sound")
        self.assertNotIn("sad-trombone", system, "only the configured pack is offered")

    def test_nothing_picked_means_no_plan_for_a_clip_with_no_listed_words(self):
        self.heard = words(("so", 1.0, 1.2), ("great", 3.5, 4.0))
        self.seed(transcript="so great")
        writer, calls = fake_copy_writer([{0: {"candidates": ["Level eight"], "hookSeconds": 7}}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])), \
                mock.patch.object(clip_fx, "transcribe_words") as speech:
            clip_job.write_copy(self.cfg, SID)
        speech.assert_not_called()  # no listed word in the transcript: no speech check, no cost
        self.assertNotIn("fx", state.read_ledger(self.cfg)["sources"][SID]["clips"][0])

    def test_a_clip_with_no_mode_is_covered_in_silence_all_of_it(self):
        clips, _calls = self.run_copy([{0: {"candidates": ["Level eight"], "hookSeconds": 7}}])
        self.assertEqual([(c["mode"], c["kind"]) for c in clips[0]["fx"]["covers"]], [("silent", "hard"), ("silent", "flagged")])
        self.assertEqual(clips[0]["fx"]["coverMode"], "silent")
        self.assertEqual(clips[0]["fx"]["effects"] + clips[0]["fx"]["emoji"], [])

    def test_picks_beyond_the_limits_are_dropped_and_logged_not_failed(self):
        clips, _calls = self.run_copy([{0: self.reply(effects=[{"time": 10 + 3 * n, "effect": "whoosh"} for n in range(5)],
                                                      emoji=[{"time": 3, "emoji": "😂"}])}])
        plan = clips[0]["fx"]
        self.assertEqual(len(plan["effects"]), clip_fx.MAX_EFFECT_PICKS)
        self.assertEqual(plan["emoji"], [])
        log = (state.logs_dir(self.cfg) / f"{SID}.copy.log").read_text(encoding="utf-8")
        self.assertIn("the hook card is still up", log)
        self.assertIn("more than 3 effects", log)

    # -- a flagged word that cannot be placed holds the clip --------------------------------------

    def test_a_flagged_word_the_speech_check_did_not_hear_holds_the_clip_and_it_gets_no_plan_and_no_card(self):
        clips, calls = self.run_copy([{0: self.reply()}], heard=words(("so", 1.0, 1.2), ("great", 3.5, 4.0)))
        held = clips[0]["held"]
        self.assertIsNotNone(held, "the clip is held")
        self.assertEqual(held["what"], "audio")
        self.assertIn("1 flagged word(s) in the transcript could not be placed in the clip's audio", held["why"])
        self.assertNotIn("fx", clips[0])
        self.assertIsNone(clips[0].get("onVideoTitle") or None, "no approved title: nothing is carded or queued")
        self.assertEqual(clips[0]["brand"], {"state": "pending"}, "the clip's own file is preserved untouched")
        self.assertEqual(len(calls), 1)

    def test_an_empty_or_short_speech_result_also_holds_a_clip_with_flagged_words(self):
        for heard in ([], words(("he", 8.0, 8.2), ("committed", 8.2, 8.7)), words(("so", 1.0, 1.2), ("fucking", 3.0, 3.4))):
            with self.subTest(heard=[w["word"] for w in heard]):
                clips, _calls = self.run_copy([{0: self.reply()}], heard=heard)
                self.assertEqual((clips[0]["held"] or {}).get("what"), "audio")

    def test_one_of_two_flagged_words_unplaced_is_still_a_hold(self):
        clips, _calls = self.run_copy([{0: self.reply()}], heard=words(("suicide", 2.0, 2.5), ("and", 3.0, 3.2)),
                                      transcript="suicide and then suicide again")
        self.assertEqual(clips[0]["held"]["what"], "audio")
        self.assertIn("1 flagged word(s)", clips[0]["held"]["why"])

    def test_a_flagged_word_that_is_placed_does_not_hold_the_clip(self):
        clips, _calls = self.run_copy([{0: self.reply()}])
        self.assertIsNone(clips[0]["held"])
        self.assertIn("fx", clips[0])

    def test_a_hard_word_that_cannot_be_placed_stays_a_note_and_does_not_hold_the_clip(self):
        clips, _calls = self.run_copy([{0: self.reply()}], heard=words(("so", 1.0, 1.2), ("great", 3.5, 4.0)),
                                      transcript="so fucking great ok")
        self.assertIsNone(clips[0]["held"])
        self.assertIn("check the audio: 1 hard word(s) in the transcript could not be placed", clips[0]["copyNote"] or "(no note)")
        self.assertNotIn("fx", clips[0])

    def test_a_hard_word_note_and_a_placed_flagged_word_do_not_hold(self):
        clips, _calls = self.run_copy([{0: self.reply()}], heard=words(("he", 8.0, 8.2), ("committed", 8.2, 8.7), ("suicide.", 8.8, 9.4)),
                                      transcript="so fucking great he committed suicide ok")
        self.assertIsNone(clips[0]["held"])
        self.assertIn("1 hard word(s)", clips[0]["copyNote"])
        self.assertEqual([c["kind"] for c in clips[0]["fx"]["covers"]], ["flagged"])

    def test_a_failed_speech_check_stops_the_job_before_any_model_call(self):
        self.seed()
        writer, calls = fake_copy_writer([{0: self.reply()}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])), \
                mock.patch.object(clip_fx, "transcribe_words", side_effect=clip_fx.FxError("the speech check failed: CUDA")):
            with self.assertRaises(clip_job.JobError) as caught:
                clip_job.write_copy(self.cfg, SID)
        self.assertEqual(calls, [], "no allowance is spent")
        self.assertIn("placing the hard words in the audio of k-01 failed: the speech check failed: CUDA", caught.exception.reason)
        self.assertFalse(caught.exception.skip, "a retry can fix it")

    def test_effects_off_in_config_changes_nothing(self):
        off = make_config(self.tmp, effects={"enabled": False})[0]
        self.seed()
        writer, calls = fake_copy_writer([{0: {"candidates": ["Level eight"], "hookSeconds": 7}}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])), \
                mock.patch.object(clip_fx, "transcribe_words") as speech:
            clip_job.write_copy(off, SID)
        speech.assert_not_called()
        clip = state.read_ledger(off)["sources"][SID]["clips"][0]
        self.assertNotIn("fx", clip)
        self.assertNotIn("Sound and emoji", calls[0]["system"])
        self.assertNotIn("Covered words in short", calls[0]["prompt"])
        self.assertEqual(clip_job.copy_schema(None), clip_job.COPY_SCHEMA)

    def test_a_broken_pack_never_fails_the_job_and_the_words_are_cut_in_silence(self):
        cfg = fx_config(self.tmp, packDir=str(self.tmp / "no-such-pack"))
        clips, _calls = self.run_copy([{0: self.reply(cover_mode="sound", bleeps=[{"n": 1, "sound": "honk"}], effects=[{"time": 10, "effect": "rimshot"}])}], cfg=cfg)
        plan = clips[0]["fx"]
        self.assertEqual([c["mode"] for c in plan["covers"]], ["silent", "silent"])
        self.assertEqual(plan["effects"], [])
        self.assertIn("effects pack", (state.logs_dir(cfg) / f"{SID}.copy.log").read_text(encoding="utf-8"))

    def test_the_plan_comes_from_the_latest_reply_for_that_clip(self):
        first = {"candidates": ["Bad title with a link https://x.com"], "hookSeconds": 7,
                 "fx": {"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "honk"}]}}
        second = self.reply(cover_mode="silent")
        clips, calls = self.run_copy([{0: first}, {0: second}])
        self.assertEqual(len(calls), 2)
        self.assertEqual({c["mode"] for c in clips[0]["fx"]["covers"]}, {"silent"})

    def test_the_schema_offers_only_the_configured_names_and_the_two_modes(self):
        schema = clip_job.copy_schema(assets())
        item = schema["properties"]["shorts"]["items"]
        props = item["properties"]
        self.assertEqual(item["required"], ["key", "candidates", "awayPremise", "clipType", "alsoBusiness", "youtube", "tiktok"],
                         "the new lists are optional (the short's awayPremise, clip type and words for each "
                         "platform are not)")
        self.assertEqual(props["cover_mode"], {"type": "string", "enum": ["silent", "sound"]})
        self.assertEqual(props["bleeps"]["items"]["properties"]["sound"]["enum"], ["bleep", "honk"])
        self.assertEqual(sorted(props["bleeps"]["items"]["properties"]), ["n", "sound"], "no per-word tone any more")
        self.assertEqual(props["bleeps"]["items"]["required"], ["n"])
        self.assertEqual(props["effects"]["items"]["properties"]["effect"]["enum"], ["rimshot", "whoosh"])
        self.assertEqual(len(props["emoji"]["items"]["properties"]["emoji"]["enum"]), 23)
        base = clip_job.COPY_SCHEMA["properties"]["shorts"]["items"]["properties"]
        self.assertNotIn("bleeps", base, "the base schema is not edited in place")
        self.assertNotIn("cover_mode", base)


class ModelCallsUnchangedTest(unittest.TestCase):
    """The real engine cli_llm behind the job's wrapper, in front of a fake Claude CLI: effects on or off, one call
    per attempt on the locked model, and the schema it was given carries the new optional lists only when on."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-fx-calls-"))
        cls.clip = make_fx_source(cls.videos / "clip.mp4", 20)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def run_once(self, effects_on: bool) -> tuple[list[dict], str]:
        tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-calls-run-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        cfg = fx_config(tmp) if effects_on else make_config(tmp, effects={"enabled": False})[0]
        fake, record = write_fake_claude(tmp)
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(
                clips=[ledger_clip("k-01", self.clip, durationMs=20000), ledger_clip("k-02", self.clip, durationMs=20000)])
        with mock.patch.object(clip_job, "CLAUDE_BIN", str(fake)), mock.patch.dict(os.environ, FAKE_KEYS), \
                mock.patch.object(clip_job, "score_text", return_value=(8, [])):
            clip_job.write_copy(cfg, SID)
        return read_calls(record), clip_job.claude_log(cfg, SID).read_text(encoding="utf-8")

    def test_one_call_on_the_locked_model_with_or_without_effects(self):
        for on in (False, True):
            with self.subTest(effects=on):
                calls, audit = self.run_once(on)
                self.assertEqual(len(calls), 1, "frames, candidates, labels and picks: still one call for both clips")
                argv = calls[0]["argv"]
                self.assertEqual((argv[argv.index("--model") + 1], argv[argv.index("--effort") + 1]), ("claude-opus-5-5", "max"))
                self.assertEqual(audit.count(" allowed claude "), 1)
                self.assertNotIn("REFUSED", audit)
                schema = argv[argv.index("--json-schema") + 1]
                self.assertEqual('"bleeps"' in schema and '"cover_mode"' in schema, on)
                self.assertEqual("Sound and emoji pop-ups" in calls[0]["system"], on)
                self.assertEqual("Covered words in short" in calls[0]["prompt"], False, "these clips have no listed word")


class HeldFlaggedClipJobTest(unittest.TestCase):
    """review end to end: the real job, a loopback stand-in for the content queue, read back afterwards."""

    def run_job(self, heard, transcript="suicide", enabled=True):
        tmp = Path(tempfile.mkdtemp(prefix="shorts-fx-held-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg = fx_config(tmp, enabled=enabled)
        (tmp / "voice.md").write_text("voice\n", encoding="utf-8")
        media = Path(cfg["mediaRoot"])
        media.mkdir()
        video = media / "k-01.mp4"
        make_fx_source(video, 20)
        self.original_md5 = ft.audio_md5(video)
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(
                clips=[ledger_clip("k-01", video, durationMs=20000, startMs=0, endMs=20000, transcript=transcript)])
        queue = FakeQueue(media_root=media).start()
        self.addCleanup(queue.stop)
        cfg["queue"] = {"kind": "http", "url": queue.url, "path": ""}
        writer, calls = fake_copy_writer([{0: {"candidates": ["Level eight, finally"], "hookSeconds": 7}}])
        with mock.patch.object(clip_job, "call_copy_model", writer), mock.patch.object(clip_job, "score_text", return_value=(8, [])), \
                mock.patch.object(clip_fx, "transcribe_words", return_value=heard):
            clip_job.run(cfg, SOURCE, out=lambda line: None)
        return cfg, video, calls

    def test_an_unlocated_flagged_word_is_held_and_nothing_is_posted_and_the_source_is_kept(self):
        for heard in ([], words(("so", 1.0, 1.2))):
            with self.subTest(heard=heard):
                cfg, video, _calls = self.run_job(heard)
                clip = state.read_ledger(cfg)["sources"][SID]["clips"][0]
                self.assertIsNotNone(clip["held"], "the clip is held")
                self.assertEqual(clip["held"]["what"], "audio")
                self.assertEqual(clip_job.queue_get(cfg), [], "nothing was posted")
                self.assertEqual(state.record_ids(clip), [], "on no Target")
                self.assertTrue(video.is_file(), "the clip's file is kept")
                self.assertEqual(ft.audio_md5(video), self.original_md5)
                self.assertEqual(clip["brand"], {"state": "pending"}, "no card was burned onto a clip that cannot go out")
                self.assertFalse(video.with_name("k-01.base.mp4").exists())

    def test_a_placed_flagged_word_is_covered_and_posted(self):
        cfg, video, _calls = self.run_job(words(("suicide", 2.0, 2.4)))
        self.assertEqual(len(clip_job.queue_get(cfg)), len(clip_job.COPY_TARGETS), "a record per Target")
        clip = state.read_ledger(cfg)["sources"][SID]["clips"][0]
        self.assertIsNone(clip["held"])
        self.assertNotEqual(ft.audio_md5(video), self.original_md5, "the flagged word was covered in the audio")

    def test_with_effects_off_there_is_no_speech_check_and_no_hold(self):
        cfg, video, _calls = self.run_job([], enabled=False)
        self.assertEqual(len(clip_job.queue_get(cfg)), len(clip_job.COPY_TARGETS), "a record per Target")
        self.assertEqual(ft.audio_md5(video), self.original_md5, "audio is stream-copied exactly as before ")
