"""The sound plug-in: any pack folder works, no pack works, and the example pack that ships is what its script writes.

  - packs/example/ loads through the real loader, every sound states a licence, the WAV files match what
    packs/make_example_pack.py writes (to one sample step), and each file's duration is the one pack.json states;
  - a clip whose covered words meet NO pack renders with silent cuts, never a sound, the rest of the audio untouched;
  - the same clip with the example pack renders the example bleep over the word and an example effect ducked under
    the voice, measured on the output audio (real FFmpeg, as in test_effects.py);
  - the copy call is only offered the sounds a pack has: no pack, no sound lists in its schema.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import audio_tools as at
from stream_fixtures import SHORTS, make_config, state
from test_clip_job import SID, SOURCE, tagged
from test_effects import BED_HZ, TITLE, WORD_A, WORD_A_HZ, make_fx_source

import clip_fx
import clip_job

PACKS = SHORTS / "packs"
EXAMPLE = PACKS / "example"
EXAMPLE_BLEEP_HZ, EXAMPLE_DING_HZ = 1000, 880
ONE_STEP = 1  # a re-built file may differ from the committed one by one 16-bit step at most (libm rounding)


def read_wav(path: Path) -> tuple[tuple[int, int, int], bytes]:
    with wave.open(str(path)) as handle:
        return (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()), handle.readframes(handle.getnframes())


class ExamplePackTest(unittest.TestCase):
    def test_the_example_pack_loads_through_the_real_loader(self):
        sounds = clip_fx.load_pack(EXAMPLE)
        self.assertEqual(sorted(sounds), ["bleep", "ding", "pop", "whoosh"])
        self.assertEqual([sound.name for sound in sounds.values() if sound.use == "bleep"], ["bleep"])

    def test_every_sound_and_the_pack_state_a_licence(self):
        pack = json.loads((EXAMPLE / "pack.json").read_text(encoding="utf-8"))
        self.assertTrue(pack["license"].startswith("MIT"))
        for entry in pack["effects"]:
            with self.subTest(entry["name"]):
                self.assertTrue(str(entry.get("license") or "").strip(), "a licence line on every sound")

    def test_nothing_but_the_example_folder_and_its_script_ships_in_packs(self):
        shipped = sorted(path.relative_to(PACKS).as_posix() for path in PACKS.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
        self.assertEqual(shipped, ["README.md", "example/bleep.wav", "example/ding.wav", "example/pack.json", "example/pop.wav",
                                   "example/whoosh.wav", "make_example_pack.py"])

    def test_each_file_is_stereo_16_bit_audio_of_the_stated_length(self):
        for entry in json.loads((EXAMPLE / "pack.json").read_text(encoding="utf-8"))["effects"]:
            with self.subTest(entry["name"]), wave.open(str(EXAMPLE / entry["file"])) as handle:
                self.assertEqual((handle.getnchannels(), handle.getsampwidth(), handle.getframerate()), (2, 2, 44100))
                self.assertAlmostEqual(handle.getnframes() / handle.getframerate(), entry["duration"], delta=0.001)

    def test_the_committed_files_are_what_the_script_writes(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("make_example_pack", PACKS / "make_example_pack.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        folder = Path(tempfile.mkdtemp(prefix="shorts-pack-rebuild-"))
        self.addCleanup(shutil.rmtree, folder, True)
        module.build(folder)
        self.assertEqual((folder / "pack.json").read_text(encoding="utf-8"), (EXAMPLE / "pack.json").read_text(encoding="utf-8"))
        for name in ("bleep", "ding", "whoosh", "pop"):
            with self.subTest(name):
                (shape_a, data_a), (shape_b, data_b) = read_wav(folder / f"{name}.wav"), read_wav(EXAMPLE / f"{name}.wav")
                self.assertEqual((shape_a, len(data_a)), (shape_b, len(data_b)))
                worst = max(abs(a - b) for a, b in zip(memoryview(data_a).cast("h"), memoryview(data_b).cast("h")))
                self.assertLessEqual(worst, ONE_STEP)

    def test_a_pack_made_the_way_the_readme_says_loads(self):
        """The README's own recipe: a folder, a pack.json with a bleep entry, a WAV file. Nothing else is needed."""
        folder = Path(tempfile.mkdtemp(prefix="shorts-pack-own-"))
        self.addCleanup(shutil.rmtree, folder, True)
        shutil.copy(EXAMPLE / "bleep.wav", folder / "my-beep.wav")
        (folder / "pack.json").write_text(json.dumps({"version": 1, "effects": [
            {"name": "my-beep", "file": "my-beep.wav", "duration": 0.8, "use": "bleep"}]}), encoding="utf-8")
        self.assertEqual(list(clip_fx.load_pack(folder)), ["my-beep"])

    def test_the_readmes_check_command_lists_the_sounds_or_says_in_one_sentence_what_is_wrong(self):
        self.assertIn("`python3 clip_fx.py my-pack`", (PACKS / "README.md").read_text(encoding="utf-8"))

        def check(folder: str) -> subprocess.CompletedProcess:
            return subprocess.run([sys.executable, "-B", "clip_fx.py", folder], cwd=SHORTS, capture_output=True, text=True,
                                  env=state.child_env(), timeout=60)

        done = check("packs/example")
        self.assertEqual((done.returncode, done.stdout.splitlines()[-1], done.stderr), (0, "The pack loads: 4 sounds.", ""))
        done = check("my-pack")
        self.assertEqual((done.returncode, done.stdout, done.stderr),
                         (1, "The pack can't be used: the effects pack my-pack/pack.json can't be read.\n", ""),
                         "one plain sentence, no traceback")


class PackRenderCase(unittest.TestCase):
    """One real render of the 20 s synthetic clip (a 220 Hz voice bed with a 600 Hz 'word' at 2.0-2.4 s) per scenario."""

    @classmethod
    def setUpClass(cls):
        cls.videos = Path(tempfile.mkdtemp(prefix="shorts-pack-videos-"))
        cls.source = make_fx_source(cls.videos / "source.mp4", 20)
        cls.gap_source = make_fx_source(cls.videos / "gap.mp4", 20, gap=(10.0, 10.8))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.videos, ignore_errors=True)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-pack-render-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def config(self, pack_dir: Path | None) -> dict:
        block = {"enabled": True, "emojiDir": str(SHORTS / "emoji"), "whisperModel": "base"}
        if pack_dir is not None:
            block["packDir"] = str(pack_dir)
        return make_config(self.tmp, effects=block)[0]

    def render(self, cfg: dict, plan: dict, source: Path | None = None, key: str = "k-01") -> Path:
        media = Path(cfg["mediaRoot"]) / SID
        media.mkdir(parents=True, exist_ok=True)
        video = media / f"{key}.mp4"
        shutil.copy(source or self.source, video)
        clip = {"key": key, "videoPath": str(video), "startMs": 0, "endMs": 20000, "durationMs": 20000, "score": 80,
                "transcript": "words", "onVideoTitle": TITLE, "title": TITLE, "content": tagged("Words."), "slopScore": 8,
                "copyNote": None, "copyAttempts": 1, "scheduledFor": None, "recordId": None, "hookSeconds": 7.0,
                "footageShots": None, "brand": {"state": "pending"}, "held": None, "fx": plan}
        with state.ledger_update(cfg) as ledger:
            state.get_or_create(ledger, SID, SOURCE, "Stream A").update(clips=[clip])
        clip_job.brand_clips(cfg, SID)
        return video

    @staticmethod
    def word_cover() -> dict:
        return {"startMs": round((WORD_A[0] - 0.05) * 1000), "endMs": round((WORD_A[1] + 0.08) * 1000), "kind": "hard", "word": "x"}


class NoPackTest(PackRenderCase):
    def test_no_pack_folder_means_no_sounds_and_a_clear_reason(self):
        for name, folder in (("not configured", None), ("folder missing", self.tmp / "absent"), ("empty folder", self.tmp)):
            with self.subTest(name):
                assets, problems = clip_job.fx_assets(self.config(folder))
                self.assertEqual(assets.sounds, {})
                self.assertEqual(len(problems), 1)
                self.assertRegex(problems[0], r"no effects pack folder is configured|effects pack .*pack\.json can't be read")

    def test_a_model_that_asks_for_sound_mode_gets_silent_cuts_when_there_is_no_pack(self):
        assets, _problems = clip_job.fx_assets(self.config(None))
        covers = [dict(self.word_cover(), n=1)]
        plan, dropped = clip_fx.build_plan(covers, {"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "bleep"}],
                                                    "effects": [{"time": 12.0, "effect": "ding"}]}, assets, 20.0, 7.0)
        self.assertEqual([cover["mode"] for cover in plan["covers"]], ["silent"])
        self.assertEqual([cover["sound"] for cover in plan["covers"]], [None])
        self.assertEqual(plan["effects"], [], "an effect the pack does not have is dropped")
        self.assertTrue(any("no bleep sound" in line for line in dropped), dropped)

    def test_the_copy_call_is_not_offered_sound_lists_with_no_pack_and_is_with_one(self):
        none, _ = clip_job.fx_assets(self.config(None))
        schema = clip_job.copy_schema(none)["properties"]["shorts"]["items"]["properties"]
        self.assertIn("cover_mode", schema)
        self.assertEqual(schema["bleeps"]["items"]["properties"].keys(), {"n"}, "no sound names to choose from")
        self.assertNotIn("effects", schema)
        text = clip_job.fx_rules_text(none)
        self.assertIn("Bleep sounds, for covered words in \"sound\" mode: (none)", text)
        have, _ = clip_job.fx_assets(self.config(EXAMPLE))
        schema = clip_job.copy_schema(have)["properties"]["shorts"]["items"]["properties"]
        self.assertEqual(schema["bleeps"]["items"]["properties"]["sound"]["enum"], ["bleep"])
        self.assertEqual(schema["effects"]["items"]["properties"]["effect"]["enum"], ["ding", "whoosh", "pop"])

    def test_a_clip_renders_with_no_pack_and_its_word_is_a_silent_cut_with_the_voice_untouched_elsewhere(self):
        cfg = self.config(None)
        assets, _ = clip_job.fx_assets(cfg)
        plan, _dropped = clip_fx.build_plan([dict(self.word_cover(), n=1)], {"cover_mode": "sound"}, assets, 20.0, 7.0)
        video = self.render(cfg, plan)
        out, original = at.decode(video), at.decode(self.source)
        self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.02, WORD_A[1] - 0.02), -50, "the word is gone")
        self.assertLess(at.tone_db(out, EXAMPLE_BLEEP_HZ, WORD_A[0], WORD_A[1]), -45, "and nothing plays in its place")
        for seconds in (0.5, 3.5, 8.0, 15.0):
            self.assertAlmostEqual(at.tone_db(out, BED_HZ, seconds, seconds + 0.5), at.tone_db(original, BED_HZ, seconds, seconds + 0.5), delta=0.6)
        done = state.read_ledger(cfg)["sources"][SID]["clips"][0]
        self.assertEqual((done["brand"]["state"], done["brand"]["fx"]["covers"]), ("done", 1))


class ExamplePackRenderTest(PackRenderCase):
    def test_the_example_bleep_plays_over_the_word_and_never_louder_than_the_voice(self):
        cfg = self.config(EXAMPLE)
        assets, problems = clip_job.fx_assets(cfg)
        self.assertEqual(problems, [])
        plan, _dropped = clip_fx.build_plan([dict(self.word_cover(), n=1)], {"cover_mode": "sound", "bleeps": [{"n": 1, "sound": "bleep"}]},
                                            assets, 20.0, 7.0)
        self.assertEqual([cover["sound"] for cover in plan["covers"]], ["bleep"])
        out, original = at.decode(self.render(cfg, plan)), at.decode(self.source)
        level = at.tone_db(out, EXAMPLE_BLEEP_HZ, WORD_A[0] + 0.05, WORD_A[1] - 0.05)
        self.assertGreater(level, -40, "the example bleep is audible")
        self.assertLess(level, at.tone_db(original, BED_HZ, 6.0, 7.0), "and under the voice")
        self.assertLess(at.tone_db(out, WORD_A_HZ, WORD_A[0] + 0.02, WORD_A[1] - 0.02), -50, "the word itself is gone")

    def test_an_example_effect_is_ducked_under_speech_and_quieter_than_the_voice(self):
        cfg = self.config(EXAMPLE)
        plan = {"covers": [], "effects": [{"atMs": 10000, "name": "ding"}], "emoji": []}
        alone = at.decode(self.render(cfg, plan, source=self.gap_source, key="gap"))
        under = at.decode(self.render(cfg, plan, key="speech"))
        loud = at.tone_db(alone, EXAMPLE_DING_HZ, 10.0, 10.5)
        self.assertGreater(loud, -40, "the ding plays")
        self.assertLess(loud, at.tone_db(at.decode(self.gap_source), BED_HZ, 6.0, 7.0))
        self.assertLess(at.tone_db(under, EXAMPLE_DING_HZ, 10.05, 10.45), loud - 6, "speech ducks it")


if __name__ == "__main__":
    unittest.main()
