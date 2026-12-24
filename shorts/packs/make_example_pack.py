"""Builds the example sound pack in packs/example/: four tiny sounds synthesised from plain maths, no recordings.

    python3 packs/make_example_pack.py            # writes packs/example/ (pack.json and the WAV files)
    python3 packs/make_example_pack.py <folder>   # writes it somewhere else

Deterministic: the same script always writes the same bytes (a fixed noise seed, integer sample maths), and
tests/test_packs.py checks that the committed files are exactly what this script writes. Everything here is under the
repository's MIT licence; that is what each entry's `license` line in pack.json says. Standard library only.
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 44100
CHANNELS = 2
PEAK = 0.5  # of full scale: the job re-levels every sound against the clip's own loudness, so this only has to be clean
NOISE_SEED = 20261221
LICENSE = "MIT (this repository): synthesised by packs/make_example_pack.py, no recording or third-party sample"


def fade(samples: list[float], seconds: float) -> list[float]:
    """Linear fade in and out so no sound starts or ends with a click."""
    count = min(len(samples) // 2, round(seconds * SAMPLE_RATE))
    for index in range(count):
        gain = index / count
        samples[index] *= gain
        samples[-1 - index] *= gain
    return samples


def bleep() -> list[float]:
    """The classic censor bleep: a 1 kHz sine."""
    length = round(0.8 * SAMPLE_RATE)
    return fade([math.sin(2 * math.pi * 1000 * n / SAMPLE_RATE) for n in range(length)], 0.01)


def ding() -> list[float]:
    """A bell-like ding: three sine partials with an exponential decay."""
    length = round(1.2 * SAMPLE_RATE)
    partials = ((880.0, 1.0), (1760.0, 0.5), (2640.0, 0.25))
    return fade([math.exp(-4.0 * n / SAMPLE_RATE) * sum(weight * math.sin(2 * math.pi * hertz * n / SAMPLE_RATE)
                                                       for hertz, weight in partials) / 1.75
                 for n in range(length)], 0.005)


def whoosh() -> list[float]:
    """A rising whoosh: seeded noise, low-passed by a moving average whose window shrinks, under a swelling envelope."""
    rng = random.Random(NOISE_SEED)
    length = round(0.7 * SAMPLE_RATE)
    noise = [rng.uniform(-1.0, 1.0) for _ in range(length)]
    out = []
    for n in range(length):
        progress = n / length
        window = max(1, round(40 * (1 - progress)))  # a long average at the start (dull), a short one at the end (bright)
        taken = noise[max(0, n - window + 1):n + 1]
        envelope = math.sin(math.pi * progress) ** 2
        out.append(envelope * sum(taken) / len(taken))
    peak = max(abs(value) for value in out) or 1.0
    return fade([value / peak for value in out], 0.01)


def pop() -> list[float]:
    """A short pop: a sine falling from 700 to 200 Hz with a fast decay."""
    length = round(0.18 * SAMPLE_RATE)
    phase = 0.0
    out = []
    for n in range(length):
        progress = n / length
        phase += 2 * math.pi * (700 - 500 * progress) / SAMPLE_RATE
        out.append(math.exp(-18.0 * progress) * math.sin(phase))
    return fade(out, 0.002)


SOUNDS = (  # name, builder, use, tone
    ("bleep", bleep, "bleep", "neutral"),
    ("ding", ding, "effect", "neutral"),
    ("whoosh", whoosh, "effect", "neutral"),
    ("pop", pop, "effect", "funny"),
)


def write_wav(path: Path, samples: list[float]) -> float:
    """Write 16-bit stereo PCM; returns the duration in seconds."""
    frames = bytearray()
    for value in samples:
        packed = struct.pack("<h", max(-32767, min(32767, round(value * PEAK * 32767))))
        frames += packed * CHANNELS
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(bytes(frames))
    return round(len(samples) / SAMPLE_RATE, 3)


def build(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, builder, use, tone in SOUNDS:
        duration = write_wav(folder / f"{name}.wav", builder())
        entries.append({"name": name, "file": f"{name}.wav", "duration": duration, "tone": tone, "use": use,
                        "lufs": None, "license": LICENSE})
    pack = {"version": 1, "license": LICENSE, "source": "packs/make_example_pack.py", "effects": entries}
    (folder / "pack.json").write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "example"
    build(target)
    print(f"wrote {target}")
