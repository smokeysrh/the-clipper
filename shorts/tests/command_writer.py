"""A scripted external copy writer for the job tests (`copy.engine` "command").

`ScriptedWriter` writes a small real program into a folder: it logs every request it is sent (one JSON per line) and
answers from a list of replies, the n-th request getting the n-th reply (the last one repeats). `CommandJobCase` is the
base class of the job tests: a temp folder, a config that points `copy.command` at the writer, seeded ledger clips, and
`run_writer`, which runs the real `clip_job.write_copy` through the real `copy_llm.run_external_writer` (a real child
process, nothing mocked but the humanizer, which a test stubs when it needs to).
"""

from __future__ import annotations

import json
import shlex
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from stream_fixtures import GOOD_WORDS, make_config, state
from test_clip_job import SID, SOURCE

import clip_job

GOOD_TITLE = "I broke the deploy and fixed it live"
PROMISE_TITLE = "Get rich with AI"
GOOD_DESCRIPTION = GOOD_WORDS["youtube"]["description"]
NO_DESCRIPTION = object()  # short(description=NO_DESCRIPTION): the reply's youtube block carries no description at all
SAME = object()  # short(description=SAME): the description the words already have

WRITER_SOURCE = '''import json, sys
from pathlib import Path

here = Path(__file__).resolve().parent
request = json.load(sys.stdin)
log = here / "requests.jsonl"
done = len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0
with open(log, "a", encoding="utf-8") as handle:
    handle.write(json.dumps(request) + "\\n")
replies = json.loads((here / "replies.json").read_text(encoding="utf-8"))
reply = replies[min(done, len(replies) - 1)]
if "exit" in reply:
    sys.stderr.write(reply.get("stderr", "") + "\\n")
    sys.exit(reply["exit"])
if "raw" in reply:
    sys.stdout.write(reply["raw"])
    sys.exit(0)
json.dump(reply, sys.stdout)
'''


def short(key: str, titles: list[str] | None = None, description: object = SAME, words: dict | None = None,
          hook_seconds: float = 8.0) -> dict:
    """One short's entry of a writer's reply: its titles, hookSeconds and its own words for each platform (`words`,
    default GOOD_WORDS); `description` replaces its youtube.description (NO_DESCRIPTION leaves the block without one)."""
    item = {"key": key, "candidates": [{"title": title} for title in (titles if titles is not None else [GOOD_TITLE])],
            "hookSeconds": hook_seconds, **json.loads(json.dumps(GOOD_WORDS if words is None else words))}
    if isinstance(item.get("youtube"), dict) and description is not SAME:
        if description is NO_DESCRIPTION:
            item["youtube"].pop("description", None)
        else:
            item["youtube"]["description"] = description
    return item


def reply_of(*items: dict) -> dict:
    return {"shorts": list(items)}


class ScriptedWriter:
    """A real writer program in `folder`: `command` is what `copy.command` holds, `requests()` what it was sent."""

    def __init__(self, folder: Path, replies: list[dict]):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "writer.py").write_text(WRITER_SOURCE, encoding="utf-8")
        (folder / "replies.json").write_text(json.dumps(replies), encoding="utf-8")
        (folder / "requests.jsonl").unlink(missing_ok=True)  # a fresh script starts a fresh log
        self.command = f"{shlex.quote(sys.executable)} -B {shlex.quote(str(folder / 'writer.py'))}"

    def requests(self) -> list[dict]:
        log = self.folder / "requests.jsonl"
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def seed_clips(cfg: dict, count: int = 2, **fields) -> list[dict]:
    """`count` rendered clips (stage 2 output shape) in a fresh ledger entry for SID."""
    media = Path(cfg["mediaRoot"]) / SID
    media.mkdir(parents=True, exist_ok=True)
    clips = []
    for rank in range(1, count + 1):
        path = media / f"20261210T030000Z-{rank:02d}.mp4"
        path.write_bytes(b"not a real clip")  # clip_frames degrades gracefully on an unreadable file
        start = 1000000 + (rank - 1) * 60000
        clip = {"key": path.stem, "videoPath": str(path), "startMs": start, "endMs": start + 30000,
                "durationMs": 30000, "score": 80, "transcript": f"words of clip {rank}",
                "timedTranscript": None, "timedClock": None, "onVideoTitle": "", "title": None,
                "content": None, "slopScore": None, "copyNote": None, "copyAttempts": 0,
                "runnersUp": [], "scheduledFor": None, "recordId": None, "hookSeconds": None,
                "footageShots": None, "brand": {"state": "pending"}, "punchlineSeconds": None,
                "punchlineText": None, "momentKind": "breakthrough", "opening": "it works", "held": None}
        clip.update(fields)
        clips.append(clip)
    with state.ledger_update(cfg) as ledger:
        entry = state.get_or_create(ledger, SID, SOURCE, "Stream A")
        entry.update(state="retry", attempts=1, clips=clips, nextAttemptAt=state.iso(state.now()))
    return clips


class CommandJobCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-command-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.writer: ScriptedWriter | None = None

    def config(self, replies: list[dict] | None = None, **overrides) -> dict:
        """A config whose copy engine is `command`, pointing at a fresh scripted writer answering `replies`."""
        self.writer = ScriptedWriter(self.tmp / "writer", replies or [])
        overrides.setdefault("copy", {"engine": "command", "command": self.writer.command, "timeoutSeconds": 60})
        return make_config(self.tmp, **overrides)[0]

    def seed(self, cfg: dict, count: int = 2, **fields) -> list[dict]:
        return seed_clips(cfg, count, **fields)

    def run_writer(self, cfg: dict, *replies: dict) -> list[dict]:
        """Run write_copy with the writer answering `replies` in order; returns the requests it was sent."""
        self.writer = ScriptedWriter(self.tmp / "writer", list(replies))
        cfg["copy"] = {**cfg["copy"], "command": self.writer.command}
        clip_job.write_copy(cfg, SID)
        return self.writer.requests()

    def clips(self, cfg: dict) -> list[dict]:
        return state.read_ledger(cfg)["sources"][SID]["clips"]
