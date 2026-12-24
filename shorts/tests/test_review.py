"""The local review queue (shorts_queue.py) and the review command (review.py): no network, a temp folder, the real code."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stream_fixtures import make_config, state  # noqa: E402

import review  # noqa: E402
import shorts_queue  # noqa: E402


def draft(title: str, video: str, targets: list[str], minutes: int, **fields) -> dict:
    """A Short the clip job would queue: a draft with the platform's own post text."""
    when = state.iso(state.now() + timedelta(minutes=minutes))
    return {"platform": "shorts", "postType": "short", "title": title, "content": f"words for {'+'.join(targets)}",
            "status": "draft", "scheduledFor": when, "notes": "On video", "videoPath": video, "shortTargets": targets,
            "sourceUrl": "https://example.invalid/watch?v=abc", "slopScore": 4, **fields}


class QueueCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="shorts-review-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cfg, self.config_path = make_config(self.tmp)
        self.queue_file = Path(self.cfg["queue"]["path"])

    def add(self, **fields) -> dict:
        body = draft(fields.pop("title", "A title"), fields.pop("video", "/clips/a.mp4"), fields.pop("targets", ["youtube"]),
                     fields.pop("minutes", 60), **fields)
        return shorts_queue.create_post(self.cfg, body)

    def run_review(self, *argv: str) -> tuple[int, str]:
        lines: list[str] = []
        code = review.main(["--config", str(self.config_path), *argv], out=lines.append)
        return code, "\n".join(lines)

    def stored(self, post_id: str) -> dict:
        return next(p for p in shorts_queue.read_posts(self.cfg) if p["id"] == post_id)


class LocalQueueTest(QueueCase):
    def test_a_new_queue_is_empty_and_the_first_post_gets_id_1(self) -> None:
        self.assertEqual(shorts_queue.read_posts(self.cfg), [])
        self.assertFalse(self.queue_file.exists(), "reading never creates the file")
        post = self.add()
        self.assertEqual((post["id"], post["status"]), ("1", "draft"))
        self.assertEqual(self.add()["id"], "2", "ids keep counting")
        self.assertEqual([p["id"] for p in shorts_queue.read_posts(self.cfg)], ["1", "2"])

    def test_an_update_changes_only_what_it_names_and_merges_post_results(self) -> None:
        post = self.add(postResults={"youtube": {"status": "posted"}})
        shorts_queue.update_post(self.cfg, {"id": post["id"], "title": "New", "postResults": {"tiktok": {"status": "failed"}}})
        stored = self.stored(post["id"])
        self.assertEqual((stored["title"], stored["content"]), ("New", post["content"]))
        self.assertEqual(sorted(stored["postResults"]), ["tiktok", "youtube"])

    def test_a_change_to_a_post_that_moved_on_is_refused_and_nothing_changes(self) -> None:
        post = self.add()
        shorts_queue.update_post(self.cfg, {"id": post["id"], "status": "rejected"})
        with self.assertRaises(shorts_queue.QueueError) as caught:
            shorts_queue.update_post(self.cfg, {"id": post["id"], "expectedStatus": "draft", "status": "scheduled"})
        self.assertTrue(caught.exception.conflict)
        self.assertEqual(self.stored(post["id"])["status"], "rejected")

    def test_a_change_to_a_post_that_is_not_there_is_a_404(self) -> None:
        with self.assertRaises(shorts_queue.QueueError) as caught:
            shorts_queue.update_post(self.cfg, {"id": "99", "title": "x"})
        self.assertEqual(caught.exception.status, 404)

    def test_a_score_over_the_limit_is_refused(self) -> None:
        with self.assertRaises(shorts_queue.QueueError) as caught:
            shorts_queue.create_post(self.cfg, draft("t", "/c.mp4", ["youtube"], 5, slopScore=shorts_queue.SLOP_MAX + 1))
        self.assertTrue(caught.exception.refused)
        self.assertEqual(shorts_queue.read_posts(self.cfg), [])

    def test_a_queue_file_that_cannot_be_read_is_never_overwritten(self) -> None:
        self.queue_file.parent.mkdir(parents=True, exist_ok=True)
        self.queue_file.write_text("{not json", encoding="utf-8")
        with self.assertRaises(shorts_queue.QueueError) as caught:
            self.add()
        self.assertIn("is never overwritten", str(caught.exception))
        self.assertEqual(self.queue_file.read_text(encoding="utf-8"), "{not json")
        self.queue_file.write_text(json.dumps({"posts": "nope", "nextId": 1}), encoding="utf-8")
        with self.assertRaises(shorts_queue.QueueError):
            shorts_queue.read_posts(self.cfg)
        self.assertEqual(json.loads(self.queue_file.read_text(encoding="utf-8"))["posts"], "nope")


class ReviewCommandTest(QueueCase):
    def test_list_shows_the_drafts_in_posting_order_and_status_all_shows_the_rest(self) -> None:
        late = self.add(title="Late one", minutes=300)
        early = self.add(title="Early one", minutes=30)
        done = self.add(title="Done one", status="posted")
        code, text = self.run_review("list")
        self.assertEqual(code, 0)
        lines = text.splitlines()
        self.assertEqual([line.split()[0] for line in lines], [early["id"], late["id"]])
        self.assertNotIn("Done one", text)
        self.assertIn("Done one", self.run_review("list", "--status", "all")[1])
        self.assertEqual(self.run_review("list", "--status", "rejected")[1], "No Shorts with status rejected.")
        self.assertTrue(done)

    def test_an_empty_queue_says_so(self) -> None:
        self.assertEqual(self.run_review("list", "--status", "all"), (0, "The review queue has no Shorts."))

    def test_show_prints_the_post_text_the_video_and_the_sibling_records(self) -> None:
        youtube = self.add(video="/clips/a.mp4", targets=["youtube"], content="YouTube words")
        tiktok = self.add(video="/clips/a.mp4", targets=["tiktok"], content="TikTok words")
        code, text = self.run_review("show", youtube["id"])
        self.assertEqual(code, 0)
        for expected in ("YouTube words", "/clips/a.mp4", f"other records: {tiktok['id']}", "approve them together with --clip"):
            self.assertIn(expected, text)
        self.assertNotIn("TikTok words", text)

    def test_approve_schedules_the_draft_with_who_approved_it(self) -> None:
        post = self.add()
        code, text = self.run_review("approve", post["id"], "--by", "Sam")
        self.assertEqual(code, 0, text)
        stored = self.stored(post["id"])
        self.assertEqual((stored["status"], stored["approvedBy"]), ("scheduled", "Sam"))
        self.assertIsNotNone(state.parse_iso(stored["approvedAt"]))

    def test_approve_with_clip_takes_every_record_that_plays_the_same_video_and_no_other(self) -> None:
        youtube = self.add(video="/clips/a.mp4", targets=["youtube"])
        tiktok = self.add(video="/clips/a.mp4", targets=["tiktok"])
        other = self.add(video="/clips/b.mp4", targets=["youtube"])
        self.assertEqual(self.run_review("approve", youtube["id"], "--clip", "--by", "Sam")[0], 0)
        self.assertEqual([self.stored(p["id"])["status"] for p in (youtube, tiktok, other)], ["scheduled", "scheduled", "draft"])

    def test_only_a_draft_can_be_approved_and_nothing_changes_when_it_is_refused(self) -> None:
        posted = self.add(status="posted")
        code, text = self.run_review("approve", posted["id"])
        self.assertEqual(code, 1)
        self.assertIn("is posted, not a draft", text)
        self.assertEqual(self.stored(posted["id"])["status"], "posted")

    def test_a_refused_record_among_several_leaves_every_one_of_them_unchanged(self) -> None:
        first, posted, last = self.add(), self.add(status="posted"), self.add()
        code, text = self.run_review("approve", first["id"], posted["id"], last["id"])
        self.assertEqual(code, 1)
        self.assertIn(f"Short {posted['id']} is posted, not a draft", text)
        self.assertNotIn("Approved", text)
        self.assertEqual([self.stored(p["id"])["status"] for p in (first, posted, last)], ["draft", "posted", "draft"])
        code, text = self.run_review("reject", first["id"], posted["id"], last["id"])
        self.assertEqual(code, 1)
        self.assertIn(f"Short {posted['id']} is posted, so it can't be rejected", text)
        self.assertEqual([self.stored(p["id"])["status"] for p in (first, posted, last)], ["draft", "posted", "draft"])

    def test_reject_stops_a_draft_or_a_scheduled_short_and_keeps_the_reason(self) -> None:
        post = self.add()
        self.run_review("approve", post["id"], "--by", "Sam")
        self.assertEqual(self.run_review("reject", post["id"], "--reason", "off topic")[0], 0)
        stored = self.stored(post["id"])
        self.assertEqual((stored["status"], stored["rejectedReason"]), ("rejected", "off topic"))
        code, text = self.run_review("reject", post["id"])
        self.assertEqual(code, 1)
        self.assertIn("is rejected, so it can't be rejected", text)

    def test_edit_changes_a_drafts_title_and_post_text_and_refuses_a_posted_one_or_empty_text(self) -> None:
        post = self.add()
        self.assertEqual(self.run_review("edit", post["id"], "--title", " Better title ", "--content", "Better words")[0], 0)
        stored = self.stored(post["id"])
        self.assertEqual((stored["title"], stored["content"]), ("Better title", "Better words"))
        code, text = self.run_review("edit", post["id"], "--title", "  ")
        self.assertEqual((code, text), (1, "give --title and/or --content, with some text"))
        self.assertEqual(self.run_review("edit", post["id"])[0], 1)
        posted = self.add(status="posted")
        code, text = self.run_review("edit", posted["id"], "--title", "x")
        self.assertEqual(code, 1)
        self.assertIn("only a draft can be edited", text)

    def test_an_unknown_id_says_where_to_look(self) -> None:
        code, text = self.run_review("show", "42")
        self.assertEqual(code, 1)
        self.assertIn("there is no Short 42", text)
        self.assertIn("review.py list --status all", text)

    def test_a_bad_config_is_exit_2_with_a_plain_line(self) -> None:
        self.config_path.write_text("{", encoding="utf-8")
        code, text = self.run_review("list")
        self.assertEqual(code, 2)
        self.assertTrue(text.startswith("Review can't start: "), text)

    def test_only_an_approved_short_is_due_for_the_publisher(self) -> None:
        """The hand-off: the publisher posts what is scheduled AND carries an approver, so a draft is never due and an
        approved one is due once its slot has come."""
        import publish  # noqa: PLC0415

        post = self.add(minutes=-5)
        now = state.now()
        self.assertFalse(publish.is_due(self.stored(post["id"]), now), "a draft is never due")
        self.run_review("approve", post["id"], "--by", "Sam")
        self.assertTrue(publish.is_due(self.stored(post["id"]), now))
        self.run_review("reject", post["id"])
        self.assertFalse(publish.is_due(self.stored(post["id"]), now), "a rejected Short is never due")


if __name__ == "__main__":
    unittest.main()
