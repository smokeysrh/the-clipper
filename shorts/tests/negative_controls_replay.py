"""Negative controls for (replay clean-up): each guard is removed in a throwaway copy of
scripts/shorts and the tests that cover it must then FAIL an assertion (a crash proves nothing). The same
tests must pass on the unchanged copy first. A control may edit several places when one rule is enforced twice.

    env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \\
        /usr/bin/python3 shorts/tests/negative_controls_replay.py

Exit 0 when every control fails as it should; 1 otherwise. Reuses run_tests() from negative_controls.py.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from negative_controls import SHORTS, run_tests  # noqa: E402

A, R, F, B = ("test_replay_cleanup.ApplyTest.", "test_replay_cleanup.RecordRulesTest.", "test_replay_cleanup.FailureMessagesTest.",
              "test_replay_cleanup.ReadbackTest.")
W, API, CON, ENV = ("test_replay_cleanup.WatcherHookTest.", "test_youtube_api.", "test_youtube_connect.SignInTest.",
                    "test_youtube_connect.")

# (guard, [(file, exact original text, replacement)], tests that must catch its removal)
CONTROLS = [
    ("a finished replay is never applied again (ledger, enforced twice)", [
        ("replay_cleanup.py", '    if entry.get("state") == "done":\n        return False\n', ""),
        ("replay_cleanup.py", 'and (ledger["replays"].get(video) or {}).get("state") != "done":', ":")],
     [A + "test_a_second_run_changes_nothing_and_asks_nobody", A + "test_a_changed_record_after_done_is_not_applied_again"]),
    ("playlist insert is checked first (never added twice)", [
        ("replay_cleanup.py", "        if not client.in_playlist(plan.playlist_id, plan.video_id):  # insert isn't idempotent: never add twice\n",
         "        if True:\n")],
     [A + "test_a_lost_reply_never_adds_the_video_to_the_playlist_twice_and_a_retry_resumes"]),
    ("finished steps are saved and not repeated on a retry", [
        ("replay_cleanup.py", '    if steps.get("update") != "done":\n', "    if True:\n"),
        ("replay_cleanup.py", '    if plan.thumbnail and steps.get("thumbnail") != "done":', "    if plan.thumbnail:")],
     [A + "test_a_lost_reply_never_adds_the_video_to_the_playlist_twice_and_a_retry_resumes",
      F + "test_quota_says_retry_tomorrow_and_tries_again_after_the_midnight_reset"]),
    ("steps saved for old inputs are discarded when the record changes (digest)", [
        ("replay_cleanup.py", '        entry["steps"] = {}  # their receipts belong to the old inputs, so every step is redone from the start\n',
         "        pass\n")],
     [A + "test_an_edited_record_after_a_partial_failure_redoes_every_step_with_the_new_inputs",
      A + "test_an_edited_title_after_a_partial_failure_also_starts_from_the_first_step"]),
    ("the digest covers the thumbnail file's bytes, not just its path", [
        ("replay_cleanup.py", "        picture = hashlib.sha256(thumbnail.read_bytes()).hexdigest() if thumbnail else None\n",
         "        picture = None\n")],
     [A + "test_an_edited_record_after_a_partial_failure_redoes_every_step_with_the_new_inputs"]),
    ("a manual run while the watcher is off says so", [
        ("replay_cleanup.py", "        print(MANUAL_WHILE_OFF_LINE)\n", "        pass\n")],
     ["test_replay_cleanup.CommandLineTest.test_a_manual_run_applies_while_the_watcher_is_off_and_says_so"]),
    ("readback must match before a replay counts as done", [
        ("replay_cleanup.py", "    if problems:\n        steps.pop", "    if False:\n        steps.pop")],
     [B + "test_a_mismatch_is_not_done_and_names_the_field", B + "test_after_the_last_try_a_mismatch_stops_until_the_record_changes"]),
    ("the thumbnail must sit inside the thumbnail folder", [
        ("replay_cleanup.py", "    if base not in real.parents:\n", "    if False:\n")],
     [R + "test_a_thumbnail_outside_the_thumbnail_folder_is_never_sent"]),
    ("the same failed token is not tried again every run", [
        ("replay_cleanup.py", '        if auth.get("status") == "blocked" and auth.get("tokenHash") == token_hash(creds):\n'
                              "            return problem_text(ledger)  # the same token failed before: wait for a new sign-in\n", "")],
     [F + "test_a_revoked_or_expired_token_says_one_sign_in_is_needed_then_waits_for_a_new_one"]),
    ("a problem is announced once per cause", [
        ("replay_cleanup.py", '    if key not in ledger["reported"]:\n', "    if True:\n")],
     [F + "test_a_revoked_or_expired_token_says_one_sign_in_is_needed_then_waits_for_a_new_one",
      F + "test_a_refusal_that_repeats_is_announced_once_a_day_not_every_try"]),
    ("only an approved record (approvedBy set) is applied", [
        ("replay_cleanup.py", 'and isinstance(record.get("approvedBy"), str) and bool(record["approvedBy"].strip()))', ")")],
     [A + "test_a_replay_with_no_approved_record_costs_nothing"]),
    ("the humanizer cap on the record's text", [
        ("replay_cleanup.py", "or slop > MAX_SLOP_SCORE:", "or False:")],
     [R + "test_a_record_that_breaks_a_rule_is_stopped_before_any_call_and_restarts_when_edited"]),
    ("a stuck replay waits for the record to change", [
        ("replay_cleanup.py", '    if entry.get("state") in ("blocked", "failed"):\n        return entry.get("blockedOnHash") != plan_hash\n', "")],
     [B + "test_after_the_last_try_a_mismatch_stops_until_the_record_changes",
      R + "test_a_record_that_breaks_a_rule_is_stopped_before_any_call_and_restarts_when_edited"]),
    ("quota waits for the midnight Pacific reset", [
        ("replay_cleanup.py", 'entry["nextAttemptAt"] = state.iso(next_quota_reset(at))',
         'entry["nextAttemptAt"] = state.iso(at + timedelta(minutes=15))')],
     [F + "test_quota_says_retry_tomorrow_and_tries_again_after_the_midnight_reset"]),
    ("disabled means the queue isn't even read", [
        ("replay_cleanup.py", "    if not cfg_settings.enabled:\n        return None\n", "")],
     ["test_replay_cleanup.ApplyTest.test_disabled_does_nothing_and_does_not_even_read_the_queue",
      W + "test_disabled_the_watcher_behaves_exactly_as_before"]),
    ("the replay waits for was_live", [
        ("replay_cleanup.py", '                if video_status(video).get("live_status") != "was_live":\n', "                if False:\n")],
     [A + "test_the_replay_waits_for_was_live_and_skips_live_and_upcoming_broadcasts"]),
    ("redirects are refused (the token never follows one)", [
        ("youtube_api.py", "        return None\n\n\n_OPENER", "        return super().redirect_request(req, fp, code, msg, headers, newurl)\n\n\n_OPENER")],
     [API + "ApiErrorTest.test_a_redirect_is_refused_so_the_token_never_follows_it"]),
    ("test origins must be loopback", [
        ("youtube_api.py", '    if not value.startswith("http://127.0.0.1:"):', "    if False:")],
     [API + "GuardsTest.test_test_origins_must_be_loopback"]),
    ("sign-in answer must carry our state", [
        ("youtube_connect.py", 'elif query.get("state") != state_token or ("code" not in query and "error" not in query):',
         'elif "code" not in query and "error" not in query:')],
     [CON + "test_only_the_real_redirect_counts"]),
    ("sign-in answer must come to our own address", [
        ("youtube_connect.py", '(self.headers.get("Host") or "").lower() not in hosts or ', "")],
     [CON + "test_only_the_real_redirect_counts"]),
    ("nothing is saved unless YouTube access was granted", [
        ("youtube_connect.py", '    if yt.SCOPE not in granted:',
         '    if False:')],
     ["test_youtube_connect.SignInFailureTest.test_a_missing_youtube_permission_is_explained_and_saves_nothing"]),
    ("nothing is saved unless analytics access was granted too", [
        ("youtube_connect.py", '    if yt.ANALYTICS_SCOPE not in granted:',
         '    if False:')],
     ["test_youtube_connect.SignInFailureTest.test_a_missing_analytics_permission_is_explained_and_saves_nothing"]),
    ("the sign-in asks for the analytics permission as well", [
        ("youtube_connect.py", '"scope": " ".join(yt.SCOPES),', '"scope": yt.SCOPE,')],
     ["test_youtube_connect.SignInTest.test_sign_in_saves_the_token_and_names_the_channel"]),
    ("env file values are checked before they are written", [
        ("env_store.py", "        if not _NAME.fullmatch(name) or not SAFE_VALUE.fullmatch(value):", "        if False:")],
     [ENV + "EnvStoreTest.test_unsafe_values_are_refused_and_the_file_is_untouched"]),
]


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="shorts-negative-controls-replay-"))
    failures = 0
    try:
        baseline = root / "baseline"
        shutil.copytree(SHORTS, baseline)
        every_test = sorted({test for _guard, _edits, tests in CONTROLS for test in tests})
        print(f"Baseline: {len(every_test)} covering tests on the unchanged code")
        for test, outcome, detail in run_tests(baseline, every_test):
            print(f"  {outcome}  {test}" + ("" if outcome == "pass" else f"  {detail}"))
            failures += 0 if outcome == "pass" else 1
        for number, (guard, edits, tests) in enumerate(CONTROLS, 1):
            copy = root / f"control-{number:02d}"
            shutil.copytree(SHORTS, copy)
            applied = True
            for name, original, replacement in edits:
                source = (copy / name).read_text(encoding="utf-8")
                if source.count(original) != 1:
                    print(f"\n{number:02d}. {guard}: the guard text is not in {name} exactly once; control NOT applied")
                    failures += 1
                    applied = False
                    break
                (copy / name).write_text(source.replace(original, replacement), encoding="utf-8")
            if not applied:
                continue
            results = run_tests(copy, tests)
            caught = [r for r in results if r[1] == "fail"]  # a crash proves nothing about the guard
            failures += 0 if caught else 1
            print(f"\n{number:02d}. {guard} (guard removed from {', '.join(sorted({e[0] for e in edits}))}): "
                  f"{'CAUGHT' if caught else 'NOT CAUGHT'}")
            for test, outcome, detail in results:
                label = {"pass": "still passes", "fail": "fails", "error": "ERRORS (does not count)"}[outcome]
                print(f"    {label}  {test}" + ("" if outcome == "pass" else f"\n        {detail}"))
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{len(CONTROLS)} controls; {'all guards caught' if not failures else f'{failures} problem(s)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
