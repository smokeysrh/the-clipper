"""Negative controls for (every posted Short gets its first-week numbers saved once), merged into
negative_controls.CONTROLS. Same contract: (guard, file, exact text that must appear once, replacement, covering tests).
A control counts only when a covering test FAILS an assertion.
"""

T = "test_stats."
W, I, M, Z, O, S, C, E = (f"{T}{name}." for name in (
    "WindowTimingTest", "IdempotencyTest", "MissingAnalyticsScopeTest", "ZernioProblemsTest", "OddLedgerEntriesTest",
    "SummaryTest", "CronStepTest", "EmptyYouTubeReportTest"))
DUE = 'due = [s for s in shorts if (s.id, s.platform) not in done and f"{s.id}:{s.platform}" not in final\n'
WINDOW_TEST = W + "test_youtube_is_read_at_day_10_over_the_7_pacific_days_from_the_posting_day"
TIKTOK_SYNC = "if self.at < due or synced is None or synced < due:"
TIKTOK_WAIT = 'self.wait_or_give_up(short, due, "Zernio never synced its numbers after its day 7")'
YOUTUBE_STOP = ("                # either, and none of them counts toward any Short's give-up.\n"
                "                return\n")
EMPTY_REPORT_WAIT = 'self.wait_or_give_up(short, due_at(short.published, "youtube"), "YouTube Analytics has no numbers for it")'
WAIT_ONLY = 'self.waiting.setdefault(short.platform, []).append(short.id)'

CONTROLS = [
    ("TikTok is read at day 7, not before", "stats.py",
     'READ_DAY = {"tiktok": 7, "youtube": 10}', 'READ_DAY = {"tiktok": 0, "youtube": 10}',
     [W + "test_tiktok_is_read_at_day_7_and_not_before"]),
    ("YouTube is read at day 10, not before (it finalizes about 3 days late)", "stats.py",
     'READ_DAY = {"tiktok": 7, "youtube": 10}', 'READ_DAY = {"tiktok": 7, "youtube": 7}',
     [WINDOW_TEST]),
    ("the YouTube window ends 7 days after posting, whatever day it is read", "stats.py",
     "end = start + timedelta(days=WINDOW_DAYS)", 'end = start + timedelta(days=READ_DAY["youtube"])',
     [WINDOW_TEST, W + "test_a_snapshot_is_late_only_when_the_run_came_well_after_the_read_day"]),
    ("the YouTube window is exactly 7 days, the posting day through +6", "stats.py",
     "WINDOW_DAYS = 6", "WINDOW_DAYS = 7",
     [WINDOW_TEST, W + "test_a_snapshot_is_late_only_when_the_run_came_well_after_the_read_day"]),
    ("the YouTube window starts on the Pacific day (YouTube Analytics days are Pacific days)", "stats.py",
     "start = short.published.astimezone(PACIFIC).date()", "start = short.published.date()",
     [WINDOW_TEST]),
    ("a snapshot read well after its day is marked late", "stats.py",
     '"late": self.at > due + LATE_AFTER_DUE,', '"late": False,',
     [W + "test_a_snapshot_is_late_only_when_the_run_came_well_after_the_read_day",
      W + "test_a_short_already_past_its_window_gets_a_late_snapshot_on_the_first_run"]),
    ("TikTok waits for a Zernio sync after day 7", "stats.py",
     TIKTOK_SYNC, "if self.at < due:",
     [W + "test_tiktok_waits_for_a_sync_after_day_7", W + "test_a_late_first_read_never_saves_numbers_zernio_synced_before_day_7",
      W + "test_a_tiktok_row_without_a_sync_time_waits"]),
    ("a late TikTok read still waits for a sync after day 7", "stats.py",
     TIKTOK_SYNC, "if self.at < due or ((synced is None or synced < due) and self.at <= due + LATE_AFTER_DUE):",
     [W + "test_a_late_first_read_never_saves_numbers_zernio_synced_before_day_7",
      W + "test_a_post_zernio_never_syncs_after_day_7_is_given_up_on_once"]),
    ("a TikTok post Zernio never syncs after day 7 is given up on at day 30", "stats.py",
     TIKTOK_WAIT, WAIT_ONLY,
     [W + "test_a_post_zernio_never_syncs_after_day_7_is_given_up_on_once"]),
    ("an empty YouTube report waits instead of locking an all-null row", "stats.py",
     "            if not report:", "            report = report or {}  # the old all-null row\n            if False:",
     [E + "test_an_empty_report_at_day_10_waits_and_a_later_run_saves_the_numbers",
      E + "test_a_report_still_empty_30_days_after_day_10_is_given_up_on_once"]),
    ("a YouTube report still empty 30 days after day 10 is given up on", "stats.py",
     EMPTY_REPORT_WAIT, WAIT_ONLY,
     [E + "test_a_report_still_empty_30_days_after_day_10_is_given_up_on_once"]),
    ("an API switched off in the Google project stops YouTube for the run, never a per-video give-up",
     "stats.py",
     "if err.kind == yt.REJECTED and err.reason not in yt.API_SWITCHED_OFF:", "if err.kind == yt.REJECTED:",
     [M + "test_an_api_switched_off_stops_youtube_for_the_run_and_never_gives_a_short_up"]),
    ("one snapshot per Short and platform (a saved one is never read again)", "stats.py",
     DUE, DUE.replace("(s.id, s.platform) not in done and ", ""),
     [I + "test_a_second_run_adds_nothing_and_asks_nobody",
      I + "test_a_snapshot_is_never_taken_again_even_when_the_numbers_have_moved"]),
    ("a Short given up on is not asked about again", "stats.py",
     DUE, DUE.replace(' and f"{s.id}:{s.platform}" not in final', ""),
     [Z + "test_a_short_that_never_shows_up_in_zernio_is_waited_for_then_given_up_on_once"]),
    ("one run at a time (stats.lock)", "stats.py",
     "        if not acquired:\n            return []\n", "",
     [I + "test_a_run_that_finds_the_lock_taken_does_nothing"]),
    ("a Google sign-in problem stops the YouTube reads for the run, and TikTok is saved before it", "stats.py",
     YOUTUBE_STOP, YOUTUBE_STOP.replace("return\n", "continue\n"),
     [M + "test_a_sign_in_without_analytics_is_one_plain_message_and_tiktok_is_still_saved"]),
    ("a Zernio 429 names its team budget", "stats.py",
     'scope = " (the team\'s request budget)" if details.get("scope") == "team_budget" else ""', 'scope = ""',
     [Z + "test_a_zernio_429_is_a_plain_line_nothing_is_saved_for_tiktok_and_youtube_still_is"]),
    ("an unusable ledger entry is said once", "stats.py",
     '(known.get("final") or known.get("reason") == reason)', 'known.get("final")',
     [O + "test_odd_entries_are_said_once_and_never_stop_the_good_ones"]),
    ("a stats file that can't be read is never treated as empty (and overwritten)", "stats.py",
     '    except (OSError, ValueError) as error:\n        raise StatsFailure(f"The Shorts stats file {path} is unreadable',
     '    except (OSError, ValueError) as error:\n        return {"version": 1, "rows": [], "skipped": {}}\n'
     '        raise StatsFailure(f"The Shorts stats file {path} is unreadable',
     [O + "test_an_unreadable_stats_file_is_never_overwritten"]),
    ("the summary's median covers the last 10 Shorts only", "stats.py",
     "recent = rows[-SUMMARY_MEDIAN_OF:]", "recent = rows",
     [S + "test_the_median_covers_the_last_10_only"]),
    ("a failure line never carries a secret", "stats.py",
     'text = zernio.sanitize(f"{type(exc).__name__}: {exc}", limit=300)', 'text = f"{type(exc).__name__}: {exc}"',
     [C + "test_an_unexpected_failure_is_one_safe_line_and_exit_1"]),
]
