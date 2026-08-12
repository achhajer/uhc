"""Deterministic appointment time formatting tests; no API calls."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from datetime_format import (
    display_timezone,
    format_datetime_for_user,
    format_time_for_user,
    normalize_datetime_text,
)


def test_zero_minutes_and_seconds_are_omitted():
    value = "2026-08-13T10:00:00Z"
    assert format_time_for_user(value) == "10 AM"
    assert format_datetime_for_user(value) == "Thu Aug 13 at 10 AM"


def test_nonzero_minutes_remain_readable():
    assert format_time_for_user("2026-08-13T10:30:00Z") == "10:30 AM"
    assert format_datetime_for_user("2026-08-13T22:05:45Z") == "Thu Aug 13 at 10:05 PM"


def test_client_timezone_matches_browser_slot_display():
    # The browser displays this UTC slot as 9:30 PM in India, while the raw
    # database value remains UTC for availability and booking checks.
    with display_timezone("Asia/Calcutta"):
        assert format_datetime_for_user("2026-08-12T16:00:00Z") == "Wed Aug 12 at 9:30 PM"


def test_invalid_client_timezone_safely_falls_back_to_utc():
    with display_timezone("not/a-real-timezone"):
        assert format_datetime_for_user("2026-08-12T16:00:00Z") == "Wed Aug 12 at 4 PM"


def test_iso_timestamp_leaking_into_reply_is_normalized():
    reply = "Your appointment is for 2026-08-13T10:00:00Z."
    assert normalize_datetime_text(reply) == "Your appointment is for Thu Aug 13 at 10 AM."


def run_all() -> int:
    tests = [
        test_zero_minutes_and_seconds_are_omitted,
        test_nonzero_minutes_remain_readable,
        test_client_timezone_matches_browser_slot_display,
        test_invalid_client_timezone_safely_falls_back_to_utc,
        test_iso_timestamp_leaking_into_reply_is_normalized,
    ]
    failures = []
    for test in tests:
        try:
            test()
            print(f"[PASS] {test.__name__}")
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
