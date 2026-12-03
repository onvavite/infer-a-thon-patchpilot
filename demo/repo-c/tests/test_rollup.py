from datetime import datetime, timezone

import rollup


def test_daily_key_is_utc_aware():
    key = rollup.daily_key()
    assert key.tzinfo is not None


def test_rollup_groups_by_event_day():
    ts = datetime(2026, 1, 1, 23, 30, tzinfo=timezone.utc)
    assert rollup.rollup_event(ts, 1.5)["day"] == "2026-01-01"
