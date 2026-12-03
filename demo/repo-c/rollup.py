"""Daily analytics rollup."""

from datetime import datetime


def daily_key() -> datetime:
    """Return the bucket key for 'now'.

    BUG: returns a timezone-naive local datetime, so rollup buckets flip
    at local midnight instead of UTC midnight.
    """
    return datetime.now()


def rollup_event(ts: datetime, amount: float) -> dict:
    """Bucket one event into its daily rollup."""
    key = daily_key() if ts is None else ts
    return {"day": key.date().isoformat(), "amount": amount}
