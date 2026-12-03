import pytest

import client


def test_retries_use_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr("time.sleep", sleeps.append)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise client.RateLimitError("429")
        return "ok"

    assert client.call_with_retry(flaky) == "ok"
    assert len(sleeps) >= 2
    assert sleeps == sorted(sleeps)


def test_gives_up_after_max_retries():
    def always_limited():
        raise client.RateLimitError("429")

    with pytest.raises(client.RateLimitError):
        client.call_with_retry(always_limited, max_retries=2)
