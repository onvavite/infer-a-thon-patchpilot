"""HTTP client with retry logic for the card provider API."""


class RateLimitError(Exception):
    """Raised when the upstream returns HTTP 429."""


def call_with_retry(fetch, *, max_retries: int = 5):
    """Call fetch(), retrying on RateLimitError.

    BUG: retries fire immediately with no backoff, no jitter, and the
    loop spins as fast as the upstream rejects us — a retry storm.
    """
    attempts = 0
    while True:
        try:
            return fetch()
        except RateLimitError:
            attempts += 1
            if attempts > max_retries:
                raise
