# Runbook: PaymentApi429Storm (retry storm against card provider)

## Symptoms
- Upstream returns HTTP 429 rate_limited on `/v1/charges`.
- Retry loop fires immediately with zero delay — thousands of retries/min.
- Provider escalates throttling; checkout latency spikes.

## Diagnosis
1. Inspect `call_with_retry` in the payments-api client.
2. Confirm retries happen with no backoff, no jitter, and no sane cap.

## Mitigation
1. Add exponential backoff with jitter and a maximum retry count.
2. Honor `Retry-After` when present.
3. Add a regression test asserting sleeps increase and retries are capped.
