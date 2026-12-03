# Runbook: DailyRollupMismatch (analytics-rollup wrong day totals)

## Symptoms
- Daily rollup totals disagree with raw event sums, typically near midnight.
- Bucket boundaries shift with the host timezone instead of UTC.

## Diagnosis
1. Find where the rollup bucket key is computed (`daily_key`).
2. Check whether timestamps are timezone-aware UTC datetimes.

## Mitigation
1. Use `datetime.now(timezone.utc)` for bucket keys.
2. Add a regression test asserting the key is UTC-aware.
3. Re-run the affected day's rollup after deploy.
