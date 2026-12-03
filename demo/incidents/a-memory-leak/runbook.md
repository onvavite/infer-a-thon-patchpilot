# Runbook: WorkerMemoryHigh (checkout-worker memory leak)

## Symptoms
- Pod RSS grows monotonically across job batches.
- `processed_jobs` history grows without bound; GC pauses increase.
- Eventually the container hits its memory limit and is OOM-killed.

## Diagnosis
1. Check which in-memory structure grows per job (`processed_jobs`).
2. Confirm no flush/eviction path runs between batches.

## Mitigation
1. Bound the history: use a bounded deque (`maxlen`) or clear after flush.
2. Add a regression test asserting the history stays bounded after many jobs.
3. Roll out the patch to checkout-worker and watch RSS for 30 minutes.
