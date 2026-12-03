# demo/repo-c

Analytics rollup with a planted bug: `daily_key()` uses naive local
time, so daily buckets break around midnight.
