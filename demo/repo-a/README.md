# demo/repo-a

Checkout worker with a planted memory leak: `processed_jobs` grows
unboundedly because nothing evicts old entries between flushes.
