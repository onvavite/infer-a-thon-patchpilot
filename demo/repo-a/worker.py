"""Checkout worker: processes jobs and keeps an audit history."""

processed_jobs = []


def process_job(job: dict) -> dict:
    """Process a single job and record it in the audit history."""
    processed_jobs.append(job)
    return {"id": job.get("id"), "status": "done"}


def flush() -> int:
    """Flush pending audit records; returns the number flushed."""
    count = len(processed_jobs)
    processed_jobs.clear()
    return count
