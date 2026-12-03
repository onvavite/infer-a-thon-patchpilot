import worker


def test_history_stays_bounded():
    worker.processed_jobs.clear()
    for i in range(5000):
        worker.process_job({"id": i})
    assert len(worker.processed_jobs) <= 1000


def test_flush_clears_history():
    worker.processed_jobs.clear()
    worker.process_job({"id": 1})
    assert worker.flush() == 1
    assert len(worker.processed_jobs) == 0
