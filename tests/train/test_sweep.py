from __future__ import annotations

import pytest

from hybrax.train import sweep


def test_job_pool_runs_every_job_and_reports_failures(monkeypatch):
    calls = []

    def run(job):
        calls.append(job.label)
        if job.label == "a":
            raise OSError("launch failed")
        return 2 if job.label == "c" else 0

    monkeypatch.setattr(sweep, "_run_job", run)
    jobs = [sweep.Job(label, ["cmd"]) for label in ("a", "b", "c")]
    with pytest.raises(
        RuntimeError, match=r"a \(OSError: launch failed\).*c \(exit 2\)"
    ):
        sweep.run_job_pool(jobs, 1)
    assert calls == ["a", "b", "c"]
