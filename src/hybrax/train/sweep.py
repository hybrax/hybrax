"""Run training jobs side by side, one computer process each.

``hybrax loo`` (one job per fold, times the seeds of a seed sweep) and ``hybrax
train`` on a seed sweep (one job per seed) both hand their jobs to
:func:`run_job_pool`. Every job is a ``python -m hybrax.train.cli ...``
subprocess, so a crashing job cannot take the others down, and
:func:`compute_parallel_runs` sizes the pool from ``parallel.runs`` and the CPU
count.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    """One subprocess of a job pool: a label for error messages and its command."""

    label: str
    cmd: list[str]


def compute_parallel_runs(
    n_jobs: int, n_cpu: int, runs: int, workers_per_run: int
) -> int:
    """Return how many jobs train at once.

    That is the requested ``runs``, capped at the job count and reduced until
    ``runs * workers_per_run <= n_cpu`` (but never below one job).
    """
    return max(1, min(runs, n_jobs, n_cpu // workers_per_run))


def worker_env() -> dict[str, str]:
    """The environment of every job: the caller's, with JAX on the CPU by default.

    Several jobs on one accelerator would compete for its memory, so jobs use the
    CPU unless ``JAX_PLATFORMS`` is already set.
    """
    env = dict(os.environ)
    env.setdefault("JAX_PLATFORMS", "cpu")
    return env


def _run_job(job: Job) -> int:
    return subprocess.Popen(job.cmd, env=worker_env()).wait()


def run_job_pool(jobs: Sequence[Job], parallel: int) -> None:
    """Run ``jobs`` with at most ``parallel`` at once.

    A failed job does not stop the others. Raises ``RuntimeError`` naming every
    failed job once all jobs have finished.
    """
    failures: list[tuple[str, str]] = []

    def _run(job: Job) -> None:
        try:
            rc = _run_job(job)
            if rc != 0:
                failures.append((job.label, f"exit {rc}"))
        except Exception as exc:  # noqa: BLE001 - record, don't abort other jobs
            failures.append((job.label, f"{type(exc).__name__}: {exc}"))

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        list(pool.map(_run, jobs))

    if failures:
        detail = ", ".join(f"{label} ({why})" for label, why in failures)
        raise RuntimeError(f"job(s) failed: {detail}")
