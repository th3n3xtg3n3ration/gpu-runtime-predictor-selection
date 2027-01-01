"""
scheduler_simulator.py

Single-Queue Discrete-Event Scheduler Simulator

This module implements a simplified discrete-event simulator for evaluating
scheduling algorithms in GPU clusters. It models a single-server queue and
supports four scheduling policies.

Schedulers Implemented
----------------------
FIFOScheduler
    Baseline First-In-First-Out (arrival order).
SJFScheduler
    Oracle Shortest-Job-First using true job runtime.
SJFPredScheduler
    ML-based SJF using the ``predicted_runtime`` column.

Metrics Computed
----------------
- ``waiting_time``    : time from submission to job start.
- ``turnaround_time`` : time from submission to job completion.
- ``completion_time`` : absolute job finish time.
- ``slowdown``        : turnaround_time / job_runtime (≥ 1).

Expected Input Schema
---------------------
A :class:`pandas.DataFrame` with columns:

- ``job_id``
- ``submit_time``
- ``runtime``             (true runtime in seconds)
- ``predicted_runtime``   (required for :class:`SJFPredScheduler`)

"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.models.evaluation import _MIN_DISTINCT_FRACTION


__all__ = [
    "SchedulerBase",
    "FIFOScheduler",
    "SJFScheduler",
    "SJFPredScheduler",
    "SRFScheduler",
    "ClusterSimulator",
    "DegeneratePredictionError",
]


class DegeneratePredictionError(ValueError):
    """Raised when a ``predicted_runtime`` column cannot rank jobs at all.

    A constant or all-NaN column is invisible in MAE/RMSE/R2, but idxmin
    always returns the same row, so SJF-Pred would silently degenerate to
    arrival order.
    """


# ============================================================
# Scheduler base class
# ============================================================


class SchedulerBase:
    """Abstract base class for scheduling algorithms."""

    # Column the policy treats as a job's duration; backfilling must reason
    # with the same estimate the policy ranks on, never the true runtime.
    estimate_column = "runtime"

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        """Select the next job from the ready queue.

        Parameters
        ----------
        queue : pd.DataFrame
            Ready queue containing jobs that have arrived and are waiting.

        Returns
        -------
        pd.Series
            The selected job row.
        """
        raise NotImplementedError

    def validate_workload(self, jobs: pd.DataFrame) -> None:
        """Optional once-per-run check over the full job table before it is
        replayed. select_job only sees a shrinking queue, the wrong place to
        judge a degenerate prediction column. No-op by default.
        """
        return None


# ============================================================
# FIFO scheduler
# ============================================================


class FIFOScheduler(SchedulerBase):
    """First-In-First-Out scheduler — selects the earliest-arrived job."""

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        return queue.iloc[0]


# ============================================================
# Oracle SJF scheduler
# ============================================================


class SJFScheduler(SchedulerBase):
    """Oracle SJF — selects the job with the smallest *true* runtime."""

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        idx = queue["runtime"].idxmin()
        return queue.loc[idx]


# ============================================================
# ML-based SJF scheduler (SJF-Pred)
# ============================================================


class SJFPredScheduler(SchedulerBase):
    """
    SJF-Pred — selects the job with the smallest *ML-predicted* runtime.

    Requires column ``predicted_runtime`` in the ready queue.
    """

    estimate_column = "predicted_runtime"

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        idx = queue["predicted_runtime"].idxmin()
        return queue.loc[idx]

    def validate_workload(self, jobs: pd.DataFrame) -> None:
        if "predicted_runtime" not in jobs.columns:
            raise ValueError(
                "SJFPredScheduler requires a 'predicted_runtime' column."
            )
        values = pd.to_numeric(jobs["predicted_runtime"], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise DegeneratePredictionError(
                "'predicted_runtime' holds no finite value, so no job can be "
                "ranked ahead of another."
            )
        if finite.size != values.size:
            raise DegeneratePredictionError(
                f"{values.size - finite.size} of {values.size} "
                "'predicted_runtime' values are non-finite (NaN/inf). "
                "idxmin() silently skips them until they are the only ones "
                "left, then returns NaN and crashes the run."
            )
        # Same rule as evaluate_regression's collapse warning: a handful of
        # distinct values over thousands of jobs is a constant with jitter.
        n_distinct = np.unique(np.round(finite, 6)).size
        if len(jobs) > 1 and (n_distinct <= 1 or n_distinct / len(jobs) < _MIN_DISTINCT_FRACTION):
            raise DegeneratePredictionError(
                f"'predicted_runtime' takes only {n_distinct} distinct value(s) "
                f"across {len(jobs)} jobs, so idxmin() mostly resolves ties by row "
                "order and this policy silently degenerates towards FIFO."
            )


# ============================================================
# Greedy Resource Heuristic (SRF)
# ============================================================


class SRFScheduler(SchedulerBase):
    """
    Smallest Resource First (SRF) — selects the job with the smallest resource demand.
    
    Acts as a greedy heuristic baseline. It mimics a simple rule-based approach 
    that ignores runtime and just clears small jobs (based on GPU demand) first.
    """

    def select_job(self, queue: pd.DataFrame) -> pd.Series:
        # Check which column name is used for GPU demand
        gpu_col = "num_gpu" if "num_gpu" in queue.columns else "gpu_demand"
        
        if gpu_col in queue.columns:
            # idxmin() returns the first occurrence of the minimum value,
            # which inherently breaks ties in FIFO order (arrival time)
            idx = queue[gpu_col].idxmin()
            return queue.loc[idx]
            
        # Fallback to FIFO if no resource columns exist
        return queue.iloc[0]


# ============================================================
# Single-queue cluster simulator
# ============================================================


class ClusterSimulator:
    """
    Discrete-event simulator for evaluating single-queue scheduling policies.

    Models one virtual "GPU server" that processes jobs one at a time.
    The simulation clock advances to each job's completion time after starting
    a job, so there is no idle wait between jobs when the queue is non-empty.

    Parameters
    ----------
    scheduler : SchedulerBase
        An instance of :class:`FIFOScheduler`, :class:`SJFScheduler`, or
        :class:`SJFPredScheduler`.
    gpu_capacity : int, default 1
        Reserved for future multi-GPU extensions. Currently unused.
    """

    def __init__(self, scheduler: SchedulerBase, gpu_capacity: int = 1) -> None:
        self.scheduler = scheduler
        self.gpu_capacity = gpu_capacity

    # ----------------------------------------------------------
    # Main simulation loop
    # ----------------------------------------------------------

    def run(self, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        Run the scheduler on a workload.

        Parameters
        ----------
        jobs : pd.DataFrame
            Must contain:

            - ``job_id``      (any hashable): unique job identifier.
            - ``submit_time`` (float):        arrival time in seconds.
            - ``runtime``     (float):        true job duration in seconds.
            - ``predicted_runtime`` (float, optional): required for SJF-Pred.

        Returns
        -------
        pd.DataFrame
            Per-job result table with columns:

            - ``job_id``
            - ``start_time``
            - ``completion_time``
            - ``waiting_time``
            - ``turnaround_time``
            - ``slowdown``
        """
        # Once, before any state is built: a policy that ranks on a data
        # column checks here that the column can rank at all. select_job only
        # ever sees a shrinking queue, the wrong place to judge this.
        self.scheduler.validate_workload(jobs)

        # Stable: FIFO's baseline is arrival order, and the default
        # quicksort reorders tied-timestamp jobs arbitrarily.
        jobs = jobs.sort_values("submit_time", kind="mergesort").reset_index(drop=True)

        current_time: float = 0.0
        results = []
        # Use a list of row dicts to avoid pandas concat dtype issues
        queue_rows: list = []
        remaining = jobs.copy()

        while len(remaining) > 0 or len(queue_rows) > 0:
            # Admit jobs that have arrived by current_time
            mask = remaining["submit_time"] <= current_time
            newly_arrived = remaining[mask]
            queue_rows.extend(newly_arrived.to_dict("records"))
            remaining = remaining[~mask].reset_index(drop=True)

            if not queue_rows:
                # Advance clock directly to the next arriving job (no +1 drift)
                current_time = float(remaining["submit_time"].iloc[0])
                continue

            # Build queue DataFrame fresh each round (avoids concat dtype mismatches)
            queue = pd.DataFrame(queue_rows)

            # Select next job via the chosen scheduler
            job = self.scheduler.select_job(queue)

            # Remove selected job from queue by job_id
            queue_rows = [r for r in queue_rows if r["job_id"] != job["job_id"]]

            start_time = max(current_time, float(job["submit_time"]))
            completion_time = start_time + float(job["runtime"])
            waiting_time = start_time - float(job["submit_time"])
            turnaround_time = completion_time - float(job["submit_time"])

            runtime = float(job["runtime"])
            slowdown = turnaround_time / runtime if runtime > 0 else float("inf")

            results.append(
                {
                    "job_id": job["job_id"],
                    "start_time": start_time,
                    "completion_time": completion_time,
                    "waiting_time": waiting_time,
                    "turnaround_time": turnaround_time,
                    "slowdown": slowdown,
                }
            )

            current_time = completion_time  # advance clock

        return pd.DataFrame(results)