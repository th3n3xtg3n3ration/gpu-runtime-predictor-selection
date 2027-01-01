"""
multi_node_simulator.py

Multi-Node Event-Driven Cluster Simulator

This module implements a heap-based discrete-event simulator for evaluating
scheduling policies across a heterogeneous multi-machine GPU cluster. Each
machine tracks CPU, GPU, and (optionally) memory resources independently.

Key Components
--------------
JobEvent
    Dataclass representing an ARRIVAL or FINISH event in the priority queue.
Machine
    Single cluster node with resource accounting.
MultiNodeClusterSimulator
    Full event-driven simulator supporting multi-machine placement.
provision_heterogeneous_gpu_cluster
    Factory that builds a realistic heterogeneous cluster configuration.
"""

from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from .scheduler_simulator import SchedulerBase


__all__ = [
    "JobEvent",
    "Machine",
    "MultiNodeClusterSimulator",
    "provision_heterogeneous_gpu_cluster",
]


def _finite(value, default: float = 0.0) -> float:
    """Coerce to float, replacing None/NaN/inf with `default`.

    `value or default` does not catch NaN, since NaN is truthy; a NaN
    resource request would pass Machine.can_fit's capacity comparison
    (always False against NaN) and then poison cpu_used/gpu_used with NaN,
    silently disabling that machine's capacity check for the rest of the run.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _gpu_request(job) -> float:
    """GPU demand of a job row: ``gpu_demand``, or ``num_gpu`` as an alias.

    A row carrying neither raises KeyError; the old default of 0 let a
    misnamed column disable the GPU constraint for the whole run.
    """
    if "gpu_demand" in job.index:
        return float(job["gpu_demand"])
    return float(job["num_gpu"])


def _normalize_workload(jobs: pd.DataFrame) -> pd.DataFrame:
    """Check the job table once, at the boundary, and return it indexed 0..n-1.

    The simulator used to read resources through defaulting getters, so a
    misnamed column (``num_gpu`` vs ``gpu_demand``) silently became 0 for
    every job and the GPU constraint never applied. Fail loudly instead.
    """
    if "gpu_demand" not in jobs.columns:
        if "num_gpu" not in jobs.columns:
            raise ValueError("job table needs a 'gpu_demand' (or 'num_gpu') column")
        jobs = jobs.assign(gpu_demand=jobs["num_gpu"])
    missing = [c for c in ("job_id", "submit_time", "runtime") if c not in jobs.columns]
    if missing:
        raise ValueError(f"job table is missing required column(s): {missing}")
    if "num_cpu" not in jobs.columns:
        jobs = jobs.assign(num_cpu=0.0)
    for col in ("submit_time", "runtime", "num_cpu", "gpu_demand"):
        values = pd.to_numeric(jobs[col], errors="coerce").to_numpy(dtype=float)
        bad = ~np.isfinite(values) | (values < 0)
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} job(s) have a non-finite or negative '{col}' "
                f"(first: job_id={jobs.loc[bad, 'job_id'].iloc[0]!r})"
            )
    if not jobs["job_id"].is_unique:
        raise ValueError("job_id must be unique; results and downstream merges are keyed on it")
    # pending_df/select_job's DataFrame.drop(row.name) removes every row
    # sharing that index label, so the index must be unique too.
    return jobs.reset_index(drop=True)


# ---------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------


_event_seq_counter = itertools.count()


@dataclass
class JobEvent:
    """
    A single simulation event (arrival or completion).

    Parameters
    ----------
    time : float
        Simulation clock time when this event occurs.
    event_type : {"ARRIVAL", "FINISH"}
        Event category.
    job : pd.Series
        The job associated with this event.
    machine_id : int, optional
        Machine assigned to this job (only set for FINISH events).
    """

    time: float
    event_type: str
    job: pd.Series
    machine_id: Optional[int] = None
    # heapq ties on `time` break in push order via `seq`, not heap-internal
    # order, so simultaneous ARRIVALs stay deterministic.
    seq: int = field(default_factory=lambda: next(_event_seq_counter))

    def __lt__(self, other: "JobEvent") -> bool:
        return (self.time, self.seq) < (other.time, other.seq)


# ---------------------------------------------------------------------
# Machine
# ---------------------------------------------------------------------


class Machine:
    """
    Represents a single cluster node with CPU, GPU, and memory resources.

    Parameters
    ----------
    machine_id : int
        Unique identifier for this node.
    cpu_capacity : float
        Total CPU cores available.
    gpu_capacity : float
        Total GPUs available.
    mem_capacity : float, default 0.0
        Total memory available (in arbitrary units). Set to 0.0 to
        disable memory checks.
    """

    def __init__(
        self,
        machine_id: int,
        cpu_capacity: float,
        gpu_capacity: float,
        mem_capacity: float = 0.0,
    ) -> None:
        self.machine_id = machine_id
        self.cpu_capacity = cpu_capacity
        self.gpu_capacity = gpu_capacity
        self.mem_capacity = mem_capacity

        self.cpu_used: float = 0.0
        self.gpu_used: float = 0.0
        self.mem_used: float = 0.0
        self.running_jobs: List[Any] = []

    def can_fit(
        self, job_cpu: float, job_gpu: float, job_mem: float = 0.0
    ) -> bool:
        """
        Check whether this machine has sufficient free resources.

        Parameters
        ----------
        job_cpu : float
            CPU cores required by the job.
        job_gpu : float
            GPUs required by the job.
        job_mem : float, default 0.0
            Memory required by the job. Ignored when ``mem_capacity == 0``.

        Returns
        -------
        bool
        """
        if (self.cpu_used + job_cpu) > self.cpu_capacity + 1e-5:
            return False
        if (self.gpu_used + job_gpu) > self.gpu_capacity + 1e-5:
            return False
        # Only enforce memory constraint when the machine has a memory budget
        if self.mem_capacity > 0.0 and (self.mem_used + job_mem) > self.mem_capacity + 1e-5:
            return False
        return True

    def allocate(
        self, job: pd.Series, job_cpu: float, job_gpu: float, job_mem: float = 0.0
    ) -> None:
        """Reserve resources for a scheduled job."""
        self.cpu_used += job_cpu
        self.gpu_used += job_gpu
        self.mem_used += job_mem
        self.running_jobs.append(job["job_id"])

    def release(
        self, job: pd.Series, job_cpu: float, job_gpu: float, job_mem: float = 0.0
    ) -> None:
        """Free resources after a job finishes."""
        self.cpu_used = max(0.0, self.cpu_used - job_cpu)
        self.gpu_used = max(0.0, self.gpu_used - job_gpu)
        self.mem_used = max(0.0, self.mem_used - job_mem)
        job_id = job["job_id"]
        if job_id in self.running_jobs:
            self.running_jobs.remove(job_id)

    def __repr__(self) -> str:
        return (
            f"Machine({self.machine_id}, "
            f"CPU: {self.cpu_used}/{self.cpu_capacity}, "
            f"GPU: {self.gpu_used}/{self.gpu_capacity})"
        )


# ---------------------------------------------------------------------
# Multi-node simulator
# ---------------------------------------------------------------------


class MultiNodeClusterSimulator:
    """
    Heap-based discrete-event simulator for multi-node GPU clusters.

    Supports any :class:`~src.simulation.SchedulerBase` policy. Jobs are
    placed on the first machine that can accommodate their resource request
    (First-Fit). When the highest-priority job cannot be placed, the default
    is head-of-line blocking: wait for the next FINISH event, even if a
    smaller job further back in the queue would fit right now. Set
    ``backfill=True`` for EASY backfilling instead: a later job may jump the
    queue and start immediately, as long as it will finish before the
    blocked head job's earliest possible start time (its *reservation*), so
    it never delays that job.

    Parameters
    ----------
    scheduler : SchedulerBase
        Scheduling policy used to order the pending queue.
    machines : list of Machine
        Cluster nodes available for job placement.
    backfill : bool, default False
        Enable EASY backfilling for jobs blocked by insufficient capacity.
    """

    def __init__(
        self, scheduler: SchedulerBase, machines: List[Machine], backfill: bool = False
    ) -> None:
        self.scheduler = scheduler
        self.machines = machines
        self.backfill = backfill
        self.time: float = 0.0
        self.results: List[dict] = []

    def _reservation_time(
        self, job_cpu: float, job_gpu: float, pending_finishes: List[JobEvent]
    ) -> float:
        """Earliest time ``job_cpu``/``job_gpu`` will fit on some machine,
        assuming only the given (already-scheduled) FINISH events occur.

        This is the blocked head job's reservation: no backfilled job may
        still be running past this time, or it would delay the head job.
        Running jobs' FINISH times are the true ones (a simplification: a
        real EASY scheduler would use their estimates).

        Replays each FINISH event against a disposable copy of every
        machine's current usage, calling the real ``Machine.can_fit`` /
        ``release`` rather than re-deriving their capacity arithmetic here.
        """
        shadow = {
            m.machine_id: Machine(m.machine_id, m.cpu_capacity, m.gpu_capacity, m.mem_capacity)
            for m in self.machines
        }
        for m in self.machines:
            shadow[m.machine_id].cpu_used = m.cpu_used
            shadow[m.machine_id].gpu_used = m.gpu_used
            shadow[m.machine_id].mem_used = m.mem_used

        def _fits_now() -> bool:
            return any(sm.can_fit(job_cpu, job_gpu) for sm in shadow.values())

        if _fits_now():
            return self.time

        for finish_event in sorted(pending_finishes, key=lambda e: e.time):
            sm = shadow.get(finish_event.machine_id)
            if sm is None:
                continue
            sm.release(
                finish_event.job,
                _finite(finish_event.job.get("num_cpu")),
                _gpu_request(finish_event.job),
            )
            if _fits_now():
                return finish_event.time

        # The pre-flight admission check guarantees this job fits on some
        # machine once fully idle; fall back defensively if it's reached.
        return max((e.time for e in pending_finishes), default=self.time)

    def _try_backfill(
        self, candidates: pd.DataFrame, reservation_time: float
    ) -> Tuple[Optional[pd.Series], Optional[Machine]]:
        """Find the highest-priority candidate that fits now and will
        finish before ``reservation_time``, walking the queue in the
        scheduler's own priority order. Returns ``(None, None)`` if none
        qualifies.
        """
        remaining = candidates
        while not remaining.empty:
            candidate = self.scheduler.select_job(remaining)
            # The policy's own duration estimate, not the true runtime: a
            # prediction-based policy must not backfill with oracle knowledge.
            runtime = float(candidate[self.scheduler.estimate_column])
            if self.time + runtime <= reservation_time + 1e-9:
                req_cpu = _finite(candidate.get("num_cpu"))
                req_gpu = _gpu_request(candidate)
                for m in self.machines:
                    if m.can_fit(req_cpu, req_gpu):
                        return candidate, m
            remaining = remaining.drop(candidate.name)
        return None, None


    def run(self, jobs: pd.DataFrame) -> pd.DataFrame:
        """
        Execute the simulation on the provided workload.

        Parameters
        ----------
        jobs : pd.DataFrame
            Job workload. Required columns:

            - ``job_id``
            - ``submit_time``  (float, seconds)
            - ``runtime``      (float, seconds)
            - ``num_cpu``      (float, optional; 0 when absent)
            - ``gpu_demand``   (float; ``num_gpu`` is accepted as an alias)
            - ``predicted_runtime`` (float, optional, for SJF-Pred)

        Returns
        -------
        pd.DataFrame
            Per-job result table with:

            - ``job_id``, ``submit_time``, ``start_time``
            - ``completion_time``, ``waiting_time``, ``turnaround_time``
            - ``slowdown``, ``machine_id``
        """
        jobs = _normalize_workload(jobs)

        # Reset state
        self.time = 0.0
        self.results = []

        for m in self.machines:
            m.cpu_used = 0.0
            m.gpu_used = 0.0
            m.mem_used = 0.0
            m.running_jobs = []

        # Once, before any state is reset further: a policy that ranks on a
        # data column checks here that the column can rank at all.
        self.scheduler.validate_workload(jobs)

        # Pre-flight: a job that no single machine can satisfy (CPU and GPU
        # together) can never be placed, and would otherwise block the queue
        # forever, silently dropping every job behind it from the results.
        # Checking against each resource's cluster-wide max independently is
        # not enough on a heterogeneous cluster: a job could fit the
        # CPU-richest machine's CPU count and the GPU-richest machine's GPU
        # count without any single machine offering both at once.
        req_cpu = jobs["num_cpu"].to_numpy(dtype=float)
        req_gpu = jobs["gpu_demand"].to_numpy(dtype=float)
        caps = np.array([(m.cpu_capacity, m.gpu_capacity) for m in self.machines], dtype=float)
        fits = ((req_cpu[:, None] <= caps[:, 0] + 1e-5) & (req_gpu[:, None] <= caps[:, 1] + 1e-5)).any(axis=1)
        if not fits.all():
            bad = jobs.loc[~fits].iloc[0]
            raise ValueError(
                f"job_id={bad['job_id']} requests cpu={bad['num_cpu']}, gpu={bad['gpu_demand']}, "
                "which no single machine in this cluster can satisfy together. "
                "This job can never be placed; it would otherwise block the head "
                "of the queue forever and silently drop every job queued behind "
                "it from the results."
            )

        # Seed event queue with all arrivals
        events: List[JobEvent] = []
        for _, job in jobs.iterrows():
            heapq.heappush(events, JobEvent(float(job["submit_time"]), "ARRIVAL", job))

        # Use a persistent DataFrame for the queue to avoid expensive O(N) conversions
        pending_df = jobs.iloc[0:0].copy()

        def _commit(job_row: pd.Series, machine: Machine) -> None:
            """Allocate `job_row` on `machine`, push its FINISH event, and
            record the result. Shared by the normal and backfill paths."""
            req_cpu = _finite(job_row.get("num_cpu"))
            req_gpu = _gpu_request(job_row)
            machine.allocate(job_row, req_cpu, req_gpu)

            start_time = self.time
            actual_runtime = _finite(job_row.get("runtime"))
            finish_time = start_time + actual_runtime
            waiting_time = start_time - float(job_row["submit_time"])
            turnaround_time = finish_time - float(job_row["submit_time"])
            slowdown = (
                turnaround_time / actual_runtime if actual_runtime > 0 else float("inf")
            )

            heapq.heappush(events, JobEvent(finish_time, "FINISH", job_row, machine.machine_id))
            self.results.append(
                {
                    "job_id": job_row["job_id"],
                    "submit_time": job_row["submit_time"],
                    "start_time": start_time,
                    "completion_time": finish_time,
                    "waiting_time": waiting_time,
                    "turnaround_time": turnaround_time,
                    "slowdown": slowdown,
                    "machine_id": machine.machine_id,
                }
            )

        while events or not pending_df.empty:
            # --- Try to schedule pending jobs ---
            if not pending_df.empty:
                scheduled_any = True
                while scheduled_any and not pending_df.empty:
                    scheduled_any = False
                    best_job_row = self.scheduler.select_job(pending_df)

                    req_cpu = _finite(best_job_row.get("num_cpu"))
                    req_gpu = _gpu_request(best_job_row)

                    allocated_machine: Optional[Machine] = None
                    for m in self.machines:
                        if m.can_fit(req_cpu, req_gpu):
                            allocated_machine = m
                            break

                    if allocated_machine is not None:
                        pending_df = pending_df.drop(best_job_row.name)
                        _commit(best_job_row, allocated_machine)
                        scheduled_any = True
                    elif self.backfill and len(pending_df) > 1:
                        # Head-of-line job is blocked: it may only start once
                        # currently-running jobs free enough resources — its
                        # reservation. A later job may backfill ahead of it
                        # if it will finish before that reservation, so it
                        # never delays the head job.
                        pending_finishes = [e for e in events if e.event_type == "FINISH"]
                        reservation_time = self._reservation_time(
                            req_cpu, req_gpu, pending_finishes
                        )
                        rest = pending_df.drop(best_job_row.name)
                        backfill_job, backfill_machine = self._try_backfill(
                            rest, reservation_time
                        )
                        if backfill_job is not None:
                            pending_df = pending_df.drop(backfill_job.name)
                            _commit(backfill_job, backfill_machine)
                            scheduled_any = True
                        # else: nothing fits within the reservation window either
                    # else: head-of-line blocking — wait for a FINISH event

            # Record utilization snapshot

            if not events:
                break

            # Advance clock
            event = heapq.heappop(events)
            self.time = event.time

            if event.event_type == "ARRIVAL":
                new_jobs = [event.job]
                # Optimization: Admit any other jobs that arrive at the exact same time
                while events and events[0].time <= self.time and events[0].event_type == "ARRIVAL":
                    new_jobs.append(heapq.heappop(events).job)
                
                pending_df = pd.concat([pending_df, pd.DataFrame(new_jobs)])
            elif event.event_type == "FINISH":
                machine = next(
                    (m for m in self.machines if m.machine_id == event.machine_id), None
                )
                if machine is not None:
                    req_cpu = _finite(event.job.get("num_cpu"))
                    req_gpu = _gpu_request(event.job)
                    machine.release(event.job, req_cpu, req_gpu)

        # Defense in depth alongside the pre-flight check above.
        if len(self.results) != len(jobs):
            missing = len(jobs) - len(self.results)
            raise RuntimeError(
                f"Simulation returned {len(self.results)} results for {len(jobs)} "
                f"input jobs; {missing} job(s) never completed."
            )
        return pd.DataFrame(self.results)


# ---------------------------------------------------------------------
# Cluster factory
# ---------------------------------------------------------------------


def provision_heterogeneous_gpu_cluster(
    n_high: int = 25,
    n_mid: int = 100,
    n_cpu: int = 50,
) -> List[Machine]:
    """
    Create a heterogeneous cluster of :class:`Machine` objects.

    Parameters
    ----------
    n_high : int, default 25
        Number of High-Performance nodes (8 GPU, 96 CPU cores).
    n_mid : int, default 100
        Number of Mid-Range nodes (2 GPU, 64 CPU cores).
    n_cpu : int, default 50
        Number of CPU-only nodes (0 GPU, 64 CPU cores).

    Returns
    -------
    list of Machine
        Ordered list: high-perf nodes first, then mid-range, then CPU-only.
    """
    machines: List[Machine] = []
    mid = 0

    for _ in range(n_high):
        machines.append(Machine(mid, cpu_capacity=96.0, gpu_capacity=8.0))
        mid += 1

    for _ in range(n_mid):
        machines.append(Machine(mid, cpu_capacity=64.0, gpu_capacity=2.0))
        mid += 1

    for _ in range(n_cpu):
        machines.append(Machine(mid, cpu_capacity=64.0, gpu_capacity=0.0))
        mid += 1

    return machines
