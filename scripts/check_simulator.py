"""Compares the fast simulator with the original one, job by job.

Usage: check_simulator.py [--workloads Venus-06] [--loads 1.5] [--policies ...] [--backfill]
The original simulator needs several minutes for a run on the larger workloads.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simulation.fast_simulator import key_of, run_policy  # noqa: E402
from src.simulation.multi_node_simulator import (MultiNodeClusterSimulator,  # noqa: E402
                                                 provision_heterogeneous_gpu_cluster)
from src.simulation.scheduler_simulator import FIFOScheduler, SJFPredScheduler  # noqa: E402
from src.study import jobs_of, nodes_of  # noqa: E402

CLUSTER = {"alibaba": dict(n_high=16, n_mid=64, n_cpu=24), "helios": dict(n_high=32, n_mid=0, n_cpu=0)}


class ByKey(SJFPredScheduler):
    """Shortest job first that also accepts keys with few distinct values. Ties keep arrival order."""

    def validate_workload(self, jobs):
        pass


def original(jobs, policy, nodes, backfill=False):
    """Turnaround time of each job in the original simulator, in the order of jobs."""
    s = jobs.assign(predicted_runtime=np.asarray(key_of(jobs, policy), float))
    scheduler = FIFOScheduler() if policy == "fifo" else ByKey()
    r = MultiNodeClusterSimulator(scheduler, provision_heterogeneous_gpu_cluster(**CLUSTER[nodes]), backfill=backfill).run(s)
    return r.set_index("job_id").turnaround_time.loc[jobs.job_id].to_numpy()


def largest_difference(jobs, policy, nodes, backfill=False):
    estimate = jobs.runtime if policy == "fifo" else None
    fast, _ = run_policy(jobs, key_of(jobs, policy), nodes, backfill, estimate)
    return np.abs(fast - original(jobs, policy, nodes, backfill)).max()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workloads", nargs="*", default=["Venus-06"])
    ap.add_argument("--loads", nargs="*", type=float, default=[1.5])
    ap.add_argument("--policies", nargs="*", default=["fifo", "fewest_gpus", "true_runtime", "rf_cat", "cnn_num"])
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args()
    for w in a.workloads:
        for load in a.loads:
            s = jobs_of(w, load)
            for p in a.policies:
                print(f"{w} load {load:g} {p}: largest difference {largest_difference(s, p, nodes_of(w), a.backfill):.1e} s", flush=True)
