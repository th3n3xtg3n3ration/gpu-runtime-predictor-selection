"""Alibaba with every instance of a job placed.

In the trace's own simulator the GPU and CPU request belongs to one instance, and a job starts when all of its instances
fit. The main runs place one instance per job. Here all instances are placed on the first nodes with room, and the
offered load and the GPU-weighted score count the GPUs of all instances. Helios records the request of the whole job.

Writes results/all_instances.csv and results/all_instances_gains.csv.

Usage: 07_all_instances.py [--workers 4]
"""
import argparse
import heapq
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN, alignment, quality, selection_loss  # noqa: E402
from src.simulation.fast_simulator import EPS, NODES, run_policy  # noqa: E402
from src.study import GPUS, MODERATE, REFERENCES, RESULTS, jobs_of, learned  # noqa: E402

WORKLOADS = {"Alibaba": (1.2, 1.5, 2.0, 4.0, 8.0), "Alibaba-no-load-features": MODERATE}


def fit_counts(used, cap, c, g, k):
    """Instances each node takes when k instances of (c, g) are placed first fit."""
    free = cap - used + EPS
    n = np.full(len(cap), k, float)
    if c > 0:
        n = np.minimum(n, np.floor(free[:, 0] / c))
    if g > 0:
        n = np.minimum(n, np.floor(free[:, 1] / g))
    n = np.maximum(n, 0)
    return np.minimum(n, np.maximum(0, k - np.r_[0, np.cumsum(n)[:-1]]))


def simulate_all_instances(submit, runtime, cpu, gpu, inst, key):
    """Turnaround time of each job. Same queue rule as the main simulator, no backfilling."""
    cap = np.array(NODES["alibaba"], float)
    used, n = np.zeros_like(cap), len(submit)
    order = np.lexsort((np.arange(n), key))
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    waiting, start = np.zeros(n, bool), np.full(n, np.nan)
    running, seq, nxt = [], 0, 0
    while nxt < n or running:
        if nxt < n and (not running or submit[nxt] <= running[0][0]):
            now = submit[nxt]
            while nxt < n and submit[nxt] <= now:
                waiting[rank[nxt]] = True
                nxt += 1
        else:
            now, _, j, a = heapq.heappop(running)
            used[:, 0] = np.maximum(0, used[:, 0] - a * cpu[j])
            used[:, 1] = np.maximum(0, used[:, 1] - a * gpu[j])
        while True:
            h = int(waiting.argmax())
            if not waiting[h]:
                break
            j = order[h]
            a = fit_counts(used, cap, cpu[j], gpu[j], inst[j])
            if a.sum() < inst[j]:
                break
            used[:, 0] += a * cpu[j]
            used[:, 1] += a * gpu[j]
            start[j], waiting[h] = now, False
            heapq.heappush(running, (now + runtime[j], seq, j, a))
            seq += 1
    return start - submit + runtime


def table(workload, load):
    """Jobs that fit on the empty cluster, with arrivals rescaled to the load of all instances."""
    s = jobs_of(workload)
    cap = np.array(NODES["alibaba"], float)
    fits = [fit_counts(np.zeros_like(cap), cap, c, g, k).sum() == k for c, g, k in zip(s.num_cpu, s.gpu_demand, s.num_inst)]
    s = s[fits].reset_index(drop=True)
    t = (s.arrival_time - s.arrival_time.min()).dt.total_seconds()
    s["total_gpu"] = s.gpu_demand * s.num_inst
    s["submit_time"] = t * (s.total_gpu * s.runtime).sum() / (t.max() * GPUS) / load
    return s


def work(task):
    workload, load, policy = task
    s = table(workload, load)
    x = [s[c].to_numpy(float) for c in ("submit_time", "runtime", "num_cpu", "gpu_demand", "num_inst")]
    key = {"fifo": np.arange(len(s)), "true_runtime": s.runtime, "fewest_gpus": s.total_gpu}.get(policy)
    key = np.asarray(s[policy] if key is None else key, float)
    return dict(workload=workload, load=load, policy=policy, mean_jct=simulate_all_instances(*x, key).mean())


def check():
    """With one instance per job the code must reproduce the main simulator."""
    s = jobs_of("Alibaba", 2.0)
    x = [s[c].to_numpy(float) for c in ("submit_time", "runtime", "num_cpu", "gpu_demand")]
    one = simulate_all_instances(*x, np.ones(len(s)), s.lgbm_cat.to_numpy(float))
    d = np.abs(run_policy(s, s.lgbm_cat, "alibaba")[0] - one).max()
    print(f"one instance per job, largest difference from the main simulator: {d:.1e} s", flush=True)
    assert d < 1e-3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    check()
    tasks = [(w, load, p) for w, loads in WORKLOADS.items() for load in loads for p in REFERENCES + learned(jobs_of(w))]
    with Pool(a.workers) as pool:
        r = pd.DataFrame(pool.map(work, tasks, chunksize=1))
    fifo = r[r.policy == "fifo"].set_index(["workload", "load"]).mean_jct
    r["jct_reduction"] = [100 * (1 - j / fifo[w, load]) for w, load, j in zip(r.workload, r.load, r.mean_jct)]
    r.to_csv(RESULTS / "all_instances_gains.csv", index=False)
    rows = []
    for w, loads in WORKLOADS.items():
        s = table(w, 1.0)
        q = pd.DataFrame({p: quality(s, p, gpus="total_gpu") for p in learned(s)}).T
        for load in loads:
            g = r[(r.workload == w) & (r.load == load)].set_index("policy").jct_reduction[q.index]
            rows += [dict(workload=w, load=load, metric=m, alignment=alignment(m, q[m], g),
                          selection_loss=selection_loss(m, q[m], g)) for m in SIGN]
    pd.DataFrame(rows).to_csv(RESULTS / "all_instances.csv", index=False)
