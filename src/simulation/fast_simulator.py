"""Fast cluster simulator, an independent implementation of the rules of multi_node_simulator.py.

Every policy is a static key. The queue is ordered by the key, ties keep arrival order. A job starts on the first node
with enough free CPU cores and GPUs and is never preempted. If the first job in the queue does not fit, the queue waits.
With backfill=True a later job may start if its estimated end is not after the time reserved for the first job (EASY).
"""
import heapq

import numpy as np

EPS = 1e-5
# (CPU cores, GPUs) of every node, in placement order
NODES = {
    "helios": [(96, 8)] * 32,
    "helios-64": [(96, 8)] * 8,
    "alibaba": [(96, 8)] * 16 + [(64, 2)] * 64 + [(64, 0)] * 24,
}


def simulate(submit, runtime, cpu, gpu, key, estimate, nodes, backfill=False):
    """Arrays in arrival order. Returns the waiting time of each job and the number of backfilled jobs."""
    n = len(submit)
    order = np.lexsort((np.arange(n), key))
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    combos, combo = np.unique(np.c_[cpu, gpu], axis=0, return_inverse=True)
    combo = combo.ravel()[order]
    est = estimate[order]
    cap = np.array(nodes, float)
    used = np.zeros_like(cap)
    waiting = np.zeros(n, bool)  # indexed by rank
    start = np.full(n, np.nan)
    running, seq, nxt, now, filled = [], n, 0, 0.0, 0
    lim = cap + EPS

    def place(j, m):
        nonlocal seq
        used[m] += (cpu[j], gpu[j])
        start[j] = now
        waiting[rank[j]] = False
        heapq.heappush(running, (now + runtime[j], seq, j, m))
        seq += 1

    def reservation(j):
        u = used.copy()
        need = np.array((cpu[j], gpu[j]))
        for t, _, i, m in sorted(running):
            u[m] = np.maximum(0.0, u[m] - (cpu[i], gpu[i]))
            if (u[m] + need <= lim[m]).all():
                return t
        raise RuntimeError("job never fits")

    while nxt < n or running:
        if nxt < n and (not running or submit[nxt] <= running[0][0]):
            now = submit[nxt]
            while nxt < n and submit[nxt] <= now:
                waiting[rank[nxt]] = True
                nxt += 1
        else:
            now, _, j, m = heapq.heappop(running)
            used[m] = np.maximum(0.0, used[m] - (cpu[j], gpu[j]))
        while True:
            h = int(waiting.argmax())
            if not waiting[h]:
                break
            j = order[h]
            ok = (used[:, 0] + cpu[j] <= lim[:, 0]) & (used[:, 1] + gpu[j] <= lim[:, 1])
            if ok.any():
                place(j, int(ok.argmax()))
                continue
            if not backfill:
                break
            fits = ((used[None, :, 0] + combos[:, None, 0] <= lim[None, :, 0])
                    & (used[None, :, 1] + combos[:, None, 1] <= lim[None, :, 1]))
            any_fit = fits.any(1)
            if not any_fit.any():
                break
            w = np.flatnonzero(waiting)
            w = w[any_fit[combo[w]]]
            if not len(w):
                break
            w = w[now + est[w] <= reservation(j) + 1e-9]
            if not len(w):
                break
            place(order[w[0]], int(fits[combo[w[0]]].argmax()))
            filled += 1
    return start - submit, filled


def run_policy(jobs, key, nodes, backfill=False, estimate=None):
    """Turnaround time of each job, in the order of jobs, and the number of backfilled jobs."""
    a = [jobs[c].to_numpy(float) for c in ("submit_time", "runtime", "num_cpu", "gpu_demand")]
    wait, filled = simulate(*a, np.asarray(key, float), np.asarray(key if estimate is None else estimate, float),
                            NODES[nodes], backfill)
    return wait + a[1], filled


def key_of(jobs, policy):
    """Queue key of a policy, lower runs first. Any other name is a prediction column, run shortest first."""
    if policy == "fifo":
        return np.arange(len(jobs))
    if policy == "true_runtime":
        return jobs.runtime
    if policy == "fewest_gpus":
        return jobs.gpu_demand
    return jobs[policy]
