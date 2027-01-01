"""What sets the Alibaba workload apart from the Helios workloads. Exploratory, made after all other results were known.

Writes results/trace_traits.csv with properties of every workload, and results/trace_changes.csv with the alignment and
selection loss on Helios at moderate load after one property is moved towards Alibaba:

  main           nothing changed
  one_gpu        every job holds one GPU
  lighter_tail   true and predicted runtimes are capped so that the longest 1% of jobs hold the same share as on Alibaba
  both           one_gpu and lighter_tail together
  one_gpu_jobs   only the jobs that request one GPU, nothing else changed

Usage: 10_compare_traces.py [--workers 4]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN, alignment, quality, selection_loss  # noqa: E402
from src.simulation.fast_simulator import run_policy  # noqa: E402
from src.statistics import bootstrap_mean, grid  # noqa: E402
from src.study import CONFIRMATION, EXPLORATION, GPUS, HELIOS_JUNE, MODERATE, RESULTS, jobs_of, learned  # noqa: E402

CHANGES = ["main", "one_gpu", "lighter_tail", "both", "one_gpu_jobs"]
HELIOS = HELIOS_JUNE + CONFIRMATION
MONTHS = ["05", "06", "07", "08"]


def top_share(y):
    """Share of the total that the largest 1% of the values hold."""
    y = np.sort(y)[::-1]
    return y[:max(1, round(len(y) * .01))].sum() / y.sum()


def traits(workload):
    s = jobs_of(workload)
    y, g = s.runtime.to_numpy(float), s.gpu_demand.to_numpy(float)
    log = np.log1p(s.runtime)
    within = log - log.groupby(s.user).transform("mean")
    rho = [quality(s, p)["Spearman"] for p in learned(s)]
    return dict(workload=workload, jobs=len(s), users=s.user.nunique(), median_runtime_s=np.median(y),
                runtime_in_top_1pct=100 * top_share(y), gpu_time_in_top_1pct=100 * top_share(y * g),
                jobs_below_one_gpu=100 * (g < 1).mean(), jobs_above_one_gpu=100 * (g > 1).mean(), mean_gpus=g.mean(),
                explained_by_user=100 * (1 - within.var() / log.var()), best_spearman=max(rho), median_spearman=np.median(rho))


def changed(s, change, target):
    if change == "one_gpu_jobs":
        s = s[s.gpu_demand == 1].reset_index(drop=True)
    if change in ("lighter_tail", "both"):
        y = s.runtime.to_numpy(float)
        low, high = np.median(y), y.max()
        for _ in range(60):
            cap = (low + high) / 2
            low, high = (cap, high) if top_share(np.minimum(y, cap)) < target else (low, cap)
        s = s.assign(**{c: np.minimum(s[c], high) for c in ["runtime", *learned(s)]})
    if change in ("one_gpu", "both"):
        s = s.assign(gpu_demand=1.0)
    return s


def work(task):
    workload, change, target = task
    s = changed(jobs_of(workload), change, target)
    t = s.submit_time.to_numpy(float) - s.submit_time.min()
    natural = (s.gpu_demand * s.runtime).sum() / (t.max() * GPUS)
    predictors = learned(s)
    q = pd.DataFrame({p: quality(s, p) for p in predictors}).T
    rows = []
    for load in MODERATE:
        x = s.assign(submit_time=t * natural / load)
        fifo = run_policy(x, np.arange(len(x)), "helios")[0].mean()
        gain = [100 * (1 - run_policy(x, x[p], "helios")[0].mean() / fifo) for p in predictors]
        rows += [dict(workload=workload, change=change, load=load, metric=m, alignment=alignment(m, q[m], gain),
                      selection_loss=selection_loss(m, q[m], gain), best=max(gain), jobs=len(x)) for m in SIGN]
    print(workload, change, flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    target = top_share(jobs_of("Alibaba").runtime.to_numpy(float))
    with Pool(a.workers) as pool:
        pd.DataFrame(pool.map(traits, EXPLORATION + CONFIRMATION, chunksize=1)).to_csv(RESULTS / "trace_traits.csv", index=False)
        tasks = sorted(((w, c, target) for w in HELIOS for c in CHANGES), key=lambda x: -len(jobs_of(x[0])))
        r = pd.DataFrame([x for rows in pool.imap(work, tasks, chunksize=1) for x in rows])
    r["change"] = pd.Categorical(r.change, CHANGES)
    r = r.sort_values(["change", "workload", "load"], kind="stable")
    r.to_csv(RESULTS / "trace_changes.csv", index=False)

    d = r.groupby(["change", "workload", "metric"], observed=True)[["alignment", "selection_loss"]].mean().reset_index()
    print(d.groupby(["change", "metric"], observed=True).alignment.mean().unstack()[list(SIGN)].round(2).to_string())
    # with one_gpu_jobs the order makes no difference on some workloads, so it has no interval
    for m in ("GPU-weighted", "Spearman"):
        main = grid(d[d.change == "main"], m, "alignment", MONTHS)
        for c in CHANGES[1:-1]:
            e = bootstrap_mean(grid(d[d.change == c], m, "alignment", MONTHS) - main)
            print(f"{m}, {c} against main: {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]")
