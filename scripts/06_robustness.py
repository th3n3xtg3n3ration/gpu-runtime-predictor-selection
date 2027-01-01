"""Robustness checks at moderate load. Each variant changes one thing in the main setting.

  main           the main setting
  backfill       EASY backfilling. FIFO uses true runtimes, shortest job first its own predictions
  64_gpus        64 GPUs instead of 256 (Helios only)
  shuffled_ties  jobs that arrive in the same second in random order, mean over five seeds
  no_top_user    without any user who submitted more than half of the test jobs
  gpu_time       queue ordered by predicted runtime times requested GPUs

Alibaba-no-load-features holds predictions of models trained without the load features and the submission time.
Writes results/robustness.csv and results/robustness_gains.csv.

Usage: 06_robustness.py [--workers 4]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN, alignment, gpu_weighted_score, quality, selection_loss  # noqa: E402
from src.simulation.fast_simulator import run_policy  # noqa: E402
from src.study import (CONFIRMATION, EXPLORATION, GPUS, MODERATE, NO_TOP_USER, RESULTS,  # noqa: E402
                       jobs_of, learned, nodes_of)

VARIANTS = ["main", "backfill", "64_gpus", "shuffled_ties", "no_top_user", "gpu_time"]
SEEDS = range(1, 6)


def gains(s, predictors, variant, nodes, seed):
    backfill = variant == "backfill"
    if variant == "64_gpus":  # same offered load on a quarter of the GPUs
        s, nodes = s.assign(submit_time=s.submit_time * GPUS / 64), "helios-64"
    if seed is not None:
        r = np.random.default_rng(seed).random(len(s))
        s = s.iloc[np.lexsort((r, s.submit_time))].reset_index(drop=True)
    weight = s.gpu_demand.to_numpy(float) if variant == "gpu_time" else 1.0
    fifo = run_policy(s, np.arange(len(s)), nodes, backfill, s.runtime)[0].mean()
    jct = {"true_runtime": run_policy(s, s.runtime * weight, nodes, backfill, s.runtime)[0].mean()}
    for p in predictors:
        jct[p] = run_policy(s, s[p] * weight, nodes, backfill, s[p])[0].mean()
    return [dict(policy=p, jct_reduction=100 * (1 - v / fifo)) for p, v in jct.items()]


def work(task):
    workload, variant = task
    name = workload + (NO_TOP_USER if variant == "no_top_user" else "")
    s = jobs_of(name)
    predictors = learned(s)
    q = pd.DataFrame({p: quality(s, p) for p in predictors}).T
    if variant == "gpu_time":  # the score judges the order that is actually used
        g = s.gpu_demand.to_numpy(float)
        q["GPU-weighted"] = [gpu_weighted_score(s[p].to_numpy(float) * g, s.runtime.to_numpy(float), g) for p in predictors]
    rows, cells = [], []
    for load in MODERATE:
        for seed in SEEDS if variant == "shuffled_ties" else [None]:
            r = gains(jobs_of(name, load), predictors, variant, nodes_of(workload), seed)
            rows += [dict(workload=workload, variant=variant, load=load, seed=seed, **x) for x in r]
            cells.append([x["jct_reduction"] for x in r[1:]])
    return rows, [dict(workload=workload, variant=variant, metric=m,
                       alignment=np.mean([alignment(m, q[m], c) for c in cells]),
                       selection_loss=np.mean([selection_loss(m, q[m], c) for c in cells]),
                       best=np.mean([max(c) for c in cells])) for m in SIGN]


def applies(workload, variant):
    if workload == "Alibaba-no-load-features":
        return variant == "main"
    if variant == "64_gpus":
        return workload != "Alibaba"
    if variant == "no_top_user":
        return len(jobs_of(workload + NO_TOP_USER)) < len(jobs_of(workload))
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tasks = [(w, v) for v in VARIANTS for w in EXPLORATION + ["Alibaba-no-load-features"] + CONFIRMATION if applies(w, v)]
    print(len(tasks), "workload and variant pairs", flush=True)
    done = []
    with Pool(a.workers) as pool:
        for r in pool.imap(work, tasks, chunksize=1):
            done.append(r)
            print(f"{len(done)}/{len(tasks)}", flush=True)
    pd.DataFrame([x for g, _ in done for x in g]).to_csv(RESULTS / "robustness_gains.csv", index=False)
    pd.DataFrame([x for _, m in done for x in m]).to_csv(RESULTS / "robustness.csv", index=False)
