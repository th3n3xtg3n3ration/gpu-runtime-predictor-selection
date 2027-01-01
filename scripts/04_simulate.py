"""Simulates every policy on every workload at fixed offered GPU loads and writes results/simulations.csv.

Usage: 04_simulate.py [--workers 4]
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.simulation.fast_simulator import key_of, run_policy  # noqa: E402
from src.study import (CONFIRMATION, CONFIRMATION_LOADS, EXPLORATION, HISTORY, LOADS, NO_TOP_USER,  # noqa: E402
                       REFERENCES, RESULTS, jobs_of, learned, nodes_of)


def work(task):
    workload, load, policy = task
    s = jobs_of(workload, load)
    jct, _ = run_policy(s, key_of(s, policy), nodes_of(workload))
    return dict(workload=workload, load=load, policy=policy, jobs=len(s), mean_jct=pd.Series(jct).mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tasks = [(w, load, p)
             for names, loads in ((EXPLORATION + ["Earth-06" + NO_TOP_USER], LOADS), (CONFIRMATION, CONFIRMATION_LOADS))
             for w in names for load in loads for p in REFERENCES + learned(jobs_of(w)) + HISTORY]
    print(len(tasks), "simulations", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap(work, tasks):
            rows.append(r)
            if len(rows) % 100 == 0:
                print(len(rows), "done", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "simulations.csv", index=False)
