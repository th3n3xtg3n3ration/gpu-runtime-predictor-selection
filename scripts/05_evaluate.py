"""Evaluates the nine metrics on every workload, from predictions/ and results/simulations.csv.

Writes workloads.csv, metrics.csv, jct_reduction.csv, alignment_by_load.csv, exploration.csv, confirmation_moderate.csv,
confirmation_backlog.csv and selection.csv, and prints the tests of the hypotheses H1 and H2 (docs/PROTOCOL.md).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.scores import SIGN, alignment, quality, selection_loss  # noqa: E402
from src.statistics import bootstrap_mean, grid  # noqa: E402
from src.study import (BACKLOG, CONFIRMATION, EXPLORATION, GPUS, HELIOS_JUNE, HISTORY, LOADS, MODERATE,  # noqa: E402
                       NO_TOP_USER, PREDICTORS, REFERENCES, RESULTS, jct_reduction, jobs_of, learned)


def describe(workload):
    s = jobs_of(workload)
    y = s.runtime.astype(float)
    span = (s.arrival_time - s.arrival_time.min()).dt.total_seconds().max()
    longest = y.sort_values(ascending=False).iloc[:max(1, round(len(s) * .01))]
    return dict(workload=workload, jobs=len(s), span_h=span / 3600, median_runtime_s=y.median(),
                p99_runtime_s=y.quantile(.99), runtime_in_top_1pct=100 * longest.sum() / y.sum(),
                jobs_of_top_user=100 * s.user.value_counts(normalize=True).iloc[0],
                jobs_above_one_gpu=100 * (s.gpu_demand > 1).mean(),
                natural_load=(s.gpu_demand * y).sum() / (span * GPUS), predictors=len(learned(s)))


def evaluate(workload, loads):
    """Alignment and selection loss of every metric at every load."""
    q = Q[workload]
    rows = []
    for load in loads:
        gain = list(jct_reduction(workload, load, q.index).values())
        rows += [dict(workload=workload, load=load, metric=m, alignment=alignment(m, q[m], gain),
                      selection_loss=selection_loss(m, q[m], gain)) for m in SIGN]
    return pd.DataFrame(rows)


def mean_over_loads(workloads, loads):
    d = pd.concat([evaluate(w, loads) for w in workloads])
    return d.groupby(["workload", "metric"], sort=False)[["alignment", "selection_loss"]].mean().reset_index()


def save(d, name):
    d.to_csv(RESULTS / name, index=False)


explored = EXPLORATION + ["Earth-06" + NO_TOP_USER]
save(pd.DataFrame([describe(w) for w in EXPLORATION + sorted(CONFIRMATION, key=lambda w: w[-2:])]), "workloads.csv")

jobs = {w: jobs_of(w) for w in explored + CONFIRMATION}
Q = {w: pd.DataFrame({p: quality(s, p) for p in learned(s)}).T for w, s in jobs.items()}
save(pd.concat([q.rename_axis("predictor").reset_index().assign(workload=w) for w, q in Q.items()])
     [["workload", "predictor", *SIGN]], "metrics.csv")

# ---- exploration ----
save(pd.concat([evaluate(w, LOADS) for w in explored]), "alignment_by_load.csv")
save(pd.concat([mean_over_loads(explored, loads).assign(setting=name)
                for name, loads in (("moderate", MODERATE), ("backlog", BACKLOG))]), "exploration.csv")

# ---- confirmation ----
for name, loads in (("moderate", MODERATE), ("backlog", (8.0,))):
    d = mean_over_loads(CONFIRMATION, loads)
    save(d, f"confirmation_{name}.csv")
    print(f"\n{name}: mean over {len(CONFIRMATION)} confirmation workloads [95% bootstrap interval]")
    for m in SIGN:
        a, l = (bootstrap_mean(grid(d, m, k)) for k in ("alignment", "selection_loss"))
        print(f"{m:13s} alignment {a[0]:5.2f} [{a[1]:5.2f}, {a[2]:5.2f}]   loss {l[0]:5.1f} [{l[1]:5.1f}, {l[2]:5.1f}]")
    for m in ("MAE", "RMSE", "Spearman"):
        h1 = bootstrap_mean(grid(d, "GPU-weighted", "alignment") - grid(d, m, "alignment"))
        h2 = bootstrap_mean(grid(d, m, "selection_loss") - grid(d, "GPU-weighted", "selection_loss"))
        print(f"GPU-weighted against {m:8s}  H1 {h1[0]:+.2f} [{h1[1]:+.2f}, {h1[2]:+.2f}]"
              f"   H2 {h2[0]:+.1f} [{h2[1]:+.1f}, {h2[2]:+.1f}] points")

# ---- what an operator gets with each way of choosing, moderate load ----
rows, gains = [], []
for w in explored + CONFIRMATION:
    q, policies = Q[w], REFERENCES[1:] + list(PREDICTORS) + HISTORY
    policies = [p for p in policies if p not in PREDICTORS or p in q.index]
    by_load = pd.DataFrame({load: jct_reduction(w, load, policies) for load in MODERATE})
    g = by_load.mean(axis=1)
    gains += [dict(workload=w, policy=p, jct_reduction=v) for p, v in g.items()]
    if w in CONFIRMATION:
        known = g[q.index]
        rows.append(dict(workload=w, best=known.max(), average=known.mean(), **g[REFERENCES[1:] + HISTORY],
                         **{f"by_{m}": known.iloc[int(np.argmax(SIGN[m] * q[m].to_numpy(float)))] for m in SIGN}))
save(pd.DataFrame(gains), "jct_reduction.csv")
save(pd.DataFrame(rows), "selection.csv")
