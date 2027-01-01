"""Bootstrap over the confirmation workloads."""
import numpy as np

from src.study import CLUSTERS, CONFIRMATION_MONTHS


def grid(table, metric, column, months=CONFIRMATION_MONTHS):
    """Values of one metric as an array of clusters by months."""
    t = table[table.metric == metric].set_index("workload")[column]
    return np.array([[t[f"{c}-{m}"] for m in months] for c in CLUSTERS])


def bootstrap_mean(values, resamples=10000, seed=0):
    """Mean and 95% interval of a clusters by months array, resampling clusters and then months within each."""
    rng = np.random.default_rng(seed)
    k, m = values.shape
    c = rng.integers(0, k, (resamples, k))
    j = rng.integers(0, m, (resamples, k, m))
    means = values[c[:, :, None], j].mean(axis=(1, 2))
    return values.mean(), *np.percentile(means, [2.5, 97.5])
