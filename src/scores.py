"""Metrics that rank runtime predictors, including the SPT score and the GPU-weighted score.

Both scores ask how much of the possible improvement over arrival order the predicted order achieves when the jobs wait
in front of one server:

    score = (C_arrival - C_predicted) / (C_arrival - C_best)

C is the total completion time. The work of a job is its runtime for the SPT score, and its runtime times its requested
GPUs for the GPU-weighted score. The score is 1 for the best order, 0 for arrival order, and negative for a worse one.
"""
import numpy as np
from scipy.stats import kendalltau, spearmanr

# +1: higher is better. -1: lower is better.
SIGN = {"MAE": -1, "RMSE": -1, "logMAE": -1, "MAPE": -1, "Pearson": 1, "Spearman": 1, "Kendall": 1,
        "SPT": 1, "GPU-weighted": 1}


def total_completion_time(work):
    """Sum of completion times when jobs run one after another in the given order."""
    return float(np.sum(work * np.arange(len(work), 0, -1)))


def order_score(key, work):
    """Share of the possible improvement over arrival order. Arrays in arrival order, ties keep arrival order."""
    i = np.arange(len(work))
    arrival = total_completion_time(work)
    predicted = total_completion_time(work[np.lexsort((i, key))])
    best = total_completion_time(np.sort(work))
    return (arrival - predicted) / (arrival - best)


def spt_score(predicted, runtime):
    return order_score(predicted, runtime)


def gpu_weighted_score(predicted, runtime, gpus):
    return order_score(predicted, runtime * gpus)


def quality(jobs, predictor, gpus="gpu_demand"):
    """All nine metrics of one prediction column. jobs in arrival order."""
    y, p, g = (jobs[c].to_numpy(float) for c in ("runtime", predictor, gpus))
    return {"MAE": np.abs(p - y).mean(), "RMSE": np.sqrt(((p - y) ** 2).mean()),
            "logMAE": np.abs(np.log1p(np.maximum(p, 0)) - np.log1p(y)).mean(), "MAPE": (np.abs(p - y) / y).mean(),
            "Pearson": np.corrcoef(p, y)[0, 1], "Spearman": spearmanr(p, y)[0], "Kendall": kendalltau(p, y)[0],
            "SPT": spt_score(p, y), "GPU-weighted": gpu_weighted_score(p, y, g)}


def alignment(metric, values, gains):
    """Rank correlation across predictors between a metric and the JCT reduction. Higher is always better."""
    return spearmanr(SIGN[metric] * np.asarray(values, float), gains)[0]


def selection_loss(metric, values, gains):
    """JCT reduction given up by deploying the predictor that the metric ranks first."""
    gains = np.asarray(gains)
    return gains.max() - gains[int(np.argmax(SIGN[metric] * np.asarray(values, float)))]
