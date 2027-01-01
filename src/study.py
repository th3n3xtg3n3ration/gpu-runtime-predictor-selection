"""Workloads, predictors and policies of the study, shared by all scripts."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "predictions"
RESULTS = ROOT / "results"

GPUS = 256
CLUSTERS = ["Venus", "Uranus", "Saturn", "Earth"]
CONFIRMATION_MONTHS = ["05", "07", "08"]
HELIOS_JUNE = [f"{c}-06" for c in CLUSTERS]
EXPLORATION = ["Alibaba"] + HELIOS_JUNE
CONFIRMATION = [f"{c}-{m}" for c in CLUSTERS for m in CONFIRMATION_MONTHS]
NO_TOP_USER = "-no-top-user"  # suffix, drops every user with more than half of the test jobs

LOADS = [8.0, 4.0, 2.0, 1.5, 1.2, 0.9]
CONFIRMATION_LOADS = [8.0, 2.0, 1.5, 1.2]
MODERATE = (1.2, 1.5, 2.0)
BACKLOG = (4.0, 8.0)

# num: numeric features. cat: numeric and categorical features. seq: windows of ten consecutive jobs.
PREDICTORS = [
    "rf_num", "lgbm_num", "xgb_num", "rf_cat", "lgbm_cat", "xgb_cat",
    "cnn_num", "lstm_num", "cnn_lstm_num", "cnn_cat", "lstm_cat", "cnn_lstm_cat",
    "cnn_num_seq", "lstm_num_seq", "cnn_lstm_num_seq", "cnn_cat_seq", "lstm_cat_seq", "cnn_lstm_cat_seq",
]
HISTORY = ["user_mean", "user_last2"]  # predictions from the user's past jobs, no model
REFERENCES = ["fifo", "true_runtime", "fewest_gpus"]


def jobs_of(workload, load=1.0):
    """Test jobs with their predictions, in arrival order, with arrivals rescaled to the offered GPU load."""
    base = workload.removesuffix(NO_TOP_USER)
    s = pd.read_parquet(PREDICTIONS / f"{base}.parquet").sort_values("arrival_time", kind="stable")
    if workload.endswith(NO_TOP_USER):
        share = s.user.value_counts(normalize=True)
        s = s[~s.user.isin(share[share > 0.5].index)]
    s = s.reset_index(drop=True)
    t = (s.arrival_time - s.arrival_time.min()).dt.total_seconds()
    natural = (s.gpu_demand * s.runtime).sum() / (t.max() * GPUS)
    return s.assign(submit_time=t * natural / load)


def learned(s):
    """Learned predictors that are not constant. A constant prediction cannot order a queue."""
    return [p for p in PREDICTORS if s[p].nunique() > 1]


def nodes_of(workload):
    return "alibaba" if workload.startswith("Alibaba") else "helios"


def read_csv(name):
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def jct_reduction(workload, load, policies):
    """Reduction of the mean job completion time against FIFO in percent, from results/simulations.csv."""
    if not hasattr(jct_reduction, "table"):
        jct_reduction.table = read_csv("simulations.csv").set_index(["workload", "load", "policy"]).mean_jct.sort_index()
    t = jct_reduction.table[workload, load]
    return {p: 100 * (1 - t[p] / t["fifo"]) for p in policies}
