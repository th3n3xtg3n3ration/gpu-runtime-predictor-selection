"""Trains the 18 predictors on one Helios cluster and month and predicts its test jobs.

Reads the Helios trace from data/helios/data.zip. The columns are mapped onto those of the Alibaba trace, with
the virtual cluster in place of the GPU type and the number of nodes in place of the number of instances. Jobs with more
than 8 GPUs do not fit on one node. They count in the load features and are removed afterwards.

Usage: 03_train_helios.py Venus 6     writes predictions/Venus-06.parquet
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import src.feature_engineering as fe  # noqa: E402
from src.study import CLUSTERS, PREDICTIONS, ROOT  # noqa: E402
from src.training import add_history, train_all  # noqa: E402

MAX_GPUS = 8

ap = argparse.ArgumentParser()
ap.add_argument("cluster", choices=CLUSTERS)
ap.add_argument("month", type=int, choices=[5, 6, 7, 8])
a = ap.parse_args()

with zipfile.ZipFile(ROOT / "data" / "helios" / "data.zip") as z, z.open(f"data/{a.cluster}/cluster_log.csv") as f:
    raw = pd.read_csv(f, parse_dates=["submit_time"])
raw = raw[(raw.submit_time >= pd.Timestamp(2020, a.month, 1)) & (raw.submit_time < pd.Timestamp(2020, a.month + 1, 1))]
raw = raw.rename(columns={"gpu_num": "num_gpu", "cpu_num": "num_cpu", "node_num": "num_inst", "vc": "gpu_type"})
raw = raw[["job_id", "submit_time", "duration", "num_gpu", "num_cpu", "num_inst", "user", "gpu_type"]]

load_features = fe.add_cluster_utilization_features


def load_features_then_drop_large_jobs(jobs, **kw):
    jobs = load_features(jobs, **kw)
    return jobs[jobs.gpu_demand <= MAX_GPUS].reset_index(drop=True)


fe.load_sample = lambda which="main", paths_cfg=None: raw
fe.add_cluster_utilization_features = load_features_then_drop_large_jobs

train, test = train_all()
name = f"{a.cluster}-{a.month:02d}"
add_history(train, test).to_parquet(PREDICTIONS / f"{name}.parquet", index=False)
print(f"{name}: {len(train):,} training jobs, {len(test):,} test jobs")
