"""Trains the Alibaba predictors without the load features and the submission time.

The load features use the recorded runtimes of other jobs, which a real scheduler would not know.
Writes predictions/Alibaba-no-load-features.parquet.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.study import PREDICTIONS  # noqa: E402
from src.training import add_history, train_all  # noqa: E402

train, test = train_all(drop=["cluster_load_cpu", "cluster_load_gpu", "active_job_count", "arrival_sec"])
test = test.sort_values("arrival_time").reset_index(drop=True)
add_history(train, test).to_parquet(PREDICTIONS / "Alibaba-no-load-features.parquet", index=False)
