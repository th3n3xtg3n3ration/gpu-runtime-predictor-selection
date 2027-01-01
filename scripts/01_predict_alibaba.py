"""Predicts the runtimes of the Alibaba test jobs with the trained models in models/.

Writes predictions/Alibaba.parquet.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # PyTorch and XGBoost each bring their own OpenMP on macOS
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.study import PREDICTIONS, PREDICTORS, ROOT  # noqa: E402
from src.training import add_history, features, job_table  # noqa: E402

MODELS = ROOT / "models"
WINDOW = 10
torch.set_num_threads(1)


def windows(x_train, x_test, length):
    """One window of consecutive jobs per test job. The first windows reach back into the training jobs."""
    x = np.vstack([x_train[len(x_train) - (length - 1):], x_test]) if length > 1 else x_test
    return torch.tensor(np.stack([x[i:i + length] for i in range(len(x_test))]), dtype=torch.float32)


out = {}
for kind, mode in (("num", "numeric_only"), ("cat", "with_categorical_onehot")):
    job_df, x_train, x_test, *_ = features(mode)
    for family in ("rf", "xgb"):
        out[f"{family}_{kind}"] = joblib.load(MODELS / f"{family}_{kind}.joblib").predict(x_test)
    scale_x, scale_y = (joblib.load(MODELS / f"scaler_{a}_{kind}.joblib") for a in "xy")
    a, b = scale_x.transform(x_train), scale_x.transform(x_test)
    for suffix, length in (("", 1), ("_seq", WINDOW)):
        w = windows(a, b, length)
        for family in ("cnn", "lstm", "cnn_lstm"):
            name = f"{family}_{kind}{suffix}"
            model = torch.load(MODELS / f"{name}.pth", map_location="cpu", weights_only=False).eval()
            with torch.no_grad():
                p = np.concatenate([model(w[i:i + 8192]).numpy().ravel() for i in range(0, len(w), 8192)])
            out[name] = np.maximum(scale_y.inverse_transform(p.reshape(-1, 1)).ravel(), 0)
    if kind == "num":
        out["lgbm_num"] = joblib.load(MODELS / "lgbm_num.joblib").predict(x_test)
        train, test = job_table(job_df, x_train.index), job_table(job_df, x_test.index)
_, _, x_test, _, _, _, categorical = features("with_categorical")
out["lgbm_cat"] = joblib.load(MODELS / "lgbm_cat.joblib").predict(x_test.astype({c: "category" for c in categorical}))

test = test.assign(**{p: out[p] for p in PREDICTORS}).sort_values("arrival_time").reset_index(drop=True)
add_history(train, test).to_parquet(PREDICTIONS / "Alibaba.parquet", index=False)
print(f"{len(test):,} jobs, {len(out)} predictors")
