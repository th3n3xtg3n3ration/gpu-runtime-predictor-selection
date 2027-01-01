"""Training of the 18 predictors with the hyperparameters in configs/hyperparameters.json."""
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from src.feature_engineering import prepare_features_for_model
from src.study import PREDICTORS, ROOT
from src.tuning import finalize_dl_model, finalize_ml_model, get_default_device, prepare_dl_datasets

SEED = 42
HYPERPARAMETERS = json.loads((ROOT / "configs" / "hyperparameters.json").read_text())
LIBRARY = {"rf": "rf", "xgb": "xgb", "lgbm": "lgbm", "cnn": "CNN", "lstm": "LSTM", "cnn_lstm": "Hybrid"}


def features(mode):
    return prepare_features_for_model(dataset="main", time_unit="s", test_size=0.20, random_state=SEED,
                                      feature_mode=mode, shuffle=False)


def job_table(job_df, index):
    """The columns of predictions/*.parquet that describe the jobs."""
    s = job_df.loc[index, ["job_id", "user", "gpu_type", "arrival_time", "job_runtime", "gpu_demand", "num_cpu", "num_inst",
                           "arrival_sec"]].rename(columns={"job_runtime": "runtime"})
    return s.assign(user=s.user.astype(str), gpu_type=s.gpu_type.astype(str))


def train_all(drop=()):
    """Trains every predictor on the first 80% of the jobs. Returns the training jobs and the test jobs with predictions."""
    predictions, tables = {}, None
    for name in sorted(PREDICTORS, key=lambda p: not p.startswith(("rf", "xgb", "lgbm"))):
        family, kind = name.replace("cnn_lstm", "cnn-lstm").split("_", 1)
        family = family.replace("-", "_")
        mode = ("numeric_only" if kind.startswith("num") else
                "with_categorical" if family == "lgbm" else "with_categorical_onehot")
        job_df, x_train, x_test, y_train, y_test, _, categorical = features(mode)
        if tables is None:
            tables = job_table(job_df, x_train.index), job_table(job_df, x_test.index)
        keep = [c for c in x_train.columns if c not in drop]
        fit = _fit_trees if family in ("rf", "xgb", "lgbm") else _fit_network
        p = fit(name, family, x_train[keep], y_train, x_test[keep], y_test, categorical, 10 if kind.endswith("seq") else 1)
        predictions[name] = p
        print(f"{name}: MAE {np.abs(p - np.asarray(y_test)).mean():,.0f} s", flush=True)
    train, test = tables
    return train.reset_index(drop=True), test.assign(**{p: predictions[p] for p in PREDICTORS}).reset_index(drop=True)


def _fit_trees(name, family, x_train, y_train, x_test, y_test, categorical, _):
    native = None
    if name == "lgbm_cat":  # LightGBM reads the categories directly, the other trees read one-hot columns
        native = list(categorical)
        x_train, x_test = (x.astype({c: "category" for c in native}) for x in (x_train, x_test))
    model, _ = finalize_ml_model(LIBRARY[family], HYPERPARAMETERS[name], x_train, y_train, x_test, y_test,
                                 random_state=SEED, verbose=False, categorical_feature=native)
    return np.asarray(model.predict(x_test), float)


def _fit_network(name, family, x_train, y_train, x_test, y_test, _, window):
    device = get_default_device()
    train, validation, test, _, _, scaler, n_features = prepare_dl_datasets(
        x_train.to_numpy(float), x_test.to_numpy(float), np.asarray(y_train, float), np.asarray(y_test, float), seq_len=window)
    # A last training batch of one job makes batch normalization and the LSTM layers fail. Such a model is trained
    # without the last training job.
    if len(train) % HYPERPARAMETERS[name]["batch_size"] == 1:
        train = Subset(train, range(len(train) - 1))
        print(f"{name}: trained without the last training job", flush=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, _ = finalize_dl_model(LIBRARY[family], HYPERPARAMETERS[name], train, validation, n_features, scaler,
                                 np.asarray(y_test), test, device=device)
    return predict_network(model, test, scaler, device)


def predict_network(model, data, scaler, device="cpu"):
    """Predicted runtimes in seconds, clipped at zero."""
    model.eval()
    with torch.no_grad():
        p = [model(x.to(device)).cpu().numpy().ravel() for x, _ in DataLoader(data, batch_size=2048, shuffle=False)]
    return np.maximum(scaler.inverse_transform(np.concatenate(p).reshape(-1, 1)).ravel(), 0)


def add_history(train, test):
    """Adds the median training runtime and two predictions from the user's own past jobs (median for new users)."""
    median = float(train.runtime.median())
    jobs = pd.concat([train, test[train.columns]], ignore_index=True)
    jobs["end"] = jobs.arrival_sec + jobs.runtime
    last_two = np.full(len(test), median)
    for user, positions in test.groupby("user").indices.items():
        past = jobs[jobs.user == user].sort_values("end")
        finished = np.searchsorted(past.end.to_numpy(), test.arrival_sec.to_numpy()[positions], side="left")
        runtime = past.runtime.to_numpy()
        for i, n in zip(positions, finished):
            if n:
                last_two[i] = runtime[max(0, n - 2):n].mean()
    user_mean = test.user.map(train.groupby("user").runtime.mean()).fillna(median).astype(float)
    return test.assign(median=median, user_mean=user_mean, user_last2=last_two).drop(columns="arrival_sec")
