"""
evaluation.py

Centralized Regression Evaluation Metrics

This module provides the standard evaluation function used across all runtime
prediction experiments. All metrics are computed in a single pass for consistency.

Key Components
--------------
evaluate_regression
    Returns a dictionary of MAE, RMSE, R², MAPE, and MdAE.
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)


__all__ = ["evaluate_regression"]

# Fewest distinct predicted values, as a share of the sample, that still lets
# a scheduler order jobs by predicted runtime. Invisible in MAE/RMSE/R2, but
# below this a model has collapsed to a near-constant output.
_MIN_DISTINCT_FRACTION = 1e-3


def evaluate_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """
    Compute standard regression metrics for model evaluation.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground-truth (correct) target runtime values.
    y_pred : array-like of shape (n_samples,)
        Model-predicted runtime values.

    Returns
    -------
    dict
        Dictionary with the following keys:

        - ``mae``   : Mean Absolute Error (seconds).
        - ``rmse``  : Root Mean Squared Error (seconds).
        - ``r2``    : Coefficient of Determination R².
        - ``mape``  : Mean Absolute Percentage Error (fraction, not %).
          Only computed over samples where ``y_true > 0`` to avoid
          division by zero.
        - ``mdae``  : Median Absolute Error (seconds).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mdae = float(median_absolute_error(y_true, y_pred))

    # MAPE: guard against zero-runtime jobs (would produce inf / nan)
    nonzero_mask = y_true > 0
    if nonzero_mask.any():
        mape = float(
            np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask]))
        )
    else:
        mape = float("nan")

    # Spread of the predictions themselves, not of the error: MAE/R2 only
    # compare predictions to the truth, so a collapsed model still lands an
    # ordinary score.
    n = len(y_pred)
    n_distinct = int(np.unique(np.round(y_pred, 6)).size) if n else 0
    pred_std = float(np.std(y_pred)) if n else float("nan")
    pred_unique_frac = float(n_distinct / n) if n else float("nan")

    if n > 1 and pred_unique_frac < _MIN_DISTINCT_FRACTION:
        warnings.warn(
            f"Predictions collapsed to {n_distinct} distinct value(s) across "
            f"{n} samples (pred_std={pred_std:.4g}). This is invisible in "
            "MAE/RMSE/R2/MAPE, but a scheduler ranking jobs by this column "
            "will impose almost no real ordering.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "mape": mape,
        "mdae": mdae,
        "pred_std": pred_std,
        "pred_unique_frac": pred_unique_frac,
        "n_predictions": n,
    }
