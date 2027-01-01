"""
src.models

Runtime Prediction Model Package

Deep learning architectures (see :mod:`src.models.dl_runtime_predictor`):

RuntimePredictorCNN
    1D-Convolutional network for tabular feature extraction.
RuntimePredictorLSTM
    LSTM recurrent network.
RuntimePredictorCNNLSTM
    Hybrid CNN + LSTM architecture.

Evaluation utility (see :mod:`src.models.evaluation`):

evaluate_regression
    Compute MAE, RMSE, R², MAPE, and MdAE for any prediction array.

Tree-based models (RandomForest, XGBoost, LightGBM) are trained directly
through scikit-learn, XGBoost and LightGBM in :mod:`src.tuning`.
"""

from .evaluation import evaluate_regression

# Deep learning models require PyTorch — import conditionally so the package
# remains usable in CPU-only / non-DL environments.
try:
    from .dl_runtime_predictor import (
        RuntimePredictorCNN,
        RuntimePredictorLSTM,
        RuntimePredictorCNNLSTM,
    )
    _DL_AVAILABLE = True
except ModuleNotFoundError:
    # torch not installed — DL classes unavailable but rest of package works.
    _DL_AVAILABLE = False

__all__ = [
    # Evaluation utility (always available)
    "evaluate_regression",
    # Deep learning models (available when torch is installed)
    "RuntimePredictorCNN",
    "RuntimePredictorLSTM",
    "RuntimePredictorCNNLSTM",
]
