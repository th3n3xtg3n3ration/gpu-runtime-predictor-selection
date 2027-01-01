"""
Unit tests for src.tuning.

Verifies chronological validation splitting and checkpoint metadata enrichment.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.tuning import (
    _compute_provenance,
    _PROVENANCE_SRC_FILES,
    chronological_train_validation_split,
    finalize_ml_model,
    save_checkpoint,
    load_checkpoint,
)


class TestTuning(unittest.TestCase):
    def test_chronological_train_validation_split_preserves_order(self):
        """Validation split should use the trailing rows without shuffling."""
        X = pd.DataFrame({"value": [0, 1, 2, 3, 4]})
        y = np.array([10, 11, 12, 13, 14])

        X_train, X_val, y_train, y_val = chronological_train_validation_split(
            X, y, validation_size=0.4
        )

        self.assertEqual(X_train["value"].tolist(), [0, 1, 2])
        self.assertEqual(X_val["value"].tolist(), [3, 4])
        self.assertEqual(y_train.tolist(), [10, 11, 12])
        self.assertEqual(y_val.tolist(), [13, 14])

    def test_save_checkpoint_enriches_required_metadata(self):
        """Checkpoint saves should include required experiment metadata fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir)

            with patch("src.tuning._CHECKPOINT_DIR", checkpoint_dir):
                checkpoint_path = save_checkpoint(
                    "exp_b_xgb_oh",
                    {
                        "metrics": {
                            "mae": np.float64(1.5),
                            "rmse": np.float64(2.5),
                            "r2": np.float64(0.5),
                            "mape": np.float64(0.1),
                            "mdae": np.float64(1.0),
                        },
                        "best_params": {"max_depth": np.int64(4)},
                        "train_size": 6,
                        "test_size": 2,
                    },
                )

            payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["experiment"], "exp_b")
            self.assertEqual(payload["model"], "xgb_oh")
            self.assertEqual(payload["feature_mode"], "with_categorical_onehot")
            self.assertEqual(payload["train_size"], 6)
            self.assertEqual(payload["test_size"], 2)
            self.assertEqual(payload["status"], "complete")
            self.assertIn("timestamp", payload)
            self.assertEqual(payload["best_params"]["max_depth"], 4)
            self.assertEqual(
                sorted(payload["metrics"].keys()),
                ["mae", "mape", "mdae", "r2", "rmse"],
            )

    def test_load_checkpoint_refuses_stale_provenance(self):
        """A checkpoint whose provenance no longer matches the source tree
        must be refused, not silently returned as current."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir)
            with patch("src.tuning._CHECKPOINT_DIR", checkpoint_dir), patch(
                "src.tuning._compute_provenance", return_value={"a.py": "hash1"}
            ):
                save_checkpoint("exp_a_rf", {"metrics": {"mae": 1.0}})

            with patch("src.tuning._CHECKPOINT_DIR", checkpoint_dir), patch(
                "src.tuning._compute_provenance", return_value={"a.py": "hash2"}
            ):
                self.assertIsNone(load_checkpoint("exp_a_rf"))

    def test_load_checkpoint_accepts_matching_provenance(self):
        """A checkpoint saved and loaded under the same source tree is
        returned normally."""
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir)
            with patch("src.tuning._CHECKPOINT_DIR", checkpoint_dir), patch(
                "src.tuning._compute_provenance", return_value={"a.py": "hash1"}
            ):
                save_checkpoint("exp_a_rf", {"metrics": {"mae": 1.0}})
                loaded = load_checkpoint("exp_a_rf")

            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["metrics"]["mae"], 1.0)

    def test_make_cv_is_chronological_not_shuffled(self):
        """_make_cv must keep every fold's validation window after its
        training prefix; a shuffled KFold would leak future rows into
        training."""
        from src.tuning import _make_cv

        cv = _make_cv({"cv": 3})
        X = np.arange(30).reshape(-1, 1)
        for train_idx, val_idx in cv.split(X):
            self.assertLess(
                train_idx.max(), val_idx.min(),
                "validation indices must all be later than training indices",
            )


class TestFinalizeMlModelLgbm(unittest.TestCase):
    """regression_l1 collapses LightGBM to a single tree on a skewed
    target (zero split gain); must stay on regression (L2), like RF/XGB."""

    def test_lgbm_trains_on_l2_objective_not_l1(self):
        rng = np.random.RandomState(0)
        n = 500
        X = pd.DataFrame({
            "f1": rng.randn(n),
            "f2": rng.randn(n),
            "f3": rng.randn(n),
        })
        y = np.abs(X["f1"] * 50 + rng.randn(n) * 5) + 1  # positive, right-skewed

        best_params = {
            "n_estimators": 100, "learning_rate": 0.1, "num_leaves": 15,
            "max_depth": 4, "subsample": 1.0, "colsample_bytree": 1.0,
            "min_child_samples": 5,
        }
        model, metrics = finalize_ml_model(
            "lgbm", best_params, X.iloc[:400], y[:400], X.iloc[400:], y[400:],
            random_state=0, verbose=False,
        )

        self.assertEqual(model.get_params()["objective"], "regression")


class TestComputeProvenance(unittest.TestCase):
    """The provenance tests above all patch _compute_provenance itself, so
    its real body — and the real _PROVENANCE_SRC_FILES tuple, including
    configs/models.yaml — never actually ran in any test."""

    def test_hashes_every_tracked_file(self):
        digests = _compute_provenance()

        self.assertEqual(set(digests.keys()), set(_PROVENANCE_SRC_FILES))
        self.assertIn("configs/models.yaml", digests)
        for rel_path, digest in digests.items():
            self.assertIsNotNone(digest, f"{rel_path} failed to hash — check the tracked path is correct")
            self.assertEqual(len(digest), 64, f"{rel_path}'s digest isn't a sha256 hex string")

    def test_is_deterministic_across_calls(self):
        """A pure content hash of static files must be identical between
        two calls with nothing changed — proves there's no hidden
        nondeterminism (timestamp, absolute path, etc.) baked in."""
        self.assertEqual(_compute_provenance(), _compute_provenance())


if __name__ == "__main__":
    unittest.main()
