"""
tests/test_feature_engineering.py

Unit tests for src.feature_engineering.

Tests cover job table construction, temporal feature extraction, 
and validation of required columns.
"""
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from src.feature_engineering import (
    _restrict_categories_to_train,
    add_cluster_utilization_features,
    add_temporal_features,
    build_job_table_from_sample,
    prepare_features_for_model,
)

class TestFeatureEngineering(unittest.TestCase):
    def test_build_job_table_logic(self):
        """Test successful construction of the job table from raw trace sample."""
        # Minimal valid input
        data = {
            "job_id": [1, 2],
            "submit_time": [1000, 2000],
            "duration": [10.0, 20.0],
            "num_gpu": [1, 2],
            "user": ["alice", "bob"],
            "gpu_type": ["T4", "V100"]
        }
        df = pd.DataFrame(data)
        
        result = build_job_table_from_sample(df, time_unit="s")
        
        self.assertEqual(len(result), 2)
        self.assertIn("job_runtime", result.columns)
        self.assertIn("gpu_demand", result.columns)
        self.assertEqual(result["job_runtime"].iloc[0], 10.0)
        self.assertEqual(result["gpu_demand"].iloc[1], 2)

    def test_build_job_table_missing_cols(self):
        """Test that missing required columns raise a ValueError."""
        data = {"job_id": [1]}
        df = pd.DataFrame(data)
        with self.assertRaisesRegex(ValueError, "Required column"):
            build_job_table_from_sample(df)

    def test_add_temporal_features(self):
        """Test extraction of hour and day features from arrival timestamps."""
        df = pd.DataFrame({
            "arrival_time": [pd.to_datetime("2024-01-01 10:00:00")]
        })
        result = add_temporal_features(df)
        self.assertEqual(result["hour_of_day"].iloc[0], 10)
        self.assertIn("day_of_week", result.columns)

    def test_build_job_table_excludes_cpu_only_by_default(self):
        """CPU-only jobs (num_gpu == 0) are dropped unless requested."""
        data = {
            "job_id": [1, 2],
            "submit_time": [1000, 2000],
            "duration": [10.0, 20.0],
            "num_gpu": [0, 1],
            "user": ["alice", "bob"],
            "gpu_type": ["T4", "V100"],
        }
        df = pd.DataFrame(data)
        result = build_job_table_from_sample(df, time_unit="s")
        self.assertEqual(result["job_id"].tolist(), [2])

    def test_build_job_table_include_cpu_only_keeps_zero_gpu_jobs(self):
        """include_cpu_only=True keeps num_gpu == 0 rows so the sweep-line
        sees their CPU demand as background load for other jobs."""
        data = {
            "job_id": [1, 2],
            "submit_time": [1000, 2000],
            "duration": [10.0, 20.0],
            "num_gpu": [0, 1],
            "user": ["alice", "bob"],
            "gpu_type": ["T4", "V100"],
        }
        df = pd.DataFrame(data)
        result = build_job_table_from_sample(df, time_unit="s", include_cpu_only=True)
        self.assertEqual(sorted(result["job_id"].tolist()), [1, 2])


class TestRestrictCategoriesToTrain(unittest.TestCase):
    def test_test_only_category_becomes_nan(self):
        """A category value seen only in the test split must not leak a
        category the model never trained on — it becomes NaN instead."""
        X_train = pd.DataFrame({"gpu_type": pd.Series(["T4", "V100", "T4"], dtype="category")})
        X_test = pd.DataFrame({"gpu_type": pd.Series(["T4", "A100"], dtype="category")})

        _restrict_categories_to_train(X_train, X_test, ["gpu_type"])

        self.assertEqual(sorted(X_train["gpu_type"].cat.categories), ["T4", "V100"])
        self.assertEqual(X_test["gpu_type"].tolist()[0], "T4")
        self.assertTrue(pd.isna(X_test["gpu_type"].iloc[1]))

    def test_train_unused_category_is_dropped(self):
        """A category present in the dtype but never observed in train
        should be removed, not just left empty."""
        X_train = pd.DataFrame({
            "gpu_type": pd.Categorical(["T4", "T4"], categories=["T4", "V100"]),
        })
        X_test = pd.DataFrame({"gpu_type": pd.Series(["T4"], dtype="category")})

        _restrict_categories_to_train(X_train, X_test, ["gpu_type"])

        self.assertEqual(list(X_train["gpu_type"].cat.categories), ["T4"])
        self.assertEqual(list(X_test["gpu_type"].cat.categories), ["T4"])


class TestClusterUtilizationFeatures(unittest.TestCase):
    def test_simultaneous_arrivals_do_not_see_each_others_demand(self):
        """Two jobs arriving at the exact same instant must not leak each
        other's demand into cluster_load_* — merge_asof with
        allow_exact_matches=False gives each the state strictly before its
        own arrival, which for a shared first instant is nothing."""
        job = pd.DataFrame({
            "arrival_sec": [0.0, 0.0],
            "job_runtime": [100.0, 100.0],
            "gpu_demand": [1.0, 2.0],
            "num_cpu": [4.0, 8.0],
        })
        result = add_cluster_utilization_features(job)

        self.assertEqual(result["cluster_load_gpu"].tolist(), [0.0, 0.0])
        self.assertEqual(result["cluster_load_cpu"].tolist(), [0.0, 0.0])

    def test_later_job_sees_full_load_of_earlier_simultaneous_jobs(self):
        """A job arriving strictly after two simultaneous jobs must see
        both of their combined demand as background load."""
        job = pd.DataFrame({
            "arrival_sec": [0.0, 0.0, 5.0],
            "job_runtime": [100.0, 100.0, 100.0],
            "gpu_demand": [1.0, 2.0, 1.0],
            "num_cpu": [4.0, 8.0, 4.0],
        })
        result = add_cluster_utilization_features(job).sort_values("arrival_sec")

        self.assertEqual(result["cluster_load_gpu"].iloc[2], 3.0)
        self.assertEqual(result["cluster_load_cpu"].iloc[2], 12.0)
        self.assertEqual(result["active_job_count"].iloc[2], 2)

    def test_job_finishing_exactly_when_a_peer_arrives_is_not_still_active(self):
        """A job that completes at the exact instant another arrives has
        already freed its resources — it must not count as background load
        for the arriving job. Starts and ends need separate exact-match
        rules: excluding a job's own arrival must not also exclude a peer's
        same-instant completion."""
        job = pd.DataFrame({
            "arrival_sec": [0.0, 100.0],
            "job_runtime": [100.0, 50.0],  # first job ends at exactly 100.0
            "gpu_demand": [4.0, 1.0],
            "num_cpu": [8.0, 2.0],
        })
        result = add_cluster_utilization_features(job).sort_values("arrival_sec")

        self.assertEqual(result["cluster_load_cpu"].iloc[1], 0.0)
        self.assertEqual(result["cluster_load_gpu"].iloc[1], 0.0)
        self.assertEqual(result["active_job_count"].iloc[1], 0)


class TestPrepareFeaturesForModel(unittest.TestCase):
    """build_job_table_from_sample(include_cpu_only=True) and the
    gpu_demand > 0 post-filter are each unit-tested individually, but
    prepare_features_for_model composes them — nothing tested that the
    composition itself keeps the ordering (sweep-line sees CPU-only jobs,
    filter runs after) that make the fix actually work end to end."""

    def test_cpu_only_jobs_contribute_load_but_are_excluded_from_output(self):
        raw_df = pd.DataFrame({
            "job_id": ["C1", "G1", "G2"],
            "submit_time": [0, 500, 1500],
            "duration": [1000.0, 100.0, 100.0],
            "num_gpu": [0, 1, 1],
            "user": ["u1", "u2", "u3"],
            "gpu_type": ["none", "T4", "T4"],
            "num_cpu": [8, 2, 2],
        })

        with patch("src.feature_engineering.load_sample", return_value=raw_df):
            job_df, X_train, X_test, y_train, y_test, numeric_cols, categorical_cols = (
                prepare_features_for_model(
                    dataset="main", time_unit="s", test_size=0.34,
                    random_state=0, feature_mode="numeric_only",
                )
            )

        # C1 (CPU-only) must not appear in the final table.
        self.assertEqual(sorted(job_df["job_id"].tolist()), ["G1", "G2"])

        # G1 arrives at t=500, while C1 (0->1000) is still running — it
        # must see C1's 8 cpu as background load, proving C1 was present
        # for the sweep-line before being filtered out.
        g1 = job_df.set_index("job_id").loc["G1"]
        self.assertEqual(g1["cluster_load_cpu"], 8.0)

        # G2 arrives at t=1500, after C1 (ends at 1000) has finished.
        g2 = job_df.set_index("job_id").loc["G2"]
        self.assertEqual(g2["cluster_load_cpu"], 0.0)


if __name__ == "__main__":
    unittest.main()
