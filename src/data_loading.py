"""
data_loading.py

Data Loading Utilities

This module provides high-level functions for loading the Alibaba PAI 100K job
sample, using the paths in ``configs/paths.yaml``.

Key Components
--------------
PathsConfig
    Dataclass for managing file and directory paths.
load_main_sample
    Loads the primary 100K job dataset.
load_baseline_estimate
    Loads optional baseline estimates for comparison.
load_sample
    Generic dispatcher controlled by a simple flag.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml


__all__ = [
    "PathsConfig",
    "load_main_sample",
    "load_baseline_estimate",
    "load_sample",
]

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATHS_CONFIG = PROJECT_ROOT / "configs" / "paths.yaml"


# ---------------------------------------------------------------------
# Paths configuration
# ---------------------------------------------------------------------


@dataclass
class PathsConfig:
    """
    Centralized holder for all data-related filesystem paths.

    Parameters
    ----------
    raw_data_dir : Path
        Directory containing raw CSV files.
    main_sample_file : str
        Filename of the primary 100K job sample CSV.
    """

    raw_data_dir: Path
    main_sample_file: str

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_PATHS_CONFIG) -> "PathsConfig":
        """
        Load ``paths.yaml`` and construct a :class:`PathsConfig` object.

        Parameters
        ----------
        path : Path or str, optional
            Location of the YAML config file. Defaults to
            ``configs/paths.yaml`` relative to the project root.

        Returns
        -------
        PathsConfig

        Raises
        ------
        FileNotFoundError
            If the YAML file does not exist.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"paths.yaml not found at: {path}")

        with path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        data_cfg: Dict = cfg.get("data", {})

        raw_dir = PROJECT_ROOT / data_cfg.get("raw_data_dir", "data/alibaba_cluster_trace/")

        main_sample_file = data_cfg.get("main_sample_file", "pai_job_no_estimate_100K.csv")

        return cls(
            raw_data_dir=raw_dir,
            main_sample_file=main_sample_file,
        )


# ---------------------------------------------------------------------
# Core CSV loader
# ---------------------------------------------------------------------


def _load_csv(path: Path) -> pd.DataFrame:
    """
    Load a CSV file with a clear error message on failure.

    Parameters
    ----------
    path : Path
        Full path to the CSV file.

    Returns
    -------
    pd.DataFrame

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist at the given path.
    """
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found at: {path}")
    return pd.read_csv(path)


# ---------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------


def load_main_sample(paths_cfg: Optional[PathsConfig] = None) -> pd.DataFrame:
    """
    Load the 100K job sample.

    Parameters
    ----------
    paths_cfg : PathsConfig, optional
        Configuration object containing data paths. If ``None``, loads
        from the default YAML at ``configs/paths.yaml``.

    Returns
    -------
    pd.DataFrame
        Job-level table containing the 100K job sample with true durations.
    """
    if paths_cfg is None:
        paths_cfg = PathsConfig.from_yaml()

    csv_path = paths_cfg.raw_data_dir / paths_cfg.main_sample_file
    logger.info("[data_loading] Loading MAIN sample from: %s", csv_path)
    return _load_csv(csv_path)


def load_sample(which: str = "main", paths_cfg: Optional[PathsConfig] = None) -> pd.DataFrame:
    """Load a data set by name. ``"main"`` is the 100K job sample."""
    if which == "main":
        return load_main_sample(paths_cfg)
    raise ValueError(f"Unknown sample type: {which!r}")
