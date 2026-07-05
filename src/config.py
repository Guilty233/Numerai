"""Configuration module for the Numerai training pipeline.

This module contains global constants, file paths, and default model parameters.
"""

import os
from pathlib import Path
from typing import Any, Dict

# Base and Data directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)

def _get_data_path(filename: str) -> Path:
    """Helper to locate a data file, checking 'data/' first, then falling back to base directory."""
    data_path = DATA_DIR / filename
    root_path = BASE_DIR / filename
    if not data_path.exists() and root_path.exists():
        return root_path
    return data_path

# File Paths
FEATURES_JSON_PATH: Path = _get_data_path("features.json")
TRAIN_PARQUET_PATH: Path = _get_data_path("train.parquet")
VAL_PARQUET_PATH: Path = _get_data_path("validation.parquet")
LIVE_PARQUET_PATH: Path = _get_data_path("live.parquet")
SUBMISSION_CSV_PATH: Path = BASE_DIR / "submission.csv"
MODEL_PICKLE_PATH: Path = BASE_DIR / "hello_numerai.pkl"

# Global Constants
VERSION: str = "v5.2"
TARGET_COL: str = "target"
ERA_COL: str = "era"

# Default XGBoost Hyperparameters
DEFAULT_MODEL_PARAMS: Dict[str, Any] = {
    "n_estimators": 50,
    "max_depth": 3,
    "learning_rate": 0.1,
}
