"""Data handling module for the Numerai training pipeline.

This module is responsible for dataset downloads, feature configuration parsing,
and memory-efficient loading of Parquet files.
"""

import gc
import json
import logging
from pathlib import Path
from typing import List, Optional
import pandas as pd
from numerapi import NumerAPI

from src.config import (
    FEATURES_JSON_PATH,
    LIVE_PARQUET_PATH,
    TRAIN_PARQUET_PATH,
    VAL_PARQUET_PATH,
    VERSION,
)

logger = logging.getLogger(__name__)


def download_datasets(napi: Optional[NumerAPI] = None) -> None:
    """Downloads necessary Numerai datasets if they do not already exist.

    Args:
        napi: An optional NumerAPI instance. If not provided, one will be initialized.
    """
    if napi is None:
        napi = NumerAPI()

    logger.info("Checking dataset availability...")

    # Ensure parent directories exist
    FEATURES_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Download features.json if not present
    if not FEATURES_JSON_PATH.exists():
        logger.info(f"Downloading {FEATURES_JSON_PATH.name}...")
        try:
            napi.download_dataset(f"{VERSION}/features.json", str(FEATURES_JSON_PATH))
        except Exception as e:
            logger.error(f"Failed to download features metadata: {e}")
            raise
    else:
        logger.info(f"-> {FEATURES_JSON_PATH.name} already exists, skipping.")

    # Files to check/download
    files_to_download = {
        f"{VERSION}/train.parquet": TRAIN_PARQUET_PATH,
        f"{VERSION}/validation.parquet": VAL_PARQUET_PATH,
        f"{VERSION}/live.parquet": LIVE_PARQUET_PATH,
    }

    for remote_path, local_path in files_to_download.items():
        if not local_path.exists():
            logger.info(f"Downloading {local_path.name} (This might take a while)...")
            try:
                napi.download_dataset(remote_path, str(local_path))
            except Exception as e:
                logger.error(f"Failed to download {local_path.name}: {e}")
                raise
        else:
            logger.info(f"-> {local_path.name} already exists, skipping.")


def load_features_config(
    features_json_path: Path = FEATURES_JSON_PATH,
    feature_set: str = "small"
) -> List[str]:
    """Loads the list of features from features.json based on the desired set size.

    Args:
        features_json_path: Path to the features.json file.
        feature_set: Name of the feature set (e.g., "small", "medium", "all").

    Returns:
        A list of feature names.
    """
    logger.info(f"Loading features configuration from {features_json_path}...")
    try:
        with open(features_json_path, "r") as f:
            feature_metadata = json.load(f)
        
        features = feature_metadata["feature_sets"][feature_set]
        logger.info(f"Successfully loaded {len(features)} features for set '{feature_set}'.")
        return features
    except FileNotFoundError:
        logger.error(f"Features metadata file not found at {features_json_path}")
        raise
    except KeyError:
        logger.error(f"Feature set '{feature_set}' not found in metadata.")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading features config: {e}")
        raise


def load_parquet_data(
    file_path: Path,
    columns: List[str]
) -> pd.DataFrame:
    """Loads specified columns of a Parquet file to optimize memory consumption.

    Args:
        file_path: Path to the Parquet data file.
        columns: The exact list of columns to load.

    Returns:
        A pandas DataFrame containing only the requested columns.
    """
    logger.info(f"Memory-efficient loading of {file_path.name}...")
    logger.info(f"Targeting specific subset: {len(columns)} columns out of full dataset.")
    
    try:
        df = pd.read_parquet(file_path, columns=columns)
        logger.info(f"Successfully loaded {file_path.name}. Memory usage: {df.memory_usage(deep=True).sum() / (1024**2):.2f} MB")
        return df
    except FileNotFoundError:
        logger.error(f"Parquet file not found at {file_path}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error loading Parquet file {file_path}: {e}")
        raise


def clean_dataframe(df: Optional[pd.DataFrame] = None) -> None:
    """Helper to explicitly free memory and trigger garbage collection.

    Args:
        df: Optional DataFrame to delete reference for.
    """
    logger.info("Executing system garbage collection...")
    if df is not None:
        del df
    gc.collect()
