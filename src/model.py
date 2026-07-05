"""Model module for the Numerai training pipeline.

This module handles model initialization, configuration, and training.
"""

import logging
from typing import Any, Dict, Optional
import pandas as pd
import xgboost as xgb

from src.config import DEFAULT_MODEL_PARAMS

logger = logging.getLogger(__name__)


def initialize_model(params: Optional[Dict[str, Any]] = None) -> xgb.XGBRegressor:
    """Initializes and returns an XGBoost regressor model.

    Args:
        params: Optional hyperparameter dictionary. If None, default parameters
                from configuration are used.

    Returns:
        An un-fit XGBRegressor model.
    """
    if params is None:
        params = DEFAULT_MODEL_PARAMS

    logger.info(f"Initializing XGBRegressor with parameters: {params}")
    try:
        model = xgb.XGBRegressor(**params)
        return model
    except Exception as e:
        logger.error(f"Error during model initialization: {e}")
        raise


def train_model(
    model: xgb.XGBRegressor,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> xgb.XGBRegressor:
    """Trains the initialized XGBoost model on the provided training dataset.

    Args:
        model: The initialized, un-fit XGBoost model.
        X_train: The DataFrame containing feature columns.
        y_train: The target column Series.

    Returns:
        The trained/fitted XGBRegressor model.
    """
    logger.info(f"Training model on {len(X_train)} samples with {X_train.shape[1]} features...")
    try:
        model.fit(X_train, y_train)
        logger.info("Model training completed successfully.")
        return model
    except Exception as e:
        logger.error(f"Error occurred during model fitting: {e}")
        raise
