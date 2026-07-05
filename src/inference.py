"""Inference module for the Numerai training pipeline.

This module is responsible for making predictions on live data and formatting
and generating the final submission file.
"""

import logging
from pathlib import Path
from typing import List
import pandas as pd
import xgboost as xgb

from src.config import SUBMISSION_CSV_PATH

logger = logging.getLogger(__name__)


def generate_predictions(
    model: xgb.XGBRegressor,
    df_live: pd.DataFrame,
    features: List[str]
) -> pd.Series:
    """Generates predictions on the live data using the trained model.

    Args:
        model: Trained XGBRegressor model.
        df_live: DataFrame containing live features.
        features: List of feature column names used for training and inference.

    Returns:
        A pandas Series containing the predictions.
    """
    logger.info("Generating predictions on live dataset...")
    try:
        preds = model.predict(df_live[features])
        # Wrap predictions as a pandas Series matching the live data index
        predictions_series = pd.Series(preds, index=df_live.index, name="prediction")
        logger.info(f"Successfully generated {len(predictions_series)} predictions.")
        return predictions_series
    except Exception as e:
        logger.error(f"Error during prediction generation: {e}")
        raise


def generate_submission(
    predictions: pd.Series,
    output_path: Path = SUBMISSION_CSV_PATH
) -> None:
    """Saves predictions in the format required by Numerai to a CSV file.

    Args:
        predictions: Series of predicted values, indexed by row identifier (ID).
        output_path: Destination path for the final CSV submission.
    """
    logger.info(f"Saving submission file to {output_path}...")
    try:
        # Convert Series to DataFrame to ensure correct index headers are preserved
        submission_df = predictions.to_frame()
        submission_df.to_csv(output_path, index=True)
        logger.info(f"Submission saved successfully! Ready to upload.")
    except Exception as e:
        logger.error(f"Failed to write submission file to {output_path}: {e}")
        raise
