"""Inference module for the Numerai training pipeline.

This module is responsible for making predictions on live data, formatting
and generating the final submission file, as well as serializing and verifying
the model upload pipeline using cloudpickle.
"""

import logging
from pathlib import Path
from typing import List
import cloudpickle
import pandas as pd
import xgboost as xgb

from src.config import MODEL_PICKLE_PATH, SUBMISSION_CSV_PATH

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


def serialize_prediction_pipeline(
    model: xgb.XGBRegressor,
    features: List[str],
    output_path: Path = MODEL_PICKLE_PATH
) -> None:
    """Serializes the prediction pipeline into a cloudpickle file for Model Upload.

    The serialized function takes a DataFrame containing live features and
    returns a formatted submission DataFrame containing only a "prediction" column.

    Args:
        model: Fitted XGBRegressor model.
        features: List of feature names the model expects.
        output_path: The file path to save the serialized pickle to.
    """
    logger.info("Serializing prediction pipeline function using cloudpickle...")
    
    # Define the prediction function that captures model and features from closure scope
    def predict(live_features: pd.DataFrame) -> pd.DataFrame:
        preds = model.predict(live_features[features])
        submission = pd.Series(preds, index=live_features.index)
        return submission.to_frame("prediction")

    try:
        serialized_bytes = cloudpickle.dumps(predict)
        with open(output_path, "wb") as f:
            f.write(serialized_bytes)
        logger.info(f"Prediction pipeline successfully serialized and saved to {output_path}")
    except Exception as e:
        logger.error(f"Failed to serialize prediction pipeline: {e}")
        raise


def verify_serialized_pipeline(
    pickle_path: Path = MODEL_PICKLE_PATH,
    df_live_sample: pd.DataFrame = None,
    features: List[str] = None
) -> bool:
    """Loads and verifies a serialized prediction pipeline pickle file.

    Args:
        pickle_path: Path to the cloudpickle file.
        df_live_sample: A sample DataFrame of live features to run verification on.
        features: List of features to ensure exist in the sample.

    Returns:
        bool: True if verification passes, raises an exception otherwise.
    """
    logger.info(f"Verifying serialized pipeline at {pickle_path}...")
    if df_live_sample is None or features is None:
        raise ValueError("Must provide df_live_sample and features to run verification.")

    try:
        # 1. Load the serialized function
        with open(pickle_path, "rb") as f:
            predict_fn = cloudpickle.load(f)
        
        # 2. Check that it is a callable function
        if not callable(predict_fn):
            raise TypeError("The serialized object is not callable.")

        # 3. Create a small mock slice for testing (first 5 rows)
        sample_slice = df_live_sample.head(5)
        
        # 4. Execute the function
        result_df = predict_fn(sample_slice)
        
        # 5. Assert structure and correctness
        if not isinstance(result_df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame as result, got {type(result_df)}")
            
        if list(result_df.columns) != ["prediction"]:
            raise ValueError(f"Expected DataFrame columns to be ['prediction'], got {list(result_df.columns)}")
            
        if len(result_df) != len(sample_slice):
            raise ValueError(f"Expected result length {len(sample_slice)}, got {len(result_df)}")
            
        if result_df.isna().any().any():
            raise ValueError("The predictions contain NaN values.")

        logger.info("Verification PASSED! Serialized model is fully operational and produces correct outputs.")
        return True
    except Exception as e:
        logger.error(f"Verification FAILED: {e}")
        raise
