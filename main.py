"""Main orchestrator for the Numerai training and inference pipeline.

This script executes the entire pipeline sequentially: downloads data, configures
features, loads datasets memory-efficiently, trains an XGBoost model, runs
inference on live data, writes the submission file, serializes the prediction
pipeline, and verifies the serialized pipeline for Model Upload.
"""

import gc
import logging
import sys
from numerapi import NumerAPI

from src.config import (
    ERA_COL,
    FEATURES_JSON_PATH,
    LIVE_PARQUET_PATH,
    MODEL_PICKLE_PATH,
    SUBMISSION_CSV_PATH,
    TARGET_COL,
    TRAIN_PARQUET_PATH,
    VAL_PARQUET_PATH,
)
from src.data import (
    clean_dataframe,
    download_datasets,
    load_features_config,
    load_parquet_data,
)
from src.inference import (
    generate_predictions,
    generate_submission,
    serialize_prediction_pipeline,
    verify_serialized_pipeline,
)
from src.model import initialize_model, train_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("numerai_pipeline")


def run_pipeline() -> None:
    """Orchestrates the entire Numerai pipeline.

    Steps:
        1. Initialize NumerAPI and check dataset files.
        2. Load metadata and select the "small" feature set.
        3. Load train parquet memory-efficiently.
        4. Initialize and fit the XGBoost model.
        5. Clean up training data from RAM.
        6. Load live parquet memory-efficiently.
        7. Generate live predictions using the model.
        8. Save formatted submission file.
        9. Serialize the prediction function using cloudpickle for Model Upload.
        10. Verify the serialized model file works correctly.
    """
    logger.info("==================================================")
    logger.info("Starting Numerai Machine Learning Pipeline")
    logger.info("==================================================")

    # Step 1: Initialize API and Check/Download Data
    napi = NumerAPI()
    download_datasets(napi)

    # Step 2: Load features configurations
    # We load the "small" feature set list to prevent RAM issues.
    features = load_features_config(FEATURES_JSON_PATH, feature_set="small")
    
    # Define columns to load
    train_cols = [ERA_COL, TARGET_COL] + features
    live_cols = [ERA_COL] + features

    # Step 3: Load Training Data memory-efficiently
    logger.info("--- Loading Train Data ---")
    train_df = load_parquet_data(TRAIN_PARQUET_PATH, columns=train_cols)

    # Step 4: Model Initialization and Training
    logger.info("--- Training Model ---")
    model = initialize_model()
    
    # Train using only selected features and target
    X_train = train_df[features]
    y_train = train_df[TARGET_COL]
    
    model = train_model(model, X_train, y_train)

    # Step 5: Memory Optimization (Clean Up Training Data)
    logger.info("--- Freeing Training Memory ---")
    del X_train
    del y_train
    del train_df
    clean_dataframe(None) # Forces gc.collect()

    # Step 6: Load Live Data memory-efficiently
    logger.info("--- Loading Live Data ---")
    live_df = load_parquet_data(LIVE_PARQUET_PATH, columns=live_cols)

    # Step 7: Generate Predictions
    logger.info("--- Generating Predictions ---")
    predictions = generate_predictions(model, live_df, features)

    # Step 8: Save Submission File
    logger.info("--- Saving Submission CSV ---")
    generate_submission(predictions, SUBMISSION_CSV_PATH)

    # Step 9: Serialize prediction pipeline for Model Upload
    logger.info("--- Serializing Prediction Pipeline ---")
    serialize_prediction_pipeline(model, features, MODEL_PICKLE_PATH)

    # Step 10: Verify the serialized pipeline functions correctly
    logger.info("--- Verifying Serialized Prediction Pipeline ---")
    verify_serialized_pipeline(MODEL_PICKLE_PATH, live_df, features)

    # Final Clean Up
    logger.info("--- Freeing Remaining Memory ---")
    del live_df
    del predictions
    clean_dataframe(None)

    logger.info("==================================================")
    logger.info("Pipeline executed successfully!")
    logger.info(f"Final submission written to: {SUBMISSION_CSV_PATH}")
    logger.info(f"Model pickle serialized and verified at: {MODEL_PICKLE_PATH}")
    logger.info("==================================================")


if __name__ == "__main__":
    run_pipeline()
