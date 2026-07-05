import os
import json
import pandas as pd
import xgboost as xgb
from numerapi import NumerAPI

# Initialize API
napi = NumerAPI()
VERSION = "v5.2"

print("1. Downloading Data & Metadata...")

# -------------------------------------------------------------
# SMART DOWNLOAD BLOCK (Skips files that already exist)
# -------------------------------------------------------------
if not os.path.exists("features.json"):
    print("Downloading features.json...")
    napi.download_dataset(f"{VERSION}/features.json", "features.json")
else:
    print("-> features.json already exists, skipping.")

files_to_download = {
    f"{VERSION}/train.parquet": "train.parquet",
    f"{VERSION}/validation.parquet": "validation.parquet",
    f"{VERSION}/live.parquet": "live.parquet"
}

for remote_path, local_path in files_to_download.items():
    if not os.path.exists(local_path):
        print(f"Downloading {local_path} (This might take a while)...")
        napi.download_dataset(remote_path, local_path)
    else:
        print(f"-> {local_path} already exists, skipping.")
# -------------------------------------------------------------

print("\n2. Configuring Features...")
# Load the metadata
with open("features.json", "r") as f:
    feature_metadata = json.load(f)

# Extract the 'small' feature set list to prevent RAM crashes
features = feature_metadata["feature_sets"]["small"]
target = "target" 
cols_to_load = ["era", target] + features

print("\n3. Loading Data into Pandas...")
# We only load the columns we explicitly defined above to save memory
print("-> Loading train.parquet...")
train = pd.read_parquet("train.parquet", columns=cols_to_load)

print("-> Loading validation.parquet...")
val = pd.read_parquet("validation.parquet", columns=cols_to_load)

print("\n4. Training the Model (XGBoost)...")
# Note: n_estimators is small (50) for testing speed. 
# For a real submission, you might want 500+ or 1000+ once you tune it.
model = xgb.XGBRegressor(n_estimators=50, max_depth=3, learning_rate=0.1)
model.fit(train[features], train[target])

print("\n5. Generating Live Predictions...")
print("-> Loading live.parquet...")
# For the live data, we don't need the target column, just the features
live = pd.read_parquet("live.parquet", columns=["era"] + features)

# Generate predictions
print("-> Predicting...")
live["prediction"] = model.predict(live[features])

print("\n6. Saving Submission File...")
# Numerai expects a CSV with the index (the ID) and a single 'prediction' column
live[["prediction"]].to_csv("submission.csv")

print("\nSuccess! 'submission.csv' is ready to upload.")