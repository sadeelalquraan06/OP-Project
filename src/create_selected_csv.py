
import numpy as np
import pandas as pd
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Input file
input_path = (
    ROOT
    / "results"
    / "part2"
    / "lambda_experiments"
    / "lambda_0.05_seed42_original"
    / "selected_data_lambda_0.05_seed42_original.npz"
)

# Output folder
output_dir = ROOT / "results" / "part2" / "final_dataset"
output_dir.mkdir(parents=True, exist_ok=True)

# Selected features from GA result
selected_features = [
    "sttl",
    "sloss",
    "dloss",
    "Spkts",
    "dwin",
    "smeansz",
    "dmeansz",
    "trans_depth",
    "Djit",
    "ct_srv_dst"
]

# Load selected data
data = np.load(input_path)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Verify dimensions
assert X_train.shape[1] == len(selected_features)
assert X_val.shape[1] == len(selected_features)
assert len(X_train) == len(y_train)
assert len(X_val) == len(y_val)

# Create DataFrames
train_df = pd.DataFrame(
    X_train,
    columns=selected_features
)
train_df["label"] = y_train

val_df = pd.DataFrame(
    X_val,
    columns=selected_features
)
val_df["label"] = y_val

# Save CSV files
train_path = output_dir / "selected_train.csv"
val_path = output_dir / "selected_validation.csv"

train_df.to_csv(train_path, index=False)
val_df.to_csv(val_path, index=False)

# Save feature names
features_path = output_dir / "selected_features.txt"

with open(features_path, "w") as file:
    file.write("\n".join(selected_features))

# Print verification
print("========== DATASET CREATED ==========")
print("Training shape:", train_df.shape)
print("Validation shape:", val_df.shape)

print("\nTraining label distribution:")
print(train_df["label"].value_counts().sort_index())

print("\nValidation label distribution:")
print(val_df["label"].value_counts().sort_index())

print("\nTraining file:", train_path)
print("Validation file:", val_path)
print("Features file:", features_path)

print("\nFirst 5 training records:")
print(train_df.head())
