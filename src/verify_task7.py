import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

result_dir = ROOT / "results" / "part2" / "lambda_experiments" / "lambda_0.05_seed42_original"
csv_dir = ROOT / "results" / "part2" / "final_dataset"

# Load GA results and selected data
with open(result_dir / "ga_result_lambda_0.05_seed42_original.json") as f:
    result = json.load(f)

saved = np.load(
    result_dir / "selected_data_lambda_0.05_seed42_original.npz"
)

train_df = pd.read_csv(csv_dir / "selected_train.csv")
val_df = pd.read_csv(csv_dir / "selected_validation.csv")

# Expected feature names from GA
expected_features = [
    name.replace("num__", "", 1)
    for name in result["selected_encoded_names"]
]

# Check column names and order
print("1. Training columns match:",
      train_df.columns.tolist() == expected_features + ["label"])

print("2. Validation columns match:",
      val_df.columns.tolist() == expected_features + ["label"])

# Check training data
print("3. Training features match:",
      np.allclose(train_df[expected_features].values, saved["X_train"]))

print("4. Training labels match:",
      np.array_equal(train_df["label"].values, saved["y_train"]))

# Check validation data
print("5. Validation features match:",
      np.allclose(val_df[expected_features].values, saved["X_val"]))

print("6. Validation labels match:",
      np.array_equal(val_df["label"].values, saved["y_val"]))