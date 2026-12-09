
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "part2"
DATA_DIR = ROOT / "datasets" / "splits"
OUTPUT_DIR = RESULTS_DIR / "final_dataset"

JSON_PATH = RESULTS_DIR / "selected_final.json"
ARRAYS_PATH = DATA_DIR / "arrays.npz"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.json"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load final selected features
with open(JSON_PATH, encoding="utf-8") as f:
    result = json.load(f)

selected_indices = result["selected_encoded_indices"]
selected_features = result["selected_encoded_names"]

# Load all encoded feature names
with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
    all_feature_names = json.load(f)

# Validate selected indices and names
assert len(selected_indices) == len(selected_features)
assert len(set(selected_indices)) == len(selected_indices)
assert all(0 <= i < len(all_feature_names) for i in selected_indices)

expected_names = [all_feature_names[i] for i in selected_indices]

assert expected_names == selected_features, (
    "Selected feature names do not match their encoded indices."
)

# Load processed datasets
data = np.load(ARRAYS_PATH)

datasets = {
    "train": ("X_train", "y_train"),
    "validation": ("X_val", "y_val"),
    "old_test": ("X_old_test", "y_old_test"),
    "new": ("X_new", "y_new"),
}

print("========== FINAL DATASET CREATION ==========")
print("Number of selected features:", len(selected_features))
print("Selected features:", selected_features)
print("Selected indices:", selected_indices)

# Apply the same selected features to all datasets
for dataset_name, (x_key, y_key) in datasets.items():

    X = data[x_key]
    y = data[y_key]

    assert X.shape[1] == len(all_feature_names)
    assert len(X) == len(y)

    # Keep exactly the same feature order
    X_selected = X[:, selected_indices]

    df = pd.DataFrame(
        X_selected,
        columns=selected_features
    )

    df["label"] = y

    output_path = OUTPUT_DIR / f"selected_{dataset_name}.csv"

    df.to_csv(output_path, index=False)

    print(f"\n{dataset_name}:")
    print("Shape:", df.shape)
    print("Saved:", output_path)

# Save selected feature names separately
features_path = OUTPUT_DIR / "selected_features.txt"

with open(features_path, "w", encoding="utf-8") as f:
    f.write("\n".join(selected_features))

print("\nAll four datasets created successfully.")
