
import json
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results" / "part2"
DATA_DIR = ROOT / "datasets" / "splits"
CSV_DIR = RESULTS_DIR / "final_dataset"

JSON_PATH = RESULTS_DIR / "selected_final.json"
ARRAYS_PATH = DATA_DIR / "arrays.npz"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.json"

# Load selected features
with open(JSON_PATH, encoding="utf-8") as f:
    result = json.load(f)

selected_indices = result["selected_encoded_indices"]
selected_features = result["selected_encoded_names"]

# Verify feature names and indices
with open(FEATURE_NAMES_PATH, encoding="utf-8") as f:
    all_feature_names = json.load(f)

assert [all_feature_names[i] for i in selected_indices] == selected_features

# Load original processed arrays
data = np.load(ARRAYS_PATH)

datasets = {
    "Training": ("X_train", "y_train", "selected_train.csv"),
    "Validation": ("X_val", "y_val", "selected_validation.csv"),
    "Old Test": ("X_old_test", "y_old_test", "selected_old_test.csv"),
    "New": ("X_new", "y_new", "selected_new.csv"),
}

print("========== TASK 7 VERIFICATION ==========")

all_passed = True

for name, (x_key, y_key, csv_name) in datasets.items():

    X = data[x_key]
    y = data[y_key]

    csv_path = CSV_DIR / csv_name

    if not csv_path.exists():
        print(f"\n{name}: FAIL - CSV file not found")
        all_passed = False
        continue

    df = pd.read_csv(csv_path)

    expected_columns = selected_features + ["label"]

    columns_ok = list(df.columns) == expected_columns
    shape_ok = df.shape == (len(y), len(selected_features) + 1)

    values_ok = (
        df[selected_features].shape == X[:, selected_indices].shape
        and np.allclose(
            df[selected_features].to_numpy(),
            X[:, selected_indices],
            rtol=1e-5,
            atol=1e-6
        )
    )

    labels_ok = np.array_equal(
        df["label"].to_numpy(),
        y
    )

    passed = columns_ok and shape_ok and values_ok and labels_ok

    print(f"\n{name}: {'PASS' if passed else 'FAIL'}")
    print("Columns:", "PASS" if columns_ok else "FAIL")
    print("Shape:", "PASS" if shape_ok else "FAIL")
    print("Feature values:", "PASS" if values_ok else "FAIL")
    print("Labels:", "PASS" if labels_ok else "FAIL")

    if not passed:
        all_passed = False

print("\n==========================================")

if all_passed:
    print("SUCCESS: All four datasets passed verification.")
else:
    print("ERROR: One or more datasets failed verification.")
    raise SystemExit(1)
