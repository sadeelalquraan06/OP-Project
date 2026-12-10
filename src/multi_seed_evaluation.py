
import numpy as np
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =====================================================
# 1. Paths and Configuration
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "datasets" / "splits"
RESULTS_DIR = PROJECT_DIR / "results" / "part2"
STABILITY_DIR = RESULTS_DIR / "stability"

SEEDS = [42, 7, 21, 100, 2026]
N_ESTIMATORS = 50


# =====================================================
# 2. Load Data
# =====================================================

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]


# =====================================================
# 3. Define Feature Groups
# =====================================================

consensus_features = [
    "sbytes",
    "Dload",
    "Dpkts",
    "Spkts",
    "ct_dst_sport_ltm",
    "ct_flw_http_mthd",
    "dur",
    "sloss",
    "smeansz",
    "sttl",
    "swin",
    "synack"
]

core_features = ["sbytes"]


print("Data loaded successfully!")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Consensus features:", len(consensus_features))
print("Core features:", len(core_features))


import numpy as np
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =====================================================
# 1. Paths and Configuration
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "datasets" / "splits"
RESULTS_DIR = PROJECT_DIR / "results" / "part2"

GA_RESULTS_PATH = (
    RESULTS_DIR
    / "stability"
    / "seed_42"
    / "ga_result.json"
)

SEEDS = [42, 7, 21, 100, 2026]

N_ESTIMATORS = 50


# =====================================================
# 2. Load Data
# =====================================================

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]


# Load selected features from Grouped GA

with open(GA_RESULTS_PATH, "r") as f:
    ga_results = json.load(f)

selected_indices = np.array(
    ga_results["selected_encoded_indices"]
)

selected_names = ga_results["selected_encoded_names"]

X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]


# Remove dtcpb for ablation experiment

dtcpb_position = selected_names.index("num__dtcpb")

selected_indices_without_dtcpb = np.delete(
    selected_indices,
    dtcpb_position
)

X_train_without_dtcpb = X_train[:, selected_indices_without_dtcpb]
X_val_without_dtcpb = X_val[:, selected_indices_without_dtcpb]


print("Features without dtcpb:", len(selected_indices_without_dtcpb))

print("Data loaded successfully!")
print("Baseline features:", X_train.shape[1])
print("Grouped GA features:", len(selected_indices))
print("Seeds:", SEEDS)


# =====================================================
# 3. Multi-Seed Evaluation
# =====================================================

baseline_scores = []
grouped_ga_scores = []
without_dtcpb_scores = []


for seed in SEEDS:

    print(f"\n========== SEED {seed} ==========")

    # ---------------------------------
    # Baseline: All 192 features
    # ---------------------------------

    baseline_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=seed,
        n_jobs=-1
    )

    baseline_model.fit(X_train, y_train)

    baseline_predictions = baseline_model.predict(X_val)

    baseline_f1 = f1_score(
        y_val,
        baseline_predictions,
        average="macro",
        zero_division=0
    )

    baseline_scores.append(float(baseline_f1))


    # ---------------------------------
    # Grouped GA: Selected 12 features
    # ---------------------------------

    grouped_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=seed,
        n_jobs=-1
    )

    grouped_model.fit(X_train_selected, y_train)

    grouped_predictions = grouped_model.predict(X_val_selected)

    grouped_f1 = f1_score(
        y_val,
        grouped_predictions,
        average="macro",
        zero_division=0
    )

    grouped_ga_scores.append(float(grouped_f1))


    # ---------------------------------
    # Grouped GA without dtcpb: 11 features
    # ---------------------------------

    without_dtcpb_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=seed,
        n_jobs=-1
    )

    without_dtcpb_model.fit(
        X_train_without_dtcpb,
        y_train
    )

    without_dtcpb_predictions = without_dtcpb_model.predict(
        X_val_without_dtcpb
    )

    without_dtcpb_f1 = f1_score(
        y_val,
        without_dtcpb_predictions,
        average="macro",
        zero_division=0
    )

    without_dtcpb_scores.append(float(without_dtcpb_f1))


    # ---------------------------------
    # Print results for current seed
    # ---------------------------------

    print("Baseline Macro-F1:", round(baseline_f1, 4))
    print("Grouped GA Macro-F1:", round(grouped_f1, 4))
    print("Without dtcpb Macro-F1:", round(without_dtcpb_f1, 4))


# =====================================================
# 4. Calculate Mean and Standard Deviation
# =====================================================

baseline_mean = np.mean(baseline_scores)
baseline_std = np.std(baseline_scores, ddof=1)

grouped_mean = np.mean(grouped_ga_scores)
grouped_std = np.std(grouped_ga_scores, ddof=1)

without_dtcpb_mean = np.mean(without_dtcpb_scores)
without_dtcpb_std = np.std(without_dtcpb_scores, ddof=1)


print("\n========== MULTI-SEED SUMMARY ==========")

print(
    f"Baseline (192 features): "
    f"{baseline_mean:.4f} +/- {baseline_std:.4f}"
)

print(
    f"Grouped GA (12 features): "
    f"{grouped_mean:.4f} +/- {grouped_std:.4f}"
)

print(
    f"Grouped GA without dtcpb (11 features): "
    f"{without_dtcpb_mean:.4f} +/- {without_dtcpb_std:.4f}"
)


# =====================================================
# 5. Save Results
# =====================================================

multi_seed_results = {

    "seeds": SEEDS,

    "baseline_scores": baseline_scores,
    "grouped_ga_scores": grouped_ga_scores,
    "without_dtcpb_scores": without_dtcpb_scores,

    "baseline_mean": float(baseline_mean),
    "baseline_std": float(baseline_std),

    "grouped_ga_mean": float(grouped_mean),
    "grouped_ga_std": float(grouped_std),

    "without_dtcpb_mean": float(without_dtcpb_mean),
    "without_dtcpb_std": float(without_dtcpb_std),

    "baseline_feature_count": int(X_train.shape[1]),
    "grouped_ga_feature_count": int(len(selected_indices)),
    "without_dtcpb_feature_count": int(
        len(selected_indices_without_dtcpb)
    )
}


output_path = RESULTS_DIR / "multi_seed_results.json"

with open(output_path, "w") as f:
    json.dump(
        multi_seed_results,
        f,
        indent=4
    )


print("\nResults saved to:", output_path)
