
import json
import numpy as np
from pathlib import Path


# ==========================================
# 1. Paths
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_DIR / "results" / "part2"

GA_PATH = (
    RESULTS_DIR
    / "stability"
    / "seed_42"
    / "ga_result.json"
)
MULTI_SEED_PATH = RESULTS_DIR / "multi_seed_results.json"

OUTPUT_PATH = RESULTS_DIR / "selected_final.json"


# ==========================================
# 2. Load Previous Results
# ==========================================

with open(GA_PATH, "r") as f:
    ga_results = json.load(f)

with open(MULTI_SEED_PATH, "r") as f:
    multi_results = json.load(f)


# ==========================================
# 3. Remove dtcpb
# ==========================================

selected_names = ga_results["selected_encoded_names"]
selected_indices = ga_results["selected_encoded_indices"]

dtcpb_position = selected_names.index("num__dtcpb")

final_names = [
    name for name in selected_names
    if name != "num__dtcpb"
]

final_indices = np.delete(
    np.array(selected_indices),
    dtcpb_position
).tolist()


# ==========================================
# 4. Create Final Selection
# ==========================================

final_results = {

    "selection_method": "Grouped Genetic Algorithm",

    "original_feature_count": 12,
    "final_feature_count": len(final_names),

    "removed_feature": "num__dtcpb",

    "selected_encoded_names": final_names,
    "selected_encoded_indices": final_indices,

    "ablation_experiment": {
        "description": "Comparison between 12 selected features and 11 features after removing dtcpb",

        "grouped_ga_12_features": {
            "mean_macro_f1": multi_results["grouped_ga_mean"],
            "std_macro_f1": multi_results["grouped_ga_std"]
        },

        "without_dtcpb_11_features": {
            "mean_macro_f1": multi_results["without_dtcpb_mean"],
            "std_macro_f1": multi_results["without_dtcpb_std"]
        },

        "reason_for_removal": (
            "Removing dtcpb maintained approximately the same "
            "Macro-F1 while reducing the number of features."
        )
    }
}


# ==========================================
# 5. Save Final JSON
# ==========================================

with open(OUTPUT_PATH, "w") as f:
    json.dump(final_results, f, indent=4)


print("Final feature selection saved successfully!")
print("Final feature count:", len(final_names))
print("Removed feature: num__dtcpb")
print("Final features:")

for name in final_names:
    print("-", name)

print("\nSaved to:", OUTPUT_PATH)
