
import json
from pathlib import Path
from collections import Counter
import pandas as pd

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
STABILITY_DIR = ROOT_DIR / "results" / "part2" / "stability"

seeds = [42, 7, 21]

frequency = Counter()

for seed in seeds:
    result_path = STABILITY_DIR / f"seed_{seed}" / "ga_result.json"

    with open(result_path, "r") as f:
        result = json.load(f)

    selected_features = result["selected_group_names"]
    frequency.update(selected_features)

# Create frequency table
df = pd.DataFrame([
    {
        "Feature": feature,
        "Count": count,
        "Frequency (%)": count / len(seeds) * 100
    }
    for feature, count in frequency.items()
])

df = df.sort_values(
    by=["Count", "Feature"],
    ascending=[False, True]
).reset_index(drop=True)

# Save results
output_dir = ROOT_DIR / "results" / "part2"
output_dir.mkdir(parents=True, exist_ok=True)

df.to_csv(output_dir / "selection_frequency.csv", index=False)

print("\nSelection Frequency Results:")
print(df.to_string(index=False))

print("\nSaved to:", output_dir / "selection_frequency.csv")
