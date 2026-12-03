
import json
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# JSON result file
result_path = (
    ROOT
    / "results"
    / "part2"
    / "lambda_experiments"
    / "lambda_0.05_seed42_original"
    / "ga_result_lambda_0.05_seed42_original.json"
)

# Load results
with open(result_path, "r") as file:
    results = json.load(file)

history = results["history"]

# Extract values
generations = [item["generation"] for item in history]
global_best = [
    item["global_best_fitness"] for item in history
]

# Plot convergence curve
plt.figure(figsize=(10, 6))

plt.plot(
    generations,
    global_best,
    marker="o",
    linewidth=2,
    markersize=5,
    label="Global Best Fitness"
)

# Highlight best generation
best_index = global_best.index(max(global_best))
best_generation = generations[best_index]
best_value = global_best[best_index]

plt.scatter(
    best_generation,
    best_value,
    color="red",
    s=90,
    zorder=5,
    label=f"Best: {best_value:.5f}"
)

plt.title("GA Convergence Curve (Lambda = 0.05)")
plt.xlabel("Generation")
plt.ylabel("Global Best Fitness")

plt.xticks(generations)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

# Save figure
output_path = result_path.parent / "convergence_curve.png"

plt.savefig(output_path, dpi=300)
plt.show()

print(f"Best generation: {best_generation}")
print(f"Best fitness: {best_value:.5f}")
print(f"Figure saved to: {output_path}")
