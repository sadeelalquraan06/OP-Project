
import json
import matplotlib.pyplot as plt
from pathlib import Path

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# JSON file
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

# Extract generation runtime
generations = []
runtimes = []

for item in history:
    runtime = item.get("generation_runtime_seconds")

    # Skip generations without recorded runtime
    if runtime is not None:
        generations.append(item["generation"])
        runtimes.append(runtime)

# Calculate average runtime
average_runtime = sum(runtimes) / len(runtimes)

# Plot
plt.figure(figsize=(10, 6))

plt.plot(
    generations,
    runtimes,
    marker="o",
    linewidth=2,
    label="Runtime per Generation"
)

plt.axhline(
    y=average_runtime,
    linestyle="--",
    label=f"Average Runtime = {average_runtime:.2f} sec"
)

plt.title("GA Runtime per Generation (Lambda = 0.05)")
plt.xlabel("Generation")
plt.ylabel("Runtime (Seconds)")

plt.xticks(generations)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

# Save figure
output_path = result_path.parent / "runtime_per_generation.png"

plt.savefig(output_path, dpi=300)
plt.show()

print(f"Average runtime: {average_runtime:.2f} seconds")
print(f"Total recorded generation runtime: {sum(runtimes):.2f} seconds")
print(f"Figure saved to: {output_path}")
