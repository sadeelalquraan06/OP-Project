"""
Main convergence analysis for OP-Project.

Reads the existing JSON histories (does NOT rerun GA, PSO, or SA).
Selected experiment folders:
  GA single-point: results/part2/pop30_gen30
  GA uniform:      results/part2/crossover_experiments/uniform
  PSO:             results/part2/pso_pop30_iter30_lambda005
  SA:              results/part2/sa_30_30_lambda005

Creates plots with the three seeds overlaid for each algorithm and a CSV
summary. The horizontal axis is generation/iteration because the JSON
histories store those counters, not a verified cumulative evaluation count.
"""

from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "part2"
OUT = RESULTS / "fresh_experiments" / "convergence"
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = (7, 21, 42)
TOLERANCE = 0.001

EXPERIMENTS = {
    "GA single-point": {
        "folder": RESULTS / "pop30_gen30",
        "filename": "ga_result.json",
        "x_key": "gen",
        "fitness_key": "best",
        "x_label": "Generation",
    },
    "GA uniform": {
        "folder": RESULTS / "crossover_experiments" / "uniform",
        "filename": "ga_result.json",
        "x_key": "gen",
        "fitness_key": "best",
        "x_label": "Generation",
    },
    "PSO": {
        "folder": RESULTS / "pso_pop30_iter30_lambda005",
        "filename": "pso_result.json",
        "x_key": "iteration",
        "fitness_key": "best_fitness",
        "x_label": "Iteration",
    },
    "SA": {
        "folder": RESULTS / "sa_30_30_lambda005",
        "filename": "sa_result.json",
        "x_key": "iteration",
        "fitness_key": "best_fitness",
        "x_label": "Iteration",
    },
}


def load_history(path: Path, x_key: str, fitness_key: str):
    with path.open("r", encoding="utf-8") as f:
        result = json.load(f)

    history = result.get("history")
    if not isinstance(history, list) or not history:
        raise ValueError("JSON has no non-empty 'history' list.")

    rows = []
    for item in history:
        if x_key not in item or fitness_key not in item:
            raise ValueError(
                f"History item missing '{x_key}' or '{fitness_key}'. "
                f"Available keys: {list(item.keys())}"
            )
        rows.append({
            "step": int(item[x_key]),
            "best_fitness": float(item[fitness_key]),
        })

    df = pd.DataFrame(rows).sort_values("step")
    return df


def main():
    summary_rows = []

    for algorithm, config in EXPERIMENTS.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = 0
        all_values = []

        for seed in SEEDS:
            json_path = config["folder"] / f"seed_{seed}" / config["filename"]

            if not json_path.exists():
                print(f"[MISSING] {json_path}")
                continue

            try:
                df = load_history(
                    json_path, config["x_key"], config["fitness_key"]
                )
            except Exception as exc:
                print(f"[ERROR] {json_path}: {exc}")
                continue

            final_best = float(df["best_fitness"].max())
            threshold = final_best - TOLERANCE
            reached = df[df["best_fitness"] >= threshold]
            first_step = int(reached.iloc[0]["step"]) if not reached.empty else None

            summary_rows.append({
                "algorithm": algorithm,
                "seed": seed,
                "final_best_fitness": final_best,
                "threshold_final_minus_0.001": threshold,
                "first_generation_or_iteration_within_0.001": first_step,
                "history_length": len(df),
                "source_file": str(json_path.relative_to(ROOT)),
            })

            ax.plot(
                df["step"], df["best_fitness"],
                linewidth=2, label=f"Seed {seed}"
            )
            all_values.extend(df["best_fitness"].tolist())
            plotted += 1

            print(
                f"[OK] {algorithm} | seed={seed} | "
                f"final best={final_best:.6f} | "
                f"first within 0.001={first_step}"
            )

        if plotted:
            ax.set_title(f"{algorithm} - Convergence")
            ax.set_xlabel(config["x_label"])
            ax.set_ylabel("Best-so-far Fitness")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend()
            fig.tight_layout()

            safe_name = algorithm.lower().replace(" ", "_").replace("-", "")
            plot_path = OUT / f"{safe_name}_convergence.png"
            fig.savefig(plot_path, dpi=300)
            print(f"[SAVED] {plot_path}")

        plt.close(fig)

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        csv_path = OUT / "main_convergence_summary.csv"
        summary.to_csv(csv_path, index=False)
        print(f"\n[SAVED] {csv_path}")
        print("\nSummary:")
        print(summary.to_string(index=False))
    else:
        print("\nNo histories were loaded. Check the experiment folder paths.")


if __name__ == "__main__":
    main()
