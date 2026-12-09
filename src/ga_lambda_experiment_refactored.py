
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


try:
    from .config import (
        GA_SEED,
        GA_POPULATION_SIZE,
        GA_NUM_GENERATIONS,
        GA_TOURNAMENT_SIZE,
        GA_CROSSOVER_RATE,
        GA_ELITE_SIZE,
        GA_MUTATION_FACTOR,
        GA_PATIENCE,
        GA_MIN_IMPROVEMENT,
        RF_N_ESTIMATORS,
        RF_CLASS_WEIGHT,
    )
    from .ga_core import run_binary_ga

except ImportError:
    from config import (
        GA_SEED,
        GA_POPULATION_SIZE,
        GA_NUM_GENERATIONS,
        GA_TOURNAMENT_SIZE,
        GA_CROSSOVER_RATE,
        GA_ELITE_SIZE,
        GA_MUTATION_FACTOR,
        GA_PATIENCE,
        GA_MIN_IMPROVEMENT,
        RF_N_ESTIMATORS,
        RF_CLASS_WEIGHT,
    )
    from ga_core import run_binary_ga

# =====================================================
# 1. Arguments and Configuration
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument("--seed", type=int, default=GA_SEED)

parser.add_argument(
    "--fitness-mode",
    choices=["original", "rareclass"],
    default="original"
)

parser.add_argument(
    "--lambda-value",
    type=float,
    choices=[0, 0.02, 0.05, 0.1],
    required=True
)

args = parser.parse_args()

RANDOM_SEED = args.seed
FITNESS_MODE = args.fitness_mode
LAMBDA = args.lambda_value

POPULATION_SIZE = GA_POPULATION_SIZE
NUM_GENERATIONS = GA_NUM_GENERATIONS
TOURNAMENT_SIZE = GA_TOURNAMENT_SIZE
CROSSOVER_RATE = GA_CROSSOVER_RATE
ELITE_SIZE = GA_ELITE_SIZE

PATIENCE = GA_PATIENCE
MIN_IMPROVEMENT = GA_MIN_IMPROVEMENT

N_ESTIMATORS = RF_N_ESTIMATORS
CLASS_WEIGHT = RF_CLASS_WEIGHT


# =====================================================
# 2. Project Paths and Data
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "datasets" / "splits"

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "part2"
    / "lambda_experiments"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

with open(
    DATA_DIR / "feature_names.json",
    encoding="utf-8"
) as f:
    feature_names = json.load(f)

N_FEATURES = X_train.shape[1]

assert len(feature_names) == N_FEATURES


# =====================================================
# 3. Group Encoded Features
# =====================================================

groups = {}

for i, name in enumerate(feature_names):

    if name.startswith("num__"):
        group_name = name.split("__", 1)[1]

    elif name.startswith("cat__proto_"):
        group_name = "proto"

    elif name.startswith("cat__state_"):
        group_name = "state"

    elif name.startswith("cat__service_"):
        group_name = "service"

    else:
        raise ValueError(f"Unknown feature name: {name}")

    groups.setdefault(group_name, []).append(i)


group_names = list(groups)

group_indices = [
    np.asarray(groups[name], dtype=int)
    for name in group_names
]

N_GROUPS = len(group_names)

assert N_GROUPS == 41

MUTATION_RATE = GA_MUTATION_FACTOR / N_GROUPS

classes = np.unique(y_train)

print("Data:", X_train.shape, X_val.shape)
print("Encoded features:", N_FEATURES)
print("Original groups:", N_GROUPS)
print("GA seed:", RANDOM_SEED)
print("Fitness:", FITNESS_MODE)
print("Lambda:", LAMBDA)
print("Class weight:", CLASS_WEIGHT)


# =====================================================
# 4. Balanced Baseline
# =====================================================

baseline = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    class_weight=CLASS_WEIGHT,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_val)

baseline_macro_f1 = f1_score(
    y_val,
    baseline_pred,
    average="macro",
    zero_division=0
)

print("\n========== BALANCED BASELINE ==========")
print("Baseline Macro-F1:", round(baseline_macro_f1, 5))


# =====================================================
# 5. Fitness Evaluation with Cache
# =====================================================

cache = {}


def evaluate(chromosome):

    selected_groups = np.flatnonzero(chromosome)

    if len(selected_groups) == 0:
        raise ValueError(
            "Chromosome must select at least one group."
        )

    key = tuple(chromosome.tolist())

    if key in cache:
        return cache[key]

    selected_columns = np.concatenate([
        group_indices[i]
        for i in selected_groups
    ])

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight=CLASS_WEIGHT,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    model.fit(
        X_train[:, selected_columns],
        y_train
    )

    pred = model.predict(
        X_val[:, selected_columns]
    )

    class_f1 = f1_score(
        y_val,
        pred,
        labels=classes,
        average=None,
        zero_division=0
    )

    macro = float(class_f1.mean())
    minimum = float(class_f1.min())

    penalty = (
        LAMBDA * len(selected_groups) / N_GROUPS
    )

    if FITNESS_MODE == "original":

        fitness = macro - penalty

    else:

        fitness = (
            macro + 0.3 * minimum - penalty
        )

    result = (
        float(fitness),
        macro,
        minimum,
        selected_columns
    )

    cache[key] = result

    return result


# =====================================================
# 6-8. Run Genetic Algorithm using reusable GA Core
# =====================================================

run_start = time.perf_counter()

ga_result = run_binary_ga(
    fitness_fn=evaluate,
    chromosome_length=N_GROUPS,
    seed=RANDOM_SEED,
    population_size=POPULATION_SIZE,
    num_generations=NUM_GENERATIONS,
    tournament_size=TOURNAMENT_SIZE,
    crossover_rate=CROSSOVER_RATE,
    mutation_rate=MUTATION_RATE,
    elite_size=ELITE_SIZE,
    patience=PATIENCE,
    min_improvement=MIN_IMPROVEMENT,
)

global_best_chromosome = ga_result["best_chromosome"]
global_best_fitness = ga_result["best_fitness"]
global_best_macro = ga_result["best_metric_1"]
global_best_minimum = ga_result["best_metric_2"]

history = ga_result["history"]
stopped_early = ga_result["stopped_early"]

total_generation_runtime = (
    ga_result["total_generation_runtime_seconds"]
)


# =====================================================
# 9. Final Evaluation
# =====================================================

selected_group_ids = np.flatnonzero(
    global_best_chromosome
)

selected_group_names = [
    group_names[i]
    for i in selected_group_ids
]

selected_indices = np.concatenate([
    group_indices[i]
    for i in selected_group_ids
])

selected_encoded_names = [
    feature_names[i]
    for i in selected_indices
]

final_evaluation_start = time.perf_counter()
final_model = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    class_weight=CLASS_WEIGHT,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

final_model.fit(
    X_train[:, selected_indices],
    y_train
)

final_pred = final_model.predict(
    X_val[:, selected_indices]
)

final_class_f1 = f1_score(
    y_val,
    final_pred,
    labels=classes,
    average=None,
    zero_division=0
)

final_macro = float(final_class_f1.mean())
final_minimum = float(final_class_f1.min())

penalty = (
    LAMBDA * len(selected_group_ids) / N_GROUPS
)

if FITNESS_MODE == "original":

    final_fitness = final_macro - penalty

else:

    final_fitness = (
        final_macro + 0.3 * final_minimum - penalty
    )


total_runtime = (
    ga_result["total_runtime_seconds"]
    + time.perf_counter() - final_evaluation_start
)


print("\n========== FINAL RESULT ==========")

print("Lambda:", LAMBDA)

print("Selected original groups:", len(selected_group_names))

print("Selected encoded columns:", len(selected_indices))

print("Macro-F1:", round(final_macro, 5))

print("Minimum class F1:", round(final_minimum, 5))

print("Fitness:", round(final_fitness, 5))

print("Total runtime (seconds):", round(total_runtime, 2))

print("Early stopped:", stopped_early)

print("Selected features:", selected_group_names)

print(
    "Per-class F1:",
    {
        str(int(c)): round(float(v), 5)
        for c, v in zip(classes, final_class_f1)
    }
)


# =====================================================
# 10. Save Results
# =====================================================

run_name = (
    f"lambda_{LAMBDA}_"
    f"seed{RANDOM_SEED}_"
    f"{FITNESS_MODE}"
)

run_dir = RESULTS_DIR / run_name

run_dir.mkdir(parents=True, exist_ok=True)


result = {

    "seed": RANDOM_SEED,

    "fitness_mode": FITNESS_MODE,

    "lambda": LAMBDA,

    "selected_group_indices": selected_group_ids.tolist(),

    "selected_group_names": selected_group_names,

    "selected_encoded_indices": selected_indices.tolist(),

    "selected_encoded_names": selected_encoded_names,

    "baseline_macro_f1_balanced": float(baseline_macro_f1),

    "best_macro_f1": final_macro,

    "minimum_class_f1": final_minimum,

    "per_class_f1": {
        str(int(c)): float(v)
        for c, v in zip(classes, final_class_f1)
    },

    "best_fitness": float(final_fitness),

    "selected_group_count": int(len(selected_group_names)),

    "selected_encoded_column_count": int(len(selected_indices)),

    "runtime_seconds": float(total_runtime),

    "total_generation_runtime_seconds": float(
        total_generation_runtime
    ),

    "stopped_early": stopped_early,

    "generations_completed": len(history),

    "ga_config": {

        "population_size": POPULATION_SIZE,

        "max_generations": NUM_GENERATIONS,

        "patience": PATIENCE,

        "min_improvement": MIN_IMPROVEMENT,

        "tournament_size": TOURNAMENT_SIZE,

        "crossover": "uniform",

        "crossover_rate": CROSSOVER_RATE,

        "mutation_rate": MUTATION_RATE,

        "elite_size": ELITE_SIZE,

        "lambda": LAMBDA,

        "n_estimators": N_ESTIMATORS,

        "class_weight": CLASS_WEIGHT

    },

    "history": history

}


json_path = (
    run_dir
    / f"ga_result_lambda_{LAMBDA}_seed{RANDOM_SEED}_{FITNESS_MODE}.json"
)

with open(json_path, "w", encoding="utf-8") as f:

    json.dump(
        result,
        f,
        indent=4,
        ensure_ascii=False
    )


np.savez(

    run_dir
    / f"selected_data_lambda_{LAMBDA}_seed{RANDOM_SEED}_{FITNESS_MODE}.npz",

    X_train=X_train[:, selected_indices],

    y_train=y_train,

    X_val=X_val[:, selected_indices],

    y_val=y_val,

    selected_indices=selected_indices,

    selected_group_indices=selected_group_ids

)


print("\nSaved results to:", run_dir)
