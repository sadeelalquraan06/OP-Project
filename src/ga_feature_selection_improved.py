
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

# =====================================================
# 1. Arguments and Configuration
# =====================================================

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--fitness-mode",
    choices=["original", "rareclass"],
    default="original"
)
args = parser.parse_args()

RANDOM_SEED = args.seed
FITNESS_MODE = args.fitness_mode

LAMBDA = 0.1
POPULATION_SIZE = 30
NUM_GENERATIONS = 30
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
ELITE_SIZE = 2

PATIENCE = 7
MIN_IMPROVEMENT = 1e-4

N_ESTIMATORS = 50
CLASS_WEIGHT = "balanced_subsample"

# =====================================================
# 2. Project Paths and Data
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "datasets" / "splits"
RESULTS_DIR = PROJECT_DIR / "results" / "part2" / "improved"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

with open(DATA_DIR / "feature_names.json", encoding="utf-8") as f:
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

assert N_GROUPS == 41, f"Expected 41 groups, found {N_GROUPS}"

assert POPULATION_SIZE % 2 == 0
assert ELITE_SIZE < POPULATION_SIZE

MUTATION_RATE = 2 / N_GROUPS

classes = np.unique(y_train)

print("Data:", X_train.shape, X_val.shape)
print("Encoded features:", N_FEATURES)
print("Original groups:", N_GROUPS)
print("GA seed:", RANDOM_SEED)
print("Fitness:", FITNESS_MODE)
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

    selected_columns = np.concatenate([
        group_indices[i]
        for i in selected_groups
    ])

    key = tuple(chromosome.tolist())

    if key in cache:
        return cache[key]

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
# 6. Initial Population
# =====================================================

rng = np.random.default_rng(RANDOM_SEED)

# Different inclusion probability for each chromosome

p = rng.uniform(
    0.2,
    0.8,
    size=(POPULATION_SIZE, 1)
)

population = (
    rng.random((POPULATION_SIZE, N_GROUPS)) < p
).astype(int)

for chromosome in population:

    if chromosome.sum() == 0:

        chromosome[
            rng.integers(0, N_GROUPS)
        ] = 1


print("\nInitial population shape:", population.shape)

print(
    "Initial selected-group counts:",
    population.sum(axis=1).tolist()
)

# =====================================================
# 7. Evaluate Initial Population
# =====================================================

fitness_scores = np.zeros(POPULATION_SIZE)
macro_scores = np.zeros(POPULATION_SIZE)
minimum_scores = np.zeros(POPULATION_SIZE)

for i, chromosome in enumerate(population):

    (
        fitness_scores[i],
        macro_scores[i],
        minimum_scores[i],
        _
    ) = evaluate(chromosome)


best_i = int(np.argmax(fitness_scores))

global_best_chromosome = population[best_i].copy()

global_best_fitness = float(fitness_scores[best_i])
global_best_macro = float(macro_scores[best_i])
global_best_minimum = float(minimum_scores[best_i])


history = [{
    "generation": 1,
    "best_fitness": global_best_fitness,
    "mean_fitness": float(fitness_scores.mean()),
    "global_best_fitness": global_best_fitness,
    "global_best_macro_f1": global_best_macro,
    "global_best_minimum_class_f1": global_best_minimum,
    "selected_groups": int(global_best_chromosome.sum()),
    "generation_runtime_seconds": None,
    "cumulative_runtime_seconds": 0.0,
}]


# =====================================================
# 8. Genetic Algorithm
# =====================================================

run_start = time.perf_counter()

total_generation_runtime = 0.0

no_improvement = 0
stopped_early = False


for generation in range(2, NUM_GENERATIONS + 1):

    gen_start = time.perf_counter()

    # -----------------------------
    # Tournament Selection
    # -----------------------------

    parents = []

    for _ in range(POPULATION_SIZE):

        competitors = rng.choice(
            POPULATION_SIZE,
            TOURNAMENT_SIZE,
            replace=False
        )

        winner = competitors[
            np.argmax(fitness_scores[competitors])
        ]

        parents.append(
            population[winner].copy()
        )

    parents = np.asarray(parents)

    # -----------------------------
    # Uniform Crossover
    # -----------------------------

    offspring = []

    for i in range(0, POPULATION_SIZE, 2):

        p1 = parents[i]
        p2 = parents[i + 1]

        if rng.random() < CROSSOVER_RATE:

            mask = rng.random(N_GROUPS) < 0.5

            c1 = np.where(mask, p1, p2)
            c2 = np.where(mask, p2, p1)

        else:

            c1 = p1.copy()
            c2 = p2.copy()

        offspring.extend([c1, c2])

    offspring = np.asarray(
        offspring,
        dtype=int
    )

    # -----------------------------
    # Mutation
    # -----------------------------

    for child in offspring:

        mask = (
            rng.random(N_GROUPS) < MUTATION_RATE
        )

        child[mask] = 1 - child[mask]

        if child.sum() == 0:

            child[
                rng.integers(0, N_GROUPS)
            ] = 1

    # -----------------------------
    # Evaluate Offspring
    # -----------------------------

    new_fitness = np.zeros(POPULATION_SIZE)
    new_macro = np.zeros(POPULATION_SIZE)
    new_minimum = np.zeros(POPULATION_SIZE)

    for i, chromosome in enumerate(offspring):

        (
            new_fitness[i],
            new_macro[i],
            new_minimum[i],
            _
        ) = evaluate(chromosome)

    # -----------------------------
    # Elitism
    # -----------------------------

    elite_ids = np.argsort(
        fitness_scores
    )[-ELITE_SIZE:]

    worst_ids = np.argsort(
        new_fitness
    )[:ELITE_SIZE]

    offspring[worst_ids] = population[elite_ids]

    new_fitness[worst_ids] = fitness_scores[elite_ids]
    new_macro[worst_ids] = macro_scores[elite_ids]
    new_minimum[worst_ids] = minimum_scores[elite_ids]

    # -----------------------------
    # Update Global Best
    # -----------------------------

    gen_best_i = int(np.argmax(new_fitness))

    gen_best_fitness = float(
        new_fitness[gen_best_i]
    )

    if (
        gen_best_fitness
        > global_best_fitness + MIN_IMPROVEMENT
    ):

        global_best_fitness = gen_best_fitness

        global_best_chromosome = (
            offspring[gen_best_i].copy()
        )

        global_best_macro = float(
            new_macro[gen_best_i]
        )

        global_best_minimum = float(
            new_minimum[gen_best_i]
        )

        no_improvement = 0

    else:

        no_improvement += 1

    # -----------------------------
    # Runtime and History
    # -----------------------------

    gen_runtime = (
        time.perf_counter() - gen_start
    )

    total_generation_runtime += gen_runtime

    cumulative = (
        time.perf_counter() - run_start
    )

    history.append({

        "generation": generation,

        "best_fitness": float(new_fitness.max()),

        "mean_fitness": float(new_fitness.mean()),

        "global_best_fitness": global_best_fitness,

        "global_best_macro_f1": global_best_macro,

        "global_best_minimum_class_f1": global_best_minimum,

        "selected_groups_global_best": int(
            global_best_chromosome.sum()
        ),

        "generation_runtime_seconds": gen_runtime,

        "cumulative_runtime_seconds": cumulative,

        "no_improvement_generations": no_improvement,

    })

    population = offspring.copy()

    fitness_scores = new_fitness
    macro_scores = new_macro
    minimum_scores = new_minimum

    print(
        f"Gen {generation:02d} | "
        f"gen best={gen_best_fitness:.5f} | "
        f"global best={global_best_fitness:.5f} | "
        f"groups={int(global_best_chromosome.sum())} | "
        f"time={gen_runtime:.1f}s | "
        f"patience={no_improvement}/{PATIENCE}"
    )

    # -----------------------------
    # Early Stopping
    # -----------------------------

    if no_improvement >= PATIENCE:

        stopped_early = True

        print("Early stopping triggered.")

        break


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
    time.perf_counter() - run_start
)


print("\n========== FINAL RESULT ==========")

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

run_name = f"seed{RANDOM_SEED}_{FITNESS_MODE}"

run_dir = RESULTS_DIR / run_name

run_dir.mkdir(parents=True, exist_ok=True)


result = {

    "seed": RANDOM_SEED,

    "fitness_mode": FITNESS_MODE,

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

        "class_weight": CLASS_WEIGHT,

    },

    "history": history,

}


json_path = (
    run_dir
    / f"ga_result_seed{RANDOM_SEED}_{FITNESS_MODE}.json"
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
    / f"selected_data_seed{RANDOM_SEED}_{FITNESS_MODE}.npz",

    X_train=X_train[:, selected_indices],

    y_train=y_train,

    X_val=X_val[:, selected_indices],

    y_val=y_val,

    selected_indices=selected_indices,

    selected_group_indices=selected_group_ids,

)


print("\nSaved results to:", run_dir)
