
import numpy as np
import json
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =====================================================
# 1. Project Paths and Configuration
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "datasets" / "splits"
RESULTS_DIR = PROJECT_DIR / "results" / "part2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.1

POPULATION_SIZE = 10
NUM_GENERATIONS = 10

TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
ELITE_SIZE = 2

import sys

RANDOM_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42


# =====================================================
# 2. Load Preprocessed Data
# =====================================================

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

with open(DATA_DIR / "feature_names.json", "r") as f:
    feature_names = json.load(f)

N_FEATURES = X_train.shape[1]

assert len(feature_names) == N_FEATURES

assert POPULATION_SIZE % 2 == 0, (
    "Population size must be even for this crossover implementation."
)

assert ELITE_SIZE < POPULATION_SIZE

print("Data loaded successfully!")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Number of encoded features:", N_FEATURES)
print("Number of feature names:", len(feature_names))
print("Classes:", np.unique(y_train))


# =====================================================
# 3. Group Encoded Features into Original Features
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


# Convert groups into lists for the Genetic Algorithm

group_names = list(groups.keys())

group_indices = [
    np.array(groups[name])
    for name in group_names
]

N_GROUPS = len(group_names)


# Verify grouping

assert N_GROUPS == 41
assert sum(len(indices) for indices in group_indices) == N_FEATURES

print("\n========== FEATURE GROUPS ==========")

for name, indices in zip(group_names, group_indices):
    print(f"{name}: {len(indices)} columns")

print("\nTotal Original Features:", N_GROUPS)
print("Total Encoded Columns:", N_FEATURES)
print("Grouping checks passed!")


# =====================================================
# 4. Baseline: Random Forest Using All Features
# =====================================================

baseline_model = RandomForestClassifier(
    n_estimators=50,
    random_state=RANDOM_SEED,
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

print("\n========== BASELINE RESULTS ==========")
print("Number of Features:", N_FEATURES)
print("Baseline Macro-F1:", round(baseline_f1, 4))


# =====================================================
# 5. Fitness Evaluation with Cache
# =====================================================

cache = {}


def evaluate(chromosome, seed=RANDOM_SEED):

    key = (tuple(chromosome), seed)

    if key in cache:
        return cache[key]

    # Find selected groups
    selected_group_indices = np.where(chromosome == 1)[0]

    if len(selected_group_indices) == 0:
        raise ValueError("Chromosome must select at least one group.")

    # Expand selected groups into encoded column indices
    selected_indices = np.concatenate([
        group_indices[i] for i in selected_group_indices
    ])

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=50,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(
        X_train[:, selected_indices],
        y_train
    )

    predictions = model.predict(
        X_val[:, selected_indices]
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    # Penalize the number of selected original features
    penalty = LAMBDA * (
        len(selected_group_indices) / N_GROUPS
    )

    fitness = f1 - penalty

    cache[key] = (fitness, f1)

    return fitness, f1


# =====================================================
# 6. Create Initial Population
# =====================================================

rng = np.random.default_rng(RANDOM_SEED)

MUTATION_RATE = 1 / N_GROUPS

population = rng.integers(
    low=0,
    high=2,
    size=(POPULATION_SIZE, N_GROUPS)
)

# Make sure every chromosome selects at least one group
for chromosome in population:

    if chromosome.sum() == 0:
        chromosome[rng.integers(0, N_GROUPS)] = 1


print("\nInitial Population:")
print("Population shape:", population.shape)

for i, chromosome in enumerate(population):

    print(
        f"Chromosome {i + 1}: "
        f"{int(chromosome.sum())} selected groups"
    )


# =====================================================
# 7. Evaluate Initial Population
# =====================================================

fitness_scores = []

print("\n========== INITIAL POPULATION EVALUATION ==========")

for i, chromosome in enumerate(population):

    fitness, f1 = evaluate(chromosome)

    fitness_scores.append(fitness)

    selected_count = int(chromosome.sum())

    penalty = LAMBDA * (
        selected_count / N_GROUPS
    )

    print(f"\nChromosome {i + 1}")
    print("Selected Groups:", selected_count)
    print("Macro-F1:", round(f1, 4))
    print("Penalty:", round(penalty, 4))
    print("Fitness:", round(fitness, 4))


fitness_scores = np.array(fitness_scores)

best_index = np.argmax(fitness_scores)

global_best_chromosome = population[best_index].copy()
global_best_fitness = fitness_scores[best_index]

print("\nBest Initial Chromosome:", best_index + 1)
print("Best Initial Fitness:", round(global_best_fitness, 4))


# =====================================================
# 8. Initialize GA History
# =====================================================

history = []

history.append({
    "gen": 1,
    "best": float(fitness_scores.max()),
    "mean": float(fitness_scores.mean()),
    "n_groups": int(
        population[np.argmax(fitness_scores)].sum()
    )
})

print("\nGeneration 1")
print("Best Fitness:", round(global_best_fitness, 4))
print(
    "Selected Groups:",
    int(global_best_chromosome.sum())
)


# =====================================================
# 9. Run Genetic Algorithm
# =====================================================

for generation in range(2, NUM_GENERATIONS + 1):

    # -----------------------------
    # Selection: Tournament
    # -----------------------------

    parents = []

    for i in range(POPULATION_SIZE):

        competitors = rng.choice(
            POPULATION_SIZE,
            size=TOURNAMENT_SIZE,
            replace=False
        )

        competitors_fitness = fitness_scores[competitors]

        winner_index = competitors[
            np.argmax(competitors_fitness)
        ]

        parents.append(population[winner_index].copy())

    parents = np.array(parents)


    # -----------------------------
    # Crossover: Single Point
    # -----------------------------

    offspring = []

    for i in range(0, POPULATION_SIZE, 2):

        parent1 = parents[i]
        parent2 = parents[i + 1]

        if rng.random() < CROSSOVER_RATE:

            point = rng.integers(1, N_GROUPS)

            child1 = np.concatenate([
                parent1[:point],
                parent2[point:]
            ])

            child2 = np.concatenate([
                parent2[:point],
                parent1[point:]
            ])

        else:

            child1 = parent1.copy()
            child2 = parent2.copy()

        offspring.append(child1)
        offspring.append(child2)

    offspring = np.array(offspring)


    # -----------------------------
    # Mutation
    # -----------------------------

    for child in offspring:

        mutation_mask = (
            rng.random(N_GROUPS) < MUTATION_RATE
        )

        child[mutation_mask] = 1 - child[mutation_mask]

        if child.sum() == 0:
            child[rng.integers(0, N_GROUPS)] = 1


    # -----------------------------
    # Evaluate Offspring
    # -----------------------------

    new_fitness_scores = []

    for chromosome in offspring:

        fitness, f1 = evaluate(chromosome)

        new_fitness_scores.append(fitness)

    new_fitness_scores = np.array(new_fitness_scores)


    # -----------------------------
    # Elitism
    # Keep Best 2 from Previous Population
    # -----------------------------

    elite_indices = np.argsort(fitness_scores)[-ELITE_SIZE:]

    elites = population[elite_indices].copy()
    elite_fitness = fitness_scores[elite_indices].copy()

    worst_indices = np.argsort(new_fitness_scores)[:ELITE_SIZE]

    offspring[worst_indices] = elites
    new_fitness_scores[worst_indices] = elite_fitness


    # -----------------------------
    # Update Global Best
    # -----------------------------

    generation_best_index = np.argmax(new_fitness_scores)

    generation_best_fitness = (
        new_fitness_scores[generation_best_index]
    )

    if generation_best_fitness > global_best_fitness:

        global_best_fitness = generation_best_fitness

        global_best_chromosome = (
            offspring[generation_best_index].copy()
        )


    # -----------------------------
    # Record Generation History
    # -----------------------------

    history.append({
        "gen": generation,
        "best": float(new_fitness_scores.max()),
        "mean": float(new_fitness_scores.mean()),
        "n_groups": int(
            offspring[generation_best_index].sum()
        )
    })


    # -----------------------------
    # Move to Next Generation
    # -----------------------------

    population = offspring.copy()
    fitness_scores = new_fitness_scores.copy()


    print(f"\nGeneration {generation}")
    print(
        "Best Fitness:",
        round(generation_best_fitness, 4)
    )
    print(
        "Selected Groups:",
        int(offspring[generation_best_index].sum())
    )
    print(
        "Global Best Fitness:",
        round(global_best_fitness, 4)
    )


# =====================================================
# 10. Final Result
# =====================================================

selected_group_indices = np.where(
    global_best_chromosome == 1
)[0]

# Get selected original feature names
selected_group_names = [
    group_names[index]
    for index in selected_group_indices
]

# Expand selected groups into encoded column indices
selected_indices = np.concatenate([
    group_indices[index]
    for index in selected_group_indices
])

# Get encoded feature names
best_feature_names = [
    feature_names[index]
    for index in selected_indices
]

print("\n========== FINAL RESULT ==========")

print("Global Best Fitness:", round(global_best_fitness, 4))

print("Selected Original Features:", len(selected_group_names))

print("Selected Encoded Columns:", len(selected_indices))

print("\nSelected Original Feature Groups:")

for name in selected_group_names:
    print(name)

print("\nSelected Encoded Columns:")

for name in best_feature_names:
    print(name)


# =====================================================
# 11. Final Evaluation of Global Best
# =====================================================

final_fitness, final_f1 = evaluate(
    global_best_chromosome
)

final_penalty = LAMBDA * (
    len(selected_group_indices) / N_GROUPS
)

print("\n========== GLOBAL BEST EVALUATION ==========")

print("Selected Original Features:", len(selected_group_names))
print("Selected Encoded Columns:", len(selected_indices))
print("Macro-F1:", round(final_f1, 4))
print("Penalty:", round(final_penalty, 4))
print("Fitness:", round(final_fitness, 4))

# Create a separate folder for each GA seed

SEED_RESULTS_DIR = (
    RESULTS_DIR / "stability" / f"seed_{RANDOM_SEED}"
)

SEED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Saving results for seed:", RANDOM_SEED)
print("Output directory:", SEED_RESULTS_DIR)

# =====================================================
# 12. Save GA Results to JSON
# =====================================================

ga_results = {

    "selected_group_indices": selected_group_indices.tolist(),

    "selected_group_names": selected_group_names,

    "selected_encoded_indices": selected_indices.tolist(),

    "selected_encoded_names": best_feature_names,

    "baseline_macro_f1": float(baseline_f1),

    "best_macro_f1": float(final_f1),

    "best_fitness": float(final_fitness),

    "selected_group_count": int(len(selected_group_names)),

    "original_group_count": int(N_GROUPS),

    "selected_encoded_column_count": int(len(selected_indices)),

    "original_encoded_column_count": int(N_FEATURES),

    "ga_config": {
        "population_size": POPULATION_SIZE,
        "generations": NUM_GENERATIONS,
        "tournament_size": TOURNAMENT_SIZE,
        "crossover_rate": CROSSOVER_RATE,
        "mutation_rate": MUTATION_RATE,
        "elite_size": ELITE_SIZE,
        "lambda": LAMBDA,
        "random_seed": RANDOM_SEED,
        "classifier": "RandomForestClassifier",
        "n_estimators": 50,
        "evaluation_metric": "Macro-F1",
        "chromosome_length": N_GROUPS,
        "selection_unit": "Original feature groups"
    },

    "history": history
}

with open(SEED_RESULTS_DIR / "ga_result.json", "w") as f:

    json.dump(
        ga_results,
        f,
        indent=4,
        ensure_ascii=False
    )



# =====================================================
# 13. Save Selected Feature Dataset
# =====================================================

X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]

np.savez(
    SEED_RESULTS_DIR / "selected_data.npz",

    X_train=X_train_selected,
    y_train=y_train,

    X_val=X_val_selected,
    y_val=y_val,

    selected_indices=selected_indices,
    selected_group_indices=selected_group_indices
)


# =====================================================
# 14. Saving Summary
# =====================================================

print("\n========== SAVING COMPLETED ==========")

print("Results saved in:", SEED_RESULTS_DIR)
print("GA results: ga_result.json")
print("Selected dataset: selected_data.npz")

print("\nSelected Original Groups:", len(selected_group_names))
print("Selected Encoded Columns:", len(selected_indices))

print("\nSelected Training Shape:", X_train_selected.shape)
print("Selected Validation Shape:", X_val_selected.shape)
