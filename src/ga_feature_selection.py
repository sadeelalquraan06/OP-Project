import json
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


def build_feature_groups(feature_names):
    """Group encoded columns by their original feature."""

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

    return group_names, group_indices


def ga_select(
    Xtr,
    ytr,
    Xva,
    yva,
    feature_names=None,
    lambda_value=0.05,
    fitness_mode="original",
    seed=GA_SEED,
):
    """
    Genetic Algorithm for grouped feature selection.

    Returns
    -------
    mask : ndarray
        Best chromosome over original feature groups.

    selected_idx : ndarray
        Selected encoded feature indices.

    history : list
        GA generation history.
    """

    if fitness_mode not in ("original", "rareclass"):
        raise ValueError(
            "fitness_mode must be 'original' or 'rareclass'."
        )

    Xtr = np.asarray(Xtr)
    ytr = np.asarray(ytr)
    Xva = np.asarray(Xva)
    yva = np.asarray(yva)

    if Xtr.ndim != 2 or Xva.ndim != 2:
        raise ValueError("Xtr and Xva must be 2D arrays.")

    if Xtr.shape[1] != Xva.shape[1]:
        raise ValueError(
            "Training and validation must have the same feature count."
        )

    if len(Xtr) != len(ytr) or len(Xva) != len(yva):
        raise ValueError("Feature and label lengths do not match.")

    # Load feature names when not explicitly supplied.
    if feature_names is None:

        project_dir = Path(__file__).resolve().parents[1]

        names_path = (
            project_dir
            / "datasets"
            / "splits"
            / "feature_names.json"
        )

        with open(names_path, encoding="utf-8") as f:
            feature_names = json.load(f)

    if len(feature_names) != Xtr.shape[1]:
        raise ValueError(
            "feature_names length does not match Xtr columns."
        )

    group_names, group_indices = build_feature_groups(feature_names)

    n_groups = len(group_names)

    if n_groups == 0:
        raise ValueError("No feature groups were found.")

    classes = np.unique(ytr)
    cache = {}

    mutation_rate = GA_MUTATION_FACTOR / n_groups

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
            n_estimators=RF_N_ESTIMATORS,
            class_weight=RF_CLASS_WEIGHT,
            random_state=seed,
            n_jobs=-1,
        )

        model.fit(Xtr[:, selected_columns], ytr)

        pred = model.predict(Xva[:, selected_columns])

        class_f1 = f1_score(
            yva,
            pred,
            labels=classes,
            average=None,
            zero_division=0,
        )

        macro = float(class_f1.mean())
        minimum = float(class_f1.min())

        penalty = (
            lambda_value * len(selected_groups) / n_groups
        )

        if fitness_mode == "original":
            fitness = macro - penalty
        else:
            fitness = macro + 0.3 * minimum - penalty

        result = (float(fitness), macro, minimum)

        cache[key] = result

        return result

    result = run_binary_ga(
        fitness_fn=evaluate,
        chromosome_length=n_groups,
        seed=seed,
        population_size=GA_POPULATION_SIZE,
        num_generations=GA_NUM_GENERATIONS,
        tournament_size=GA_TOURNAMENT_SIZE,
        crossover_rate=GA_CROSSOVER_RATE,
        mutation_rate=mutation_rate,
        elite_size=GA_ELITE_SIZE,
        patience=GA_PATIENCE,
        min_improvement=GA_MIN_IMPROVEMENT,
    )

    best_mask = result["best_chromosome"]

    selected_group_ids = np.flatnonzero(best_mask)

    selected_idx = np.concatenate([
        group_indices[i]
        for i in selected_group_ids
    ])

    return best_mask, selected_idx, result["history"]
