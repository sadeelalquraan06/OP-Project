import time
import numpy as np


def run_binary_ga(
    fitness_fn,
    chromosome_length,
    seed=42,
    population_size=30,
    num_generations=30,
    tournament_size=3,
    crossover_rate=0.8,
    mutation_rate=None,
    elite_size=2,
    patience=7,
    min_improvement=1e-4,
    verbose=True,
):
    """
    Generic Binary Genetic Algorithm.

    Parameters
    ----------
    fitness_fn : callable
        Evaluates one chromosome and returns:
        (fitness, metric_1, metric_2, ...)

        The first value must be the fitness score.
        The second and third values are optional metrics.

    chromosome_length : int
        Number of genes in each chromosome.

    Returns
    -------
    dict
        Best chromosome, fitness, metrics, history,
        runtime, and early-stopping information.
    """

    if chromosome_length < 1:
        raise ValueError("chromosome_length must be at least 1.")

    if population_size < 2 or population_size % 2 != 0:
        raise ValueError(
            "population_size must be an even number greater than 1."
        )

    if not 1 <= tournament_size <= population_size:
        raise ValueError("Invalid tournament_size.")

    if not 1 <= elite_size <= population_size:
        raise ValueError("Invalid elite_size.")

    if num_generations < 1:
        raise ValueError("num_generations must be at least 1.")

    if patience < 1:
        raise ValueError("patience must be at least 1.")

    if mutation_rate is None:
        mutation_rate = 1.0 / chromosome_length

    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between 0 and 1.")

    rng = np.random.default_rng(seed)

    # Initial Population
    p = rng.uniform(
        0.2,
        0.8,
        size=(population_size, 1)
    )

    population = (
        rng.random((population_size, chromosome_length)) < p
    ).astype(int)

    for chromosome in population:
        if chromosome.sum() == 0:
            chromosome[rng.integers(0, chromosome_length)] = 1

    def evaluate(chromosome):
        result = fitness_fn(chromosome)

        if not isinstance(result, (tuple, list, np.ndarray)):
            return float(result), 0.0, 0.0

        fitness = float(result[0])
        metric_1 = float(result[1]) if len(result) > 1 else 0.0
        metric_2 = float(result[2]) if len(result) > 2 else 0.0

        return fitness, metric_1, metric_2

    def evaluate_population(current_population):
        fitness_scores = np.zeros(population_size)
        metric_1_scores = np.zeros(population_size)
        metric_2_scores = np.zeros(population_size)

        for i, chromosome in enumerate(current_population):
            (
                fitness_scores[i],
                metric_1_scores[i],
                metric_2_scores[i],
            ) = evaluate(chromosome)

        return fitness_scores, metric_1_scores, metric_2_scores

    fitness_scores, metric_1_scores, metric_2_scores = (
        evaluate_population(population)
    )

    best_i = int(np.argmax(fitness_scores))

    global_best_chromosome = population[best_i].copy()
    global_best_fitness = float(fitness_scores[best_i])
    global_best_metric_1 = float(metric_1_scores[best_i])
    global_best_metric_2 = float(metric_2_scores[best_i])

    history = [{
        "generation": 1,
        "best_fitness": global_best_fitness,
        "mean_fitness": float(fitness_scores.mean()),
        "global_best_fitness": global_best_fitness,
        "global_best_macro_f1": global_best_metric_1,
        "global_best_minimum_class_f1": global_best_metric_2,
        "selected_groups": int(global_best_chromosome.sum()),
        "generation_runtime_seconds": None,
        "cumulative_runtime_seconds": 0.0
    }]

    # Genetic Algorithm
    run_start = time.perf_counter()
    total_generation_runtime = 0.0
    no_improvement = 0
    stopped_early = False

    for generation in range(2, num_generations + 1):

        gen_start = time.perf_counter()

        # Tournament Selection
        parents = []

        for _ in range(population_size):

            competitors = rng.choice(
                population_size,
                tournament_size,
                replace=False
            )

            winner = competitors[
                np.argmax(fitness_scores[competitors])
            ]

            parents.append(population[winner].copy())

        parents = np.asarray(parents)

        # Uniform Crossover
        offspring = []

        for i in range(0, population_size, 2):

            p1 = parents[i]
            p2 = parents[i + 1]

            if rng.random() < crossover_rate:

                mask = rng.random(chromosome_length) < 0.5

                c1 = np.where(mask, p1, p2)
                c2 = np.where(mask, p2, p1)

            else:
                c1 = p1.copy()
                c2 = p2.copy()

            offspring.extend([c1, c2])

        offspring = np.asarray(offspring, dtype=int)

        # Mutation
        for child in offspring:

            mask = rng.random(chromosome_length) < mutation_rate
            child[mask] = 1 - child[mask]

            if child.sum() == 0:
                child[rng.integers(0, chromosome_length)] = 1

        # Evaluate Offspring
        new_fitness, new_metric_1, new_metric_2 = (
            evaluate_population(offspring)
        )

        # Elitism
        elite_ids = np.argsort(fitness_scores)[-elite_size:]
        worst_ids = np.argsort(new_fitness)[:elite_size]

        offspring[worst_ids] = population[elite_ids]

        new_fitness[worst_ids] = fitness_scores[elite_ids]
        new_metric_1[worst_ids] = metric_1_scores[elite_ids]
        new_metric_2[worst_ids] = metric_2_scores[elite_ids]

        # Update Global Best
        gen_best_i = int(np.argmax(new_fitness))
        gen_best_fitness = float(new_fitness[gen_best_i])

        if gen_best_fitness > global_best_fitness + min_improvement:

            global_best_fitness = gen_best_fitness
            global_best_chromosome = offspring[gen_best_i].copy()
            global_best_metric_1 = float(new_metric_1[gen_best_i])
            global_best_metric_2 = float(new_metric_2[gen_best_i])

            no_improvement = 0

        else:
            no_improvement += 1

        # Runtime and History
        gen_runtime = time.perf_counter() - gen_start
        total_generation_runtime += gen_runtime

        cumulative = time.perf_counter() - run_start

        history.append({
            "generation": generation,
            "best_fitness": float(new_fitness.max()),
            "mean_fitness": float(new_fitness.mean()),
            "global_best_fitness": global_best_fitness,
            "global_best_macro_f1": global_best_metric_1,
            "global_best_minimum_class_f1": global_best_metric_2,
            "selected_groups_global_best": int(
                global_best_chromosome.sum()
            ),
            "generation_runtime_seconds": gen_runtime,
            "cumulative_runtime_seconds": cumulative,
            "no_improvement_generations": no_improvement
        })

        population = offspring.copy()
        fitness_scores = new_fitness
        metric_1_scores = new_metric_1
        metric_2_scores = new_metric_2

        if verbose:
            print(
                f"Gen {generation:02d} | "
                f"gen best={gen_best_fitness:.5f} | "
                f"global best={global_best_fitness:.5f} | "
                f"groups={int(global_best_chromosome.sum())} | "
                f"time={gen_runtime:.1f}s | "
                f"patience={no_improvement}/{patience}"
            )

        # Early Stopping
        if no_improvement >= patience:

            stopped_early = True

            if verbose:
                print("Early stopping triggered.")

            break

    total_runtime = time.perf_counter() - run_start

    return {
        "best_chromosome": global_best_chromosome,
        "best_fitness": global_best_fitness,
        "best_metric_1": global_best_metric_1,
        "best_metric_2": global_best_metric_2,
        "history": history,
        "total_runtime_seconds": total_runtime,
        "total_generation_runtime_seconds": total_generation_runtime,
        "stopped_early": stopped_early,
        "generations_completed": len(history),
    }
