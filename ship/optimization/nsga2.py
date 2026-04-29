"""NSGA-II multi-objective evolutionary algorithm."""

from __future__ import annotations

import numpy as np
from typing import Callable, Optional
from dataclasses import dataclass


@dataclass
class Individual:
    """An individual in the evolutionary population."""

    params: np.ndarray
    objectives: list[float]
    rank: int
    crowding_distance: float

    def __init__(self, params: np.ndarray):
        self.params = params
        self.objectives = []
        self.rank = 0
        self.crowding_distance = 0.0


class NSGA2:
    """NSGA-II multi-objective optimizer.

    Minimizes objectives. Works with any number of objectives >= 2.
    """

    def __init__(
        self,
        n_variables: int,
        n_objectives: int,
        bounds: list[tuple[float, float]],
        population_size: int = 100,
        mutation_prob: float = 0.1,
        eta: float = 20.0,
    ):
        """Initialize NSGA-II.

        Parameters
        ----------
        n_variables : int
            Number of decision variables (hull parameters)
        n_objectives : int
            Number of objectives (e.g. Cd, Cl)
        bounds : list of (min, max) tuples
            Variable bounds for each parameter
        population_size : int
            Population size (must be even)
        mutation_prob : float
            Polynomial mutation probability
        eta : float
            Distribution index for SBX crossover and polynomial mutation
        """
        self.n_vars = n_variables
        self.n_obj = n_objectives
        self.bounds = np.array(bounds)
        self.pop_size = population_size if population_size % 2 == 0 else population_size + 1
        self.p_mutation = mutation_prob
        self.eta = eta

    def initialize_population(self) -> list[Individual]:
        """Create initial random population."""
        pop = []
        for _ in range(self.pop_size):
            params = np.random.uniform(self.bounds[:, 0], self.bounds[:, 1])
            ind = Individual(params)
            pop.append(ind)
        return pop

    def evaluate(
        self,
        population: list[Individual],
        fitness_func: Callable[[np.ndarray], list[float]],
    ) -> None:
        """Evaluate fitness for all individuals."""
        for ind in population:
            if not ind.objectives:
                ind.objectives = fitness_func(ind.params)

    def fast_non_dominated_sort(
        self,
        population: list[Individual],
    ) -> list[list[Individual]]:
        """Sort population into Pareto fronts using fast non-dominated sort."""
        fronts = [[]]
        domination_count = [0] * len(population)
        dominated_set = [[] for _ in range(len(population))]

        for i, ind_i in enumerate(population):
            for j, ind_j in enumerate(population):
                if i == j:
                    continue
                if self._dominates(ind_i.objectives, ind_j.objectives):
                    dominated_set[i].append(j)
                elif self._dominates(ind_j.objectives, ind_i.objectives):
                    domination_count[i] += 1

            if domination_count[i] == 0:
                ind_i.rank = 0
                fronts[0].append(ind_i)

        k = 0
        while fronts[k]:
            next_front = []
            for ind_i in fronts[k]:
                for j in dominated_set[self._index(population, ind_i)]:
                    domination_count[j] -= 1
                    if domination_count[j] == 0:
                        ind_j = population[j]
                        ind_j.rank = k + 1
                        next_front.append(ind_j)
            k += 1
            fronts.append(next_front)

        return fronts[:-1]

    def _dominates(self, obj_a: list[float], obj_b: list[float]) -> bool:
        """Check if obj_a dominates obj_b (minimization)."""
        better_in_any = False
        for a, b in zip(obj_a, obj_b):
            if a > b:
                return False
            if a < b:
                better_in_any = True
        return better_in_any

    def _index(self, population: list[Individual], ind: Individual) -> int:
        return population.index(ind)

    def crowding_distance(
        self,
        front: list[Individual],
    ) -> None:
        """Assign crowding distance within a front."""
        n = len(front)
        if n <= 2:
            for ind in front:
                ind.crowding_distance = float("inf")
            return

        for ind in front:
            ind.crowding_distance = 0.0

        for m in range(self.n_obj):
            sorted_front = sorted(front, key=lambda x: x.objectives[m])
            sorted_front[0].crowding_distance = float("inf")
            sorted_front[-1].crowding_distance = float("inf")

            obj_range = sorted_front[-1].objectives[m] - sorted_front[0].objectives[m]
            if obj_range == 0:
                obj_range = 1.0

            for i in range(1, n - 1):
                sorted_front[i].crowding_distance += (
                    sorted_front[i + 1].objectives[m] - sorted_front[i - 1].objectives[m]
                ) / obj_range

    def tournament_select(
        self,
        population: list[Individual],
    ) -> Individual:
        """Binary tournament selection based on rank and crowding distance."""
        candidates = np.random.choice(len(population), 2, replace=False)
        ind_a, ind_b = population[candidates[0]], population[candidates[1]]

        if ind_a.rank < ind_b.rank:
            return ind_a
        if ind_b.rank < ind_a.rank:
            return ind_b
        if ind_a.crowding_distance == float("inf"):
            return ind_a
        if ind_b.crowding_distance == float("inf"):
            return ind_b

        return ind_a if ind_a.crowding_distance > ind_b.crowding_distance else ind_b

    def crossover(
        self,
        parent_a: Individual,
        parent_b: Individual,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Simulated Binary Crossover (SBX)."""
        child_a = parent_a.params.copy()
        child_b = parent_b.params.copy()

        for i in range(self.n_vars):
            if np.random.random() < 0.5:
                if abs(parent_a.params[i] - parent_b.params[i]) > 1e-12:
                    u = np.random.random()
                    if u <= 0.5:
                        beta = (2 * u) ** (1.0 / (self.eta + 1))
                    else:
                        beta = (1 / (2 * (1 - u))) ** (1.0 / (self.eta + 1))

                    child_a[i] = 0.5 * (
                        (1 + beta) * parent_a.params[i] + (1 - beta) * parent_b.params[i]
                    )
                    child_b[i] = 0.5 * (
                        (1 - beta) * parent_a.params[i] + (1 + beta) * parent_b.params[i]
                    )

        return child_a, child_b

    def mutate(self, params: np.ndarray) -> np.ndarray:
        """Polynomial mutation."""
        mutated = params.copy()
        for i in range(self.n_vars):
            if np.random.random() < self.p_mutation:
                u = np.random.random()
                if u < 0.5:
                    delta = (2 * u) ** (1.0 / (self.eta + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - u)) ** (1.0 / (self.eta + 1))

                mutated[i] += delta * (self.bounds[i, 1] - self.bounds[i, 0])
                mutated[i] = np.clip(mutated[i], self.bounds[i, 0], self.bounds[i, 1])

        return mutated

    def create_offspring(
        self,
        population: list[Individual],
    ) -> list[Individual]:
        """Create offspring population via selection, crossover, mutation."""
        offspring = []
        while len(offspring) < self.pop_size:
            parent_a = self.tournament_select(population)
            parent_b = self.tournament_select(population)
            child_a_params, child_b_params = self.crossover(parent_a, parent_b)
            child_a = Individual(self.mutate(child_a_params))
            child_b = Individual(self.mutate(child_b_params))
            offspring.extend([child_a, child_b])

        return offspring[: self.pop_size]

    def select(
        self,
        combined: list[Individual],
    ) -> list[Individual]:
        """Select next generation using non-dominated sorting and crowding."""
        fronts = self.fast_non_dominated_sort(combined)
        for front in fronts:
            self.crowding_distance(front)

        selected = []
        for front in fronts:
            if len(selected) + len(front) <= self.pop_size:
                selected.extend(front)
            else:
                remaining = self.pop_size - len(selected)
                sorted_front = sorted(
                    front,
                    key=lambda x: -x.crowding_distance,
                )
                selected.extend(sorted_front[:remaining])
                break

        return selected

    def run(
        self,
        fitness_func: Callable[[np.ndarray], list[float]],
        generations: int = 100,
        verbose: bool = True,
        callback: Optional[Callable[[int, list[Individual]], None]] = None,
    ) -> list[Individual]:
        """Run NSGA-II optimization.

        Parameters
        ----------
        fitness_func : callable
            Function that takes params (ndarray) and returns list of objectives
        generations : int
            Number of generations
        verbose : bool
            Print progress
        callback : callable, optional
            Called after each generation with (gen, population)

        Returns
        -------
        list[Individual]
            Final population (Pareto front in first front)
        """
        population = self.initialize_population()
        self.evaluate(population, fitness_func)
        fronts = self.fast_non_dominated_sort(population)
        for front in fronts:
            self.crowding_distance(front)

        for gen in range(generations):
            offspring = self.create_offspring(population)
            self.evaluate(offspring, fitness_func)
            combined = population + offspring
            population = self.select(combined)
            fronts = self.fast_non_dominated_sort(population)
            for front in fronts:
                self.crowding_distance(front)

            if verbose and (gen + 1) % 10 == 0:
                front_0 = [i for i in population if i.rank == 0]
                avg_obj = np.mean([i.objectives for i in front_0], axis=0)
                print(f"Gen {gen + 1}: front_size={len(front_0)}, avg_obj={avg_obj}")

            if callback:
                callback(gen + 1, population)

        return population