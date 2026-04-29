"""Tests for NSGA-II optimizer."""

import pytest
import numpy as np
from ship.optimization.nsga2 import NSGA2, Individual


def sphere_function(x):
    """Minimize sum of squares."""
    return [sum(x**2)]


def test_nsga2_init():
    bounds = [(0, 1)] * 5
    opt = NSGA2(n_variables=5, n_objectives=1, bounds=bounds, population_size=10)
    assert opt.n_vars == 5
    assert opt.n_obj == 1
    assert opt.pop_size == 10


def test_initialize_population():
    bounds = [(0, 1)] * 3
    opt = NSGA2(n_variables=3, n_objectives=1, bounds=bounds, population_size=10)
    pop = opt.initialize_population()
    assert len(pop) == 10
    for ind in pop:
        assert len(ind.params) == 3
        assert np.all(ind.params >= 0) and np.all(ind.params <= 1)


def test_evaluate():
    bounds = [(0, 1)] * 3
    opt = NSGA2(n_variables=3, n_objectives=1, bounds=bounds, population_size=5)

    def fitness(params):
        return [np.sum(params**2)]

    pop = opt.initialize_population()
    opt.evaluate(pop, fitness)
    for ind in pop:
        assert len(ind.objectives) == 1
        assert ind.objectives[0] >= 0


def test_fast_non_dominated_sort():
    bounds = [(0, 1)] * 2
    opt = NSGA2(n_variables=2, n_objectives=2, bounds=bounds, population_size=10)

    pop = opt.initialize_population()
    for i, ind in enumerate(pop):
        ind.objectives = [float(i % 3), float((i + 1) % 3)]

    fronts = opt.fast_non_dominated_sort(pop)
    assert len(fronts) >= 1
    assert len(fronts[0]) >= 1


def test_crowding_distance():
    bounds = [(0, 1)] * 2
    opt = NSGA2(n_variables=2, n_objectives=2, bounds=bounds, population_size=5)
    pop = opt.initialize_population()
    for ind in pop:
        ind.objectives = list(np.random.rand(2))
    opt.crowding_distance(pop)
    for ind in pop:
        assert ind.crowding_distance >= 0


def test_crossover():
    bounds = [(0, 1)] * 5
    opt = NSGA2(n_variables=5, n_objectives=1, bounds=bounds, population_size=10)
    parent_a = Individual(np.array([0.1, 0.2, 0.3, 0.4, 0.5]))
    parent_b = Individual(np.array([0.9, 0.8, 0.7, 0.6, 0.5]))
    child_a, child_b = opt.crossover(parent_a, parent_b)
    assert child_a.shape == (5,)
    assert child_b.shape == (5,)


def test_mutate():
    bounds = [(0, 1)] * 5
    opt = NSGA2(n_variables=5, n_objectives=1, bounds=bounds, population_size=10)
    params = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    mutated = opt.mutate(params)
    assert mutated.shape == (5,)
    assert np.all(mutated >= 0) and np.all(mutated <= 1)


def test_run():
    bounds = [(0, 1)] * 3
    opt = NSGA2(n_variables=3, n_objectives=1, bounds=bounds, population_size=20)

    def fitness(params):
        return [np.sum(params**2)]

    pop = opt.run(fitness, generations=5, verbose=False)
    assert len(pop) == 20


def test_individual_pareto_sorting():
    bounds = [(0, 1)] * 2
    opt = NSGA2(n_variables=2, n_objectives=2, bounds=bounds, population_size=8)
    pop = opt.initialize_population()

    def fitness(params):
        return list(params)

    opt.evaluate(pop, fitness)
    fronts = opt.fast_non_dominated_sort(pop)
    assert all(ind.rank >= 0 for ind in pop)