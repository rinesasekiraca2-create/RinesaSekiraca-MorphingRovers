"""The challenge code must keep producing the fitness values of the official evaluator."""

import numpy as np
import pytest
import torch

from morphing_rovers.chromosome import CHROMOSOME_SIZE, load_chromosome
from morphing_rovers.udp import (
    CENTRE_MIN,
    MASK_CENTRES,
    NUM_BIASES,
    NUM_WEIGHTS,
    SCENARIO_POSITIONS,
    Record,
    Rover,
    get_bounds,
    velocity_function,
)

# Per-scenario fitness of the example chromosome of the challenge, computed with the original code (NumPy 1.26).
LEGACY_SCENARIO_FITNESS = {0: 4.86532, 14: 18.061377, 19: 36.645378}
# Fitness of the best chromosome (seed 16) over the 30 scenarios, as reported by its Kaggle run (4 decimals).
SEED_16_FITNESS = 1.6694


def test_problem_dimensions(udp):
    lower, upper = get_bounds()
    assert (NUM_BIASES, NUM_WEIGHTS) == (146, 18496)
    assert len(lower) == len(upper) == len(udp.example()) == CHROMOSOME_SIZE == 19133
    assert all(lower[c] == CENTRE_MIN for c in MASK_CENTRES)
    assert udp.get_bounds() == (lower, upper)


def test_velocity_function():
    view = torch.rand(11, 11) + 0.5
    assert velocity_function(view, view).item() == pytest.approx(1.0)
    assert 0 < velocity_function(torch.randn(11, 11), view).item() < 1


def test_best_chromosome_is_within_the_bounds_of_the_challenge(solution):
    lower, upper = get_bounds()
    assert solution.shape == (CHROMOSOME_SIZE,)
    assert np.all(solution >= lower) and np.all(solution <= upper)
    assert np.all(solution[-7:] == np.round(solution[-7:]))


def test_rover_chromosome_round_trip(solution):
    np.testing.assert_allclose(Rover(solution).chromosome, solution, rtol=1e-6)


@pytest.mark.parametrize("scenario", LEGACY_SCENARIO_FITNESS)
def test_scenario_fitness_matches_legacy(udp, scenario):
    assert udp.fitness(udp.example(), [scenario])[0] == pytest.approx(LEGACY_SCENARIO_FITNESS[scenario], abs=1e-5)


def test_fitness_of_subset_is_mean_of_scenarios(udp, solution):
    expected = np.mean([udp.fitness(solution, [s])[0] for s in (0, 19)])
    assert udp.fitness(solution, [0, 19])[0] == pytest.approx(expected, abs=1e-5)


def test_scenarios_are_independent_of_previous_runs(udp, solution):
    rover = Rover(solution)
    first = udp.run_single_scenario(rover, 3, 4)
    udp.run_single_scenario(rover, 0, 0)
    assert udp.run_single_scenario(rover, 3, 4) == first
    assert SCENARIO_POSITIONS[3][4].tolist() == pytest.approx([2380.0, 2123.6, 2598.4, 2006.0])


def test_on_step_hook_sees_every_step_before_the_update(udp, solution):
    seen, record = [], Record()
    rover = Rover(solution)
    result = udp.run_single_scenario(rover, 0, 1, record, on_step=lambda r, *_: seen.append(r.position.tolist()))
    assert result == udp.run_single_scenario(Rover(solution), 0, 1)
    trajectory = np.stack([record[0][1]["x"], record[0][1]["y"]], axis=1)
    np.testing.assert_array_equal(seen, trajectory[:-1])


def test_pretty_marks_skipped_scenarios(udp, solution, capsys):
    (fitness,), record = udp.pretty(solution, [0])
    table = capsys.readouterr().out
    assert fitness == pytest.approx(udp.fitness(solution, [0])[0], abs=1e-5)
    assert record[0][0]["fitness"] and not record[0][1]["fitness"]
    assert f"{fitness:.3f}" in table and " - " in table


@pytest.mark.slow
def test_full_fitness_of_the_best_chromosome(udp, solution_path):
    assert udp.fitness(load_chromosome(solution_path))[0] == pytest.approx(SEED_16_FITNESS, abs=1e-4)
