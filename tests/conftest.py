from pathlib import Path

import numpy as np
import pytest

from morphing_rovers.chromosome import load_chromosome
from morphing_rovers.udp import morphing_rover_UDP


@pytest.fixture(scope="session")
def artifacts() -> Path:
    return Path(__file__).parents[1] / "artifacts"


@pytest.fixture(scope="session")
def udp() -> morphing_rover_UDP:
    """Loading the maps takes a few seconds, so the problem is shared by all tests."""
    return morphing_rover_UDP()


@pytest.fixture(scope="session")
def solution_path(artifacts) -> Path:
    """Best chromosome of the project, seed 16 run on Kaggle (fitness 1.6694)."""
    return artifacts / "seed-16" / "best_chromosome.npy"


@pytest.fixture(scope="session")
def solution(solution_path) -> np.ndarray:
    return load_chromosome(solution_path)
