import numpy as np

from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.numerics import (
    hypersphere_points,
    solve_linear_system,
)


def algorithm2(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    breaking_set: np.ndarray,
    *,
    rng: np.random.Generator,
    return_boundary: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:

    # znalezienie akceptowanego punktu
    c = None

    for b in breaking_set:
        if oracle.verify(b):
            c = b.copy()
            break

    if c is None:
        raise ValueError("No accepted point in breaking_set")

    # inicjalizacja zbioru punktów
    points = []

    #  d+1 iteracji
    for _ in range(config.dimension + 1):

        # losowanie kierunku i wyznaczenie oi
        directions = rng.normal(size=(1, config.dimension))

        outside = hypersphere_points(
            c,
            2.0 * config.threshold,
            directions,
        )[0]

        # 
        inside = c.copy()

        # bisekcja
        for _ in range(config.bisection_steps):
            q = (inside + outside) / 2.0

            if oracle.verify(q):
                inside = q
            else:
                outside = q

        # zapis punktu granicznego
        points.append((inside + outside) / 2.0)

    #  konstrukcja i rozwiązanie układu
    points = np.array(points, dtype=np.float64)

    offsets = points[1:] - points[0]

    matrix = 2.0 * offsets
    rhs = np.sum(offsets**2, axis=1)

    solution = points[0] + solve_linear_system(matrix, rhs)

    if return_boundary:
        return solution, points
    return solution
