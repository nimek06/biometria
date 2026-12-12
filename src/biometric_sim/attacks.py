"""Template reconstruction attacks and baseline comparison methods."""

from __future__ import annotations

import numpy as np

from biometric_sim.config import ExperimentConfig
from biometric_sim.numerics import (
    _finite_array,
    hypersphere_points,
    solve_linear_system,
)
from biometric_sim.oracle import BiometricOracle


def _validate_probe_matrix(probes: np.ndarray, dimension: int, name: str) -> np.ndarray:
    matrix = _finite_array(probes, name)
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise ValueError(f"{name} must have shape (n, {dimension})")
    return matrix


def algorithm1(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    probe_set: np.ndarray,
    *,
    max_queries: int | None = None,
    return_accepted: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Baseline Algorithm 1: naive arithmetic average of accepted probes.

    Iterates over ``probe_set`` in order (up to ``max_queries`` if given),
    verifies each vector via ``oracle.verify``, and returns the mean of all
    accepted vectors as the template estimate.
    """
    if not isinstance(oracle, BiometricOracle):
        raise TypeError("oracle must be a BiometricOracle")
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    probes = _validate_probe_matrix(probe_set, config.dimension, "probe_set")

    if max_queries is not None:
        if isinstance(max_queries, bool) or not isinstance(max_queries, int):
            raise TypeError("max_queries must be an integer or None")
        if max_queries < 1:
            raise ValueError("max_queries must be at least 1")
        limit = min(max_queries, probes.shape[0])
    else:
        limit = probes.shape[0]

    accepted: list[np.ndarray] = []
    for index in range(limit):
        probe = probes[index]
        if oracle.verify(probe):
            accepted.append(probe.copy())

    if not accepted:
        raise ValueError("No accepted point in probe_set")

    accepted_array = np.asarray(accepted, dtype=np.float64)
    estimate = np.asarray(np.mean(accepted_array, axis=0), dtype=np.float64)

    if return_accepted:
        return estimate, accepted_array
    return estimate


def algorithm1_local_search(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    breaking_set: np.ndarray,
    *,
    rng: np.random.Generator,
    query_budget: int | None = None,
    sample_radius: float | None = None,
    snapshot_queries: tuple[int, ...] | None = None,
) -> np.ndarray | tuple[np.ndarray, list[dict[str, object]]]:
    """Adaptive Algorithm 1 baseline for high-dimensional query-budget comparisons.

    Finds an initial accepted vector ``c`` from ``breaking_set`` (mirroring the
    entry condition of ``algorithm2``), then spends the remaining query budget
    probing random directions around the running mean of accepted vectors and
    averaging all accepted points.
    """
    if not isinstance(oracle, BiometricOracle):
        raise TypeError("oracle must be a BiometricOracle")
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    probes = _validate_probe_matrix(breaking_set, config.dimension, "breaking_set")

    budget = (
        (config.dimension + 1) * config.bisection_steps
        if query_budget is None
        else query_budget
    )
    if isinstance(budget, bool) or not isinstance(budget, int):
        raise TypeError("query_budget must be an integer")
    if budget < 1:
        raise ValueError("query_budget must be at least 1")

    radius = float(config.threshold) if sample_radius is None else float(sample_radius)
    if radius <= 0.0 or not np.isfinite(radius):
        raise ValueError("sample_radius must be positive and finite")

    start_queries = oracle.query_count
    seed_point: np.ndarray | None = None
    for probe in probes:
        if oracle.query_count - start_queries >= budget:
            break
        if oracle.verify(probe):
            seed_point = probe.copy()
            break

    if seed_point is None:
        raise ValueError("No accepted point in breaking_set")

    accepted_sum = seed_point.copy()
    accepted_count = 1
    running_mean = seed_point.copy()

    checkpoints = sorted({int(q) for q in snapshot_queries if int(q) >= 1}) if snapshot_queries else []
    checkpoint_idx = 0
    history: list[dict[str, object]] = []

    def _record_checkpoints() -> None:
        nonlocal checkpoint_idx
        used = oracle.query_count - start_queries
        while checkpoint_idx < len(checkpoints) and used >= checkpoints[checkpoint_idx]:
            history.append(
                {
                    "query_count": used,
                    "accepted_count": accepted_count,
                    "estimate": running_mean.copy(),
                }
            )
            checkpoint_idx += 1

    _record_checkpoints()

    while oracle.query_count - start_queries < budget:
        direction = rng.standard_normal(config.dimension)
        norm = float(np.linalg.norm(direction))
        if norm == 0.0:
            continue
        # Sample step length within (0.05*radius, 0.5*radius) so isotropic moves
        # from an accepted point remain likely to stay inside the L2 acceptance ball.
        step_scale = float(rng.uniform(0.05, 0.5) * radius)
        candidate = running_mean + step_scale * (direction / norm)
        if oracle.verify(candidate):
            accepted_sum += candidate
            accepted_count += 1
            running_mean = accepted_sum / accepted_count
        _record_checkpoints()

    if snapshot_queries is not None:
        used = oracle.query_count - start_queries
        if not history or history[-1]["query_count"] != used:
            history.append(
                {
                    "query_count": used,
                    "accepted_count": accepted_count,
                    "estimate": running_mean.copy(),
                }
            )
        return running_mean, history
    return running_mean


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
