"""Template reconstruction attacks and baseline comparison methods."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA

from biometric_sim.config import ExperimentConfig
from biometric_sim.numerics import (
    _finite_array,
    hypersphere_points,
    solve_linear_system,
)
from biometric_sim.oracle import BiometricOracle


class NoAcceptedPointError(ValueError):
    """The oracle rejected every candidate for the starting point."""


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


def find_start_point(oracle: BiometricOracle, breaking_set: np.ndarray) -> np.ndarray:
    """Zwróć pierwszy wektor z breaking_set zaakceptowany przez wyrocznię."""
    for candidate in breaking_set:
        if oracle.verify(candidate):
            return candidate.copy()
    raise NoAcceptedPointError("No accepted point in breaking_set")


@dataclass(frozen=True)
class BisectionPath:
    """Początkowy odcinek i kolejne pytania do wyroczni na jednym kierunku."""

    start: np.ndarray
    outside: np.ndarray
    midpoints: np.ndarray
    decisions: np.ndarray


def collect_boundary_points(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    start: np.ndarray,
    directions: np.ndarray,
    *,
    trace: list[BisectionPath] | None = None,
) -> np.ndarray:
    """Wyznacz punkty brzegowe i opcjonalnie zapisz przebieg każdej bisekcji."""
    # Każdy odcinek zaczyna się w zaakceptowanym punkcie i ma długość 2T.
    far_points = hypersphere_points(start, 2.0 * config.threshold, directions)
    points = np.empty_like(far_points)
    for index, outside in enumerate(far_points):
        inside = start.copy()
        if trace is not None:
            midpoints = np.empty((config.bisection_steps, start.size), dtype=np.float64)
            decisions = np.empty(config.bisection_steps, dtype=np.bool_)
        for step in range(config.bisection_steps):
            q = (inside + outside) / 2.0
            accepted = oracle.verify(q)
            if trace is not None:
                midpoints[step] = q
                decisions[step] = accepted
            if accepted:
                inside = q
            else:
                outside = q
        points[index] = (inside + outside) / 2.0
        if trace is not None:
            # Po bisekcji początkowy koniec odcinka wciąż jest w far_points.
            trace.append(BisectionPath(start.copy(), far_points[index].copy(), midpoints, decisions))
    return points


def algorithm2(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    breaking_set: np.ndarray,
    *,
    rng: np.random.Generator,
    return_boundary: bool = False,
    trace: list[BisectionPath] | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Wyznacz środek z d+1 punktów brzegowych. Do trace dopisz przebieg bisekcji."""
    c = find_start_point(oracle, breaking_set)
    directions = rng.normal(size=(config.dimension + 1, config.dimension))
    points = collect_boundary_points(oracle, config, c, directions, trace=trace)

    # Po odjęciu równania sfery dla points[0] skracają się ||f||² i T².
    offsets = points[1:] - points[0]
    matrix = 2.0 * offsets
    rhs = np.sum(offsets**2, axis=1)
    solution = points[0] + solve_linear_system(matrix, rhs)

    if return_boundary:
        return solution, points
    return solution


def fit_pca_basis(background: np.ndarray, n_components: int) -> np.ndarray:
    """Zwróć m głównych składowych zbioru tła jako wiersze macierzy (m, d)."""
    background = _finite_array(background, "background")
    if not 1 <= n_components <= min(background.shape):
        raise ValueError("n_components must be between 1 and min(n, d)")
    # Domyślny solver bywa losowy, a wyniki mają być odtwarzalne.
    return PCA(n_components=n_components, svd_solver="full").fit(background).components_


def fit_sphere_center(points: np.ndarray) -> np.ndarray:
    """Wyznacz środek sfery z punktów brzegowych metodą najmniejszych kwadratów.

    Od równań ||p_i - g||² = T² odejmujemy ich średnią, co usuwa ||g||² i T²:
    2 (p_i - p_mean)·g = ||p_i||² - mean(||p||²).
    Gdy punktów jest za mało, lstsq zwraca rozwiązanie o najmniejszej normie.
    """
    points = _finite_array(points, "points")
    if points.ndim != 2 or len(points) < 2:
        raise ValueError("points must have shape (n, d) with n >= 2")
    squared_norms = np.sum(points**2, axis=1)
    matrix = 2.0 * (points - points.mean(axis=0))
    rhs = squared_norms - squared_norms.mean()
    return np.linalg.lstsq(matrix, rhs, rcond=None)[0]


def algorithm2_lstsq(
    oracle: BiometricOracle,
    config: ExperimentConfig,
    breaking_set: np.ndarray,
    *,
    rng: np.random.Generator,
    n_points: int | None = None,
    basis: np.ndarray | None = None,
) -> np.ndarray:
    """Algorithm 2 z dowolną liczbą punktów brzegowych i opcjonalną bazą PCA.

    Z bazą (m, d) atak szuka tylko w podprzestrzeni c + span(basis), więc układ
    ma m niewiadomych zamiast d. Domyślnie punktów jest o jeden więcej niż
    niewiadomych.
    """
    if basis is not None:
        basis = _validate_probe_matrix(basis, config.dimension, "basis")
    unknowns = config.dimension if basis is None else len(basis)
    if n_points is None:
        n_points = unknowns + 1
    if n_points < 2:
        raise ValueError("n_points must be at least 2")

    c = find_start_point(oracle, breaking_set)
    directions = rng.normal(size=(n_points, unknowns))
    if basis is not None:
        directions = directions @ basis

    # Liczymy względem c, żeby przy małej liczbie punktów estymata została blisko c.
    offsets = collect_boundary_points(oracle, config, c, directions) - c
    if basis is None:
        return c + fit_sphere_center(offsets)
    return c + fit_sphere_center(offsets @ basis.T) @ basis
