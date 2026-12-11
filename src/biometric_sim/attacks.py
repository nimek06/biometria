"""Synthetic-only experimental reconstruction strategies.

Implements the strategies from Rahimi et al. (2025, 2026 / arXiv:2610.25118):
- Algorithm 1: naive averaging of accepted samples (baseline)
- Algorithm 2: 1-bit geometric bisection + linear system solve
- Improvement 1: PCA prior subspace attack
- Improvement 2: Least-squares (LSQ) attack for low-budget and anti-noise regimes

Keep all strategy implementations strictly isolated from real authentication
systems and real biometric templates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from biometric_sim.oracle import OracleProtocol


@dataclass
class AttackResult:
    """Output of a single synthetic reconstruction run."""

    estimate: NDArray[np.float64]
    query_count: int
    boundary_points: NDArray[np.float64]
    start_point: NDArray[np.float64]
    method: str
    bisection_traces: list[NDArray[np.float64]] | None = None
    accepted_points: NDArray[np.float64] | None = None


def find_boundary_point(
    oracle: OracleProtocol,
    start_point: ArrayLike,
    direction: ArrayLike,
    bisection_steps: int = 20,
    initial_step: float = 0.1,
    max_expand_steps: int = 40,
    record_trace: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Locate a boundary point along a ray ``start_point + t * direction``.

    1. Exponentially expands ``t`` until the oracle rejects (outside boundary).
    2. Performs ``bisection_steps`` iterations of binary search between the
       accepted and rejected bracket endpoints.
    """
    c = np.asarray(start_point, dtype=np.float64)
    u = np.asarray(direction, dtype=np.float64)
    u_norm = float(np.linalg.norm(u))
    if u_norm == 0.0:
        raise ValueError("direction must be non-zero")
    u = u / u_norm

    trace: list[NDArray[np.float64]] | None = [] if record_trace else None

    low = 0.0
    high = float(initial_step)
    for _ in range(max_expand_steps):
        candidate = c + high * u
        if trace is not None:
            trace.append(candidate.copy())
        if not oracle.verify(candidate):
            break
        low = high
        high *= 2.0

    for _ in range(bisection_steps):
        mid = 0.5 * (low + high)
        candidate = c + mid * u
        if trace is not None:
            trace.append(candidate.copy())
        if oracle.verify(candidate):
            low = mid
        else:
            high = mid

    boundary = c + 0.5 * (low + high) * u
    trace_arr = np.asarray(trace, dtype=np.float64) if trace is not None else None
    return boundary, trace_arr


def solve_sphere_center(
    boundary_points: ArrayLike,
    reference_point: ArrayLike | None = None,
    use_lsq: bool = False,
) -> NDArray[np.float64]:
    """Recover sphere center from boundary points via subtracted sphere equations.

    Given points q_0, ..., q_k on ||q_i - f||_2^2 = T^2, shifting by reference
    point c (p_i = q_i - c, delta = f - c) yields the linear system:
        2 (p_k - p_i)^T delta = ||p_k||_2^2 - ||p_i||_2^2   for i = 0, ..., k - 1.

    Shifting by ``c`` preserves exact solutions for square and overdetermined
    systems while ensuring that underdetermined ``lstsq`` returns the minimum-norm
    step from ``c`` rather than collapsing toward the origin.
    """
    pts = np.asarray(boundary_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        raise ValueError("Need at least 2 boundary points to form a linear system")

    dim = pts.shape[1]
    ref = (
        np.zeros(dim, dtype=np.float64)
        if reference_point is None
        else np.asarray(reference_point, dtype=np.float64)
    )
    shifted = pts - ref[None, :]
    last = shifted[-1]
    others = shifted[:-1]

    # A @ delta = b
    a_mat = 2.0 * (last[None, :] - others)
    b_vec = float(np.dot(last, last)) - np.sum(others * others, axis=1)

    is_square = a_mat.shape[0] == a_mat.shape[1]
    if is_square and not use_lsq:
        try:
            delta = np.linalg.solve(a_mat, b_vec)
        except np.linalg.LinAlgError:
            delta, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
    else:
        delta, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)

    return ref + delta


def averaging_attack(
    oracle: OracleProtocol,
    start_point: ArrayLike,
    n_queries: int = 500,
    step_scale: float = 0.15,
    random_seed: int = 42,
) -> AttackResult:
    """Algorithm 1 (baseline): naive averaging of accepted probes around start_point."""
    if n_queries < 1:
        raise ValueError("n_queries must be at least 1")

    c = np.asarray(start_point, dtype=np.float64).copy()
    dim = oracle.dimension
    rng = np.random.default_rng(random_seed)
    start_queries = oracle.query_count

    accepted: list[NDArray[np.float64]] = [c.copy()]
    running_mean = c.copy()
    coord_std = step_scale / np.sqrt(dim)

    for _ in range(n_queries):
        candidate = running_mean + rng.normal(0.0, coord_std, size=dim)
        if oracle.verify(candidate):
            accepted.append(candidate)
            n_acc = len(accepted)
            running_mean = running_mean + (candidate - running_mean) / n_acc

    used_queries = oracle.query_count - start_queries
    return AttackResult(
        estimate=running_mean,
        query_count=used_queries,
        boundary_points=np.empty((0, dim), dtype=np.float64),
        start_point=c,
        method="averaging",
        accepted_points=np.asarray(accepted, dtype=np.float64),
    )


def base_geometric_attack(
    oracle: OracleProtocol,
    start_point: ArrayLike,
    bisection_steps: int = 20,
    initial_step: float = 0.1,
    random_seed: int = 42,
    record_traces: bool = False,
) -> AttackResult:
    """Algorithm 2 (base attack): d + 1 bisections + exact linear solve."""
    c = np.asarray(start_point, dtype=np.float64).copy()
    dim = oracle.dimension
    rng = np.random.default_rng(random_seed)
    start_queries = oracle.query_count

    n_points = dim + 1
    boundary_points = np.empty((n_points, dim), dtype=np.float64)
    traces: list[NDArray[np.float64]] | None = [] if record_traces else None

    for i in range(n_points):
        direction = rng.normal(0.0, 1.0, size=dim)
        direction /= np.linalg.norm(direction)
        q_i, trace = find_boundary_point(
            oracle=oracle,
            start_point=c,
            direction=direction,
            bisection_steps=bisection_steps,
            initial_step=initial_step,
            record_trace=record_traces,
        )
        boundary_points[i] = q_i
        if traces is not None and trace is not None:
            traces.append(trace)

    estimate = solve_sphere_center(boundary_points, reference_point=c, use_lsq=False)
    used_queries = oracle.query_count - start_queries
    return AttackResult(
        estimate=estimate,
        query_count=used_queries,
        boundary_points=boundary_points,
        start_point=c,
        method="base_geometric",
        bisection_traces=traces,
    )


def lsq_attack(
    oracle: OracleProtocol,
    start_point: ArrayLike,
    n_boundary_points: int,
    bisection_steps: int = 20,
    initial_step: float = 0.1,
    random_seed: int = 42,
) -> AttackResult:
    """Improvement 2 (LSQ): flexible boundary budget solved via ``np.linalg.lstsq``.

    - Low-budget mode: ``n_boundary_points < d + 1`` (underdetermined).
    - Anti-noise mode: ``n_boundary_points > d + 1`` (overdetermined).
    """
    if n_boundary_points < 2:
        raise ValueError("n_boundary_points must be at least 2")

    c = np.asarray(start_point, dtype=np.float64).copy()
    dim = oracle.dimension
    rng = np.random.default_rng(random_seed)
    start_queries = oracle.query_count

    boundary_points = np.empty((n_boundary_points, dim), dtype=np.float64)
    for i in range(n_boundary_points):
        direction = rng.normal(0.0, 1.0, size=dim)
        direction /= np.linalg.norm(direction)
        q_i, _ = find_boundary_point(
            oracle=oracle,
            start_point=c,
            direction=direction,
            bisection_steps=bisection_steps,
            initial_step=initial_step,
            record_trace=False,
        )
        boundary_points[i] = q_i

    estimate = solve_sphere_center(boundary_points, reference_point=c, use_lsq=True)
    used_queries = oracle.query_count - start_queries
    return AttackResult(
        estimate=estimate,
        query_count=used_queries,
        boundary_points=boundary_points,
        start_point=c,
        method=f"lsq_{n_boundary_points}",
    )


def fit_pca_subspace(
    background_population: ArrayLike,
    n_components: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit PCA on a public background set (excluding victim) using NumPy SVD.

    Returns ``(mean, components)`` where ``components`` has shape ``(m, d)``
    with orthonormal rows.
    """
    pop = np.asarray(background_population, dtype=np.float64)
    if pop.ndim != 2 or pop.shape[0] < 2:
        raise ValueError("background_population must be a 2D array with at least 2 rows")
    max_comp = min(pop.shape[0], pop.shape[1])
    if not (1 <= n_components <= max_comp):
        raise ValueError(f"n_components must be in [1, {max_comp}], got {n_components}")

    mean = np.mean(pop, axis=0)
    centered = pop - mean[None, :]
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components].copy()
    return mean, components


def pca_attack(
    oracle: OracleProtocol,
    start_point: ArrayLike,
    pca_components: ArrayLike,
    n_boundary_points: int | None = None,
    bisection_steps: int = 20,
    initial_step: float = 0.1,
    random_seed: int = 42,
    use_lsq: bool = False,
) -> AttackResult:
    """Improvement 1 (PCA prior): bisect and solve inside the m-dimensional subspace.

    Restricts bisection rays to ``span(pca_components^T)`` starting from ``c``,
    solving a reduced ``m``-dimensional sphere-center problem (requiring only
    ``m + 1`` boundary points instead of ``d + 1``).
    """
    c = np.asarray(start_point, dtype=np.float64).copy()
    basis = np.asarray(pca_components, dtype=np.float64)
    if basis.ndim != 2 or basis.shape[1] != oracle.dimension:
        raise ValueError(
            f"pca_components must have shape (m, {oracle.dimension}), got {basis.shape}"
        )

    m = basis.shape[0]
    n_pts = (m + 1) if n_boundary_points is None else int(n_boundary_points)
    if n_pts < 2:
        raise ValueError("n_boundary_points must be at least 2")

    rng = np.random.default_rng(random_seed)
    start_queries = oracle.query_count

    boundary_full = np.empty((n_pts, oracle.dimension), dtype=np.float64)
    boundary_sub = np.empty((n_pts, m), dtype=np.float64)

    for i in range(n_pts):
        sub_dir = rng.normal(0.0, 1.0, size=m)
        sub_dir /= np.linalg.norm(sub_dir)
        full_dir = basis.T @ sub_dir
        q_i, _ = find_boundary_point(
            oracle=oracle,
            start_point=c,
            direction=full_dir,
            bisection_steps=bisection_steps,
            initial_step=initial_step,
            record_trace=False,
        )
        boundary_full[i] = q_i
        boundary_sub[i] = basis @ (q_i - c)

    delta_sub = solve_sphere_center(
        boundary_sub,
        reference_point=np.zeros(m, dtype=np.float64),
        use_lsq=use_lsq or (n_pts != m + 1),
    )
    estimate = c + basis.T @ delta_sub
    used_queries = oracle.query_count - start_queries

    return AttackResult(
        estimate=estimate,
        query_count=used_queries,
        boundary_points=boundary_full,
        start_point=c,
        method=f"pca_m{m}",
    )
