"""Metrics for reconstruction error, threshold calibration, and FRR/FMR evaluation.

Definitions follow ISO/IEC 19795-1:
- FMR (False Match Rate): proportion of zero-effort impostor comparisons that
  erroneously result in a match (decision == True).
- FRR (False Reject Rate / FNMR): proportion of genuine comparisons that
  erroneously result in a non-match (decision == False).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from biometric_sim.config import DistanceMetric
from biometric_sim.oracle import OracleProtocol, compute_distance


@dataclass(frozen=True)
class BiometricRates:
    """Biometric verification error rates with explicit numerators and denominators."""

    frr: float
    fmr: float
    false_rejects: int
    genuine_trials: int
    false_matches: int
    impostor_trials: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reconstruction_error(true_template: ArrayLike, estimate: ArrayLike) -> float:
    """Return Euclidean reconstruction error ||f - f_hat||_2."""
    f = np.asarray(true_template, dtype=np.float64)
    f_hat = np.asarray(estimate, dtype=np.float64)
    if f.ndim != 1 or f_hat.ndim != 1 or f.shape != f_hat.shape:
        raise ValueError(f"Expected matching 1D vectors, got {f.shape} and {f_hat.shape}")
    return float(np.linalg.norm(f - f_hat))


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Return cosine similarity between two 1D vectors."""
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)
    if vec_a.ndim != 1 or vec_b.ndim != 1 or vec_a.shape != vec_b.shape:
        raise ValueError(f"Expected matching 1D vectors, got {vec_a.shape} and {vec_b.shape}")
    denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    if denom == 0.0:
        return 0.0
    return float(np.clip(np.dot(vec_a, vec_b) / denom, -1.0, 1.0))


def attack_succeeded(
    true_template: ArrayLike,
    estimate: ArrayLike,
    threshold: float,
    metric: DistanceMetric = "euclidean",
) -> bool:
    """Return True if the reconstructed vector falls inside the acceptance region."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    dist = compute_distance(true_template, estimate, metric=metric)
    return bool(dist <= threshold)


def compute_batch_distances(
    template: ArrayLike,
    samples: ArrayLike,
    metric: DistanceMetric = "euclidean",
) -> NDArray[np.float64]:
    """Compute distances from a 1D template to every row of a 2D sample matrix."""
    f = np.asarray(template, dtype=np.float64)
    mat = np.asarray(samples, dtype=np.float64)
    if f.ndim != 1:
        raise ValueError("template must be 1D")
    if mat.ndim != 2 or mat.shape[1] != f.shape[0]:
        raise ValueError(
            f"samples must have shape (N, {f.shape[0]}), got {mat.shape}"
        )

    if metric == "euclidean":
        return np.linalg.norm(mat - f[None, :], axis=1)
    if metric == "cosine":
        f_norm = float(np.linalg.norm(f))
        s_norms = np.linalg.norm(mat, axis=1)
        denom = f_norm * s_norms
        sims = np.zeros(mat.shape[0], dtype=np.float64)
        valid = denom > 0.0
        sims[valid] = np.clip((mat[valid] @ f) / denom[valid], -1.0, 1.0)
        return 1.0 - sims
    raise ValueError(f"Unsupported metric: {metric!r}")


def calibrate_threshold_for_fmr(
    template: ArrayLike,
    impostors: ArrayLike,
    target_fmr: float = 0.01,
    metric: DistanceMetric = "euclidean",
) -> float:
    """Calibrate decision threshold T to achieve approximately ``target_fmr``.

    For a given set of impostor distances sorted in ascending order, chooses a
    positive threshold such that the empirical FMR does not exceed ``target_fmr``.
    """
    if not (0.0 < target_fmr < 1.0):
        raise ValueError("target_fmr must lie in (0, 1)")

    distances = np.sort(compute_batch_distances(template, impostors, metric=metric))
    n_imp = distances.shape[0]
    if n_imp == 0:
        raise ValueError("impostors array must not be empty")

    allowed_matches = int(np.floor(target_fmr * n_imp))
    if allowed_matches <= 0:
        # Strictest non-zero threshold strictly below the closest impostor
        threshold = float(distances[0] * 0.99)
    elif allowed_matches >= n_imp:
        threshold = float(distances[-1])
    else:
        # Midpoint between the last allowed match and the next impostor
        threshold = float(0.5 * (distances[allowed_matches - 1] + distances[allowed_matches]))

    if threshold <= 0.0:
        raise ValueError("Calibrated threshold must be positive; check impostor distances")
    return threshold


def evaluate_biometric_rates_deterministic(
    template: ArrayLike,
    genuine_samples: ArrayLike,
    impostors: ArrayLike,
    threshold: float,
    metric: DistanceMetric = "euclidean",
) -> BiometricRates:
    """Compute exact FRR and FMR for a noiseless threshold system."""
    if threshold <= 0:
        raise ValueError("threshold must be positive")

    gen_dists = compute_batch_distances(template, genuine_samples, metric=metric)
    imp_dists = compute_batch_distances(template, impostors, metric=metric)
    if gen_dists.size == 0 or imp_dists.size == 0:
        raise ValueError("genuine_samples and impostors must both be non-empty")

    false_rejects = int(np.sum(gen_dists > threshold))
    false_matches = int(np.sum(imp_dists <= threshold))
    n_gen = int(gen_dists.size)
    n_imp = int(imp_dists.size)
    return BiometricRates(
        frr=false_rejects / n_gen,
        fmr=false_matches / n_imp,
        false_rejects=false_rejects,
        genuine_trials=n_gen,
        false_matches=false_matches,
        impostor_trials=n_imp,
    )


def evaluate_biometric_rates(
    oracle: OracleProtocol,
    genuine_samples: ArrayLike,
    impostors: ArrayLike,
    repeats: int = 1,
) -> BiometricRates:
    """Evaluate FRR and FMR by querying an oracle (supports noisy thresholds)."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    gen = np.asarray(genuine_samples, dtype=np.float64)
    imp = np.asarray(impostors, dtype=np.float64)
    if gen.ndim != 2 or imp.ndim != 2:
        raise ValueError("genuine_samples and impostors must be 2D arrays")
    if gen.shape[0] == 0 or imp.shape[0] == 0:
        raise ValueError("genuine_samples and impostors must both be non-empty")

    false_rejects = 0
    false_matches = 0
    for _ in range(repeats):
        for sample in gen:
            if not oracle.verify(sample):
                false_rejects += 1
        for sample in imp:
            if oracle.verify(sample):
                false_matches += 1

    genuine_trials = int(gen.shape[0] * repeats)
    impostor_trials = int(imp.shape[0] * repeats)
    return BiometricRates(
        frr=false_rejects / genuine_trials,
        fmr=false_matches / impostor_trials,
        false_rejects=false_rejects,
        genuine_trials=genuine_trials,
        false_matches=false_matches,
        impostor_trials=impostor_trials,
    )
