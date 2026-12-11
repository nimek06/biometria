"""Local, synthetic threshold oracle with optional Gaussian decision noise.

This module belongs strictly to the local simulation layer and never connects
to external authentication services or real biometric data.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from biometric_sim.config import DistanceMetric, VALID_METRICS


def compute_distance(
    a: ArrayLike,
    b: ArrayLike,
    metric: DistanceMetric = "euclidean",
) -> float:
    """Compute distance between two 1D feature vectors."""
    vec_a = np.asarray(a, dtype=np.float64)
    vec_b = np.asarray(b, dtype=np.float64)
    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError("Vectors must be 1D")
    if vec_a.shape != vec_b.shape:
        raise ValueError(f"Vector shape mismatch: {vec_a.shape} vs {vec_b.shape}")

    if metric == "euclidean":
        return float(np.linalg.norm(vec_a - vec_b))
    if metric == "cosine":
        norm_a = float(np.linalg.norm(vec_a))
        norm_b = float(np.linalg.norm(vec_b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 1.0
        cos_sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
        cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
        return 1.0 - cos_sim
    raise ValueError(f"Unsupported metric: {metric!r}")


class OracleProtocol(Protocol):
    """Minimal protocol expected by attack and evaluation routines."""

    @property
    def dimension(self) -> int: ...

    @property
    def query_count(self) -> int: ...

    def verify(self, query: ArrayLike) -> bool: ...


class BiometricOracle:
    """Synthetic 1-bit verification oracle with optional threshold noise (T + eps).

    Without noise (noise_sigma == 0):
        accepts iff distance(f, q) <= threshold.
    With noise (noise_sigma > 0):
        draws eps ~ N(0, noise_sigma^2) per query and accepts iff
        distance(f, q) <= threshold + eps.
    """

    def __init__(
        self,
        template: ArrayLike,
        threshold: float,
        noise_sigma: float = 0.0,
        metric: DistanceMetric = "euclidean",
        random_seed: int | None = 42,
    ) -> None:
        vec = np.asarray(template, dtype=np.float64)
        if vec.ndim != 1 or vec.shape[0] < 2:
            raise ValueError("template must be a 1D vector with at least 2 dimensions")
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        if noise_sigma < 0:
            raise ValueError("noise_sigma cannot be negative")
        if metric not in VALID_METRICS:
            raise ValueError(f"metric must be one of {VALID_METRICS}, got {metric!r}")

        self._template: NDArray[np.float64] = vec.copy()
        self._threshold: float = float(threshold)
        self._noise_sigma: float = float(noise_sigma)
        self._metric: DistanceMetric = metric
        self._rng: np.random.Generator = np.random.default_rng(random_seed)
        self._query_count: int = 0

    @property
    def dimension(self) -> int:
        return int(self._template.shape[0])

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def noise_sigma(self) -> float:
        return self._noise_sigma

    @property
    def metric(self) -> DistanceMetric:
        return self._metric

    @property
    def query_count(self) -> int:
        return self._query_count

    def reset_query_count(self) -> None:
        """Reset the verification query counter to zero."""
        self._query_count = 0

    def verify(self, query: ArrayLike) -> bool:
        """Return a single boolean authentication decision and increment query_count."""
        q = np.asarray(query, dtype=np.float64)
        if q.ndim != 1 or q.shape != self._template.shape:
            raise ValueError(
                f"Expected 1D query of shape {self._template.shape}, got {q.shape}"
            )

        self._query_count += 1
        dist = compute_distance(self._template, q, metric=self._metric)
        effective_threshold = self._threshold
        if self._noise_sigma > 0.0:
            effective_threshold += float(self._rng.normal(0.0, self._noise_sigma))
        return bool(dist <= effective_threshold)
