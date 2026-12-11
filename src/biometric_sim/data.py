"""Synthetic population generation for local biometric simulation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray


DEFAULT_GENERATED_DIR = Path("data/generated")


@dataclass(frozen=True)
class SyntheticDataset:
    """Container for a synthetic victim, genuine probes, and background impostors."""

    victim: NDArray[np.float64]
    genuine_samples: NDArray[np.float64]
    impostors: NDArray[np.float64]
    dimension: int
    effective_dims: int
    dominant_variance_ratio: float
    random_seed: int


def normalize_vectors(vectors: ArrayLike) -> NDArray[np.float64]:
    """Project 1D or 2D vectors onto the unit L2 hypersphere."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if norm == 0.0:
            raise ValueError("Cannot normalize a zero vector")
        return arr / norm
    if arr.ndim == 2:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError("Cannot normalize a batch containing a zero vector")
        return arr / norms
    raise ValueError(f"Expected 1D or 2D array, got ndim={arr.ndim}")


def build_anisotropic_std(
    dimension: int,
    effective_dims: int = 50,
    dominant_variance_ratio: float = 0.95,
) -> NDArray[np.float64]:
    """Build per-dimension standard deviations with strong anisotropy.

    Places ``dominant_variance_ratio`` of the total variance in the first
    ``effective_dims`` coordinates (with smooth exponential decay) and distributes
    the remaining variance across the tail dimensions.
    """
    if dimension < 2:
        raise ValueError("dimension must be at least 2")
    if not (0.0 < dominant_variance_ratio < 1.0):
        raise ValueError("dominant_variance_ratio must lie in (0, 1)")

    eff = min(max(1, effective_dims), dimension - 1)
    tail = dimension - eff

    # Exponentially decaying spectrum in the dominant subspace
    decay = np.exp(-np.linspace(0.0, 2.5, eff))
    dominant_var = dominant_variance_ratio * (decay / np.sum(decay))
    tail_var = np.full(tail, (1.0 - dominant_variance_ratio) / tail, dtype=np.float64)
    variances = np.concatenate([dominant_var, tail_var])
    return np.sqrt(variances)


def generate_population(
    n_samples: int = 1000,
    dimension: int = 512,
    effective_dims: int = 50,
    dominant_variance_ratio: float = 0.95,
    random_seed: int = 42,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Generate a synthetic anisotropic population on the unit hypersphere."""
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")

    rng = np.random.default_rng(random_seed)
    stds = build_anisotropic_std(
        dimension=dimension,
        effective_dims=effective_dims,
        dominant_variance_ratio=dominant_variance_ratio,
    )
    raw = rng.normal(loc=0.0, scale=stds, size=(n_samples, dimension))
    if normalize:
        return normalize_vectors(raw)
    return raw


def generate_genuine_samples(
    template: ArrayLike,
    n_samples: int = 200,
    spread: float = 0.25,
    random_seed: int = 101,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Generate genuine probes clustered closely around the target template.

    ``spread`` controls the expected Euclidean perturbation scale before
    optional unit-sphere projection.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if spread < 0:
        raise ValueError("spread cannot be negative")

    base = np.asarray(template, dtype=np.float64)
    if base.ndim != 1 or base.shape[0] < 2:
        raise ValueError("template must be a 1D vector with at least 2 dimensions")

    rng = np.random.default_rng(random_seed)
    dim = base.shape[0]
    sigma_per_coord = spread / np.sqrt(dim)
    noise = rng.normal(loc=0.0, scale=sigma_per_coord, size=(n_samples, dim))
    probes = base[None, :] + noise
    if normalize:
        return normalize_vectors(probes)
    return probes


def split_victim_and_impostors(
    population: ArrayLike,
    victim_index: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Separate a victim template from the remaining background/impostor population."""
    pop = np.asarray(population, dtype=np.float64)
    if pop.ndim != 2 or pop.shape[0] < 2:
        raise ValueError("population must be a 2D array with at least 2 rows")
    if not (0 <= victim_index < pop.shape[0]):
        raise IndexError(f"victim_index {victim_index} out of range for size {pop.shape[0]}")

    victim = pop[victim_index].copy()
    mask = np.ones(pop.shape[0], dtype=bool)
    mask[victim_index] = False
    impostors = pop[mask].copy()
    return victim, impostors


def create_synthetic_dataset(
    n_population: int = 1000,
    n_genuine: int = 200,
    dimension: int = 512,
    effective_dims: int = 50,
    dominant_variance_ratio: float = 0.95,
    genuine_spread: float = 0.90,
    victim_index: int = 0,
    random_seed: int = 42,
    normalize: bool = True,
) -> SyntheticDataset:
    """Create a complete synthetic dataset (victim, genuine probes, impostors)."""
    population = generate_population(
        n_samples=n_population,
        dimension=dimension,
        effective_dims=effective_dims,
        dominant_variance_ratio=dominant_variance_ratio,
        random_seed=random_seed,
        normalize=normalize,
    )
    victim, impostors = split_victim_and_impostors(population, victim_index=victim_index)
    genuine_samples = generate_genuine_samples(
        template=victim,
        n_samples=n_genuine,
        spread=genuine_spread,
        random_seed=random_seed + 1000,
        normalize=normalize,
    )
    return SyntheticDataset(
        victim=victim,
        genuine_samples=genuine_samples,
        impostors=impostors,
        dimension=dimension,
        effective_dims=effective_dims,
        dominant_variance_ratio=dominant_variance_ratio,
        random_seed=random_seed,
    )


def save_dataset(dataset: SyntheticDataset, path: Path | str | None = None) -> Path:
    """Save a synthetic dataset as a compressed .npz archive in data/generated/."""
    target = Path(path) if path is not None else DEFAULT_GENERATED_DIR / f"pop_d{dataset.dimension}_seed{dataset.random_seed}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        victim=dataset.victim,
        genuine_samples=dataset.genuine_samples,
        impostors=dataset.impostors,
        metadata=np.array(
            [
                dataset.dimension,
                dataset.effective_dims,
                dataset.dominant_variance_ratio,
                dataset.random_seed,
            ],
            dtype=np.float64,
        ),
    )
    return target


def load_dataset(path: Path | str) -> SyntheticDataset:
    """Load a synthetic dataset previously saved with ``save_dataset``."""
    with np.load(Path(path)) as data:
        meta = data["metadata"]
        return SyntheticDataset(
            victim=data["victim"].astype(np.float64),
            genuine_samples=data["genuine_samples"].astype(np.float64),
            impostors=data["impostors"].astype(np.float64),
            dimension=int(meta[0]),
            effective_dims=int(meta[1]),
            dominant_variance_ratio=float(meta[2]),
            random_seed=int(meta[3]),
        )
