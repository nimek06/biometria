"""Synthetic population generation for local experiments.

Provides anisotropic hyperspherical embedding generation (e.g., 512D vectors
with ~95% of variance concentrated in the leading 40-60 dimensions), genuine
and impostor sampling, strict contract validation, and local persistence under
``data/generated/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np


def _validate_rng(rng: np.random.Generator) -> np.random.Generator:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return rng


def _validate_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _validate_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    min_inclusive: bool = True,
    max_value: float | None = None,
    max_inclusive: bool = True,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    numeric = float(value)
    if not isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if min_value is not None:
        if min_inclusive and numeric < min_value:
            raise ValueError(f"{name} must be >= {min_value}")
        if not min_inclusive and numeric <= min_value:
            raise ValueError(f"{name} must be > {min_value}")
    if max_value is not None:
        if max_inclusive and numeric > max_value:
            raise ValueError(f"{name} must be <= {max_value}")
        if not max_inclusive and numeric >= max_value:
            raise ValueError(f"{name} must be < {max_value}")
    return numeric


def _validate_float64_array(array: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(array, np.ndarray) or array.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return array


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """Return a unit L2-norm copy of a 1D ``float64`` vector without mutating input."""
    array = _validate_float64_array(vector, "vector")
    if array.ndim != 1 or array.size == 0:
        raise ValueError("vector must be a nonempty 1D array with shape (d,)")
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        raise ValueError("vector has zero L2 norm and cannot be normalized")
    return np.asarray(array / norm, dtype=np.float64)


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return a row-wise unit L2-norm copy of a 2D ``float64`` matrix ``(n, d)``."""
    array = _validate_float64_array(vectors, "vectors")
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("vectors must have shape (n, d) with d >= 1")
    if array.shape[0] == 0:
        return np.empty_like(array, dtype=np.float64)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("vectors contain a zero-norm row that cannot be normalized")
    return np.asarray(array / norms, dtype=np.float64)


def default_effective_dim(dimension: int) -> int:
    """Choose a sensible anisotropic subspace size for ``dimension``."""
    dimension = _validate_int(dimension, "dimension", 2)
    if dimension >= 60:
        return 50
    return max(1, min(dimension - 1, dimension // 2))


@dataclass(frozen=True)
class PopulationConfig:
    """Parameters defining a synthetic anisotropic biometric population."""

    dimension: int = 512
    background_size: int = 1000
    genuine_size: int = 200
    impostor_size: int = 1000
    genuine_spread: float = 0.35
    effective_dim: int | None = None
    explained_variance_ratio: float = 0.95
    head_decay: float = 0.06
    random_rotation: bool = False

    def __post_init__(self) -> None:
        _validate_int(self.dimension, "dimension", 2)
        _validate_int(self.background_size, "background_size", 0)
        _validate_int(self.genuine_size, "genuine_size", 0)
        _validate_int(self.impostor_size, "impostor_size", 0)
        _validate_float(self.genuine_spread, "genuine_spread", min_value=0.0, min_inclusive=False)
        _validate_float(
            self.explained_variance_ratio,
            "explained_variance_ratio",
            min_value=0.0,
            min_inclusive=False,
            max_value=1.0,
            max_inclusive=False,
        )
        _validate_float(self.head_decay, "head_decay", min_value=0.0, min_inclusive=True)
        if not isinstance(self.random_rotation, bool):
            raise TypeError("random_rotation must be a bool")

        resolved_effective_dim = (
            default_effective_dim(self.dimension)
            if self.effective_dim is None
            else _validate_int(self.effective_dim, "effective_dim", 1)
        )
        if resolved_effective_dim >= self.dimension:
            raise ValueError("effective_dim must be strictly less than dimension")
        object.__setattr__(self, "effective_dim", resolved_effective_dim)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SyntheticPopulation:
    """Container for a unit-normalized synthetic population and its metadata."""

    template: np.ndarray
    background: np.ndarray
    genuine: np.ndarray
    impostors: np.ndarray
    variance_spectrum: np.ndarray
    metadata: dict[str, Any]

    @property
    def dimension(self) -> int:
        return int(self.template.shape[0])


def build_anisotropic_variances(
    dimension: int,
    *,
    effective_dim: int | None = None,
    explained_variance_ratio: float = 0.95,
    head_decay: float = 0.06,
) -> np.ndarray:
    """Build a unit-sum variance spectrum concentrating variance in leading axes.

    The first ``effective_dim`` coordinates hold exactly ``explained_variance_ratio``
    of the total variance with an exponential decay profile, while the remaining
    ``dimension - effective_dim`` coordinates share the residual variance uniformly.
    """
    dimension = _validate_int(dimension, "dimension", 2)
    k = (
        default_effective_dim(dimension)
        if effective_dim is None
        else _validate_int(effective_dim, "effective_dim", 1)
    )
    if k >= dimension:
        raise ValueError("effective_dim must be strictly less than dimension")
    ratio = _validate_float(
        explained_variance_ratio,
        "explained_variance_ratio",
        min_value=0.0,
        min_inclusive=False,
        max_value=1.0,
        max_inclusive=False,
    )
    decay = _validate_float(head_decay, "head_decay", min_value=0.0, min_inclusive=True)

    head_weights = np.exp(-decay * np.arange(k, dtype=np.float64))
    head = ratio * (head_weights / np.sum(head_weights))
    tail_dim = dimension - k
    tail = np.full(tail_dim, (1.0 - ratio) / tail_dim, dtype=np.float64)
    variances = np.concatenate((head, tail)).astype(np.float64, copy=False)
    # Re-normalize defensively to avoid floating-point drift from 1.0.
    variances = variances / np.sum(variances)
    return variances


def _random_orthogonal_matrix(dimension: int, rng: np.random.Generator) -> np.ndarray:
    gaussian = rng.standard_normal((dimension, dimension))
    q_matrix, r_matrix = np.linalg.qr(gaussian)
    signs = np.sign(np.diag(r_matrix))
    signs[signs == 0.0] = 1.0
    return np.asarray(q_matrix * signs, dtype=np.float64)


def sample_anisotropic_vectors(
    count: int,
    dimension: int,
    *,
    rng: np.random.Generator,
    effective_dim: int | None = None,
    explained_variance_ratio: float = 0.95,
    head_decay: float = 0.06,
    variances: np.ndarray | None = None,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Sample ``count`` unit-norm vectors from an anisotropic Gaussian on S^(d-1)."""
    count = _validate_int(count, "count", 0)
    dimension = _validate_int(dimension, "dimension", 2)
    rng = _validate_rng(rng)

    if count == 0:
        return np.empty((0, dimension), dtype=np.float64)

    if variances is None:
        spectrum = build_anisotropic_variances(
            dimension,
            effective_dim=effective_dim,
            explained_variance_ratio=explained_variance_ratio,
            head_decay=head_decay,
        )
    else:
        spectrum = _validate_float64_array(variances, "variances")
        if spectrum.shape != (dimension,) or np.any(spectrum < 0.0) or np.sum(spectrum) <= 0.0:
            raise ValueError("variances must be a nonnegative shape (d,) array with positive sum")

    stds = np.sqrt(spectrum)
    raw = rng.standard_normal((count, dimension)) * stds
    if rotation is not None:
        rot = _validate_float64_array(rotation, "rotation")
        if rot.shape != (dimension, dimension):
            raise ValueError(f"rotation must have shape ({dimension}, {dimension})")
        raw = raw @ rot.T

    # Guard against the measure-zero event of sampling an exact zero vector.
    norms = np.linalg.norm(raw, axis=1)
    zero_mask = norms == 0.0
    while np.any(zero_mask):
        replacement = rng.standard_normal((int(np.sum(zero_mask)), dimension)) * stds
        if rotation is not None:
            replacement = replacement @ rotation.T
        raw[zero_mask] = replacement
        norms = np.linalg.norm(raw, axis=1)
        zero_mask = norms == 0.0

    return normalize_vectors(raw)


def sample_genuine_vectors(
    template: np.ndarray,
    count: int,
    *,
    genuine_spread: float,
    rng: np.random.Generator,
    variances: np.ndarray | None = None,
    rotation: np.ndarray | None = None,
) -> np.ndarray:
    """Generate ``count`` unit-norm genuine samples clustered around ``template``.

    Perturbations are drawn from the same anisotropic covariance (or isotropic
    when ``variances`` is omitted), projected onto the tangent space at
    ``template`` so the resulting norm is strictly >= 1, and then normalized
    back onto the unit hypersphere.
    """
    unit_template = normalize_vector(template)
    dimension = unit_template.shape[0]
    count = _validate_int(count, "count", 0)
    spread = _validate_float(genuine_spread, "genuine_spread", min_value=0.0, min_inclusive=False)
    rng = _validate_rng(rng)

    if count == 0:
        return np.empty((0, dimension), dtype=np.float64)

    if variances is None:
        stds = np.full(dimension, 1.0 / np.sqrt(dimension), dtype=np.float64)
    else:
        spectrum = _validate_float64_array(variances, "variances")
        if spectrum.shape != (dimension,) or np.any(spectrum < 0.0) or np.sum(spectrum) <= 0.0:
            raise ValueError("variances must be a nonnegative shape (d,) array with positive sum")
        stds = np.sqrt(spectrum / np.sum(spectrum))

    noise = rng.standard_normal((count, dimension)) * stds
    if rotation is not None:
        rot = _validate_float64_array(rotation, "rotation")
        if rot.shape != (dimension, dimension):
            raise ValueError(f"rotation must have shape ({dimension}, {dimension})")
        noise = noise @ rot.T

    # Project perturbations onto the tangent hyperplane orthogonal to template.
    radial = (noise @ unit_template)[:, None] * unit_template[None, :]
    tangent = noise - radial
    perturbed = unit_template[None, :] + spread * tangent
    return normalize_vectors(perturbed)


def compute_empirical_variance_summary(
    vectors: np.ndarray,
    effective_dim: int,
) -> dict[str, Any]:
    """Compute coordinate and PCA cumulative variance ratios for diagnostics."""
    matrix = _validate_float64_array(vectors, "vectors")
    if matrix.ndim != 2 or matrix.shape[1] < 2:
        raise ValueError("vectors must have shape (n, d) with d >= 2")
    k = _validate_int(effective_dim, "effective_dim", 1)
    if k >= matrix.shape[1]:
        raise ValueError("effective_dim must be strictly less than dimension")
    if matrix.shape[0] < 2:
        return {
            "sample_count": int(matrix.shape[0]),
            "effective_dim": k,
            "coordinate_top_k_ratio": None,
            "pca_top_k_ratio": None,
            "pca_cumulative_ratios": [],
            "coordinate_variances": [],
        }

    coord_vars = np.var(matrix, axis=0, ddof=1)
    total_coord_var = float(np.sum(coord_vars))
    coord_ratio = float(np.sum(coord_vars[:k]) / total_coord_var) if total_coord_var > 0.0 else 0.0

    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    _, singular_values, _ = np.linalg.svd(centered, full_matrices=False)
    eigenvalues = (singular_values**2) / (matrix.shape[0] - 1)
    total_eig = float(np.sum(eigenvalues))
    if total_eig > 0.0:
        explained = eigenvalues / total_eig
        cumulative = np.cumsum(explained)
        pca_top_k = float(cumulative[min(k, len(cumulative)) - 1])
    else:
        cumulative = np.zeros_like(eigenvalues)
        pca_top_k = 0.0

    return {
        "sample_count": int(matrix.shape[0]),
        "effective_dim": k,
        "coordinate_top_k_ratio": coord_ratio,
        "pca_top_k_ratio": pca_top_k,
        "pca_cumulative_ratios": [float(v) for v in cumulative],
        "coordinate_variances": [float(v) for v in coord_vars],
    }


def generate_population(
    config: PopulationConfig,
    *,
    rng: np.random.Generator,
) -> SyntheticPopulation:
    """Generate a complete unit-normalized synthetic population."""
    if not isinstance(config, PopulationConfig):
        raise TypeError("config must be a PopulationConfig")
    rng = _validate_rng(rng)

    effective_dim = int(config.effective_dim)
    variances = build_anisotropic_variances(
        config.dimension,
        effective_dim=effective_dim,
        explained_variance_ratio=config.explained_variance_ratio,
        head_decay=config.head_decay,
    )
    rotation = (
        _random_orthogonal_matrix(config.dimension, rng) if config.random_rotation else None
    )

    template = sample_anisotropic_vectors(
        1,
        config.dimension,
        rng=rng,
        variances=variances,
        rotation=rotation,
    )[0]
    background = sample_anisotropic_vectors(
        config.background_size,
        config.dimension,
        rng=rng,
        variances=variances,
        rotation=rotation,
    )
    genuine = sample_genuine_vectors(
        template,
        config.genuine_size,
        genuine_spread=config.genuine_spread,
        rng=rng,
        variances=variances,
        rotation=rotation,
    )
    impostors = sample_anisotropic_vectors(
        config.impostor_size,
        config.dimension,
        rng=rng,
        variances=variances,
        rotation=rotation,
    )

    variance_summary = (
        compute_empirical_variance_summary(background, effective_dim)
        if config.background_size >= 2
        else None
    )
    metadata: dict[str, Any] = {
        "synthetic": True,
        "config": config.to_dict(),
        "theoretical_top_k_variance_ratio": float(np.sum(variances[:effective_dim])),
        "empirical_background_variance": {
            "coordinate_top_k_ratio": (
                variance_summary["coordinate_top_k_ratio"] if variance_summary else None
            ),
            "pca_top_k_ratio": (
                variance_summary["pca_top_k_ratio"] if variance_summary else None
            ),
        },
        "shapes": {
            "template": list(template.shape),
            "background": list(background.shape),
            "genuine": list(genuine.shape),
            "impostors": list(impostors.shape),
        },
    }

    return SyntheticPopulation(
        template=template,
        background=background,
        genuine=genuine,
        impostors=impostors,
        variance_spectrum=variances,
        metadata=metadata,
    )


def generate_calibration_impostors(
    dimension: int,
    impostor_count: int,
    *,
    rng: np.random.Generator,
    effective_dim: int | None = None,
    explained_variance_ratio: float = 0.95,
    head_decay: float = 0.06,
    random_rotation: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an independent synthetic template and impostor set for threshold calibration.

    Intended to be seeded via ``SeedSequence([random_seed, 2])`` per INTERFACES.md
    so threshold calibration never touches evaluation impostors.
    """
    dimension = _validate_int(dimension, "dimension", 2)
    impostor_count = _validate_int(impostor_count, "impostor_count", 1)
    rng = _validate_rng(rng)

    variances = build_anisotropic_variances(
        dimension,
        effective_dim=effective_dim,
        explained_variance_ratio=explained_variance_ratio,
        head_decay=head_decay,
    )
    rotation = _random_orthogonal_matrix(dimension, rng) if random_rotation else None
    template = sample_anisotropic_vectors(
        1, dimension, rng=rng, variances=variances, rotation=rotation
    )[0]
    impostors = sample_anisotropic_vectors(
        impostor_count, dimension, rng=rng, variances=variances, rotation=rotation
    )
    return template, impostors


def save_population(
    population: SyntheticPopulation,
    output_root: str | Path = Path("data") / "generated",
    *,
    name: str = "population_512d",
) -> Path:
    """Persist a synthetic population to ``<output_root>/<name>/`` (unversioned)."""
    if not isinstance(population, SyntheticPopulation):
        raise TypeError("population must be a SyntheticPopulation")
    target_dir = Path(output_root) / name
    target_dir.mkdir(parents=True, exist_ok=True)

    np.savez(
        target_dir / "population.npz",
        template=population.template,
        background=population.background,
        genuine=population.genuine,
        impostors=population.impostors,
        variance_spectrum=population.variance_spectrum,
    )
    with (target_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(population.metadata, handle, indent=2, ensure_ascii=False)
    return target_dir


def load_population(dataset_dir: str | Path) -> SyntheticPopulation:
    """Reload a persisted synthetic population from ``dataset_dir``."""
    directory = Path(dataset_dir)
    with np.load(directory / "population.npz") as archive:
        template = np.asarray(archive["template"], dtype=np.float64)
        background = np.asarray(archive["background"], dtype=np.float64)
        genuine = np.asarray(archive["genuine"], dtype=np.float64)
        impostors = np.asarray(archive["impostors"], dtype=np.float64)
        variance_spectrum = np.asarray(archive["variance_spectrum"], dtype=np.float64)
    with (directory / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    return SyntheticPopulation(
        template=template,
        background=background,
        genuine=genuine,
        impostors=impostors,
        variance_spectrum=variance_spectrum,
        metadata=metadata,
    )
