"""Local synthetic biometric decision-noise simulation."""

from biometric_sim.attacks import (
    AttackResult,
    averaging_attack,
    base_geometric_attack,
    find_boundary_point,
    fit_pca_subspace,
    lsq_attack,
    pca_attack,
    solve_sphere_center,
)
from biometric_sim.config import ExperimentConfig
from biometric_sim.data import (
    SyntheticDataset,
    create_synthetic_dataset,
    generate_genuine_samples,
    generate_population,
    load_dataset,
    normalize_vectors,
    save_dataset,
)
from biometric_sim.metrics import (
    BiometricRates,
    attack_succeeded,
    calibrate_threshold_for_fmr,
    cosine_similarity,
    evaluate_biometric_rates,
    evaluate_biometric_rates_deterministic,
    reconstruction_error,
)
from biometric_sim.oracle import BiometricOracle, compute_distance

__all__ = [
    "AttackResult",
    "BiometricOracle",
    "BiometricRates",
    "ExperimentConfig",
    "SyntheticDataset",
    "attack_succeeded",
    "averaging_attack",
    "base_geometric_attack",
    "calibrate_threshold_for_fmr",
    "compute_distance",
    "cosine_similarity",
    "create_synthetic_dataset",
    "evaluate_biometric_rates",
    "evaluate_biometric_rates_deterministic",
    "find_boundary_point",
    "fit_pca_subspace",
    "generate_genuine_samples",
    "generate_population",
    "load_dataset",
    "lsq_attack",
    "normalize_vectors",
    "pca_attack",
    "reconstruction_error",
    "save_dataset",
    "solve_sphere_center",
]
