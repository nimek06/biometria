"""Local synthetic biometric decision-noise simulation."""

from biometric_sim.config import ExperimentConfig
from biometric_sim.data import PopulationConfig, SyntheticPopulation, generate_population
from biometric_sim.experiments import (
    DefenseExperimentConfig,
    ExperimentRun,
    load_experiment_run,
    reproduce_experiment,
    run_baseline_comparison_experiment,
    run_noise_defense_experiment,
    save_experiment_run,
)
from biometric_sim.metrics import (
    CalibrationResult,
    aggregate_metrics,
    calibrate_threshold,
    compute_metrics,
    compute_verification_metrics,
)

__all__ = [
    "CalibrationResult",
    "DefenseExperimentConfig",
    "ExperimentConfig",
    "ExperimentRun",
    "PopulationConfig",
    "SyntheticPopulation",
    "aggregate_metrics",
    "calibrate_threshold",
    "compute_metrics",
    "compute_verification_metrics",
    "generate_population",
    "load_experiment_run",
    "reproduce_experiment",
    "run_baseline_comparison_experiment",
    "run_noise_defense_experiment",
    "save_experiment_run",
]
