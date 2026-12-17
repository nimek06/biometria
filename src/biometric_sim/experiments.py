"""Experiment orchestration, parameter sweeps, persistence, and reproducibility.

Follows the INTERFACES.md specification:
- Independent SeedSequence streams for data, oracle verification, threshold
  calibration, and attack execution.
- Shared synthetic population across all noise levels within each trial.
- Fresh BiometricOracle per measurement; genuine evaluated before impostors.
- Strict CSV/JSON artifact schema under ``reports/<run_id>/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as pkg_version
import json
from math import isfinite
from pathlib import Path
import platform
from typing import Any

import numpy as np

from biometric_sim.attacks import (
    BisectionPath,
    NoAcceptedPointError,
    algorithm1,
    algorithm1_local_search,
    algorithm2,
    algorithm2_lstsq,
    fit_pca_basis,
)
from biometric_sim.config import ExperimentConfig
from biometric_sim.data import (
    PopulationConfig,
    SyntheticPopulation,
    default_effective_dim,
    generate_calibration_impostors,
    generate_population,
    save_population,
)
from biometric_sim.metrics import (
    CalibrationResult,
    aggregate_by_group,
    calibrate_threshold,
    compute_pairwise_distances,
    compute_reconstruction_metrics,
    compute_verification_metrics,
    expected_noisy_rates,
    reconstruction_error_l2,
)
from biometric_sim.oracle import BiometricOracle

RESULTS_CSV_COLUMNS: tuple[str, ...] = (
    "trial_index",
    "noise_index",
    "method",
    "dimension",
    "threshold",
    "noise_sigma",
    "query_count",
    "reconstruction_error_l2",
    "within_threshold",
    "genuine_count",
    "false_reject_count",
    "frr",
    "impostor_count",
    "false_match_count",
    "fmr",
)

SUPPORTED_METHODS: tuple[str, ...] = (
    "verification",
    "algorithm1",
    "algorithm1_probe",
    "algorithm2",
)


def make_data_rng(random_seed: int, trial_index: int) -> np.random.Generator:
    """Create deterministic RNG stream for trial data generation per INTERFACES.md."""
    return np.random.default_rng(np.random.SeedSequence([random_seed, 0, trial_index]))


def make_oracle_rng(
    random_seed: int, trial_index: int, noise_index: int
) -> np.random.Generator:
    """Create deterministic RNG stream for verification oracle decisions per INTERFACES.md."""
    return np.random.default_rng(
        np.random.SeedSequence([random_seed, 1, trial_index, noise_index])
    )


def make_calibration_rng(random_seed: int) -> np.random.Generator:
    """Create deterministic RNG stream for threshold calibration per INTERFACES.md."""
    return np.random.default_rng(np.random.SeedSequence([random_seed, 2]))


def make_attack_rngs(
    random_seed: int, trial_index: int, noise_index: int, method_index: int
) -> tuple[np.random.Generator, np.random.Generator]:
    """Create independent deterministic RNG streams for attack oracle and attacker."""
    oracle_rng = np.random.default_rng(
        np.random.SeedSequence([random_seed, 3, trial_index, noise_index, method_index, 0])
    )
    attack_rng = np.random.default_rng(
        np.random.SeedSequence([random_seed, 3, trial_index, noise_index, method_index, 1])
    )
    return oracle_rng, attack_rng


def collect_library_versions() -> dict[str, str | None]:
    """Collect versions of Python and key scientific dependencies for reproducibility."""
    packages = {
        "numpy": "numpy",
        "scipy": "scipy",
        "matplotlib": "matplotlib",
        "scikit-learn": "scikit-learn",
        "streamlit": "streamlit",
        "biometric_sim": "biometric-noise-simulator",
    }
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for key, dist_name in packages.items():
        try:
            versions[key] = pkg_version(dist_name)
        except PackageNotFoundError:
            versions[key] = None
    return versions


def make_sigma_grid(
    threshold: float,
    *,
    max_ratio: float = 0.2,
    num_points: int = 9,
) -> tuple[float, ...]:
    """Build an evenly spaced decision-noise grid from ``0.0`` to ``max_ratio * threshold``."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be positive and finite")
    if isinstance(max_ratio, bool) or not isinstance(max_ratio, (int, float)) or not isfinite(max_ratio) or max_ratio < 0.0:
        raise ValueError("max_ratio must be nonnegative and finite")
    if isinstance(num_points, bool) or not isinstance(num_points, int) or num_points < 1:
        raise ValueError("num_points must be an integer >= 1")
    if num_points == 1:
        return (0.0,)
    grid = np.linspace(0.0, float(max_ratio) * float(threshold), num_points, dtype=np.float64)
    return tuple(round(float(val), 8) for val in grid)


@dataclass(frozen=True)
class DefenseExperimentConfig:
    """Validated specification for a noise-defense parameter sweep."""

    base_config: ExperimentConfig = field(default_factory=ExperimentConfig)
    noise_sigmas: tuple[float, ...] | None = None
    trial_count: int = 5
    background_size: int = 1000
    genuine_size: int = 200
    impostor_size: int = 1000
    effective_dim: int | None = None
    explained_variance_ratio: float = 0.95
    head_decay: float = 0.06
    genuine_spread: float = 1.25
    random_rotation: bool = False
    target_fmr: float | None = 0.01
    calibration_impostor_size: int = 2000
    calibration_method: str = "empirical_quantile"
    methods: tuple[str, ...] = ("verification", "algorithm1", "algorithm2")
    algorithm1_budget: int | None = None
    breaking_set_source: str = "genuine"
    sigma_max_ratio: float = 0.2
    sigma_grid_points: int = 9

    def __post_init__(self) -> None:
        if not isinstance(self.base_config, ExperimentConfig):
            raise TypeError("base_config must be an ExperimentConfig")
        if isinstance(self.trial_count, bool) or not isinstance(self.trial_count, int) or self.trial_count < 1:
            raise ValueError("trial_count must be an integer >= 1")
        if not self.methods:
            raise ValueError("methods must be nonempty")
        unknown = [m for m in self.methods if m not in SUPPORTED_METHODS]
        if unknown:
            raise ValueError(f"Unsupported methods: {unknown}")
        if self.breaking_set_source not in ("genuine", "background_then_genuine", "background_only"):
            raise ValueError(f"Unsupported breaking_set_source: {self.breaking_set_source!r}")
        if self.noise_sigmas is not None:
            if len(self.noise_sigmas) == 0:
                raise ValueError("noise_sigmas must be nonempty")
            cleaned = []
            for sigma in self.noise_sigmas:
                if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
                    raise TypeError("noise_sigmas entries must be numeric")
                val = float(sigma)
                if not isfinite(val) or val < 0.0:
                    raise ValueError("noise_sigmas entries must be finite and nonnegative")
                cleaned.append(val)
            object.__setattr__(self, "noise_sigmas", tuple(cleaned))
        if self.target_fmr is not None:
            if isinstance(self.target_fmr, bool) or not isinstance(self.target_fmr, (int, float)):
                raise TypeError("target_fmr must be float or None")
            if not isfinite(self.target_fmr) or not (0.0 <= float(self.target_fmr) < 1.0):
                raise ValueError("target_fmr must be in [0.0, 1.0)")
        if self.algorithm1_budget is not None:
            if isinstance(self.algorithm1_budget, bool) or not isinstance(self.algorithm1_budget, int) or self.algorithm1_budget < 1:
                raise ValueError("algorithm1_budget must be a positive integer or None")
        resolved_eff = (
            default_effective_dim(self.base_config.dimension)
            if self.effective_dim is None
            else self.effective_dim
        )
        # Validate population config eagerly.
        PopulationConfig(
            dimension=self.base_config.dimension,
            background_size=self.background_size,
            genuine_size=self.genuine_size,
            impostor_size=self.impostor_size,
            genuine_spread=self.genuine_spread,
            effective_dim=resolved_eff,
            explained_variance_ratio=self.explained_variance_ratio,
            head_decay=self.head_decay,
            random_rotation=self.random_rotation,
        )
        object.__setattr__(self, "effective_dim", resolved_eff)


@dataclass
class ExperimentRun:
    """Structured container for an experiment series matching INTERFACES.md."""

    scenario: str
    run_id: str
    config: ExperimentConfig
    noise_sigmas: list[float]
    trial_count: int
    scenario_params: dict[str, Any]
    versions: dict[str, str | None]
    rows: list[dict[str, Any]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def config_payload(self) -> dict[str, Any]:
        """Return the JSON payload for ``config.json`` per INTERFACES.md."""
        return {
            "scenario": self.scenario,
            "run_id": self.run_id,
            "config": asdict(self.config),
            "noise_sigmas": [float(s) for s in self.noise_sigmas],
            "trial_count": int(self.trial_count),
            "scenario_params": self.scenario_params,
            "versions": self.versions,
        }

    def summary_by_noise_and_method(self) -> list[dict[str, Any]]:
        """Return pooled summaries grouped by (noise_index, noise_sigma, method)."""
        return aggregate_by_group(self.rows, ("noise_index", "noise_sigma", "method"))


@dataclass(frozen=True)
class GeometryResult:
    """Próby do pierwszej akceptacji i wynik rekonstrukcji w 2D lub 3D."""

    center: np.ndarray
    points: np.ndarray
    decisions: np.ndarray
    boundary_points: np.ndarray
    estimate: np.ndarray
    query_count: int
    bisection_paths: tuple[BisectionPath, ...] = ()

    @property
    def error(self) -> float:
        return reconstruction_error_l2(self.center, self.estimate)


# Zachowaj dotychczasową nazwę dla kodu korzystającego z eksperymentu 2D.
Geometry2DResult = GeometryResult


class GeometrySearchMiss(RuntimeError):
    """Zachowaj środek i sprawdzone punkty do wizualizacji po wyczerpaniu prób."""

    def __init__(self, center: np.ndarray, points: np.ndarray) -> None:
        target = "koło" if center.size == 2 else "kulę"
        super().__init__(f"Nie udało się trafić w {target} w {len(points)} próbach.")
        self.center = center
        self.points = points


def run_geometry_2d_experiment(
    radius: float,
    noise_sigma: float,
    *,
    bisection_steps: int = 25,
    seed: int | None = None,
    max_tries: int = 10_000,
) -> Geometry2DResult:
    """Zwróć próby do pierwszej akceptacji i przebieg trzech bisekcji w 2D."""
    return _run_geometry_experiment(
        2, radius, noise_sigma, bisection_steps=bisection_steps, seed=seed, max_tries=max_tries
    )


def run_geometry_3d_experiment(
    radius: float,
    noise_sigma: float,
    *,
    bisection_steps: int = 25,
    seed: int | None = None,
    max_tries: int = 10_000,
) -> GeometryResult:
    """Wyznacz cztery punkty brzegowe i oszacuj środek kuli w 3D."""
    return _run_geometry_experiment(
        3, radius, noise_sigma, bisection_steps=bisection_steps, seed=seed, max_tries=max_tries
    )


def _run_geometry_experiment(
    dimension: int,
    radius: float,
    noise_sigma: float,
    *,
    bisection_steps: int,
    seed: int | None,
    max_tries: int,
) -> GeometryResult:
    config = ExperimentConfig(
        dimension=dimension,
        threshold=radius,
        noise_sigma=noise_sigma,
        bisection_steps=bisection_steps,
    )
    rng = np.random.default_rng(seed)
    (oracle_rng,) = rng.spawn(1)
    center = rng.uniform(-2.0, 2.0, size=dimension)
    candidates = rng.uniform(-3.0, 3.0, size=(max(0, max_tries), dimension))
    oracle = BiometricOracle(center, config, rng=oracle_rng)
    paths: list[BisectionPath] = []

    try:
        estimate, boundary_points = algorithm2(
            oracle, config, candidates, rng=rng, return_boundary=True,
            trace=paths if dimension == 2 else None,
        )
    except NoAcceptedPointError as error:
        raise GeometrySearchMiss(center, candidates) from error

    # Algorithm 2 sprawdza kandydatów do pierwszego trafienia, a potem wykonuje bisekcję.
    search_tries = oracle.query_count - len(boundary_points) * config.bisection_steps
    decisions = np.zeros(search_tries, dtype=np.bool_)
    decisions[-1] = True
    return GeometryResult(
        center=center,
        points=candidates[:search_tries].copy(),
        decisions=decisions,
        boundary_points=boundary_points,
        estimate=estimate,
        query_count=oracle.query_count,
        bisection_paths=tuple(paths),
    )


def _empty_row(
    *,
    trial_index: int,
    noise_index: int,
    method: str,
    dimension: int,
    threshold: float,
    noise_sigma: float,
) -> dict[str, Any]:
    return {
        "trial_index": int(trial_index),
        "noise_index": int(noise_index),
        "method": str(method),
        "dimension": int(dimension),
        "threshold": float(threshold),
        "noise_sigma": float(noise_sigma),
        "query_count": None,
        "reconstruction_error_l2": None,
        "within_threshold": None,
        "genuine_count": None,
        "false_reject_count": None,
        "frr": None,
        "impostor_count": None,
        "false_match_count": None,
        "fmr": None,
    }


def _select_breaking_set(
    population: SyntheticPopulation, source: str
) -> np.ndarray:
    if source == "genuine":
        return population.genuine
    if source == "background_only":
        return population.background
    if source == "background_then_genuine":
        if population.background.shape[0] == 0:
            return population.genuine
        if population.genuine.shape[0] == 0:
            return population.background
        return np.vstack((population.background, population.genuine))
    raise ValueError(f"Unsupported breaking_set_source: {source!r}")


def _evaluate_verification(
    population: SyntheticPopulation,
    step_config: ExperimentConfig,
    rng: np.random.Generator,
) -> tuple[dict[str, int | float | None], int]:
    """Evaluate genuine samples first, then impostors, preserving row order."""
    oracle = BiometricOracle(population.template, step_config, rng=rng)
    genuine_decisions = np.fromiter(
        (oracle.verify(sample) for sample in population.genuine),
        dtype=np.bool_,
        count=population.genuine.shape[0],
    )
    impostor_decisions = np.fromiter(
        (oracle.verify(sample) for sample in population.impostors),
        dtype=np.bool_,
        count=population.impostors.shape[0],
    )
    metrics = compute_verification_metrics(genuine_decisions, impostor_decisions)
    return metrics, oracle.query_count


def _default_run_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}"


def run_noise_defense_experiment(
    spec: DefenseExperimentConfig,
    *,
    run_id: str | None = None,
    save_dataset_dir: str | Path | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> ExperimentRun:
    """Run the Modules 2 & 3 decision-noise defense sweep and return structured results.

    Performs optional FMR-based threshold calibration on an independent impostor
    set at ``noise_sigma = 0``, then evaluates verification (FRR/FMR) and
    configured reconstruction attacks across ``trial_count`` synthetic trials
    and all ``noise_sigmas`` levels.
    """
    if not isinstance(spec, DefenseExperimentConfig):
        raise TypeError("spec must be a DefenseExperimentConfig")

    base = spec.base_config
    effective_dim = int(spec.effective_dim)
    calibration_result: CalibrationResult | None = None
    active_threshold = float(base.threshold)

    if spec.target_fmr is not None:
        cal_rng = make_calibration_rng(base.random_seed)
        cal_template, cal_impostors = generate_calibration_impostors(
            base.dimension,
            spec.calibration_impostor_size,
            rng=cal_rng,
            effective_dim=effective_dim,
            explained_variance_ratio=spec.explained_variance_ratio,
            head_decay=spec.head_decay,
            random_rotation=spec.random_rotation,
        )
        calibration_result = calibrate_threshold(
            cal_template,
            cal_impostors,
            target_fmr=spec.target_fmr,
            method=spec.calibration_method,
        )
        active_threshold = calibration_result.threshold

    resolved_config = ExperimentConfig(
        dimension=base.dimension,
        threshold=active_threshold,
        noise_sigma=0.0,
        random_seed=base.random_seed,
        bisection_steps=base.bisection_steps,
    )

    noise_sigmas = (
        list(spec.noise_sigmas)
        if spec.noise_sigmas is not None
        else list(
            make_sigma_grid(
                active_threshold,
                max_ratio=spec.sigma_max_ratio,
                num_points=spec.sigma_grid_points,
            )
        )
    )

    pop_cfg = PopulationConfig(
        dimension=resolved_config.dimension,
        background_size=spec.background_size,
        genuine_size=spec.genuine_size,
        impostor_size=spec.impostor_size,
        genuine_spread=spec.genuine_spread,
        effective_dim=effective_dim,
        explained_variance_ratio=spec.explained_variance_ratio,
        head_decay=spec.head_decay,
        random_rotation=spec.random_rotation,
    )

    rows: list[dict[str, Any]] = []
    all_genuine_distances: list[np.ndarray] = []
    all_impostor_distances: list[np.ndarray] = []
    first_population: SyntheticPopulation | None = None

    total_steps = spec.trial_count * len(noise_sigmas)
    completed_steps = 0

    for trial_index in range(spec.trial_count):
        data_rng = make_data_rng(resolved_config.random_seed, trial_index)
        population = generate_population(pop_cfg, rng=data_rng)
        if trial_index == 0:
            first_population = population
            if save_dataset_dir is not None:
                save_population(
                    population,
                    save_dataset_dir,
                    name=f"pop_{resolved_config.dimension}d_seed{resolved_config.random_seed}",
                )

        if population.genuine.shape[0] > 0:
            all_genuine_distances.append(
                compute_pairwise_distances(population.template, population.genuine)
            )
        if population.impostors.shape[0] > 0:
            all_impostor_distances.append(
                compute_pairwise_distances(population.template, population.impostors)
            )

        breaking_set = _select_breaking_set(population, spec.breaking_set_source)

        for noise_index, sigma in enumerate(noise_sigmas):
            step_config = ExperimentConfig(
                dimension=resolved_config.dimension,
                threshold=active_threshold,
                noise_sigma=float(sigma),
                random_seed=resolved_config.random_seed,
                bisection_steps=resolved_config.bisection_steps,
            )

            for method_index, method in enumerate(spec.methods):
                row = _empty_row(
                    trial_index=trial_index,
                    noise_index=noise_index,
                    method=method,
                    dimension=step_config.dimension,
                    threshold=step_config.threshold,
                    noise_sigma=step_config.noise_sigma,
                )

                if method == "verification":
                    oracle_rng = make_oracle_rng(
                        resolved_config.random_seed, trial_index, noise_index
                    )
                    ver_metrics, q_count = _evaluate_verification(
                        population, step_config, oracle_rng
                    )
                    row["query_count"] = q_count
                    row.update(ver_metrics)
                else:
                    oracle_rng, attack_rng = make_attack_rngs(
                        resolved_config.random_seed, trial_index, noise_index, method_index
                    )
                    oracle = BiometricOracle(population.template, step_config, rng=oracle_rng)
                    try:
                        if method == "algorithm2":
                            estimate = algorithm2(
                                oracle,
                                step_config,
                                breaking_set,
                                rng=attack_rng,
                            )
                        elif method == "algorithm1":
                            budget = (
                                spec.algorithm1_budget
                                if spec.algorithm1_budget is not None
                                else (step_config.dimension + 1) * step_config.bisection_steps
                            )
                            estimate = algorithm1_local_search(
                                oracle,
                                step_config,
                                breaking_set,
                                rng=attack_rng,
                                query_budget=budget,
                            )
                        elif method == "algorithm1_probe":
                            probe_pool = (
                                np.vstack((population.background, population.genuine))
                                if population.background.shape[0] > 0 and population.genuine.shape[0] > 0
                                else breaking_set
                            )
                            estimate = algorithm1(
                                oracle,
                                step_config,
                                probe_pool,
                                max_queries=spec.algorithm1_budget,
                            )
                        else:
                            raise ValueError(f"Unknown method: {method!r}")

                        rec_metrics = compute_reconstruction_metrics(
                            population.template,
                            estimate,
                            active_threshold,
                            query_count=oracle.query_count,
                        )
                        row["query_count"] = rec_metrics["query_count"]
                        row["reconstruction_error_l2"] = rec_metrics["reconstruction_error_l2"]
                        row["within_threshold"] = rec_metrics["within_threshold"]
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                        row["query_count"] = oracle.query_count
                        row["reconstruction_error_l2"] = None
                        row["within_threshold"] = False

                rows.append(row)

            completed_steps += 1
            if progress_callback is not None:
                progress_callback(
                    completed_steps,
                    total_steps,
                    f"Trial {trial_index + 1}/{spec.trial_count} | sigma={sigma:.4f}",
                )

    pooled_genuine_dist = (
        np.concatenate(all_genuine_distances)
        if all_genuine_distances
        else np.empty(0, dtype=np.float64)
    )
    pooled_impostor_dist = (
        np.concatenate(all_impostor_distances)
        if all_impostor_distances
        else np.empty(0, dtype=np.float64)
    )

    theoretical_curves: list[dict[str, float | None]] = []
    for sigma in noise_sigmas:
        rates = expected_noisy_rates(
            pooled_genuine_dist,
            pooled_impostor_dist,
            threshold=active_threshold,
            noise_sigma=float(sigma),
        )
        theoretical_curves.append(
            {
                "noise_sigma": float(sigma),
                "sigma_over_threshold": float(sigma / active_threshold),
                "expected_frr": rates["expected_frr"],
                "expected_fmr": rates["expected_fmr"],
            }
        )

    scenario_params: dict[str, Any] = {
        "background_size": spec.background_size,
        "genuine_size": spec.genuine_size,
        "impostor_size": spec.impostor_size,
        "effective_dim": effective_dim,
        "explained_variance_ratio": spec.explained_variance_ratio,
        "head_decay": spec.head_decay,
        "genuine_spread": spec.genuine_spread,
        "random_rotation": spec.random_rotation,
        "target_fmr": spec.target_fmr,
        "calibration_impostor_size": spec.calibration_impostor_size,
        "calibration_method": spec.calibration_method,
        "calibration_result": calibration_result.to_dict() if calibration_result else None,
        "methods": list(spec.methods),
        "algorithm1_budget": spec.algorithm1_budget,
        "breaking_set_source": spec.breaking_set_source,
        "sigma_max_ratio": spec.sigma_max_ratio,
        "sigma_grid_points": spec.sigma_grid_points,
        "base_threshold_before_calibration": float(base.threshold),
    }

    diagnostics: dict[str, Any] = {
        "genuine_distances": pooled_genuine_dist,
        "impostor_distances": pooled_impostor_dist,
        "theoretical_curves": theoretical_curves,
        "calibration_result": calibration_result,
        "first_population": first_population,
    }

    return ExperimentRun(
        scenario="noise_defense_512d" if resolved_config.dimension == 512 else f"noise_defense_{resolved_config.dimension}d",
        run_id=run_id or _default_run_id("noise_defense"),
        config=resolved_config,
        noise_sigmas=noise_sigmas,
        trial_count=spec.trial_count,
        scenario_params=scenario_params,
        versions=collect_library_versions(),
        rows=rows,
        diagnostics=diagnostics,
    )


def run_baseline_comparison_experiment(
    *,
    base_config: ExperimentConfig | None = None,
    trial_count: int = 5,
    query_budgets: Sequence[int] = (50, 200, 500, 1000, 2500, 5000, 10260),
    background_size: int = 1000,
    genuine_size: int = 100,
    impostor_size: int = 500,
    effective_dim: int | None = None,
    explained_variance_ratio: float = 0.95,
    head_decay: float = 0.06,
    genuine_spread: float = 1.25,
    target_fmr: float | None = 0.01,
    calibration_impostor_size: int = 2000,
    run_id: str | None = None,
) -> ExperimentRun:
    """Compare Algorithm 1 (naive averaging across query budgets) vs Algorithm 2 at sigma=0."""
    cfg = base_config or ExperimentConfig()
    eff_dim = default_effective_dim(cfg.dimension) if effective_dim is None else effective_dim

    active_threshold = float(cfg.threshold)
    calibration_result: CalibrationResult | None = None
    if target_fmr is not None:
        cal_rng = make_calibration_rng(cfg.random_seed)
        cal_template, cal_impostors = generate_calibration_impostors(
            cfg.dimension,
            calibration_impostor_size,
            rng=cal_rng,
            effective_dim=eff_dim,
            explained_variance_ratio=explained_variance_ratio,
            head_decay=head_decay,
        )
        calibration_result = calibrate_threshold(
            cal_template, cal_impostors, target_fmr=target_fmr
        )
        active_threshold = calibration_result.threshold

    resolved_config = ExperimentConfig(
        dimension=cfg.dimension,
        threshold=active_threshold,
        noise_sigma=0.0,
        random_seed=cfg.random_seed,
        bisection_steps=cfg.bisection_steps,
    )

    pop_cfg = PopulationConfig(
        dimension=resolved_config.dimension,
        background_size=background_size,
        genuine_size=genuine_size,
        impostor_size=impostor_size,
        genuine_spread=genuine_spread,
        effective_dim=eff_dim,
        explained_variance_ratio=explained_variance_ratio,
        head_decay=head_decay,
    )

    budgets = sorted({int(b) for b in query_budgets if int(b) >= 1})
    if not budgets:
        raise ValueError("query_budgets must contain at least one positive integer")
    max_budget = budgets[-1]

    rows: list[dict[str, Any]] = []
    for trial_index in range(trial_count):
        data_rng = make_data_rng(resolved_config.random_seed, trial_index)
        population = generate_population(pop_cfg, rng=data_rng)

        # Algorithm 1 trajectory across all requested query budgets in a single run.
        oracle_rng1, attack_rng1 = make_attack_rngs(resolved_config.random_seed, trial_index, 0, 1)
        oracle1 = BiometricOracle(population.template, resolved_config, rng=oracle_rng1)
        _, history = algorithm1_local_search(
            oracle1,
            resolved_config,
            population.genuine,
            rng=attack_rng1,
            query_budget=max_budget,
            snapshot_queries=tuple(budgets),
        )
        for snap in history:
            est = snap["estimate"]
            q_used = int(snap["query_count"])
            rec = compute_reconstruction_metrics(
                population.template, est, active_threshold, query_count=q_used
            )
            row = _empty_row(
                trial_index=trial_index,
                noise_index=0,
                method=f"algorithm1_q{q_used}",
                dimension=resolved_config.dimension,
                threshold=active_threshold,
                noise_sigma=0.0,
            )
            row["query_count"] = q_used
            row["reconstruction_error_l2"] = rec["reconstruction_error_l2"]
            row["within_threshold"] = rec["within_threshold"]
            rows.append(row)

        # Algorithm 2 full noiseless reconstruction.
        oracle_rng2, attack_rng2 = make_attack_rngs(resolved_config.random_seed, trial_index, 0, 2)
        oracle2 = BiometricOracle(population.template, resolved_config, rng=oracle_rng2)
        est2 = algorithm2(oracle2, resolved_config, population.genuine, rng=attack_rng2)
        rec2 = compute_reconstruction_metrics(
            population.template, est2, active_threshold, query_count=oracle2.query_count
        )
        row2 = _empty_row(
            trial_index=trial_index,
            noise_index=0,
            method="algorithm2",
            dimension=resolved_config.dimension,
            threshold=active_threshold,
            noise_sigma=0.0,
        )
        row2["query_count"] = rec2["query_count"]
        row2["reconstruction_error_l2"] = rec2["reconstruction_error_l2"]
        row2["within_threshold"] = rec2["within_threshold"]
        rows.append(row2)

    return ExperimentRun(
        scenario="baseline_comparison_512d" if resolved_config.dimension == 512 else f"baseline_comparison_{resolved_config.dimension}d",
        run_id=run_id or _default_run_id("baseline_comparison"),
        config=resolved_config,
        noise_sigmas=[0.0],
        trial_count=trial_count,
        scenario_params={
            "query_budgets": budgets,
            "background_size": background_size,
            "genuine_size": genuine_size,
            "impostor_size": impostor_size,
            "effective_dim": eff_dim,
            "explained_variance_ratio": explained_variance_ratio,
            "head_decay": head_decay,
            "genuine_spread": genuine_spread,
            "target_fmr": target_fmr,
            "calibration_impostor_size": calibration_impostor_size,
            "calibration_result": calibration_result.to_dict() if calibration_result else None,
            "base_threshold_before_calibration": float(cfg.threshold),
        },
        versions=collect_library_versions(),
        rows=rows,
    )


@dataclass(frozen=True)
class ImprovementPopulation:
    """Populacja i kalibracja progu w eksperymentach z PCA i LSQ."""

    background_size: int = 1000
    genuine_size: int = 50
    effective_dim: int | None = None
    explained_variance_ratio: float = 0.95
    head_decay: float = 0.06
    genuine_spread: float = 1.25
    target_fmr: float | None = 0.01
    calibration_impostor_size: int = 2000

    def population_config(self, dimension: int) -> PopulationConfig:
        return PopulationConfig(
            dimension=dimension,
            background_size=self.background_size,
            genuine_size=self.genuine_size,
            impostor_size=0,
            genuine_spread=self.genuine_spread,
            effective_dim=self.effective_dim,
            explained_variance_ratio=self.explained_variance_ratio,
            head_decay=self.head_decay,
        )


def _calibrate_config(
    base: ExperimentConfig, population: ImprovementPopulation
) -> tuple[ExperimentConfig, CalibrationResult | None]:
    """Ustaw próg T na docelowy FMR; bez target_fmr zostaje próg z konfiguracji."""
    if population.target_fmr is None:
        return replace(base, noise_sigma=0.0), None
    template, impostors = generate_calibration_impostors(
        base.dimension,
        population.calibration_impostor_size,
        rng=make_calibration_rng(base.random_seed),
        effective_dim=population.population_config(base.dimension).effective_dim,
        explained_variance_ratio=population.explained_variance_ratio,
        head_decay=population.head_decay,
    )
    calibration = calibrate_threshold(template, impostors, target_fmr=population.target_fmr)
    return replace(base, threshold=calibration.threshold, noise_sigma=0.0), calibration


def _attack_row(
    config: ExperimentConfig,
    template: np.ndarray,
    estimate: np.ndarray | None,
    *,
    method: str,
    query_count: int,
    trial_index: int,
    noise_index: int = 0,
) -> dict[str, Any]:
    row = _empty_row(
        trial_index=trial_index,
        noise_index=noise_index,
        method=method,
        dimension=config.dimension,
        threshold=config.threshold,
        noise_sigma=config.noise_sigma,
    )
    row["query_count"] = query_count
    row["within_threshold"] = False
    if estimate is not None:
        metrics = compute_reconstruction_metrics(template, estimate, config.threshold)
        row["reconstruction_error_l2"] = metrics["reconstruction_error_l2"]
        row["within_threshold"] = metrics["within_threshold"]
    return row


def _run_lstsq_attack(
    config: ExperimentConfig,
    population: SyntheticPopulation,
    *,
    method: str,
    method_index: int,
    trial_index: int,
    noise_index: int = 0,
    n_points: int | None = None,
    basis: np.ndarray | None = None,
) -> dict[str, Any]:
    oracle_rng, attack_rng = make_attack_rngs(
        config.random_seed, trial_index, noise_index, method_index
    )
    oracle = BiometricOracle(population.template, config, rng=oracle_rng)
    try:
        estimate = algorithm2_lstsq(
            oracle, config, population.genuine, rng=attack_rng, n_points=n_points, basis=basis
        )
    except ValueError:  # wyrocznia odrzuciła wszystkie próbki startowe
        estimate = None
    return _attack_row(
        config,
        population.template,
        estimate,
        method=method,
        query_count=oracle.query_count,
        trial_index=trial_index,
        noise_index=noise_index,
    )


def run_query_efficiency_experiment(
    *,
    base_config: ExperimentConfig | None = None,
    population: ImprovementPopulation | None = None,
    trial_count: int = 3,
    lstsq_points: Sequence[int] = (50, 100, 200, 400),
    pca_components: Sequence[int] = (16, 32, 64, 128),
    algorithm1_budgets: Sequence[int] = (500, 1000, 2500, 5000, 10260),
    run_id: str | None = None,
) -> ExperimentRun:
    """Porównaj bez szumu błąd i liczbę zapytań Algorithm 1, Algorithm 2, LSQ i PCA."""
    base = base_config or ExperimentConfig()
    population = population or ImprovementPopulation()
    config, calibration = _calibrate_config(base, population)
    pop_cfg = population.population_config(config.dimension)
    budgets = sorted(set(algorithm1_budgets))

    rows: list[dict[str, Any]] = []
    for trial_index in range(trial_count):
        pop = generate_population(pop_cfg, rng=make_data_rng(config.random_seed, trial_index))

        oracle_rng, attack_rng = make_attack_rngs(config.random_seed, trial_index, 0, 0)
        _, history = algorithm1_local_search(
            BiometricOracle(pop.template, config, rng=oracle_rng),
            config,
            pop.genuine,
            rng=attack_rng,
            query_budget=budgets[-1],
            snapshot_queries=tuple(budgets),
        )
        for snapshot in history:
            queries = int(snapshot["query_count"])
            rows.append(
                _attack_row(
                    config,
                    pop.template,
                    snapshot["estimate"],
                    method=f"algorithm1_q{queries}",
                    query_count=queries,
                    trial_index=trial_index,
                )
            )

        oracle_rng, attack_rng = make_attack_rngs(config.random_seed, trial_index, 0, 1)
        oracle = BiometricOracle(pop.template, config, rng=oracle_rng)
        estimate = algorithm2(oracle, config, pop.genuine, rng=attack_rng)
        rows.append(
            _attack_row(
                config,
                pop.template,
                estimate,
                method="algorithm2",
                query_count=oracle.query_count,
                trial_index=trial_index,
            )
        )

        variants = [(f"lstsq_n{n}", n, None) for n in lstsq_points]
        variants += [
            (f"pca_m{m}_n{m + 1}", m + 1, fit_pca_basis(pop.background, m)) for m in pca_components
        ]
        for method_index, (method, n_points, basis) in enumerate(variants, start=2):
            rows.append(
                _run_lstsq_attack(
                    config,
                    pop,
                    method=method,
                    method_index=method_index,
                    trial_index=trial_index,
                    n_points=n_points,
                    basis=basis,
                )
            )

    return ExperimentRun(
        scenario=f"query_efficiency_{config.dimension}d",
        run_id=run_id or _default_run_id("query_efficiency"),
        config=config,
        noise_sigmas=[0.0],
        trial_count=trial_count,
        scenario_params={
            **asdict(population),
            "calibration_result": calibration.to_dict() if calibration else None,
            "base_threshold_before_calibration": base.threshold,
            "lstsq_points": list(lstsq_points),
            "pca_components": list(pca_components),
            "algorithm1_budgets": budgets,
        },
        versions=collect_library_versions(),
        rows=rows,
    )


def run_lsq_noise_experiment(
    *,
    base_config: ExperimentConfig | None = None,
    population: ImprovementPopulation | None = None,
    trial_count: int = 3,
    noise_ratios: Sequence[float] = (0.0, 0.05, 0.1, 0.2),
    point_counts: Sequence[int] | None = None,
    pca_components: int = 64,
    pca_point_counts: Sequence[int] | None = None,
    run_id: str | None = None,
) -> ExperimentRun:
    """Zmierz, jak dodatkowe punkty brzegowe zmniejszają błąd przy szumie sigma = ratio * T.

    Domyślne liczby punktów to wielokrotności d+1 (cała przestrzeń) i m+1 (PCA).
    """
    base = base_config or ExperimentConfig()
    population = population or ImprovementPopulation()
    config, calibration = _calibrate_config(base, population)
    pop_cfg = population.population_config(config.dimension)
    m = pca_components
    point_counts = point_counts or [k * (config.dimension + 1) for k in (1, 2, 3)]
    pca_point_counts = pca_point_counts or [k * (m + 1) for k in (1, 3, 8)]
    noise_sigmas = [ratio * config.threshold for ratio in noise_ratios]

    rows: list[dict[str, Any]] = []
    for trial_index in range(trial_count):
        pop = generate_population(pop_cfg, rng=make_data_rng(config.random_seed, trial_index))
        basis = fit_pca_basis(pop.background, m)
        variants = [(f"lstsq_n{n}", n, None) for n in point_counts]
        variants += [(f"pca_m{m}_n{n}", n, basis) for n in pca_point_counts]
        for noise_index, sigma in enumerate(noise_sigmas):
            for method_index, (method, n_points, method_basis) in enumerate(variants):
                rows.append(
                    _run_lstsq_attack(
                        replace(config, noise_sigma=sigma),
                        pop,
                        method=method,
                        method_index=method_index,
                        trial_index=trial_index,
                        noise_index=noise_index,
                        n_points=n_points,
                        basis=method_basis,
                    )
                )

    return ExperimentRun(
        scenario=f"lsq_noise_{config.dimension}d",
        run_id=run_id or _default_run_id("lsq_noise"),
        config=config,
        noise_sigmas=noise_sigmas,
        trial_count=trial_count,
        scenario_params={
            **asdict(population),
            "calibration_result": calibration.to_dict() if calibration else None,
            "base_threshold_before_calibration": base.threshold,
            "noise_ratios": list(noise_ratios),
            "point_counts": list(point_counts),
            "pca_components": m,
            "pca_point_counts": list(pca_point_counts),
        },
        versions=collect_library_versions(),
        rows=rows,
    )


def _format_csv_value(column: str, value: Any) -> str:
    if value is None:
        return ""
    if column == "within_threshold":
        return "1" if bool(value) else "0"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _parse_csv_row(raw: Mapping[str, str]) -> dict[str, Any]:
    int_cols = {
        "trial_index",
        "noise_index",
        "dimension",
        "query_count",
        "genuine_count",
        "false_reject_count",
        "impostor_count",
        "false_match_count",
    }
    float_cols = {
        "threshold",
        "noise_sigma",
        "reconstruction_error_l2",
        "frr",
        "fmr",
    }

    parsed: dict[str, Any] = {}
    for col in RESULTS_CSV_COLUMNS:
        text = raw.get(col, "")
        if text == "":
            parsed[col] = None
        elif col == "within_threshold":
            parsed[col] = text == "1"
        elif col in int_cols:
            parsed[col] = int(text)
        elif col in float_cols:
            parsed[col] = float(text)
        else:
            parsed[col] = text
    return parsed


def save_experiment_run(
    run: ExperimentRun,
    reports_root: str | Path = Path("reports"),
) -> Path:
    """Save ``config.json`` and ``results.csv`` into ``<reports_root>/<run.run_id>/``."""
    if not isinstance(run, ExperimentRun):
        raise TypeError("run must be an ExperimentRun")

    run_dir = Path(reports_root) / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(run.config_payload(), handle, indent=2, ensure_ascii=False)

    csv_path = run_dir / "results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=",")
        writer.writerow(RESULTS_CSV_COLUMNS)
        for row in run.rows:
            writer.writerow([_format_csv_value(col, row.get(col)) for col in RESULTS_CSV_COLUMNS])

    return run_dir


def load_experiment_run(run_dir: str | Path) -> ExperimentRun:
    """Load an experiment run from ``<run_dir>/config.json`` and ``results.csv``."""
    directory = Path(run_dir)
    with (directory / "config.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    config = ExperimentConfig(**payload["config"])
    rows: list[dict[str, Any]] = []
    with (directory / "results.csv").open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RESULTS_CSV_COLUMNS:
            raise ValueError(
                f"Unexpected CSV columns in {directory / 'results.csv'}: {reader.fieldnames}"
            )
        for raw in reader:
            rows.append(_parse_csv_row(raw))

    return ExperimentRun(
        scenario=payload["scenario"],
        run_id=payload.get("run_id", directory.name),
        config=config,
        noise_sigmas=[float(s) for s in payload["noise_sigmas"]],
        trial_count=int(payload["trial_count"]),
        scenario_params=dict(payload.get("scenario_params", {})),
        versions=dict(payload.get("versions", {})),
        rows=rows,
    )


def reproduce_experiment(run_dir: str | Path) -> ExperimentRun:
    """Re-execute a saved experiment solely from its ``config.json``."""
    saved = load_experiment_run(run_dir)
    params = saved.scenario_params
    base_threshold = float(params.get("base_threshold_before_calibration", saved.config.threshold))
    base_config = ExperimentConfig(
        dimension=saved.config.dimension,
        threshold=base_threshold,
        noise_sigma=0.0,
        random_seed=saved.config.random_seed,
        bisection_steps=saved.config.bisection_steps,
    )

    if saved.scenario.startswith("noise_defense"):
        spec = DefenseExperimentConfig(
            base_config=base_config,
            noise_sigmas=tuple(saved.noise_sigmas),
            trial_count=saved.trial_count,
            background_size=int(params["background_size"]),
            genuine_size=int(params["genuine_size"]),
            impostor_size=int(params["impostor_size"]),
            effective_dim=int(params["effective_dim"]),
            explained_variance_ratio=float(params["explained_variance_ratio"]),
            head_decay=float(params["head_decay"]),
            genuine_spread=float(params["genuine_spread"]),
            random_rotation=bool(params.get("random_rotation", False)),
            target_fmr=params.get("target_fmr"),
            calibration_impostor_size=int(params.get("calibration_impostor_size", 2000)),
            calibration_method=str(params.get("calibration_method", "empirical_quantile")),
            methods=tuple(params["methods"]),
            algorithm1_budget=params.get("algorithm1_budget"),
            breaking_set_source=str(params.get("breaking_set_source", "genuine")),
            sigma_max_ratio=float(params.get("sigma_max_ratio", 0.2)),
            sigma_grid_points=int(params.get("sigma_grid_points", len(saved.noise_sigmas))),
        )
        return run_noise_defense_experiment(spec, run_id=saved.run_id)

    if saved.scenario.startswith("baseline_comparison"):
        return run_baseline_comparison_experiment(
            base_config=base_config,
            trial_count=saved.trial_count,
            query_budgets=tuple(params["query_budgets"]),
            background_size=int(params["background_size"]),
            genuine_size=int(params["genuine_size"]),
            impostor_size=int(params["impostor_size"]),
            effective_dim=int(params["effective_dim"]),
            explained_variance_ratio=float(params["explained_variance_ratio"]),
            head_decay=float(params["head_decay"]),
            genuine_spread=float(params["genuine_spread"]),
            target_fmr=params.get("target_fmr"),
            calibration_impostor_size=int(params.get("calibration_impostor_size", 2000)),
            run_id=saved.run_id,
        )

    if saved.scenario.startswith(("query_efficiency", "lsq_noise")):
        population = ImprovementPopulation(
            **{name: params[name] for name in ImprovementPopulation.__dataclass_fields__}
        )
        if saved.scenario.startswith("query_efficiency"):
            return run_query_efficiency_experiment(
                base_config=base_config,
                population=population,
                trial_count=saved.trial_count,
                lstsq_points=params["lstsq_points"],
                pca_components=params["pca_components"],
                algorithm1_budgets=params["algorithm1_budgets"],
                run_id=saved.run_id,
            )
        return run_lsq_noise_experiment(
            base_config=base_config,
            population=population,
            trial_count=saved.trial_count,
            noise_ratios=params["noise_ratios"],
            point_counts=params["point_counts"],
            pca_components=params["pca_components"],
            pca_point_counts=params["pca_point_counts"],
            run_id=saved.run_id,
        )

    raise ValueError(f"Unsupported scenario for reproduction: {saved.scenario!r}")
