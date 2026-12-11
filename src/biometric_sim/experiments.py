"""Experiment orchestration, parameter sweeps, and reproducible result export."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from biometric_sim.attacks import (
    AttackResult,
    averaging_attack,
    base_geometric_attack,
    fit_pca_subspace,
    lsq_attack,
    pca_attack,
)
from biometric_sim.config import ExperimentConfig
from biometric_sim.data import SyntheticDataset, create_synthetic_dataset
from biometric_sim.metrics import (
    attack_succeeded,
    calibrate_threshold_for_fmr,
    evaluate_biometric_rates,
    reconstruction_error,
)
from biometric_sim.oracle import BiometricOracle


DEFAULT_REPORTS_DIR = Path("reports")


@dataclass(frozen=True)
class Geometry2DResults:
    """Outputs for Chart 1: 2D noiseless vs noisy attack geometry."""

    true_template: NDArray[np.float64]
    threshold: float
    noisy_sigma: float
    clean_result: AttackResult
    noisy_result: AttackResult


def make_interior_start_point(
    template: NDArray[np.float64],
    threshold: float,
    offset_fraction: float = 0.45,
    random_seed: int = 7,
) -> NDArray[np.float64]:
    """Create a guaranteed interior starting point c inside ||f - c||_2 < T."""
    rng = np.random.default_rng(random_seed)
    direction = rng.normal(0.0, 1.0, size=template.shape[0])
    direction /= np.linalg.norm(direction)
    return template + (offset_fraction * threshold) * direction


def save_experiment_records(
    records: Sequence[dict[str, Any]],
    config: dict[str, Any],
    base_name: str,
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
) -> tuple[Path, Path]:
    """Persist tabular records to CSV and full metadata+records to JSON."""
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{base_name}.json"
    csv_path = out_dir / f"{base_name}.csv"

    payload = {
        "config": config,
        "synthetic_data_notice": (
            "All data in this experiment are locally generated synthetic vectors."
        ),
        "records": list(records),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    return csv_path, json_path


def run_2d_geometry_experiment(
    threshold: float = 0.5,
    noisy_sigma_ratio: float = 0.08,
    bisection_steps: int = 20,
    random_seed: int = 42,
) -> Geometry2DResults:
    """Module 1: Run clean and noisy base attacks in 2D with full bisection traces."""
    true_f = np.array([0.25, 0.35], dtype=np.float64)
    start_c = np.array([0.05, 0.20], dtype=np.float64)
    noisy_sigma = noisy_sigma_ratio * threshold

    clean_oracle = BiometricOracle(
        template=true_f,
        threshold=threshold,
        noise_sigma=0.0,
        random_seed=random_seed,
    )
    clean_res = base_geometric_attack(
        oracle=clean_oracle,
        start_point=start_c,
        bisection_steps=bisection_steps,
        initial_step=0.15,
        random_seed=random_seed,
        record_traces=True,
    )

    noisy_oracle = BiometricOracle(
        template=true_f,
        threshold=threshold,
        noise_sigma=noisy_sigma,
        random_seed=random_seed + 1,
    )
    noisy_res = base_geometric_attack(
        oracle=noisy_oracle,
        start_point=start_c,
        bisection_steps=bisection_steps,
        initial_step=0.15,
        random_seed=random_seed,
        record_traces=True,
    )

    return Geometry2DResults(
        true_template=true_f,
        threshold=threshold,
        noisy_sigma=noisy_sigma,
        clean_result=clean_res,
        noisy_result=noisy_res,
    )


def run_512d_comparison_experiment(
    dataset: SyntheticDataset | None = None,
    target_fmr: float = 0.01,
    bisection_steps: int = 20,
    averaging_budgets: Sequence[int] = (500, 1500, 4000, 8000, 12000),
    lsq_budgets: Sequence[int] = (50, 100, 200, 400),
    pca_components_list: Sequence[int] = (32, 64, 128),
    random_seed: int = 42,
    reports_dir: Path | str | None = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Modules 2, 4, 5: Compare averaging, base attack, low-budget LSQ, and PCA."""
    ds = dataset or create_synthetic_dataset(random_seed=random_seed)
    threshold = calibrate_threshold_for_fmr(
        ds.victim, ds.impostors, target_fmr=target_fmr, metric="euclidean"
    )
    # Realistic starting point: an accepted background/population vector near the victim
    # (or an anisotropic interior probe so PCA prior reflects real embedding geometry).
    dists_imp = np.linalg.norm(ds.impostors - ds.victim[None, :], axis=1)
    closest_imp = ds.impostors[int(np.argmin(dists_imp))]
    if float(np.linalg.norm(closest_imp - ds.victim)) < threshold:
        start_c = closest_imp.copy()
    else:
        start_c = make_interior_start_point(
            ds.victim, threshold, offset_fraction=0.55, random_seed=random_seed + 5
        )

    records: list[dict[str, Any]] = []

    # 1. Baseline: naive averaging (Algorithm 1)
    for budget in averaging_budgets:
        oracle = BiometricOracle(
            template=ds.victim, threshold=threshold, noise_sigma=0.0, random_seed=random_seed
        )
        res = averaging_attack(
            oracle=oracle,
            start_point=start_c,
            n_queries=int(budget),
            step_scale=threshold * 0.6,
            random_seed=random_seed,
        )
        err = reconstruction_error(ds.victim, res.estimate)
        records.append(
            {
                "family": "averaging",
                "label": f"Averaging ({budget} q)",
                "param": int(budget),
                "query_count": res.query_count,
                "reconstruction_error": err,
                "attack_success": attack_succeeded(ds.victim, res.estimate, threshold),
            }
        )

    # 2. Base geometric attack (Algorithm 2)
    oracle = BiometricOracle(
        template=ds.victim, threshold=threshold, noise_sigma=0.0, random_seed=random_seed
    )
    base_res = base_geometric_attack(
        oracle=oracle,
        start_point=start_c,
        bisection_steps=bisection_steps,
        initial_step=threshold * 0.5,
        random_seed=random_seed,
    )
    records.append(
        {
            "family": "base_geometric",
            "label": f"Base 512D (d+1={ds.dimension + 1})",
            "param": ds.dimension + 1,
            "query_count": base_res.query_count,
            "reconstruction_error": reconstruction_error(ds.victim, base_res.estimate),
            "attack_success": attack_succeeded(ds.victim, base_res.estimate, threshold),
        }
    )

    # 3. Improvement 2 (low-budget LSQ, below d+1)
    for k in lsq_budgets:
        oracle = BiometricOracle(
            template=ds.victim, threshold=threshold, noise_sigma=0.0, random_seed=random_seed
        )
        res = lsq_attack(
            oracle=oracle,
            start_point=start_c,
            n_boundary_points=int(k),
            bisection_steps=bisection_steps,
            initial_step=threshold * 0.5,
            random_seed=random_seed,
        )
        records.append(
            {
                "family": "lsq_low_budget",
                "label": f"LSQ ({k} pts)",
                "param": int(k),
                "query_count": res.query_count,
                "reconstruction_error": reconstruction_error(ds.victim, res.estimate),
                "attack_success": attack_succeeded(ds.victim, res.estimate, threshold),
            }
        )

    # 4. Improvement 1 (PCA prior fitted on public background excluding victim)
    for m in pca_components_list:
        if m >= ds.dimension:
            continue
        _, components = fit_pca_subspace(ds.impostors, n_components=int(m))
        oracle = BiometricOracle(
            template=ds.victim, threshold=threshold, noise_sigma=0.0, random_seed=random_seed
        )
        res = pca_attack(
            oracle=oracle,
            start_point=start_c,
            pca_components=components,
            bisection_steps=bisection_steps,
            initial_step=threshold * 0.5,
            random_seed=random_seed,
        )
        records.append(
            {
                "family": "pca",
                "label": f"PCA (m={m})",
                "param": int(m),
                "query_count": res.query_count,
                "reconstruction_error": reconstruction_error(ds.victim, res.estimate),
                "attack_success": attack_succeeded(ds.victim, res.estimate, threshold),
            }
        )

    config_meta = {
        "dimension": ds.dimension,
        "target_fmr": target_fmr,
        "calibrated_threshold": threshold,
        "bisection_steps": bisection_steps,
        "random_seed": random_seed,
        "n_impostors": int(ds.impostors.shape[0]),
        "n_genuine": int(ds.genuine_samples.shape[0]),
    }

    if reports_dir is not None:
        save_experiment_records(
            records=records,
            config=config_meta,
            base_name="comparison_512d",
            reports_dir=reports_dir,
        )

    return {"config": config_meta, "records": records}


def run_noise_defense_experiment(
    dataset: SyntheticDataset | None = None,
    target_fmr: float = 0.01,
    sigma_ratios: Sequence[float] = (0.0, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20),
    n_attack_trials: int = 3,
    rate_repeats: int = 3,
    bisection_steps: int = 20,
    random_seed: int = 42,
    reports_dir: Path | str | None = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Module 3: Sweep decision noise sigma in [0, 0.2*T], measuring attack vs FRR/FMR."""
    ds = dataset or create_synthetic_dataset(random_seed=random_seed)
    threshold = calibrate_threshold_for_fmr(
        ds.victim, ds.impostors, target_fmr=target_fmr, metric="euclidean"
    )
    start_c = make_interior_start_point(
        ds.victim, threshold, offset_fraction=0.50, random_seed=random_seed + 11
    )

    records: list[dict[str, Any]] = []
    for idx, ratio in enumerate(sigma_ratios):
        sigma = float(ratio * threshold)
        errors: list[float] = []
        successes: list[bool] = []
        queries: list[int] = []

        for trial in range(n_attack_trials):
            trial_seed = random_seed + idx * 100 + trial
            oracle = BiometricOracle(
                template=ds.victim,
                threshold=threshold,
                noise_sigma=sigma,
                random_seed=trial_seed,
            )
            res = base_geometric_attack(
                oracle=oracle,
                start_point=start_c,
                bisection_steps=bisection_steps,
                initial_step=threshold * 0.5,
                random_seed=trial_seed + 50,
            )
            errors.append(reconstruction_error(ds.victim, res.estimate))
            successes.append(attack_succeeded(ds.victim, res.estimate, threshold))
            queries.append(res.query_count)

        # Evaluate biometric utility (FRR / FMR) on a dedicated oracle
        eval_oracle = BiometricOracle(
            template=ds.victim,
            threshold=threshold,
            noise_sigma=sigma,
            random_seed=random_seed + 9000 + idx,
        )
        rates = evaluate_biometric_rates(
            oracle=eval_oracle,
            genuine_samples=ds.genuine_samples,
            impostors=ds.impostors,
            repeats=rate_repeats,
        )

        records.append(
            {
                "sigma_ratio": float(ratio),
                "sigma": sigma,
                "mean_reconstruction_error": float(np.mean(errors)),
                "std_reconstruction_error": float(np.std(errors)),
                "attack_success_rate": float(np.mean(successes)),
                "mean_query_count": float(np.mean(queries)),
                "attack_trials": int(n_attack_trials),
                "frr": rates.frr,
                "fmr": rates.fmr,
                "false_rejects": rates.false_rejects,
                "genuine_trials": rates.genuine_trials,
                "false_matches": rates.false_matches,
                "impostor_trials": rates.impostor_trials,
            }
        )

    config_meta = ExperimentConfig(
        dimension=ds.dimension,
        threshold=threshold,
        noise_sigma=0.0,
        random_seed=random_seed,
        bisection_steps=bisection_steps,
        metric="euclidean",
    ).to_dict()
    config_meta.update(
        {
            "target_fmr": target_fmr,
            "sigma_ratios": [float(r) for r in sigma_ratios],
            "n_attack_trials": int(n_attack_trials),
            "rate_repeats": int(rate_repeats),
            "n_genuine": int(ds.genuine_samples.shape[0]),
            "n_impostors": int(ds.impostors.shape[0]),
        }
    )

    if reports_dir is not None:
        save_experiment_records(
            records=records,
            config=config_meta,
            base_name="noise_defense_results",
            reports_dir=reports_dir,
        )

    return {"config": config_meta, "records": records}


def run_arms_race_experiment(
    dataset: SyntheticDataset | None = None,
    target_fmr: float = 0.01,
    sigma_ratios: Sequence[float] = (0.04, 0.08),
    boundary_budgets: Sequence[int] = (513, 700, 900, 1200, 1500),
    bisection_steps: int = 20,
    random_seed: int = 42,
    reports_dir: Path | str | None = DEFAULT_REPORTS_DIR,
) -> dict[str, Any]:
    """Module 5 (anti-noise LSQ): Overdetermined lstsq counterattack vs noisy threshold."""
    ds = dataset or create_synthetic_dataset(random_seed=random_seed)
    threshold = calibrate_threshold_for_fmr(
        ds.victim, ds.impostors, target_fmr=target_fmr, metric="euclidean"
    )
    start_c = make_interior_start_point(
        ds.victim, threshold, offset_fraction=0.50, random_seed=random_seed + 19
    )

    records: list[dict[str, Any]] = []
    for s_idx, ratio in enumerate(sigma_ratios):
        sigma = float(ratio * threshold)
        for b_idx, n_pts in enumerate(boundary_budgets):
            run_seed = random_seed + s_idx * 1000 + b_idx * 17
            oracle = BiometricOracle(
                template=ds.victim,
                threshold=threshold,
                noise_sigma=sigma,
                random_seed=run_seed,
            )
            res = lsq_attack(
                oracle=oracle,
                start_point=start_c,
                n_boundary_points=int(n_pts),
                bisection_steps=bisection_steps,
                initial_step=threshold * 0.5,
                random_seed=run_seed + 7,
            )
            records.append(
                {
                    "sigma_ratio": float(ratio),
                    "sigma": sigma,
                    "n_boundary_points": int(n_pts),
                    "query_count": res.query_count,
                    "reconstruction_error": reconstruction_error(ds.victim, res.estimate),
                    "attack_success": attack_succeeded(ds.victim, res.estimate, threshold),
                }
            )

    config_meta = {
        "dimension": ds.dimension,
        "target_fmr": target_fmr,
        "calibrated_threshold": threshold,
        "sigma_ratios": [float(r) for r in sigma_ratios],
        "boundary_budgets": [int(b) for b in boundary_budgets],
        "bisection_steps": bisection_steps,
        "random_seed": random_seed,
    }

    if reports_dir is not None:
        save_experiment_records(
            records=records,
            config=config_meta,
            base_name="arms_race_lsq",
            reports_dir=reports_dir,
        )

    return {"config": config_meta, "records": records}


def run_all_experiments(
    reports_dir: Path | str = DEFAULT_REPORTS_DIR,
    random_seed: int = 42,
) -> dict[str, Path]:
    """Run all 4 modules' experiments, persist CSV/JSON reports, and render Charts 1–4."""
    from biometric_sim.visualization import (
        plot_2d_geometry,
        plot_512d_comparison,
        plot_arms_race,
        plot_noise_defense,
    )

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = create_synthetic_dataset(random_seed=random_seed)

    geo_res = run_2d_geometry_experiment(random_seed=random_seed)
    c1 = out_dir / "chart1_geometry_2d.png"
    plot_2d_geometry(geo_res, save_path=c1)

    comp_res = run_512d_comparison_experiment(
        dataset=dataset, random_seed=random_seed, reports_dir=out_dir
    )
    c2 = out_dir / "chart2_accuracy_512d.png"
    plot_512d_comparison(comp_res, save_path=c2)

    defense_res = run_noise_defense_experiment(
        dataset=dataset, random_seed=random_seed, reports_dir=out_dir
    )
    c3 = out_dir / "chart3_noise_defense.png"
    plot_noise_defense(defense_res, save_path=c3)

    arms_res = run_arms_race_experiment(
        dataset=dataset, random_seed=random_seed, reports_dir=out_dir
    )
    c4 = out_dir / "chart4_arms_race_lsq.png"
    plot_arms_race(arms_res, save_path=c4)

    return {
        "chart1": c1,
        "chart2": c2,
        "chart3": c3,
        "chart4": c4,
    }


if __name__ == "__main__":
    outputs = run_all_experiments()
    for name, path in outputs.items():
        print(f"Generated {name}: {path}")

