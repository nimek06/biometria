"""Generuje cztery wykresy wynikowe oraz config.json i results.csv każdego eksperymentu.

PYTHONPATH=src python3 scripts/wykresy.py --preset quick   # 64D, kilka sekund
PYTHONPATH=src python3 scripts/wykresy.py --preset full    # 512D, ok. minuty
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.experiments import (
    DefenseExperimentConfig,
    ImprovementPopulation,
    make_oracle_rng,
    run_lsq_noise_experiment,
    run_noise_defense_experiment,
    run_query_efficiency_experiment,
    save_experiment_run,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import (
    plot_attack_comparison_2d,
    plot_lsq_noise_race,
    plot_noise_defense_tradeoff,
    plot_query_efficiency,
)

PRESETS = {
    "quick": {
        "dimension": 64,
        "effective_dim": 12,
        "trial_count": 2,
        "lstsq_points": (8, 16, 32, 48),
        "pca_components": (4, 8, 16, 32),
        "race_pca_components": 16,
        "algorithm1_budgets": (100, 300, 600, 1300),
    },
    "full": {
        "dimension": 512,
        "effective_dim": 50,
        "trial_count": 3,
        "lstsq_points": (50, 100, 200, 400),
        "pca_components": (16, 32, 64, 128),
        "race_pca_components": 64,
        "algorithm1_budgets": (500, 1000, 2500, 5000, 10260),
    },
}


def figure_1(seed: int, noise_sigma: float):
    """Atak w 2D z tym samym punktem startowym i kierunkami, bez szumu i z szumem."""
    center = np.array([0.4, -0.3])
    start = center + np.array([0.35, 0.2])
    results = []
    for noise_index, sigma in enumerate((0.0, noise_sigma)):
        config = ExperimentConfig(dimension=2, threshold=1.0, noise_sigma=sigma, random_seed=seed)
        oracle = BiometricOracle(center, config, rng=make_oracle_rng(seed, 0, noise_index))
        estimate, boundary = algorithm2(
            oracle, config, start[None, :], rng=np.random.default_rng(seed), return_boundary=True
        )
        results += [boundary, estimate]
    return plot_attack_comparison_2d(center, 1.0, start, *results, noise_sigma=noise_sigma)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cztery wykresy wynikowe projektu.")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    preset = PRESETS[args.preset]
    trial_count = preset["trial_count"]
    base = ExperimentConfig(dimension=preset["dimension"], random_seed=args.seed)
    population = ImprovementPopulation(effective_dim=preset["effective_dim"])
    out_dir = args.out / f"wykresy_{args.preset}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    def save(figure, name: str) -> None:
        figure.savefig(out_dir / name, dpi=150)
        print(f"Zapisano {out_dir / name}")

    save(figure_1(args.seed, noise_sigma=0.1), "wykres1_geometria_2d.png")

    efficiency = run_query_efficiency_experiment(
        base_config=base,
        population=population,
        trial_count=trial_count,
        lstsq_points=preset["lstsq_points"],
        pca_components=preset["pca_components"],
        algorithm1_budgets=preset["algorithm1_budgets"],
        run_id="query_efficiency",
    )
    save_experiment_run(efficiency, out_dir)
    save(plot_query_efficiency(efficiency.rows, threshold=efficiency.config.threshold), "wykres2_dokladnosc.png")

    defense = run_noise_defense_experiment(
        DefenseExperimentConfig(
            base_config=base,
            trial_count=trial_count,
            effective_dim=preset["effective_dim"],
            methods=("verification", "algorithm2"),
        ),
        run_id="noise_defense",
    )
    save_experiment_run(defense, out_dir)
    figure_3 = plot_noise_defense_tradeoff(
        defense.rows,
        threshold=defense.config.threshold,
        theoretical_curves=defense.diagnostics["theoretical_curves"],
    )
    save(figure_3, "wykres3_obrona_szumem.png")

    race = run_lsq_noise_experiment(
        base_config=base,
        population=population,
        trial_count=trial_count,
        pca_components=preset["race_pca_components"],
        run_id="lsq_noise",
    )
    save_experiment_run(race, out_dir)
    save(plot_lsq_noise_race(race.rows, threshold=race.config.threshold), "wykres4_wyscig_zbrojen.png")


if __name__ == "__main__":
    main()
