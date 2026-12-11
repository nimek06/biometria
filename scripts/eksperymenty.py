from pathlib import Path
import numpy as np

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import plot_geometry_2d


def run_experiment(radius: float, noise_sigma: float, max_search_points: int = 5000) -> None:
    rng = np.random.default_rng()
    config = ExperimentConfig(
        dimension=2,
        threshold=radius,
        noise_sigma=noise_sigma,
        bisection_steps=25,
    )

    # Prawdziwy środek losowany w kwadracie [-2, 2] x [-2, 2]
    true_center = rng.uniform(low=-2.0, high=2.0, size=2)
    oracle = BiometricOracle(true_center, config, rng=rng)

    # Duża pula kandydatów w obszarze [-3, 3] x [-3, 3]
    breaking_set = rng.uniform(low=-3.0, high=3.0, size=(max_search_points, 2))

    # Uruchamiamy atak (sam zużyje tyle punktów z breaking_set, ile trzeba do 1. trafienia)
    estimated_center, boundary_pts = algorithm2(
        oracle,
        config,
        breaking_set,
        rng=rng,
        return_boundary=True,
    )

    total_queries = oracle.query_count
    bisection_queries = (config.dimension + 1) * config.bisection_steps
    search_tries = total_queries - bisection_queries
    error = np.linalg.norm(true_center - estimated_center)

    print(
        f"Promień={radius:<5} | Szum={noise_sigma:<5} | "
        f"Strzały do 1. trafienia: {search_tries:<4} | "
        f"Wszystkie zapytania: {total_queries:<5} | Błąd środka: {error:.5f}"
    )

    # Rysujemy tylko próbkę 150 punktów z breaking_set, żeby nie zamazać wykresu tysiącami kropek
    sample_points = breaking_set[:150]
    decisions = np.array([oracle.verify(p) for p in sample_points], dtype=np.bool_)

    fig = plot_geometry_2d(
        center=true_center,
        radius=radius,
        points=sample_points,
        decisions=decisions,
        boundary_points=boundary_pts,
        estimate=estimated_center,
    )

    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(reports_dir / f"exp_r{radius}_s{noise_sigma}.png", dpi=150)


if __name__ == "__main__":
    # Seria eksperymentów od dużego do bardzo małego koła
    for r in [1.5, 0.5, 0.15, 0.05]:
        run_experiment(radius=r, noise_sigma=0.0)

    # Eksperyment z małym kołem i szumem
    run_experiment(radius=0.5, noise_sigma=0.05)