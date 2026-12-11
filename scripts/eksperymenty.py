from pathlib import Path
import numpy as np

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import plot_geometry_2d


def run_experiment(radius: float, noise_sigma: float, max_tries: int = 10000) -> None:
    rng = np.random.default_rng()
    config = ExperimentConfig(
        dimension=2,
        threshold=radius,
        noise_sigma=noise_sigma,
        bisection_steps=25,
    )

    # 1. Losujemy ukryty środek okręgu w kwadracie [-2, 2] x [-2, 2]
    true_center = rng.uniform(low=-2.0, high=2.0, size=2)
    oracle = BiometricOracle(true_center, config, rng=rng)

    # 2. Szukamy punktu startowego: strzelamy aż do PIERWSZEGO trafienia
    checked_points = []
    decisions = []

    for _ in range(max_tries):
        candidate = rng.uniform(low=-3.0, high=3.0, size=2)
        accepted = oracle.verify(candidate)

        checked_points.append(candidate)
        decisions.append(accepted)

        if accepted:
            break  # Mamy 1 trafiony punkt -> natychmiast przerywamy szukanie!
    else:
        raise RuntimeError(f"Nie udało się trafić w koło w {max_tries} próbach.")

    points_array = np.array(checked_points, dtype=np.float64)
    decisions_array = np.array(decisions, dtype=np.bool_)

    # 3. Uruchamiamy atak, podając mu tylko ten JEDEN trafiony punkt (ostatni z listy)
    estimated_center, boundary_pts = algorithm2(
        oracle,
        config,
        points_array[-1:],
        rng=rng,
        return_boundary=True,
    )

    # 4. Statystyki zapytań (teraz oracle.query_count nie ma żadnych nadmiarowych strzałów)
    search_tries = len(checked_points)
    total_queries = oracle.query_count
    error = np.linalg.norm(true_center - estimated_center)

    print(
        f"Promień={radius:<5} | Szum={noise_sigma:<5} | "
        f"Próby do 1. trafienia: {search_tries:<4} | "
        f"Wszystkie zapytania: {total_queries:<4} | Błąd środka: {error:.5f}"
    )

    # 5. Rysujemy wykres: wszystkie pudła (czerwone) + ten 1 trafiony (zielony)
    fig = plot_geometry_2d(
        center=true_center,
        radius=radius,
        points=points_array,
        decisions=decisions_array,
        boundary_points=boundary_pts,
        estimate=estimated_center,
    )

    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(reports_dir / f"exp_r{radius}_s{noise_sigma}.png", dpi=150)


if __name__ == "__main__":
    for r in [1.5, 0.5, 0.15, 0.05]:
        run_experiment(radius=r, noise_sigma=0.0)

    run_experiment(radius=0.5, noise_sigma=0.05)