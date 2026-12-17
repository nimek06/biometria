from pathlib import Path

from biometric_sim.experiments import run_geometry_2d_experiment
from biometric_sim.visualization import plot_geometry_2d


def run_experiment(radius: float, noise_sigma: float, max_tries: int = 10000) -> None:
    result = run_geometry_2d_experiment(radius, noise_sigma, max_tries=max_tries)
    print(
        f"Promień={radius:<5} | Szum={noise_sigma:<5} | "
        f"Próby do 1. trafienia: {len(result.points):<4} | "
        f"Wszystkie zapytania: {result.query_count:<4} | Błąd środka: {result.error:.5f}"
    )

    fig = plot_geometry_2d(
        center=result.center,
        radius=radius,
        points=result.points,
        decisions=result.decisions,
        boundary_points=result.boundary_points,
        estimate=result.estimate,
        bisection_paths=result.bisection_paths,
    )

    reports_dir = Path(__file__).resolve().parents[1] / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(reports_dir / f"exp_r{radius}_s{noise_sigma}.png", dpi=150)


if __name__ == "__main__":
    for r in [1.5, 0.5, 0.15, 0.05]:
        run_experiment(radius=r, noise_sigma=0.0)

    run_experiment(radius=0.5, noise_sigma=0.05)
