from datetime import datetime
from pathlib import Path
import numpy as np

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import plot_geometry_2d, plot_noise_comparison_2d


def main() -> None:
    # --- PARAMETRY DO ZABAWY ---
    RADIUS = 0.4          # zmniejszaj np. na 0.1, 0.05 albo zwiększaj na 3.0
    NOISE_SIGMA = 0.08    # 0.0 = brak szumu; spróbuj 0.05, 0.15, 0.3
    BISECTION_STEPS = 25  # im mniej (np. 5), tym mniej dokładna estymata
    # ---------------------------

    # Brak ziarna (None) sprawia, że każde odpalenie da inne losowanie
    rng = np.random.default_rng()

    # Losujemy prawdziwy środek gdzieś w kwadracie [-5, 5] x [-5, 5]
    true_center = rng.uniform(low=-5.0, high=5.0, size=2)

    # Generujemy punkty testowe (breaking_set) wokół prawdziwego środka,
    # skalowane względem promienia, żeby przy małym kole zawsze coś trafiło do środka
    spread = max(RADIUS * 2.5, 0.5)
    breaking_set = rng.uniform(
        low=true_center - spread,
        high=true_center + spread,
        size=(80, 2),
    )

    # 1. Konfiguracja Z SZUMEM (lub bez, jeśli NOISE_SIGMA = 0.0)
    config_noisy = ExperimentConfig(
        dimension=2,
        threshold=RADIUS,
        noise_sigma=NOISE_SIGMA,
        bisection_steps=BISECTION_STEPS,
    )
    oracle_noisy = BiometricOracle(true_center, config_noisy, rng=rng)

    # Uruchamiamy atak
    estimated_center, boundary_pts = algorithm2(
        oracle_noisy,
        config_noisy,
        breaking_set,
        rng=rng,
        return_boundary=True,
    )
    decisions_noisy = np.array([oracle_noisy.verify(p) for p in breaking_set], dtype=np.bool_)

    # 2. Konfiguracja BEZ SZUMU (tylko do wykresu porównawczego)
    config_clean = ExperimentConfig(
        dimension=2,
        threshold=RADIUS,
        noise_sigma=0.0,
        bisection_steps=BISECTION_STEPS,
    )
    oracle_clean = BiometricOracle(true_center, config_clean, rng=rng)
    decisions_clean = np.array([oracle_clean.verify(p) for p in breaking_set], dtype=np.bool_)

    # Przygotowanie folderu reports/ i unikalnej nazwy pliku z godziną
    project_root = Path(__file__).resolve().parents[1]
    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")

    # Wykres 1: Wynik ataku (środek + estymata)
    fig_attack = plot_geometry_2d(
        center=true_center,
        radius=RADIUS,
        points=breaking_set,
        decisions=decisions_noisy,
        estimate=estimated_center,
    )
    path_attack = reports_dir / f"atak_r{RADIUS}_szum{NOISE_SIGMA}_{timestamp}.png"
    fig_attack.savefig(path_attack, dpi=150)

    # Wykres 2: Porównanie decyzji bez szumu vs z szumem
    fig_noise = plot_noise_comparison_2d(
        center=true_center,
        radius=RADIUS,
        points=breaking_set,
        decisions_without_noise=decisions_clean,
        decisions_with_noise=decisions_noisy,
    )
    path_noise = reports_dir / f"porownanie_szumu_{timestamp}.png"
    fig_noise.savefig(path_noise, dpi=150)

    error = np.linalg.norm(true_center - estimated_center)
    print(f"Prawdziwy środek: {np.round(true_center, 4)}")
    print(f"Estymata ataku:   {np.round(estimated_center, 4)}")
    print(f"Błąd estymacji:   {error:.4f}")
    print(f"Zapisano:\n - {path_attack}\n - {path_noise}")


if __name__ == "__main__":
    main()