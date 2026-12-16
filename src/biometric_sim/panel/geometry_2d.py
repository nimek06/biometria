"""Zakładka 6: geometria ataku w 2D."""

from __future__ import annotations

import numpy as np
import streamlit as st

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import plot_geometry_2d, plot_noise_comparison_2d

CENTER = np.array([0.3, -0.2])


def _attack(config: ExperimentConfig, probes: np.ndarray, oracle_seed: int, attack_seed: int):
    """Zwróć estymatę środka, punkty brzegowe i decyzje wyroczni dla próbek."""
    oracle = BiometricOracle(CENTER, config, rng=np.random.default_rng(oracle_seed))
    estimate, boundary = algorithm2(
        oracle, config, probes, rng=np.random.default_rng(attack_seed), return_boundary=True
    )
    decisions = np.array([oracle.verify(probe) for probe in probes])
    return estimate, boundary, decisions


def render() -> None:
    st.subheader("Geometria ataku w 2D")
    c1, c2, c3, c4 = st.columns(4)
    radius = c1.slider("Promień okręgu T", min_value=0.1, max_value=2.0, value=0.5, step=0.05)
    sigma = c2.slider("Szum σ", min_value=0.0, max_value=0.25, value=0.04, step=0.01)
    steps = c3.slider("Kroki bisekcji", min_value=4, max_value=30, value=20)
    seed = c4.number_input("Seed", min_value=0, max_value=99999, value=42)

    probes = np.random.default_rng(seed).uniform(CENTER - 2.2 * radius, CENTER + 2.2 * radius, size=(60, 2))
    # Pierwsza próbka zawsze leży w okręgu, żeby atak miał punkt startowy.
    probes[0] = CENTER + np.array([0.25, -0.15]) * radius

    clean = ExperimentConfig(dimension=2, threshold=radius, bisection_steps=steps)
    noisy = ExperimentConfig(dimension=2, threshold=radius, noise_sigma=sigma, bisection_steps=steps)
    estimate_clean, boundary_clean, decisions_clean = _attack(clean, probes, seed + 1, seed + 2)
    estimate_noisy, boundary_noisy, decisions_noisy = _attack(noisy, probes, seed + 3, seed + 4)

    c1, c2 = st.columns(2)
    c1.metric("Błąd L2 (σ = 0)", f"{np.linalg.norm(CENTER - estimate_clean):.2e}")
    c2.metric(f"Błąd L2 (σ = {sigma:.2f})", f"{np.linalg.norm(CENTER - estimate_noisy):.4f}")

    view = st.radio(
        "Wykres",
        options=["Decyzje wyroczni", "Rekonstrukcja bez szumu", "Rekonstrukcja z szumem"],
        horizontal=True,
    )
    if view == "Decyzje wyroczni":
        figure = plot_noise_comparison_2d(CENTER, radius, probes, decisions_clean, decisions_noisy)
    elif view == "Rekonstrukcja bez szumu":
        figure = plot_geometry_2d(
            CENTER, radius, probes, decisions_clean, boundary_points=boundary_clean, estimate=estimate_clean
        )
    else:
        figure = plot_geometry_2d(
            CENTER, radius, probes, decisions_noisy, boundary_points=boundary_noisy, estimate=estimate_noisy
        )
    st.pyplot(figure, width="stretch")
