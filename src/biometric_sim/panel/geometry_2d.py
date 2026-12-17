"""Zakładka 6: geometria ataku w 2D."""

from __future__ import annotations

import numpy as np
import streamlit as st

from biometric_sim.experiments import run_geometry_2d_experiment
from biometric_sim.visualization import plot_geometry_2d


def render() -> None:
    st.subheader("Geometria ataku w 2D")
    view = st.radio(
        "Wykres",
        options=["Rekonstrukcja bez szumu", "Rekonstrukcja z szumem"],
        horizontal=True,
    )
    with_noise = view == "Rekonstrukcja z szumem"

    c1, c2, c3, c4 = st.columns(4)
    radius = c1.slider("Promień okręgu T", min_value=0.05, max_value=2.0, value=0.5, step=0.05)
    sigma = c2.slider(
        "Szum σ", min_value=0.0, max_value=0.25, value=0.05, step=0.01, disabled=not with_noise
    )
    steps = c3.slider("Kroki bisekcji", min_value=4, max_value=30, value=25)
    seed = c4.number_input("Seed", min_value=0, max_value=99999, value=42)

    noise_sigma = sigma if with_noise else 0.0
    try:
        result = run_geometry_2d_experiment(
            radius, noise_sigma, bisection_steps=steps, seed=seed
        )
    except RuntimeError as error:
        st.warning(str(error))
        return
    except (np.linalg.LinAlgError, FloatingPointError):
        st.warning("Nie udało się wyznaczyć środka z punktów brzegowych.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Próby do pierwszego trafienia", len(result.points))
    c2.metric("Wszystkie zapytania", result.query_count)
    c3.metric("Błąd L2", f"{result.error:.2e}")

    figure = plot_geometry_2d(
        center=result.center,
        radius=radius,
        points=result.points,
        decisions=result.decisions,
        boundary_points=result.boundary_points,
        estimate=result.estimate,
    )
    st.pyplot(figure, width="stretch")
