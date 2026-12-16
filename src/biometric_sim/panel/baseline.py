"""Zakładka 3: Algorithm 1 i Algorithm 2 bez szumu."""

from __future__ import annotations

import streamlit as st

from biometric_sim.experiments import run_baseline_comparison_experiment, save_experiment_run
from biometric_sim.panel.results import NO_START_POINT, render_baseline_run
from biometric_sim.panel.settings import Settings


def render(settings: Settings) -> None:
    st.subheader("Algorithm 1 (uśrednianie) i Algorithm 2 (bisekcja)")
    c1, c2, c3 = st.columns(3)
    trials = c1.slider("Liczba prób", min_value=1, max_value=10, value=2, key="base_trials")
    steps = c2.slider("Kroki bisekcji (Alg. 2)", min_value=5, max_value=30, value=20, key="base_steps")
    save = c3.checkbox("Zapisz do reports/", value=True, key="base_save")

    if st.button("Uruchom porównanie", type="primary"):
        algorithm2_queries = (settings.population.dimension + 1) * steps
        try:
            with st.spinner("Liczenie..."):
                run = run_baseline_comparison_experiment(
                    base_config=settings.base_config(steps),
                    trial_count=trials,
                    query_budgets=(50, 200, 500, 1000, 2500, 5000, algorithm2_queries),
                    impostor_size=settings.population.impostor_size,
                    **settings.experiment_params(),
                )
        except ValueError:
            st.error(NO_START_POINT)
        else:
            st.session_state["last_baseline_run"] = run
            if save:
                st.success(f"Zapisano w: {save_experiment_run(run)}")

    if "last_baseline_run" in st.session_state:
        render_baseline_run(st.session_state["last_baseline_run"])
