"""Zakładka 4: obrona szumem decyzyjnym."""

from __future__ import annotations

import streamlit as st

from biometric_sim.experiments import (
    DefenseExperimentConfig,
    run_noise_defense_experiment,
    save_experiment_run,
)
from biometric_sim.panel.results import render_defense_run
from biometric_sim.panel.settings import Settings

METHODS = ["verification", "algorithm1", "algorithm2"]


def render(settings: Settings) -> None:
    st.subheader("Obrona szumem decyzyjnym (T + ε)")
    c1, c2, c3, c4 = st.columns(4)
    trials = c1.slider("Liczba prób", min_value=1, max_value=10, value=2, key="def_trials")
    sigma_points = c2.slider("Liczba wartości σ", min_value=3, max_value=15, value=7, key="def_sigma_pts")
    sigma_max_ratio = c3.slider(
        "Maks. σ / T", min_value=0.05, max_value=0.40, value=0.20, step=0.05, key="def_max_r"
    )
    steps = c4.slider("Kroki bisekcji", min_value=5, max_value=30, value=20, key="def_bsteps")

    c1, c2, c3 = st.columns([2, 1, 1])
    methods = c1.multiselect("Metody", options=METHODS, default=METHODS)
    budget = c2.number_input("Budżet zapytań Alg. 1", min_value=100, max_value=20000, value=2000, step=500)
    save = c3.checkbox("Zapisz do reports/", value=True, key="def_save")

    if st.button("Uruchom eksperyment", type="primary", disabled=not methods):
        spec = DefenseExperimentConfig(
            base_config=settings.base_config(steps),
            trial_count=trials,
            impostor_size=settings.population.impostor_size,
            methods=tuple(methods),
            algorithm1_budget=budget,
            sigma_max_ratio=sigma_max_ratio,
            sigma_grid_points=sigma_points,
            **settings.experiment_params(),
        )
        progress = st.progress(0.0, text="Liczenie...")
        run = run_noise_defense_experiment(
            spec,
            progress_callback=lambda done, total, label: progress.progress(done / total, text=label),
        )
        progress.empty()
        st.session_state["last_defense_run"] = run
        if save:
            st.success(f"Zapisano w: {save_experiment_run(run)}")

    if "last_defense_run" in st.session_state:
        render_defense_run(st.session_state["last_defense_run"], key_prefix="live_def")
