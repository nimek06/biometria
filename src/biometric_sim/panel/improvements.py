"""Zakładka 8: usprawnienia ataku, czyli PCA i LSQ."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import streamlit as st

from biometric_sim.attacks import algorithm2_lstsq, fit_pca_basis
from biometric_sim.experiments import (
    ImprovementPopulation,
    make_oracle_rng,
    run_lsq_noise_experiment,
    run_query_efficiency_experiment,
    save_experiment_run,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.panel.results import NO_START_POINT, render_improvement_run
from biometric_sim.panel.settings import Preview, Settings

PCA_CHOICES = (4, 8, 16, 32, 64, 128)


def render(settings: Settings, preview: Preview) -> None:
    st.subheader("Usprawnienia ataku: PCA i LSQ")
    st.markdown(
        "PCA jest dopasowane do zbioru tła, bez szablonu ofiary. "
        "Atak startuje z pierwszej zaakceptowanej próbki autentycznej."
    )
    dimension = settings.population.dimension
    pca_options = [m for m in PCA_CHOICES if m < min(dimension, settings.population.background_size)]

    c1, c2, c3, c4 = st.columns(4)
    use_pca = c1.checkbox("Bisekcja w podprzestrzeni PCA", value=True)
    m = c1.select_slider(
        "Liczba składowych m", options=pca_options, value=min(64, pca_options[-1]), disabled=not use_pca
    )
    unknowns = m if use_pca else dimension
    use_lsq = c2.checkbox("Własna liczba punktów (lstsq)", value=False)
    chosen_points = c2.slider(
        "Liczba punktów brzegowych n",
        min_value=2,
        max_value=4 * (unknowns + 1),
        value=unknowns + 1,
        disabled=not use_lsq,
    )
    n_points = chosen_points if use_lsq else unknowns + 1
    sigma_ratio = c3.slider("Szum σ / T", min_value=0.0, max_value=0.3, value=0.0, step=0.01)
    steps = c4.slider("Kroki bisekcji", min_value=5, max_value=30, value=20, key="imp_steps")

    if st.button("Uruchom atak", type="primary", key="imp_run"):
        _run_single_attack(settings, preview, m if use_pca else None, n_points, sigma_ratio, steps)

    st.divider()
    _render_comparison(settings, pca_options, m, steps)


def _run_single_attack(
    settings: Settings, preview: Preview, m: int | None, n_points: int, sigma_ratio: float, steps: int
) -> None:
    """Uruchom jeden atak na populacji z paska bocznego; m = None oznacza brak PCA."""
    population, threshold = preview.population, preview.threshold
    config = replace(
        settings.base_config(steps), threshold=threshold, noise_sigma=sigma_ratio * threshold
    )
    oracle = BiometricOracle(population.template, config, rng=make_oracle_rng(settings.random_seed, 0, 0))
    basis = None if m is None else fit_pca_basis(population.background, m)
    try:
        estimate = algorithm2_lstsq(
            oracle,
            config,
            population.genuine,
            rng=np.random.default_rng(settings.random_seed),
            n_points=n_points,
            basis=basis,
        )
    except ValueError:
        st.error(NO_START_POINT)
        return

    error = np.linalg.norm(estimate - population.template)
    start_errors = np.linalg.norm(population.genuine - population.template, axis=1)
    start_error = start_errors[start_errors <= threshold][0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Błąd ||f - f̂||₂", f"{error:.3e}")
    c2.metric("Błąd punktu startowego (σ = 0)", f"{start_error:.3f}")
    c3.metric("Zapytania do wyroczni", oracle.query_count)
    c4.metric("f̂ w kuli T", "tak" if error <= threshold else "nie")
    st.caption(
        f"Niewiadome: {m or config.dimension}, punkty brzegowe: {n_points}, T = {threshold:.4f}. "
        f"Bazowy Algorithm 2 w {config.dimension}D potrzebuje {(config.dimension + 1) * steps + 1} zapytań."
    )


def _render_comparison(settings: Settings, pca_options: list[int], m: int, steps: int) -> None:
    """Eksperymenty na wielu próbach: wykresy 2 i 4."""
    st.markdown("**Porównanie metod dla wielu prób**")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    trials = c1.slider("Liczba prób", min_value=1, max_value=5, value=2, key="imp_trials")
    save = c2.checkbox("Zapisz do reports/", value=False, key="imp_save")
    run_efficiency = c3.button("Błąd a liczba zapytań", key="imp_eff")
    run_noise_race = c4.button("LSQ przy szumie", key="imp_race")

    if run_efficiency or run_noise_race:
        square = settings.population.dimension + 1  # liczba punktów w Algorithm 2
        common = {
            "base_config": settings.base_config(steps),
            "population": ImprovementPopulation(**settings.experiment_params()),
            "trial_count": trials,
        }
        try:
            with st.spinner("Liczenie..."):
                if run_efficiency:
                    run = run_query_efficiency_experiment(
                        **common,
                        lstsq_points=[square * k // 10 for k in (2, 4, 6, 8)],
                        pca_components=pca_options,
                        algorithm1_budgets=[square * steps * k // 8 for k in (1, 2, 4, 8)],
                    )
                else:
                    run = run_lsq_noise_experiment(**common, pca_components=m)
        except ValueError:
            st.error(NO_START_POINT)
        else:
            st.session_state["last_improvement_run"] = run
            if save:
                st.success(f"Zapisano w: {save_experiment_run(run)}")

    if "last_improvement_run" in st.session_state:
        render_improvement_run(st.session_state["last_improvement_run"])
