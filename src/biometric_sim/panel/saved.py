"""Zakładka 5: przeglądanie i ponowne liczenie zapisanych eksperymentów."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from biometric_sim.experiments import load_experiment_run, reproduce_experiment
from biometric_sim.panel.results import (
    render_baseline_run,
    render_defense_run,
    render_improvement_run,
)


def _saved_run_dirs(reports: Path) -> list[Path]:
    """Katalogi z config.json i results.csv w odwrotnej kolejności alfabetycznej."""
    with_config = {path.parent for path in reports.glob("*/config.json")}
    with_results = {path.parent for path in reports.glob("*/results.csv")}
    return sorted(with_config & with_results, reverse=True)


def render() -> None:
    st.subheader("Zapisane wyniki")
    run_dirs = _saved_run_dirs(Path("reports"))
    if not run_dirs:
        st.info(
            "Katalog reports/ nie zawiera wyników. Uruchom eksperyment w zakładce 3, 4 lub 7 "
            "z zaznaczonym zapisem."
        )
        return

    run_dir = st.selectbox("Eksperyment", options=run_dirs, format_func=lambda path: path.name)
    run = load_experiment_run(run_dir)
    c1, c2 = st.columns([3, 1])
    c1.write(
        f"`{run.scenario}`: d = {run.config.dimension}, T = {run.config.threshold:.4f}, "
        f"próby: {run.trial_count}, seed: {run.config.random_seed}"
    )
    if c2.button("Policz ponownie i porównaj", key="btn_verify_repro"):
        with st.spinner("Liczenie na podstawie config.json..."):
            reproduced = reproduce_experiment(run_dir)
        if reproduced.rows == run.rows:
            st.success(f"Wyniki są identyczne ({len(run.rows)} wierszy).")
        else:
            st.error("Wyniki różnią się od zapisanych.")

    if run.scenario.startswith("baseline_comparison"):
        render_baseline_run(run)
    elif run.scenario.startswith(("query_efficiency", "lsq_noise")):
        render_improvement_run(run)
    else:
        render_defense_run(run, key_prefix=f"saved_{run_dir.name}")
