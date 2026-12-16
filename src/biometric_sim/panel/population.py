"""Zakładka 1: syntetyczna populacja i jej anizotropia."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from biometric_sim.data import compute_empirical_variance_summary, save_population
from biometric_sim.panel.settings import Preview, Settings
from biometric_sim.visualization import plot_population_anisotropy


def render(settings: Settings, preview: Preview) -> None:
    st.subheader("Syntetyczna populacja")
    config = settings.population
    population = preview.population
    variance = compute_empirical_variance_summary(population.background, config.effective_dim)

    k1, k2, k3 = st.columns(3)
    k1.metric("Wymiar d / efektywny k", f"{config.dimension} / {config.effective_dim}")
    k2.metric("Wariancja w k współrzędnych", f"{(variance['coordinate_top_k_ratio'] or 0.0) * 100:.1f}%")
    k3.metric("Wariancja w k składowych PCA", f"{(variance['pca_top_k_ratio'] or 0.0) * 100:.1f}%")

    st.pyplot(plot_population_anisotropy(population), width="stretch")

    c_save, c_meta = st.columns([1, 2])
    with c_save:
        ds_name = st.text_input("Nazwa katalogu", value=f"pop_{config.dimension}d_seed{settings.random_seed}")
        if st.button("Zapisz populację do data/generated/"):
            saved_path = save_population(population, Path("data") / "generated", name=ds_name)
            st.success(f"Zapisano w: {saved_path}")
    with c_meta:
        with st.expander("Metadane"):
            st.json(population.metadata)
