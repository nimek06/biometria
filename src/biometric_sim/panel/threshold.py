"""Zakładka 2: próg T, rozkłady odległości i krzywe ROC / DET."""

from __future__ import annotations

import streamlit as st

from biometric_sim.metrics import compute_roc_det_eer, expected_noisy_rates
from biometric_sim.panel.settings import Preview
from biometric_sim.visualization import plot_distance_distributions, plot_roc_det_curves


def render(preview: Preview) -> None:
    st.subheader("Próg T i krzywe ROC / DET")
    threshold = preview.threshold
    calibration = preview.calibration
    genuine = preview.genuine_distances
    impostors = preview.impostor_distances

    roc = compute_roc_det_eer(genuine, impostors)
    preview_sigma = st.slider(
        "Szum σ",
        min_value=0.0,
        max_value=float(round(0.30 * threshold, 4)),
        value=float(round(0.10 * threshold, 4)),
        step=max(0.002, round(0.01 * threshold, 4)),
    )
    clean_rates = expected_noisy_rates(genuine, impostors, threshold=threshold, noise_sigma=0.0)
    noisy_rates = expected_noisy_rates(genuine, impostors, threshold=threshold, noise_sigma=preview_sigma)

    def _rate_change(key: str) -> str:
        return f"{(clean_rates[key] or 0.0) * 100:.2f}% → {(noisy_rates[key] or 0.0) * 100:.2f}%"

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Próg T", f"{threshold:.4f}")
    m2.metric("EER (σ = 0)", f"{roc['eer'] * 100:.2f}%")
    m3.metric("FRR bez szumu → z szumem", _rate_change("expected_frr"))
    m4.metric("FMR bez szumu → z szumem", _rate_change("expected_fmr"))
    if calibration is not None:
        st.caption(
            f"Próg skalibrowany na osobnym zbiorze: {calibration.false_match_count} błędnych akceptacji "
            f"na {calibration.impostor_count} impostorów ({calibration.achieved_fmr * 100:.2f}%)."
        )

    sub_view = st.radio(
        "Wykres",
        options=["Rozkład odległości", "ROC i DET", "Oba"],
        horizontal=True,
    )
    if sub_view in ("Rozkład odległości", "Oba"):
        fig_dist = plot_distance_distributions(
            genuine,
            impostors,
            threshold=threshold,
            noise_sigma=preview_sigma,
            eer_threshold=roc["eer_threshold"],
        )
        st.pyplot(fig_dist, width="stretch")

    if sub_view in ("ROC i DET", "Oba"):
        overlay_sigmas = [0.05 * threshold, 0.12 * threshold, 0.20 * threshold]
        fig_roc = plot_roc_det_curves(
            genuine,
            impostors,
            threshold=threshold,
            noise_sigmas=overlay_sigmas,
        )
        st.pyplot(fig_roc, width="stretch")
