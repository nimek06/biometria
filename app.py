"""Interactive Streamlit panel for the 1-bit biometric attack & defense simulator."""

from __future__ import annotations

import numpy as np

from biometric_sim.attacks import (
    base_geometric_attack,
    fit_pca_subspace,
    lsq_attack,
    pca_attack,
)
from biometric_sim.data import create_synthetic_dataset
from biometric_sim.experiments import (
    make_interior_start_point,
    run_2d_geometry_experiment,
)
from biometric_sim.metrics import (
    attack_succeeded,
    calibrate_threshold_for_fmr,
    evaluate_biometric_rates,
    reconstruction_error,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import plot_2d_geometry


def main() -> None:
    """Run the Streamlit dashboard or raise a clear message when ``ui`` extra is missing."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            'Optional UI dependencies are not installed. Install them with: '
            'python -m pip install -e ".[ui]"'
        ) from exc

    st.set_page_config(page_title="Symulator ataku 1-bitowego", layout="wide")
    st.title("Symulator ataku 1-bitowego i obrony szumem decyzyjnym (T + ε)")
    st.caption(
        "Wszystkie symulacje działają lokalnie wyłącznie na danych syntetycznych."
    )

    with st.sidebar:
        st.header("Parametry symulacji")
        dimension = st.select_slider("Wymiar przestrzeni (d)", options=[2, 16, 64, 128, 512], value=64)
        bisection_steps = st.slider("Kroki bisekcji", min_value=5, max_value=30, value=20)
        sigma_ratio = st.slider("Szum decyzyjny σ / T", min_value=0.0, max_value=0.20, value=0.05, step=0.01)
        use_pca = st.checkbox("Użyj wiedzy a priori (PCA)", value=False)
        pca_components = st.slider(
            "Liczba składowych PCA (m)",
            min_value=2,
            max_value=max(2, min(128, dimension - 1)),
            value=min(16, max(2, dimension // 2)),
            disabled=not use_pca or dimension <= 2,
        )
        use_lsq = st.checkbox("Użyj aproksymacji LSQ (lstsq)", value=False)
        lsq_points = st.slider(
            "Liczba punktów brzegowych (LSQ)",
            min_value=max(4, dimension // 4),
            max_value=min(1500, dimension * 3),
            value=dimension + 1,
            disabled=not use_lsq,
        )
        seed = st.number_input("Seed", min_value=0, max_value=10000, value=42, step=1)

    tab_2d, tab_nd = st.tabs(["Geometria 2D (Moduł 1)", "Symulacja d-wymiarowa (Moduły 2–5)"])

    with tab_2d:
        geo = run_2d_geometry_experiment(
            threshold=0.5,
            noisy_sigma_ratio=max(sigma_ratio, 0.01),
            bisection_steps=bisection_steps,
            random_seed=int(seed),
        )
        fig = plot_2d_geometry(geo)
        st.pyplot(fig)

    with tab_nd:
        if dimension == 2:
            st.info("Wybierz wymiar d >= 16 w panelu bocznym, aby uruchomić symulację wielowymiarową.")
            return

        if st.button("Uruchom symulację", type="primary"):
            ds = create_synthetic_dataset(
                n_population=400,
                n_genuine=100,
                dimension=dimension,
                effective_dims=min(50, max(4, dimension // 4)),
                random_seed=int(seed),
            )
            threshold = calibrate_threshold_for_fmr(ds.victim, ds.impostors, target_fmr=0.01)
            sigma = sigma_ratio * threshold
            start_c = make_interior_start_point(ds.victim, threshold, random_seed=int(seed) + 1)

            oracle = BiometricOracle(
                template=ds.victim,
                threshold=threshold,
                noise_sigma=sigma,
                random_seed=int(seed),
            )

            if use_pca:
                _, comps = fit_pca_subspace(ds.impostors, n_components=int(pca_components))
                res = pca_attack(
                    oracle=oracle,
                    start_point=start_c,
                    pca_components=comps,
                    n_boundary_points=int(lsq_points) if use_lsq else None,
                    bisection_steps=bisection_steps,
                    random_seed=int(seed),
                    use_lsq=use_lsq,
                )
            elif use_lsq:
                res = lsq_attack(
                    oracle=oracle,
                    start_point=start_c,
                    n_boundary_points=int(lsq_points),
                    bisection_steps=bisection_steps,
                    random_seed=int(seed),
                )
            else:
                res = base_geometric_attack(
                    oracle=oracle,
                    start_point=start_c,
                    bisection_steps=bisection_steps,
                    random_seed=int(seed),
                )

            err = reconstruction_error(ds.victim, res.estimate)
            passed = attack_succeeded(ds.victim, res.estimate, threshold)

            eval_oracle = BiometricOracle(
                template=ds.victim,
                threshold=threshold,
                noise_sigma=sigma,
                random_seed=int(seed) + 999,
            )
            rates = evaluate_biometric_rates(eval_oracle, ds.genuine_samples, ds.impostors)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Błąd ||f - f_hat||_2", f"{err:.5f}")
            c2.metric("Próg T (FMR=1%)", f"{threshold:.4f}")
            c3.metric("Zapytania", f"{res.query_count}")
            c4.metric("Włamanie udane?", "TAK" if passed else "NIE")

            st.write(
                f"**Użyteczność systemu przy σ = {sigma:.4f}:** "
                f"FRR = {rates.frr:.2%} ({rates.false_rejects}/{rates.genuine_trials}), "
                f"FMR = {rates.fmr:.2%} ({rates.false_matches}/{rates.impostor_trials})"
            )


if __name__ == "__main__":
    main()
