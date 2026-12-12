"""Interactive Streamlit dashboard for the Biometric Decision-Noise Simulator.

Provides multi-view exploration for Person B (Modules 2 & 3: anisotropic 512D
population, threshold calibration, ROC/DET, Algorithm 1 vs Algorithm 2 baseline,
and T + epsilon noise defense) while seamlessly integrating Person A's 2D
geometry visualization and saved-report inspection/reproducibility checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.data import (
    PopulationConfig,
    compute_empirical_variance_summary,
    generate_calibration_impostors,
    generate_population,
    save_population,
)
from biometric_sim.experiments import (
    DefenseExperimentConfig,
    ExperimentRun,
    load_experiment_run,
    make_calibration_rng,
    make_data_rng,
    reproduce_experiment,
    run_baseline_comparison_experiment,
    run_noise_defense_experiment,
    save_experiment_run,
)
from biometric_sim.metrics import (
    aggregate_by_group,
    calibrate_threshold,
    compute_pairwise_distances,
    compute_roc_det_eer,
    expected_noisy_rates,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.reporting import (
    build_html_report,
    build_unified_summary_rows,
    format_summary_table,
)
from biometric_sim.visualization import (
    plot_baseline_comparison_512d,
    plot_distance_distributions,
    plot_geometry_2d,
    plot_noise_comparison_2d,
    plot_noise_defense_tradeoff,
    plot_person_b_dashboard,
    plot_population_anisotropy,
    plot_roc_det_curves,
)


def _discover_saved_runs(reports_root: Path) -> list[Path]:
    if not reports_root.exists():
        return []
    candidates = [
        path
        for path in sorted(reports_root.iterdir(), reverse=True)
        if path.is_dir() and (path / "config.json").exists() and (path / "results.csv").exists()
    ]
    return candidates


def _render_run_viewer(st: Any, run: ExperimentRun, *, key_prefix: str) -> None:
    """Reusable multi-view display widget for any ExperimentRun."""
    t_val = float(run.config.threshold)
    diag = run.diagnostics or {}
    theo = diag.get("theoretical_curves")

    view_mode = st.radio(
        "Wybierz tryb wyświetlania wyników:",
        options=[
            "Wykres dwuosiowy (błąd vs FRR/FMR)",
            "Rozbicie 3-panelowe",
            "Krzywa Pareto (bezpieczeństwo vs użyteczność)",
            "Poster zbiorczy 2×2",
            "Tabela zagregowana",
            "Surowe wiersze prób (CSV)",
            "Eksport (Markdown / LaTeX / JSON / HTML)",
        ],
        horizontal=True,
        key=f"{key_prefix}_view_mode",
    )

    if view_mode == "Wykres dwuosiowy (błąd vs FRR/FMR)":
        log_scale = st.checkbox("Skala logarytmiczna błędu L2", value=True, key=f"{key_prefix}_log_dual")
        fig = plot_noise_defense_tradeoff(
            run.rows, threshold=t_val, theoretical_curves=theo, mode="dual_axis", log_error=log_scale
        )
        st.pyplot(fig, width="stretch")

    elif view_mode == "Rozbicie 3-panelowe":
        log_scale = st.checkbox("Skala logarytmiczna błędu L2", value=True, key=f"{key_prefix}_log_pan")
        fig = plot_noise_defense_tradeoff(
            run.rows, threshold=t_val, theoretical_curves=theo, mode="panels", log_error=log_scale
        )
        st.pyplot(fig, width="stretch")

    elif view_mode == "Krzywa Pareto (bezpieczeństwo vs użyteczność)":
        log_scale = st.checkbox("Skala logarytmiczna błędu L2", value=True, key=f"{key_prefix}_log_par")
        fig = plot_noise_defense_tradeoff(
            run.rows, threshold=t_val, theoretical_curves=theo, mode="pareto", log_error=log_scale
        )
        st.pyplot(fig, width="stretch")

    elif view_mode == "Poster zbiorczy 2×2":
        fig = plot_person_b_dashboard(run)
        st.pyplot(fig, width="stretch")

    elif view_mode == "Tabela zagregowana":
        unified = build_unified_summary_rows(run)
        st.dataframe(unified, width="stretch")
        st.caption(
            "FRR i FMR agregowane są jako iloraz sum liczników i mianowników (ISO/IEC 19795-1 / INTERFACES.md)."
        )

    elif view_mode == "Surowe wiersze prób (CSV)":
        methods = sorted({str(r["method"]) for r in run.rows})
        selected = st.multiselect("Filtruj metody:", methods, default=methods, key=f"{key_prefix}_filter_m")
        filtered = [r for r in run.rows if str(r["method"]) in selected]
        st.dataframe(filtered, width="stretch")

    else:
        col1, col2, col3, col4 = st.columns(4)
        md_text = format_summary_table(run, fmt="markdown")
        tex_text = format_summary_table(run, fmt="latex")
        json_text = format_summary_table(run, fmt="json")
        csv_text = format_summary_table(run, fmt="csv")
        html_text = build_html_report(run)

        col1.download_button("Pobierz Markdown (.md)", md_text, f"{run.run_id}_summary.md", key=f"{key_prefix}_dl_md")
        col2.download_button("Pobierz LaTeX (.tex)", tex_text, f"{run.run_id}_table.tex", key=f"{key_prefix}_dl_tex")
        col3.download_button("Pobierz JSON (.json)", json_text, f"{run.run_id}_summary.json", key=f"{key_prefix}_dl_json")
        col4.download_button("Pobierz raport HTML", html_text, f"{run.run_id}_report.html", mime="text/html", key=f"{key_prefix}_dl_html")

        sub_t1, sub_t2, sub_t3, sub_t4 = st.tabs(["Markdown", "LaTeX (booktabs)", "CSV", "config.json"])
        with sub_t1:
            st.code(md_text, language="markdown")
        with sub_t2:
            st.code(tex_text, language="latex")
        with sub_t3:
            st.code(csv_text, language="csv")
        with sub_t4:
            st.json(run.config_payload())


def main() -> None:
    """Launch the Streamlit simulation dashboard."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise RuntimeError(
            'Install the optional UI dependencies with: python -m pip install -e ".[ui]"'
        ) from exc

    st.set_page_config(
        page_title="Symulator szumu decyzyjnego — Osoba B",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Symulator ataku 1-bitowego i obrony szumem decyzyjnym")
    st.caption(
        "Lokalna symulacja na danych syntetycznych (Rahimi i in., 2025/2026) · "
        "Moduły 2 i 3 (Osoba B: populacja 512D, metoda bazowa, metryki FRR/FMR, obrona T + ε) + integracja z Modułem 1 (2D)."
    )

    # Sidebar — shared synthetic population & calibration parameters
    with st.sidebar:
        st.header("Parametry globalne (dane syntetyczne)")
        dimension = st.select_slider("Wymiar przestrzeni (d)", options=[16, 32, 64, 128, 256, 512], value=512)
        max_eff = max(2, dimension - 1)
        default_eff = min(50, max(2, dimension // 2)) if dimension < 60 else 50
        effective_dim = st.slider("Wymiar efektywny k (anizotropia)", min_value=2, max_value=min(128, max_eff), value=min(default_eff, max_eff))
        explained_ratio = st.slider("Udział wariancji w top-k", min_value=0.60, max_value=0.99, value=0.95, step=0.01)
        head_decay = st.slider("Wygasanie widma (head_decay)", min_value=0.0, max_value=0.20, value=0.06, step=0.01)
        genuine_spread = st.slider("Rozrzut próbek autentycznych", min_value=0.10, max_value=2.00, value=1.25, step=0.05)

        st.divider()
        st.subheader("Liczebność populacji i seed")
        background_size = st.number_input("Rozmiar tła (background)", min_value=50, max_value=5000, value=1000, step=100)
        genuine_size = st.number_input("Próbki autentyczne (genuine)", min_value=20, max_value=2000, value=200, step=50)
        impostor_size = st.number_input("Impostorzy (impostors)", min_value=50, max_value=5000, value=1000, step=100)
        random_seed = int(st.number_input("Ziarno losowe (random_seed)", min_value=0, max_value=999999, value=42, step=1))

        st.divider()
        st.subheader("Próg akceptacji T")
        calibration_mode = st.radio(
            "Tryb wyznaczania progu T",
            options=["Kalibracja FMR = 1%", "Kalibracja FMR = 0.1%", "Własny FMR", "Ręczny próg T"],
            index=0,
        )
        target_fmr: float | None = 0.01
        manual_threshold = 0.5
        if calibration_mode == "Kalibracja FMR = 1%":
            target_fmr = 0.01
        elif calibration_mode == "Kalibracja FMR = 0.1%":
            target_fmr = 0.001
        elif calibration_mode == "Własny FMR":
            target_fmr = st.number_input("Docelowy FMR", min_value=0.0001, max_value=0.25, value=0.01, format="%.4f")
        else:
            target_fmr = None
            manual_threshold = st.slider("Ręczny próg T (L2)", min_value=0.10, max_value=1.50, value=0.50, step=0.02)

        cal_impostors_n = int(st.number_input("Liczba impostorów kalibracyjnych", min_value=200, max_value=10000, value=2000, step=500))

    # Build preview population & calibrated threshold reactively (cached via session state key)
    pop_cfg = PopulationConfig(
        dimension=int(dimension),
        background_size=int(background_size),
        genuine_size=int(genuine_size),
        impostor_size=int(impostor_size),
        genuine_spread=float(genuine_spread),
        effective_dim=int(effective_dim),
        explained_variance_ratio=float(explained_ratio),
        head_decay=float(head_decay),
    )

    @st.cache_data(show_spinner=False)
    def _cached_preview(cfg_dict: dict[str, Any], seed: int, fmr_t: float | None, man_t: float, cal_n: int):
        p_cfg = PopulationConfig(**cfg_dict)
        pop = generate_population(p_cfg, rng=make_data_rng(seed, 0))
        cal_res = None
        if fmr_t is not None:
            cal_tpl, cal_imp = generate_calibration_impostors(
                p_cfg.dimension,
                cal_n,
                rng=make_calibration_rng(seed),
                effective_dim=p_cfg.effective_dim,
                explained_variance_ratio=p_cfg.explained_variance_ratio,
                head_decay=p_cfg.head_decay,
            )
            cal_res = calibrate_threshold(cal_tpl, cal_imp, target_fmr=fmr_t)
            active_t = cal_res.threshold
        else:
            active_t = man_t
        gen_d = compute_pairwise_distances(pop.template, pop.genuine)
        imp_d = compute_pairwise_distances(pop.template, pop.impostors)
        var_sum = compute_empirical_variance_summary(pop.background, int(p_cfg.effective_dim))
        return pop, cal_res, active_t, gen_d, imp_d, var_sum

    pop, cal_res, active_threshold, gen_dist, imp_dist, var_summary = _cached_preview(
        pop_cfg.to_dict(), random_seed, target_fmr, manual_threshold, cal_impostors_n
    )

    tabs = st.tabs(
        [
            "1. Populacja 512D & Anizotropia",
            "2. Kalibracja Progu & ROC/DET",
            "3. Atak 512D: Alg. 1 vs Alg. 2",
            "4. Obrona Szumem (T + ε)",
            "5. Zapisane Raporty & Odtwarzalność",
            "6. Geometria 2D (Moduł 1)",
        ]
    )

    # --- TAB 1: Population & Anisotropy ---
    with tabs[0]:
        st.subheader("Syntetyczna populacja na hipersferze jednostkowej")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Wymiar / efektywny k", f"{pop.dimension}D / k={effective_dim}")
        k2.metric("Wariancja top-k (empir. współrz.)", f"{(var_summary['coordinate_top_k_ratio'] or 0.0) * 100:.2f}%")
        k3.metric("Wariancja top-k (empir. PCA)", f"{(var_summary['pca_top_k_ratio'] or 0.0) * 100:.2f}%")
        max_norm_err = float(
            max(
                abs(np.linalg.norm(pop.template) - 1.0),
                np.max(np.abs(np.linalg.norm(pop.background, axis=1) - 1.0)),
                np.max(np.abs(np.linalg.norm(pop.genuine, axis=1) - 1.0)),
                np.max(np.abs(np.linalg.norm(pop.impostors, axis=1) - 1.0)),
            )
        )
        k4.metric("Maks. odchylenie normy ||x||₂ - 1", f"{max_norm_err:.2e}")

        fig_pop = plot_population_anisotropy(pop)
        st.pyplot(fig_pop, width="stretch")

        c_save, c_meta = st.columns([1, 2])
        with c_save:
            ds_name = st.text_input("Nazwa katalogu w data/generated/", value=f"pop_{dimension}d_seed{random_seed}")
            if st.button("Zapisz populację do data/generated/"):
                saved_path = save_population(pop, Path("data") / "generated", name=ds_name)
                st.success(f"Zapisano lokalny zbiór syntetyczny w: {saved_path}")
        with c_meta:
            with st.expander("Metadane wygenerowanej populacji"):
                st.json(pop.metadata)

    # --- TAB 2: Threshold Calibration & ROC / DET ---
    with tabs[1]:
        st.subheader("Kalibracja progu T oraz analiza ROC / DET")
        roc = compute_roc_det_eer(gen_dist, imp_dist)
        preview_sigma = st.slider(
            "Podgląd wpływu szumu σ na rozkład decyzji",
            min_value=0.0,
            max_value=float(round(0.30 * active_threshold, 4)),
            value=float(round(0.10 * active_threshold, 4)),
            step=max(0.002, round(0.01 * active_threshold, 4)),
        )
        clean_rates = expected_noisy_rates(gen_dist, imp_dist, threshold=active_threshold, noise_sigma=0.0)
        noisy_rates = expected_noisy_rates(gen_dist, imp_dist, threshold=active_threshold, noise_sigma=preview_sigma)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Próg bazowy T", f"{active_threshold:.4f}", help="Wyznaczony na osobnym zbiorze kalibracyjnym przy σ=0.")
        m2.metric("EER / AUC (σ=0)", f"{roc['eer'] * 100:.2f}%", f"AUC = {roc['auc']:.4f}")
        m3.metric("FRR (σ=0 → σ)", f"{(noisy_rates['expected_frr'] or 0.0) * 100:.2f}%", f"bazowo {(clean_rates['expected_frr'] or 0.0) * 100:.2f}%")
        m4.metric("FMR (σ=0 → σ)", f"{(noisy_rates['expected_fmr'] or 0.0) * 100:.2f}%", f"bazowo {(clean_rates['expected_fmr'] or 0.0) * 100:.2f}%")
        if cal_res is not None:
            m5.metric("FMR kalibracyjne", f"{cal_res.achieved_fmr * 100:.3f}%", f"{cal_res.false_match_count}/{cal_res.impostor_count}")
        else:
            m5.metric("Tryb progu", "Ręczny")

        sub_view = st.radio(
            "Widok diagnostyki biometrycznej:",
            options=["Rozkład odległości L2 (Histogram + KDE)", "Krzywe ROC i DET (z wpływem szumu)", "Oba wykresy"],
            horizontal=True,
        )
        if sub_view in ("Rozkład odległości L2 (Histogram + KDE)", "Oba wykresy"):
            fig_dist = plot_distance_distributions(
                gen_dist,
                imp_dist,
                threshold=active_threshold,
                noise_sigma=preview_sigma,
                eer_threshold=roc["eer_threshold"],
            )
            st.pyplot(fig_dist, width="stretch")

        if sub_view in ("Krzywe ROC i DET (z wpływem szumu)", "Oba wykresy"):
            overlay_sigmas = [0.05 * active_threshold, 0.12 * active_threshold, 0.20 * active_threshold]
            fig_roc = plot_roc_det_curves(
                gen_dist,
                imp_dist,
                threshold=active_threshold,
                noise_sigmas=overlay_sigmas,
            )
            st.pyplot(fig_roc, width="stretch")

    # --- TAB 3: Baseline 512D Comparison (Alg. 1 vs Alg. 2) ---
    with tabs[2]:
        st.subheader("Porównanie dokładności: Algorithm 1 (uśrednianie) vs Algorithm 2 (1-bit bisekcja)")
        c1, c2, c3 = st.columns(3)
        b_trials = int(c1.slider("Liczba prób (trials)", min_value=1, max_value=10, value=2, key="base_trials"))
        b_steps = int(c2.slider("Kroki bisekcji (Alg. 2)", min_value=5, max_value=30, value=20, key="base_steps"))
        b_save = c3.checkbox("Zapisz wyniki do reports/", value=True, key="base_save")

        default_budgets = (50, 200, 500, 1000, 2500, 5000, (dimension + 1) * b_steps)
        if st.button("Uruchom porównanie Alg. 1 vs Alg. 2", type="primary"):
            with st.spinner(f"Trwa symulacja porównawcza w {dimension}D..."):
                b_cfg = ExperimentConfig(
                    dimension=int(dimension),
                    threshold=float(manual_threshold),
                    noise_sigma=0.0,
                    random_seed=random_seed,
                    bisection_steps=b_steps,
                )
                b_run = run_baseline_comparison_experiment(
                    base_config=b_cfg,
                    trial_count=b_trials,
                    query_budgets=default_budgets,
                    background_size=int(background_size),
                    genuine_size=int(genuine_size),
                    impostor_size=int(impostor_size),
                    effective_dim=int(effective_dim),
                    explained_variance_ratio=float(explained_ratio),
                    head_decay=float(head_decay),
                    genuine_spread=float(genuine_spread),
                    target_fmr=target_fmr,
                    calibration_impostor_size=cal_impostors_n,
                )
                st.session_state["last_baseline_run"] = b_run
                if b_save:
                    saved_dir = save_experiment_run(b_run)
                    st.success(f"Zapisano porównanie w: {saved_dir}")

        if "last_baseline_run" in st.session_state:
            b_run = st.session_state["last_baseline_run"]
            fig_base = plot_baseline_comparison_512d(b_run.rows, threshold=b_run.config.threshold)
            st.pyplot(fig_base, width="stretch")
            st.dataframe(aggregate_by_group(b_run.rows, ("method",)), width="stretch")

    # --- TAB 4: Decision Noise Defense Sweep ---
    with tabs[3]:
        st.subheader("Eksperyment obrony szumem decyzyjnym (T + ε)")
        col_a, col_b, col_c, col_d = st.columns(4)
        n_trials = int(col_a.slider("Powtórzenia (trials)", min_value=1, max_value=10, value=2, key="def_trials"))
        sigma_points = int(col_b.slider("Punkty siatki σ", min_value=3, max_value=15, value=7, key="def_sigma_pts"))
        sigma_max_ratio = float(col_c.slider("Maks. σ / T", min_value=0.05, max_value=0.40, value=0.20, step=0.05, key="def_max_r"))
        bisect_steps = int(col_d.slider("Kroki bisekcji", min_value=5, max_value=30, value=20, key="def_bsteps"))

        col_m1, col_m2, col_m3 = st.columns([2, 1, 1])
        methods = col_m1.multiselect(
            "Metody do uruchomienia:",
            options=["verification", "algorithm1", "algorithm2"],
            default=["verification", "algorithm1", "algorithm2"],
        )
        alg1_budget = int(col_m2.number_input("Budżet zapytań Alg. 1", min_value=100, max_value=20000, value=2000, step=500))
        auto_save = col_m3.checkbox("Zapisz do reports/", value=True, key="def_save")

        if st.button("Uruchom eksperyment obrony szumem", type="primary"):
            if not methods:
                st.error("Wybierz co najmniej jedną metodę.")
            else:
                progress = st.progress(0.0, text="Przygotowanie eksperymentu...")
                spec = DefenseExperimentConfig(
                    base_config=ExperimentConfig(
                        dimension=int(dimension),
                        threshold=float(manual_threshold),
                        noise_sigma=0.0,
                        random_seed=random_seed,
                        bisection_steps=bisect_steps,
                    ),
                    trial_count=n_trials,
                    background_size=int(background_size),
                    genuine_size=int(genuine_size),
                    impostor_size=int(impostor_size),
                    effective_dim=int(effective_dim),
                    explained_variance_ratio=float(explained_ratio),
                    head_decay=float(head_decay),
                    genuine_spread=float(genuine_spread),
                    target_fmr=target_fmr,
                    calibration_impostor_size=cal_impostors_n,
                    methods=tuple(methods),
                    algorithm1_budget=alg1_budget,
                    sigma_max_ratio=sigma_max_ratio,
                    sigma_grid_points=sigma_points,
                )

                def _cb(done: int, total: int, label: str) -> None:
                    progress.progress(done / max(total, 1), text=label)

                run = run_noise_defense_experiment(spec, progress_callback=_cb)
                progress.empty()
                st.session_state["last_defense_run"] = run
                if auto_save:
                    saved_dir = save_experiment_run(run)
                    st.success(f"Zapisano komplet wyników (config.json + results.csv) w: {saved_dir}")

        if "last_defense_run" in st.session_state:
            _render_run_viewer(st, st.session_state["last_defense_run"], key_prefix="live_def")

    # --- TAB 5: Saved Reports & Reproducibility ---
    with tabs[4]:
        st.subheader("Przeglądarka zapisanych raportów (reports/<run_id>/) i weryfikacja odtwarzalności")
        reports_root = Path("reports")
        saved_dirs = _discover_saved_runs(reports_root)
        if not saved_dirs:
            st.info(
                "Brak zapisanych katalogów reports/<run_id>/ z plikami config.json i results.csv. "
                "Uruchom eksperyment w zakładce 4 lub przez CLI: python scripts/run_person_b.py --preset quick"
            )
        else:
            selected_dir = st.selectbox(
                "Wybierz zapisany eksperyment:",
                options=saved_dirs,
                format_func=lambda p: p.name,
            )
            loaded = load_experiment_run(selected_dir)
            c_info, c_repro = st.columns([3, 1])
            c_info.write(
                f"**Scenariusz:** `{loaded.scenario}` · **d={loaded.config.dimension}** · "
                f"**T={loaded.config.threshold:.4f}** · **próby={loaded.trial_count}** · **seed={loaded.config.random_seed}**"
            )
            if c_repro.button("Zweryfikuj odtwarzalność", key="btn_verify_repro"):
                with st.spinner("Odtwarzam eksperyment na podstawie samego config.json..."):
                    reproduced = reproduce_experiment(selected_dir)
                if reproduced.rows == loaded.rows:
                    st.success(f"100% odtwarzalność potwierdzona! Wszystkie {len(loaded.rows)} wierszy są identyczne.")
                else:
                    st.error("Wykryto różnice względem zapisanych wyników.")

            if loaded.scenario.startswith("baseline_comparison"):
                fig_b = plot_baseline_comparison_512d(loaded.rows, threshold=loaded.config.threshold)
                st.pyplot(fig_b, width="stretch")
                st.dataframe(aggregate_by_group(loaded.rows, ("method",)), width="stretch")
            else:
                _render_run_viewer(st, loaded, key_prefix=f"saved_{selected_dir.name}")

    # --- TAB 6: 2D Geometry (Person A integration) ---
    with tabs[5]:
        st.subheader("Wizualizacja 2D geometrii ataku 1-bitowego (integracja z Modułem 1)")
        g1, g2, g3, g4 = st.columns(4)
        r2d = float(g1.slider("Promień okręgu T", min_value=0.1, max_value=2.0, value=0.5, step=0.05))
        s2d = float(g2.slider("Szum σ (2D)", min_value=0.0, max_value=0.25, value=0.04, step=0.01))
        b2d = int(g3.slider("Kroki bisekcji (2D)", min_value=4, max_value=30, value=20))
        seed2d = int(g4.number_input("Seed 2D", min_value=0, max_value=99999, value=42))

        rng_2d = np.random.default_rng(seed2d)
        true_center = np.array([0.3, -0.2], dtype=np.float64)
        cfg_clean = ExperimentConfig(dimension=2, threshold=r2d, noise_sigma=0.0, random_seed=seed2d, bisection_steps=b2d)
        cfg_noisy = ExperimentConfig(dimension=2, threshold=r2d, noise_sigma=s2d, random_seed=seed2d, bisection_steps=b2d)
        probes = rng_2d.uniform(true_center - 2.2 * r2d, true_center + 2.2 * r2d, size=(60, 2))
        # Ensure at least one clean hit for demonstration
        probes[0] = true_center + np.array([0.25 * r2d, -0.15 * r2d], dtype=np.float64)

        oracle_clean = BiometricOracle(true_center, cfg_clean, rng=np.random.default_rng(seed2d + 1))
        est_clean, bnd_clean = algorithm2(oracle_clean, cfg_clean, probes, rng=np.random.default_rng(seed2d + 2), return_boundary=True)
        dec_clean = np.array([oracle_clean.verify(p) for p in probes], dtype=np.bool_)

        oracle_noisy = BiometricOracle(true_center, cfg_noisy, rng=np.random.default_rng(seed2d + 3))
        est_noisy, bnd_noisy = algorithm2(oracle_noisy, cfg_noisy, probes, rng=np.random.default_rng(seed2d + 4), return_boundary=True)
        dec_noisy = np.array([oracle_noisy.verify(p) for p in probes], dtype=np.bool_)

        err_clean = float(np.linalg.norm(true_center - est_clean))
        err_noisy = float(np.linalg.norm(true_center - est_noisy))
        cm1, cm2 = st.columns(2)
        cm1.metric("Błąd L2 (σ = 0)", f"{err_clean:.2e}")
        cm2.metric(f"Błąd L2 (σ = {s2d:.2f})", f"{err_noisy:.4f}")

        view_2d = st.radio(
            "Widok 2D:",
            options=["Bez szumu vs Z szumem (decyzje)", "Rekonstrukcja bez szumu", "Rekonstrukcja z szumem"],
            horizontal=True,
        )
        if view_2d == "Bez szumu vs Z szumem (decyzje)":
            st.pyplot(plot_noise_comparison_2d(true_center, r2d, probes, dec_clean, dec_noisy), width="stretch")
        elif view_2d == "Rekonstrukcja bez szumu":
            st.pyplot(
                plot_geometry_2d(true_center, r2d, probes, dec_clean, boundary_points=bnd_clean, estimate=est_clean),
                width="stretch",
            )
        else:
            st.pyplot(
                plot_geometry_2d(true_center, r2d, probes, dec_noisy, boundary_points=bnd_noisy, estimate=est_noisy),
                width="stretch",
            )


if __name__ == "__main__":
    main()
