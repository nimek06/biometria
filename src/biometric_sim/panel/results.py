"""Widoki wyników używane po uruchomieniu eksperymentu i w zakładce z zapisanymi."""

from __future__ import annotations

import streamlit as st

from biometric_sim.experiments import ExperimentRun
from biometric_sim.metrics import aggregate_by_group
from biometric_sim.reporting import (
    build_html_report,
    build_unified_summary_rows,
    format_summary_table,
)
from biometric_sim.visualization import (
    plot_baseline_comparison_512d,
    plot_lsq_noise_race,
    plot_noise_defense_tradeoff,
    plot_query_efficiency,
)

NO_START_POINT = (
    "Atak nie ma punktu startowego: żadna próbka autentyczna nie przeszła weryfikacji. "
    "Zwiększ próg T albo zmniejsz rozrzut próbek autentycznych."
)


def render_baseline_run(run: ExperimentRun) -> None:
    """Wykres i tabela porównania Algorithm 1 z Algorithm 2."""
    st.pyplot(plot_baseline_comparison_512d(run.rows, threshold=run.config.threshold), width="stretch")
    st.dataframe(aggregate_by_group(run.rows, ("method",)), width="stretch")


def render_defense_run(run: ExperimentRun, *, key_prefix: str) -> None:
    """Wykres, tabela i eksport wyników eksperymentu obrony szumem."""
    view = st.radio(
        "Widok",
        options=["Wspólny wykres", "Osobne panele", "Tabela", "Pojedyncze próby"],
        horizontal=True,
        key=f"{key_prefix}_view",
    )
    if view in ("Wspólny wykres", "Osobne panele"):
        log_error = st.checkbox("Błąd w skali logarytmicznej", value=True, key=f"{key_prefix}_log")
        figure = plot_noise_defense_tradeoff(
            run.rows,
            threshold=run.config.threshold,
            theoretical_curves=(run.diagnostics or {}).get("theoretical_curves"),
            mode="dual_axis" if view == "Wspólny wykres" else "panels",
            log_error=log_error,
        )
        st.pyplot(figure, width="stretch")
    elif view == "Tabela":
        st.dataframe(build_unified_summary_rows(run), width="stretch")
        st.caption("FRR i FMR to suma błędnych decyzji podzielona przez sumę porównań ze wszystkich prób.")
    else:
        st.dataframe(run.rows, width="stretch")

    col_csv, col_html = st.columns(2)
    col_csv.download_button(
        "Pobierz tabelę (CSV)",
        format_summary_table(run, fmt="csv"),
        f"{run.run_id}_summary.csv",
        key=f"{key_prefix}_csv",
    )
    col_html.download_button(
        "Pobierz raport (HTML)",
        lambda: build_html_report(run),  # raport powstaje dopiero po kliknięciu
        f"{run.run_id}_report.html",
        mime="text/html",
        key=f"{key_prefix}_html",
    )


def render_improvement_run(run: ExperimentRun) -> None:
    """Wykres i tabela porównania metod albo LSQ przy szumie."""
    threshold = run.config.threshold
    if run.scenario.startswith("query_efficiency"):
        st.pyplot(plot_query_efficiency(run.rows, threshold=threshold), width="stretch")
        groups = aggregate_by_group(run.rows, ("method",))
    else:
        st.pyplot(plot_lsq_noise_race(run.rows, threshold=threshold), width="stretch")
        groups = aggregate_by_group(run.rows, ("noise_sigma", "method"))
    columns = ("noise_sigma", "method", "query_count_mean", "reconstruction_error_l2_median", "within_threshold_rate")
    st.dataframe([{key: g.get(key) for key in columns} for g in groups], width="stretch")
