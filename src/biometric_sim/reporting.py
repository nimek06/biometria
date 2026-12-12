"""Multi-format result presentation: terminal, Markdown, LaTeX, JSON, CSV, charts, and HTML.

Allows inspecting and exporting any ``ExperimentRun`` in multiple ways without
requiring extra third-party reporting libraries.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
import csv
import html
import io
import json
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from biometric_sim.experiments import ExperimentRun
from biometric_sim.metrics import aggregate_by_group
from biometric_sim.visualization import (
    plot_baseline_comparison_512d,
    plot_distance_distributions,
    plot_noise_defense_tradeoff,
    plot_person_b_dashboard,
    plot_population_anisotropy,
    plot_roc_det_curves,
)


def _fmt_pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100.0:.2f}%"


def _fmt_err(value: float | None) -> str:
    if value is None:
        return "—"
    if value == 0.0:
        return "0.00e+00"
    if value < 1e-2 or value >= 1e3:
        return f"{value:.2e}"
    return f"{value:.4f}"


def _fmt_int(value: float | int | None) -> str:
    return "—" if value is None else f"{int(round(float(value)))}"


def build_unified_summary_rows(run: ExperimentRun) -> list[dict[str, Any]]:
    """Combine verification and attack pooled aggregates into one row per noise level."""
    grouped = aggregate_by_group(run.rows, ("noise_index", "noise_sigma", "method"))
    t_val = float(run.config.threshold)

    by_noise: dict[tuple[int, float], dict[str, dict[str, Any]]] = {}
    for item in grouped:
        key = (int(item["noise_index"]), float(item["noise_sigma"]))
        by_noise.setdefault(key, {})[str(item["method"])] = item

    unified: list[dict[str, Any]] = []
    for noise_index, sigma in sorted(by_noise.keys()):
        methods = by_noise[(noise_index, sigma)]
        ver = methods.get("verification")
        alg1 = methods.get("algorithm1") or methods.get("algorithm1_probe")
        alg2 = methods.get("algorithm2")

        unified.append(
            {
                "noise_index": noise_index,
                "noise_sigma": sigma,
                "sigma_over_threshold": sigma / t_val,
                "frr": ver["frr"] if ver else None,
                "frr_fraction": (
                    f"{ver['false_reject_count']}/{ver['genuine_count']}"
                    if ver and ver["genuine_count"] > 0
                    else "—"
                ),
                "fmr": ver["fmr"] if ver else None,
                "fmr_fraction": (
                    f"{ver['false_match_count']}/{ver['impostor_count']}"
                    if ver and ver["impostor_count"] > 0
                    else "—"
                ),
                "alg1_error_median": alg1["reconstruction_error_l2_median"] if alg1 else None,
                "alg1_pass_rate": alg1["within_threshold_rate"] if alg1 else None,
                "alg1_queries": alg1["query_count_mean"] if alg1 else None,
                "alg2_error_median": alg2["reconstruction_error_l2_median"] if alg2 else None,
                "alg2_error_mean": alg2["reconstruction_error_l2_mean"] if alg2 else None,
                "alg2_pass_rate": alg2["within_threshold_rate"] if alg2 else None,
                "alg2_queries": alg2["query_count_mean"] if alg2 else None,
            }
        )
    return unified


def _table_headers_and_cells(run: ExperimentRun) -> tuple[list[str], list[list[str]]]:
    if run.scenario.startswith("baseline_comparison"):
        grouped = aggregate_by_group(run.rows, ("method",))
        grouped.sort(key=lambda g: (0 if str(g["method"]).startswith("algorithm1") else 1, float(g["query_count_mean"] or 0.0)))
        headers = [
            "Metoda",
            "Zapytania (śr.)",
            "Błąd L2 mediana",
            "Błąd L2 średnia",
            "Błąd L2 IQR",
            "Włamania (≤ T)",
            "Próby",
        ]
        body: list[list[str]] = []
        for g in grouped:
            iqr = (
                f"[{_fmt_err(g['reconstruction_error_l2_q25'])}, {_fmt_err(g['reconstruction_error_l2_q75'])}]"
                if g["reconstruction_error_l2_q25"] is not None
                else "—"
            )
            body.append(
                [
                    str(g["method"]),
                    _fmt_int(g["query_count_mean"]),
                    _fmt_err(g["reconstruction_error_l2_median"]),
                    _fmt_err(g["reconstruction_error_l2_mean"]),
                    iqr,
                    _fmt_pct(g["within_threshold_rate"]),
                    str(g["attack_count"]),
                ]
            )
        return headers, body

    unified = build_unified_summary_rows(run)
    headers = [
        "σ",
        "σ/T",
        "FRR (FR/N_g)",
        "FMR (FM/N_i)",
        "Alg.1 błąd L2",
        "Alg.2 błąd L2",
        "Alg.2 włamania",
        "Alg.2 zapytania",
    ]
    body = []
    for r in unified:
        frr_cell = f"{_fmt_pct(r['frr'])} ({r['frr_fraction']})" if r["frr"] is not None else "—"
        fmr_cell = f"{_fmt_pct(r['fmr'])} ({r['fmr_fraction']})" if r["fmr"] is not None else "—"
        body.append(
            [
                f"{r['noise_sigma']:.4f}",
                f"{r['sigma_over_threshold']:.3f}",
                frr_cell,
                fmr_cell,
                _fmt_err(r["alg1_error_median"]),
                _fmt_err(r["alg2_error_median"]),
                _fmt_pct(r["alg2_pass_rate"]),
                _fmt_int(r["alg2_queries"]),
            ]
        )
    return headers, body


def format_summary_table(run: ExperimentRun, *, fmt: str = "terminal") -> str:
    """Render an experiment summary in ``terminal``, ``markdown``, ``latex``, ``json``, or ``csv``."""
    fmt_norm = fmt.lower()
    if fmt_norm == "json":
        payload = {
            "scenario": run.scenario,
            "run_id": run.run_id,
            "dimension": run.config.dimension,
            "threshold": run.config.threshold,
            "trial_count": run.trial_count,
            "random_seed": run.config.random_seed,
            "summary": (
                aggregate_by_group(run.rows, ("method",))
                if run.scenario.startswith("baseline_comparison")
                else build_unified_summary_rows(run)
            ),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    headers, body = _table_headers_and_cells(run)

    if fmt_norm == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(headers)
        writer.writerows(body)
        return buf.getvalue()

    if fmt_norm == "markdown":
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for row in body:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    if fmt_norm == "latex":
        def _esc(text: str) -> str:
            return (
                text.replace("\\", "\\textbackslash{}")
                .replace("_", "\\_")
                .replace("%", "\\%")
                .replace("σ", "$\\sigma$")
                .replace("≤", "$\\le$")
                .replace("—", "---")
            )

        col_spec = "r" * len(headers)
        lines = [
            "\\begin{table}[htbp]",
            "\\centering",
            f"\\caption{{Wyniki syntetyczne ({_esc(run.scenario)}, $d={run.config.dimension}$, $T={run.config.threshold:.4f}$, próby={run.trial_count})}}",
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & ".join(_esc(h) for h in headers) + " \\\\",
            "\\midrule",
        ]
        for row in body:
            lines.append(" & ".join(_esc(c) for c in row) + " \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
        return "\n".join(lines)

    if fmt_norm == "terminal":
        widths = [max(len(headers[i]), *(len(r[i]) for r in body)) for i in range(len(headers))] if body else [len(h) for h in headers]

        def _sep(left: str, mid: str, right: str, fill: str = "─") -> str:
            return left + mid.join(fill * (w + 2) for w in widths) + right

        def _fmt_row(cells: Sequence[str]) -> str:
            return "│ " + " │ ".join(cells[i].rjust(widths[i]) if i > 0 else cells[i].ljust(widths[i]) for i in range(len(cells))) + " │"

        title = (
            f" {run.scenario} | d={run.config.dimension} | T={run.config.threshold:.4f} "
            f"| próby={run.trial_count} | seed={run.config.random_seed} (DANE SYNTETYCZNE) "
        )
        lines = [
            title,
            _sep("┌", "┬", "┐"),
            _fmt_row(headers),
            _sep("├", "┼", "┤"),
        ]
        for row in body:
            lines.append(_fmt_row(row))
        lines.append(_sep("└", "┴", "┘"))
        return "\n".join(lines)

    raise ValueError(f"Unsupported format: {fmt!r}")


def _figure_to_base64_png(figure: Figure, dpi: int = 150) -> str:
    buf = io.BytesIO()
    FigureCanvasAgg(figure)
    figure.savefig(buf, format="png", dpi=dpi)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def generate_run_figures(
    run: ExperimentRun,
    *,
    chart_modes: Sequence[str] = ("dual_axis", "panels", "pareto"),
) -> dict[str, Figure]:
    """Generate all applicable Matplotlib figures for an ``ExperimentRun``."""
    figures: dict[str, Figure] = {}
    t_val = float(run.config.threshold)
    diag = run.diagnostics or {}

    if run.scenario.startswith("baseline_comparison"):
        figures["baseline_comparison_512d"] = plot_baseline_comparison_512d(
            run.rows, threshold=t_val
        )
        return figures

    theo = diag.get("theoretical_curves")
    for mode in chart_modes:
        if mode in ("dual_axis", "panels", "pareto"):
            figures[f"noise_defense_{mode}"] = plot_noise_defense_tradeoff(
                run.rows,
                threshold=t_val,
                theoretical_curves=theo,
                mode=mode,
            )

    figures["dashboard_summary"] = plot_person_b_dashboard(run)

    first_pop = diag.get("first_population")
    if first_pop is not None:
        figures["population_anisotropy"] = plot_population_anisotropy(first_pop)

    gen_d = diag.get("genuine_distances")
    imp_d = diag.get("impostor_distances")
    if gen_d is not None and imp_d is not None and len(gen_d) > 0 and len(imp_d) > 0:
        sample_sigmas = [s for s in run.noise_sigmas if s > 0.0]
        picked_sigmas = (
            [sample_sigmas[len(sample_sigmas) // 2], sample_sigmas[-1]]
            if len(sample_sigmas) >= 2
            else sample_sigmas
        )
        figures["distance_distributions"] = plot_distance_distributions(
            gen_d,
            imp_d,
            threshold=t_val,
            noise_sigma=sample_sigmas[-1] if sample_sigmas else 0.0,
        )
        figures["roc_det_curves"] = plot_roc_det_curves(
            gen_d,
            imp_d,
            threshold=t_val,
            noise_sigmas=picked_sigmas,
        )

    return figures


def export_charts(
    run: ExperimentRun,
    output_dir: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    chart_modes: Sequence[str] = ("dual_axis", "panels", "pareto"),
    dpi: int = 160,
) -> list[Path]:
    """Save generated figures to ``output_dir`` in one or more formats (png/svg/pdf)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures = generate_run_figures(run, chart_modes=chart_modes)
    saved: list[Path] = []

    for name, figure in figures.items():
        FigureCanvasAgg(figure)
        for ext in formats:
            clean_ext = ext.lower().lstrip(".")
            path = out / f"{name}.{clean_ext}"
            figure.savefig(path, format=clean_ext, dpi=dpi)
            saved.append(path)
    return saved


def build_html_report(
    run: ExperimentRun,
    *,
    output_path: str | Path | None = None,
    chart_dpi: int = 150,
    extra_figures: dict[str, Figure] | None = None,
) -> str:
    """Build a standalone, interactive HTML report with theme toggle, chart tabs, and tables."""
    figures = generate_run_figures(run)
    if extra_figures:
        figures.update(extra_figures)

    chart_labels = {
        "noise_defense_dual_axis": "Wykres dwuosiowy (błąd vs FRR/FMR)",
        "noise_defense_panels": "Rozbicie 3-panelowe",
        "noise_defense_pareto": "Krzywa Pareto (bezpieczeństwo vs użyteczność)",
        "dashboard_summary": "Poster 2×2 (podsumowanie)",
        "population_anisotropy": "Anizotropia populacji & PCA 2D",
        "distance_distributions": "Rozkład odległości L2 & próg T",
        "roc_det_curves": "Krzywe ROC i DET",
        "baseline_comparison_512d": "Porównanie 512D (Alg. 1 vs Alg. 2)",
    }

    encoded_charts = [
        (key, chart_labels.get(key, key), _figure_to_base64_png(fig, dpi=chart_dpi))
        for key, fig in figures.items()
    ]

    headers, body = _table_headers_and_cells(run)
    markdown_table = format_summary_table(run, fmt="markdown")
    latex_table = format_summary_table(run, fmt="latex")
    config_json_str = json.dumps(run.config_payload(), indent=2, ensure_ascii=False)

    # Compute KPIs
    unified = build_unified_summary_rows(run) if not run.scenario.startswith("baseline_comparison") else []
    clean_row = unified[0] if unified else None
    max_row = unified[-1] if unified else None
    cal_info = run.scenario_params.get("calibration_result") or {}

    kpi_cards = [
        ("Wymiar przestrzeni", f"{run.config.dimension}D", f"eff_dim={run.scenario_params.get('effective_dim', '—')}, 95% war."),
        ("Próg bazowy T", f"{run.config.threshold:.4f}", f"FMR cel={run.scenario_params.get('target_fmr', 'ręczny')} / uzysk={_fmt_pct(cal_info.get('achieved_fmr'))}"),
        ("Próby & Seed", f"{run.trial_count} prób", f"seed={run.config.random_seed}, bisekcja={run.config.bisection_steps}"),
    ]
    if clean_row:
        kpi_cards.append(
            ("Atak Alg. 2 (σ=0)", _fmt_err(clean_row["alg2_error_median"]), f"włamania: {_fmt_pct(clean_row['alg2_pass_rate'])}")
        )
    if max_row:
        kpi_cards.append(
            (f"Atak Alg. 2 (σ={max_row['noise_sigma']:.3f})", _fmt_err(max_row["alg2_error_median"]), f"włamania: {_fmt_pct(max_row['alg2_pass_rate'])}")
        )
        kpi_cards.append(
            ("Koszt szumu (max σ)", f"FRR {_fmt_pct(max_row['frr'])}", f"FMR {_fmt_pct(max_row['fmr'])}")
        )

    kpi_html = "\n".join(
        f"""<div class="kpi-card">
          <div class="kpi-label">{html.escape(label)}</div>
          <div class="kpi-value">{html.escape(value)}</div>
          <div class="kpi-sub">{html.escape(sub)}</div>
        </div>"""
        for label, value, sub in kpi_cards
    )

    tab_buttons = "\n".join(
        f'<button class="tab-btn{" active" if i == 0 else ""}" onclick="showTab(\'{html.escape(key)}\', this)">{html.escape(label)}</button>'
        for i, (key, label, _) in enumerate(encoded_charts)
    )
    tab_panels = "\n".join(
        f"""<div id="tab-{html.escape(key)}" class="tab-panel{" active" if i == 0 else ""}">
          <img src="data:image/png;base64,{b64}" alt="{html.escape(label)}" class="chart-img"/>
        </div>"""
        for i, (key, label, b64) in enumerate(encoded_charts)
    )

    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tr_html = "\n".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>"
        for row in body
    )

    document = f"""<!DOCTYPE html>
<html lang="pl" data-theme="light">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Raport Osoby B — {html.escape(run.run_id)}</title>
<style>
  :root {{
    --bg: #f8fafc; --surface: #ffffff; --text: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #1d4ed8; --accent-soft: #eff6ff; --code-bg: #f1f5f9;
  }}
  [data-theme="dark"] {{
    --bg: #0b1120; --surface: #111827; --text: #f1f5f9; --muted: #94a3b8;
    --border: #1f2937; --accent: #60a5fa; --accent-soft: #1e293b; --code-bg: #0f172a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.55;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 28px 20px 60px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px;
  }}
  .badge {{
    display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
    font-weight: 600; background: var(--accent-soft); color: var(--accent); margin-right: 8px;
  }}
  h1 {{ margin: 6px 0 4px; font-size: 26px; }}
  .subtitle {{ color: var(--muted); font-size: 14px; margin: 0; }}
  .btn {{
    border: 1px solid var(--border); background: var(--surface); color: var(--text);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .btn:hover {{ border-color: var(--accent); color: var(--accent); }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 14px; margin-bottom: 26px;
  }}
  .kpi-card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; margin: 4px 0; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px; margin-bottom: 24px;
  }}
  .card h2 {{ margin-top: 0; font-size: 18px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab-btn {{
    border: 1px solid var(--border); background: var(--bg); color: var(--text);
    padding: 8px 13px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 600;
  }}
  .tab-btn.active {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
  .tab-panel {{ display: none; text-align: center; }}
  .tab-panel.active {{ display: block; }}
  .chart-img {{ max-width: 100%; height: auto; border-radius: 8px; background: #fff; padding: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 9px 11px; border-bottom: 1px solid var(--border); text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
  th {{ background: var(--bg); font-size: 12px; text-transform: uppercase; letter-spacing: 0.03em; }}
  tr:hover td {{ background: var(--accent-soft); }}
  pre {{
    background: var(--code-bg); padding: 14px; border-radius: 10px; overflow-x: auto;
    font-size: 12.5px; border: 1px solid var(--border);
  }}
  .toolbar {{ display: flex; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }}
  .note {{ font-size: 13px; color: var(--muted); }}
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <span class="badge">Osoba B · Moduły 2 i 3</span>
      <span class="badge">Dane syntetyczne (lokalne)</span>
      <h1>Symulator ataku 1-bitowego i obrony szumem decyzyjnym</h1>
      <p class="subtitle">Scenariusz: <strong>{html.escape(run.scenario)}</strong> · Run ID: <code>{html.escape(run.run_id)}</code></p>
    </div>
    <div>
      <button class="btn" onclick="toggleTheme()">Przełącz motyw (jasny/ciemny)</button>
    </div>
  </header>

  <section class="kpi-grid">{kpi_html}</section>

  <section class="card">
    <h2>Wizualizacje wyników (wybierz widok)</h2>
    <div class="tabs">{tab_buttons}</div>
    {tab_panels}
  </section>

  <section class="card">
    <h2>Tabela podsumowująca (agregacja z sum liczników i mianowników)</h2>
    <div class="toolbar">
      <button class="btn" onclick="copyBlock('md-src')">Kopiuj Markdown</button>
      <button class="btn" onclick="copyBlock('tex-src')">Kopiuj LaTeX (booktabs)</button>
    </div>
    <div style="overflow-x:auto;">
      <table>
        <thead><tr>{th_html}</tr></thead>
        <tbody>{tr_html}</tbody>
      </table>
    </div>
    <p class="note">
      Definicje (ISO/IEC 19795-1): FRR = false_reject_count / genuine_count, FMR = false_match_count / impostor_count,
      agregowane jako iloraz sum liczników i mianowników. Wszystkie wyniki dotyczą wyłącznie lokalnych danych syntetycznych
      i nie pozwalają wnioskować o bezpieczeństwie rzeczywistego systemu biometrycznego.
    </p>
  </section>

  <section class="card">
    <h2>Eksport i odtwarzalność (config.json)</h2>
    <details>
      <summary style="cursor:pointer;font-weight:600;margin-bottom:10px;">Pokaż tabelę Markdown</summary>
      <pre id="md-src">{html.escape(markdown_table)}</pre>
    </details>
    <details style="margin-top:10px;">
      <summary style="cursor:pointer;font-weight:600;margin-bottom:10px;">Pokaż tabelę LaTeX</summary>
      <pre id="tex-src">{html.escape(latex_table)}</pre>
    </details>
    <details style="margin-top:10px;">
      <summary style="cursor:pointer;font-weight:600;margin-bottom:10px;">Pokaż pełny config.json</summary>
      <pre>{html.escape(config_json_str)}</pre>
    </details>
  </section>
</div>
<script>
function showTab(key, btn) {{
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  const el = document.getElementById('tab-' + key);
  if (el) el.classList.add('active');
  if (btn) btn.classList.add('active');
}}
function toggleTheme() {{
  const htmlEl = document.documentElement;
  htmlEl.setAttribute('data-theme', htmlEl.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
}}
function copyBlock(id) {{
  const text = document.getElementById(id).innerText;
  navigator.clipboard.writeText(text);
}}
</script>
</body>
</html>
"""
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document, encoding="utf-8")
    return document
