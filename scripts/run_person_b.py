"""CLI runner and multi-format viewer for Person B (Modules 2 and 3).

Examples:
    # Fast 128D preview with terminal table + HTML report + PNG charts
    python scripts/run_person_b.py --preset quick --display terminal png html

    # Full 512D suite (defense sweep + baseline Alg.1 vs Alg.2 + FMR 1% & 0.1%)
    python scripts/run_person_b.py --preset full --display all --save-dataset

    # Re-render any saved run from reports/<run_id> in Markdown / LaTeX / HTML
    python scripts/run_person_b.py --inspect reports/<run_id> --display terminal markdown latex html

    # Verify exact bit-for-bit reproducibility from config.json
    python scripts/run_person_b.py --verify-repro reports/<run_id>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from biometric_sim.config import ExperimentConfig
from biometric_sim.experiments import (
    DefenseExperimentConfig,
    ExperimentRun,
    load_experiment_run,
    reproduce_experiment,
    run_baseline_comparison_experiment,
    run_noise_defense_experiment,
    save_experiment_run,
)
from biometric_sim.reporting import (
    build_html_report,
    export_charts,
    format_summary_table,
)
from biometric_sim.visualization import plot_baseline_comparison_512d

PRESETS: dict[str, dict[str, object]] = {
    "quick": {
        "dimension": 64,
        "effective_dim": 12,
        "trial_count": 2,
        "background_size": 300,
        "genuine_size": 100,
        "impostor_size": 300,
        "calibration_impostor_size": 1000,
        "sigma_grid_points": 7,
        "bisection_steps": 18,
        "algorithm1_budget": 1000,
        "query_budgets": (50, 200, 500, 1200),
    },
    "standard": {
        "dimension": 512,
        "effective_dim": 50,
        "trial_count": 3,
        "background_size": 1000,
        "genuine_size": 200,
        "impostor_size": 1000,
        "calibration_impostor_size": 2000,
        "sigma_grid_points": 9,
        "bisection_steps": 20,
        "algorithm1_budget": 2000,
        "query_budgets": (50, 200, 500, 1000, 2500, 5000, 10260),
    },
    "full": {
        "dimension": 512,
        "effective_dim": 50,
        "trial_count": 5,
        "background_size": 1000,
        "genuine_size": 250,
        "impostor_size": 1000,
        "calibration_impostor_size": 5000,
        "sigma_grid_points": 11,
        "bisection_steps": 20,
        "algorithm1_budget": 4000,
        "query_budgets": (50, 200, 500, 1000, 2500, 5000, 10260),
    },
}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Symulator ataku 1-bitowego i obrony szumem — narzędzie Osoby B (Moduły 2 i 3)."
    )
    parser.add_argument(
        "--preset",
        choices=("quick", "standard", "full"),
        default="standard",
        help="Zestaw parametrów: quick (64D, kilka sekund), standard (512D), full (512D + porównania).",
    )
    parser.add_argument("--dimension", type=int, default=None, help="Wymiar przestrzeni cech (domyślnie z presetu).")
    parser.add_argument("--effective-dim", type=int, default=None, help="Liczba wiodących wymiarów skupiających wariancję.")
    parser.add_argument("--trials", type=int, default=None, help="Liczba niezależnych powtórzeń eksperymentu.")
    parser.add_argument("--seed", type=int, default=42, help="Ziarno generatora losowego (domyślnie 42).")
    parser.add_argument("--bisection-steps", type=int, default=None, help="Liczba kroków bisekcji (domyślnie 20).")
    parser.add_argument(
        "--target-fmr",
        type=str,
        default="0.01",
        help="Docelowy FMR do kalibracji progu (np. 0.01, 0.001) albo 'none' dla ręcznego --threshold.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Bazowy próg T (gdy --target-fmr none).")
    parser.add_argument("--genuine-spread", type=float, default=1.25, help="Rozrzut próbek autentycznych wokół szablonu f.")
    parser.add_argument("--sigma-max-ratio", type=float, default=0.2, help="Maksymalny szum jako ułamek T (domyślnie 0.2).")
    parser.add_argument("--sigma-points", type=int, default=None, help="Liczba punktów w siatce szumu σ.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["verification", "algorithm1", "algorithm2"],
        choices=("verification", "algorithm1", "algorithm1_probe", "algorithm2"),
        help="Metody do uruchomienia w eksperymencie obrony szumem.",
    )
    parser.add_argument(
        "--with-baseline-sweep",
        action="store_true",
        help="Dodatkowo uruchom eksperyment porównawczy Alg. 1 (rosnący budżet zapytań) vs Alg. 2.",
    )
    parser.add_argument(
        "--display",
        nargs="+",
        default=["terminal", "png", "html"],
        choices=("terminal", "markdown", "latex", "json", "csv", "png", "svg", "pdf", "html", "all"),
        help="Formaty wyświetlania i eksportu wyników.",
    )
    parser.add_argument(
        "--chart-modes",
        nargs="+",
        default=["dual_axis", "panels", "pareto"],
        choices=("dual_axis", "panels", "pareto"),
        help="Warianty wykresu obrony szumem.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Własny identyfikator uruchomienia w reports/<run_id>.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"), help="Katalog docelowy raportów.")
    parser.add_argument(
        "--save-dataset",
        action="store_true",
        help="Zapisz wygenerowaną populację syntetyczną do data/generated/.",
    )
    parser.add_argument(
        "--inspect",
        type=Path,
        default=None,
        help="Wczytaj istniejący katalog reports/<run_id> i wyświetl wyniki bez ponownej symulacji.",
    )
    parser.add_argument(
        "--verify-repro",
        type=Path,
        default=None,
        help="Odtwórz eksperyment z reports/<run_id>/config.json i zweryfikuj identyczność wyników.",
    )
    return parser.parse_args(argv)


def _expand_display_modes(requested: list[str]) -> set[str]:
    modes = set(requested)
    if "all" in modes:
        return {"terminal", "markdown", "latex", "json", "csv", "png", "svg", "html"}
    return modes


def _render_outputs(
    run: ExperimentRun,
    run_dir: Path,
    *,
    display_modes: set[str],
    chart_modes: list[str],
    extra_figures: dict | None = None,
) -> None:
    if "terminal" in display_modes:
        print("\n" + format_summary_table(run, fmt="terminal") + "\n")

    for text_fmt, filename in (
        ("markdown", "summary.md"),
        ("latex", "summary_table.tex"),
        ("json", "summary.json"),
        ("csv", "summary.csv"),
    ):
        if text_fmt in display_modes:
            rendered = format_summary_table(run, fmt=text_fmt)
            out_file = run_dir / filename
            out_file.write_text(rendered, encoding="utf-8")
            print(f"[{text_fmt.upper()}] Zapisano: {out_file}")
            if text_fmt in ("markdown", "latex"):
                print(rendered + "\n")

    chart_formats = [ext for ext in ("png", "svg", "pdf") if ext in display_modes]
    if chart_formats:
        saved_charts = export_charts(
            run,
            run_dir / "charts",
            formats=chart_formats,
            chart_modes=chart_modes,
        )
        print(f"[WYKRESY] Wygenerowano {len(saved_charts)} plików w {run_dir / 'charts'}")
        for path in saved_charts:
            print(f"  - {path}")

    if "html" in display_modes:
        html_path = run_dir / "report.html"
        build_html_report(run, output_path=html_path, extra_figures=extra_figures)
        print(f"[HTML] Wygenerowano interaktywny raport: {html_path}")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    display_modes = _expand_display_modes(args.display)

    if args.verify_repro is not None:
        print(f"Weryfikacja odtwarzalności: {args.verify_repro}")
        saved = load_experiment_run(args.verify_repro)
        reproduced = reproduce_experiment(args.verify_repro)
        if saved.rows != reproduced.rows:
            print("BŁĄD: Odtworzone wiersze różnią się od zapisanych!", file=sys.stderr)
            return 1
        print(
            f"OK: Odtworzono identycznie {len(reproduced.rows)} wierszy "
            f"(scenario={reproduced.scenario}, seed={reproduced.config.random_seed}, T={reproduced.config.threshold:.6f})."
        )
        return 0

    if args.inspect is not None:
        loaded = load_experiment_run(args.inspect)
        _render_outputs(loaded, args.inspect, display_modes=display_modes, chart_modes=args.chart_modes)
        return 0

    preset = PRESETS[args.preset]
    dimension = int(args.dimension if args.dimension is not None else preset["dimension"])
    effective_dim = args.effective_dim if args.effective_dim is not None else int(preset["effective_dim"])
    if effective_dim >= dimension:
        effective_dim = max(1, dimension // 2)
    trial_count = int(args.trials if args.trials is not None else preset["trial_count"])
    bisection_steps = int(args.bisection_steps if args.bisection_steps is not None else preset["bisection_steps"])
    sigma_points = int(args.sigma_points if args.sigma_points is not None else preset["sigma_grid_points"])

    target_fmr: float | None
    if args.target_fmr.strip().lower() in ("none", "off", "manual"):
        target_fmr = None
    else:
        target_fmr = float(args.target_fmr)

    base_config = ExperimentConfig(
        dimension=dimension,
        threshold=args.threshold,
        noise_sigma=0.0,
        random_seed=args.seed,
        bisection_steps=bisection_steps,
    )

    spec = DefenseExperimentConfig(
        base_config=base_config,
        trial_count=trial_count,
        background_size=int(preset["background_size"]),
        genuine_size=int(preset["genuine_size"]),
        impostor_size=int(preset["impostor_size"]),
        effective_dim=effective_dim,
        genuine_spread=args.genuine_spread,
        target_fmr=target_fmr,
        calibration_impostor_size=int(preset["calibration_impostor_size"]),
        methods=tuple(args.methods),
        algorithm1_budget=int(preset["algorithm1_budget"]),
        sigma_max_ratio=args.sigma_max_ratio,
        sigma_grid_points=sigma_points,
    )

    print(
        f"Start eksperymentu Osoby B | preset={args.preset} | d={dimension} | "
        f"trials={trial_count} | target_fmr={target_fmr} | seed={args.seed}"
    )
    t0 = time.perf_counter()

    def _progress(done: int, total: int, label: str) -> None:
        pct = 100.0 * done / max(total, 1)
        print(f"  [{done:>3}/{total}] ({pct:5.1f}%) {label}", flush=True)

    run = run_noise_defense_experiment(
        spec,
        run_id=args.run_id,
        save_dataset_dir=Path("data") / "generated" if args.save_dataset else None,
        progress_callback=_progress,
    )
    run_dir = save_experiment_run(run, reports_root=args.reports_dir)
    elapsed = time.perf_counter() - t0
    print(f"Zapisano wyniki w {run_dir} (czas: {elapsed:.2f}s)")

    extra_figures = {}
    if args.with_baseline_sweep or args.preset == "full":
        print("\nUruchamiam eksperyment porównawczy Alg. 1 (rosnący budżet) vs Alg. 2...")
        baseline_run = run_baseline_comparison_experiment(
            base_config=base_config,
            trial_count=trial_count,
            query_budgets=tuple(preset["query_budgets"]),
            background_size=int(preset["background_size"]),
            genuine_size=int(preset["genuine_size"]),
            impostor_size=int(preset["impostor_size"]),
            effective_dim=effective_dim,
            genuine_spread=args.genuine_spread,
            target_fmr=target_fmr,
            calibration_impostor_size=int(preset["calibration_impostor_size"]),
            run_id=f"{run.run_id}_baseline",
        )
        baseline_dir = save_experiment_run(baseline_run, reports_root=args.reports_dir)
        print(f"Zapisano porównanie bazowe w {baseline_dir}")
        _render_outputs(
            baseline_run,
            baseline_dir,
            display_modes=display_modes,
            chart_modes=args.chart_modes,
        )
        extra_figures["baseline_comparison_512d"] = plot_baseline_comparison_512d(
            baseline_run.rows, threshold=baseline_run.config.threshold
        )

    _render_outputs(
        run,
        run_dir,
        display_modes=display_modes,
        chart_modes=args.chart_modes,
        extra_figures=extra_figures,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
