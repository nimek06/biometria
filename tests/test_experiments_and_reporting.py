import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import pytest

from biometric_sim.attacks import algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.experiments import (
    RESULTS_CSV_COLUMNS,
    DefenseExperimentConfig,
    GeometrySearchMiss,
    load_experiment_run,
    reproduce_experiment,
    run_baseline_comparison_experiment,
    run_geometry_2d_experiment,
    run_geometry_3d_experiment,
    run_noise_defense_experiment,
    save_experiment_run,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.reporting import (
    build_html_report,
    export_charts,
    format_summary_table,
)
from biometric_sim.visualization import (
    plot_baseline_comparison_512d,
    plot_distance_distributions,
    plot_noise_defense_tradeoff,
    plot_person_b_dashboard,
    plot_population_anisotropy,
    plot_roc_det_curves,
)


def test_geometry_2d_reports_only_probes_up_to_first_acceptance(monkeypatch) -> None:
    checked = []
    verify = BiometricOracle.verify

    def record_decision(oracle, candidate):
        decision = verify(oracle, candidate)
        checked.append((candidate.copy(), decision))
        return decision

    monkeypatch.setattr(BiometricOracle, "verify", record_decision)
    radius = 0.5
    steps = 25
    result = run_geometry_2d_experiment(radius, 0.05, bisection_steps=steps, seed=42)

    search_tries = len(result.points)
    probes, decisions = zip(*checked[:search_tries])
    np.testing.assert_array_equal(result.points, probes)
    np.testing.assert_array_equal(result.decisions, decisions)
    assert not result.decisions[:-1].any()
    assert result.decisions[-1]
    assert len(checked) == result.query_count == search_tries + 3 * steps

    # Odtwórz kolejne przedziały z faktycznych odpowiedzi wyroczni z szumem.
    assert len(result.bisection_paths) == 3
    for index, path in enumerate(result.bisection_paths):
        offset = search_tries + index * steps
        midpoints, decisions = zip(*checked[offset : offset + steps])
        np.testing.assert_array_equal(path.midpoints, midpoints)
        np.testing.assert_array_equal(path.decisions, decisions)
        assert path.decisions.dtype == np.bool_
        np.testing.assert_array_equal(path.start, result.points[-1])
        np.testing.assert_allclose(np.linalg.norm(path.outside - path.start), 2 * radius)

        inside, outside = path.start, path.outside
        for midpoint, accepted in zip(midpoints, decisions):
            np.testing.assert_array_equal(midpoint, (inside + outside) / 2)
            if accepted:
                inside = midpoint
            else:
                outside = midpoint
        np.testing.assert_array_equal(result.boundary_points[index], (inside + outside) / 2)


def test_recording_bisection_paths_preserves_results_and_random_streams() -> None:
    config = ExperimentConfig(dimension=2, threshold=1.0, noise_sigma=0.05, bisection_steps=8)
    probes = np.array([[2.0, 0.0], [0.2, 0.1]])

    def run(trace):
        oracle_rng = np.random.default_rng(42)
        attack_rng = np.random.default_rng(17)
        oracle = BiometricOracle(np.zeros(2), config, rng=oracle_rng)
        estimate, boundary = algorithm2(
            oracle, config, probes, rng=attack_rng, return_boundary=True, trace=trace
        )
        return estimate, boundary, oracle.query_count, (oracle_rng.random(), attack_rng.random())

    trace = []
    expected_center, expected_boundary, expected_count, expected_next = run(None)
    center, boundary, query_count, next_values = run(trace)
    assert len(trace) == 3
    np.testing.assert_array_equal(center, expected_center)
    np.testing.assert_array_equal(boundary, expected_boundary)
    assert query_count == expected_count
    assert next_values == expected_next


def test_geometry_3d_reconstructs_sphere_from_four_boundary_points() -> None:
    radius = 1.0
    result = run_geometry_3d_experiment(radius, 0.0, seed=42)

    assert result.center.shape == result.estimate.shape == (3,)
    assert result.boundary_points.shape == (4, 3)
    distances = np.linalg.norm(result.points - result.center, axis=1)
    np.testing.assert_array_equal(result.decisions, distances <= radius)
    assert result.decisions[-1] and not result.decisions[:-1].any()
    assert result.query_count == len(result.points) + 4 * 25
    boundary_radii = np.linalg.norm(result.boundary_points - result.center, axis=1)
    np.testing.assert_allclose(boundary_radii, radius, atol=1e-7)
    assert result.error < 1e-5


def test_geometry_3d_miss_preserves_center_and_rejected_probes() -> None:
    result = run_geometry_3d_experiment(1.0, 0.0, seed=42)
    with pytest.raises(GeometrySearchMiss) as miss:
        run_geometry_3d_experiment(1.0, 0.0, seed=42, max_tries=3)

    np.testing.assert_array_equal(miss.value.center, result.center)
    np.testing.assert_array_equal(miss.value.points, result.points[:3])


def _small_defense_spec() -> DefenseExperimentConfig:
    return DefenseExperimentConfig(
        base_config=ExperimentConfig(
            dimension=12,
            threshold=0.5,
            noise_sigma=0.0,
            random_seed=42,
            bisection_steps=16,
        ),
        trial_count=2,
        background_size=60,
        genuine_size=30,
        impostor_size=60,
        effective_dim=4,
        genuine_spread=0.30,
        target_fmr=0.05,
        calibration_impostor_size=200,
        methods=("verification", "algorithm1", "algorithm2"),
        algorithm1_budget=200,
        sigma_max_ratio=0.2,
        sigma_grid_points=4,
    )


def test_integration_run_save_reload_reproduce_and_render(tmp_path: Path) -> None:
    spec = _small_defense_spec()
    run = run_noise_defense_experiment(
        spec,
        run_id="integration_test_run",
        save_dataset_dir=tmp_path / "generated",
    )

    # 2 trials * 4 noise levels * 3 methods = 24 rows
    assert len(run.rows) == 24
    assert (tmp_path / "generated" / "pop_12d_seed42" / "population.npz").exists()

    # Verify clean sigma=0 algorithm2 achieves near-zero error and 100% pass rate.
    clean_alg2 = [
        r for r in run.rows if r["method"] == "algorithm2" and r["noise_index"] == 0
    ]
    assert len(clean_alg2) == 2
    for row in clean_alg2:
        assert row["reconstruction_error_l2"] < 1e-3
        assert row["within_threshold"] is True

    # Verify save adheres strictly to INTERFACES.md CSV/JSON schema.
    run_dir = save_experiment_run(run, reports_root=tmp_path / "reports")
    config_file = run_dir / "config.json"
    csv_file = run_dir / "results.csv"
    assert config_file.exists() and csv_file.exists()

    payload = json.loads(config_file.read_text(encoding="utf-8"))
    for required_key in ("scenario", "config", "noise_sigmas", "trial_count", "scenario_params", "versions"):
        assert required_key in payload

    with csv_file.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        assert tuple(header) == RESULTS_CSV_COLUMNS
        raw_rows = list(reader)
        assert len(raw_rows) == 24
        # Verification row has empty within_threshold; attack row has "1" or "0".
        wt_idx = RESULTS_CSV_COLUMNS.index("within_threshold")
        method_idx = RESULTS_CSV_COLUMNS.index("method")
        for raw in raw_rows:
            if raw[method_idx] == "verification":
                assert raw[wt_idx] == ""
            else:
                assert raw[wt_idx] in ("0", "1")

    # Reload and verify exact bit-for-bit reproducibility from config.json alone!
    loaded = load_experiment_run(run_dir)
    assert loaded.rows == run.rows

    reproduced = reproduce_experiment(run_dir)
    assert reproduced.rows == loaded.rows

    # Test all summary display formats.
    for fmt in ("terminal", "markdown", "latex", "json", "csv"):
        rendered = format_summary_table(run, fmt=fmt)
        assert isinstance(rendered, str) and len(rendered) > 50

    # Test all matplotlib visualization modes render cleanly without error.
    t_val = run.config.threshold
    figs = [
        plot_population_anisotropy(run.diagnostics["first_population"]),
        plot_distance_distributions(
            run.diagnostics["genuine_distances"],
            run.diagnostics["impostor_distances"],
            threshold=t_val,
            noise_sigma=run.noise_sigmas[-1],
        ),
        plot_roc_det_curves(
            run.diagnostics["genuine_distances"],
            run.diagnostics["impostor_distances"],
            threshold=t_val,
            noise_sigmas=[run.noise_sigmas[-1]],
        ),
        plot_noise_defense_tradeoff(run.rows, threshold=t_val, theoretical_curves=run.diagnostics["theoretical_curves"], mode="dual_axis"),
        plot_noise_defense_tradeoff(run.rows, threshold=t_val, theoretical_curves=run.diagnostics["theoretical_curves"], mode="panels"),
        plot_noise_defense_tradeoff(run.rows, threshold=t_val, theoretical_curves=run.diagnostics["theoretical_curves"], mode="pareto"),
        plot_person_b_dashboard(run),
    ]
    for fig in figs:
        assert isinstance(fig, Figure)
        FigureCanvasAgg(fig).draw()

    # Test multi-format chart export & standalone interactive HTML report.
    saved_charts = export_charts(run, run_dir / "charts", formats=("png", "svg"))
    assert len(saved_charts) >= 6
    assert all(p.exists() and p.stat().st_size > 0 for p in saved_charts)

    html_path = run_dir / "report.html"
    html_text = build_html_report(run, output_path=html_path)
    assert html_path.exists()
    assert "data:image/png;base64," in html_text
    assert "ISO/IEC 19795-1" in html_text


def test_baseline_comparison_experiment_and_reproduction(tmp_path: Path) -> None:
    cfg = ExperimentConfig(dimension=12, threshold=0.5, noise_sigma=0.0, random_seed=11, bisection_steps=16)
    run = run_baseline_comparison_experiment(
        base_config=cfg,
        trial_count=2,
        query_budgets=(30, 80, 160),
        background_size=50,
        genuine_size=20,
        impostor_size=50,
        effective_dim=4,
        target_fmr=0.05,
        calibration_impostor_size=150,
        run_id="baseline_test",
    )
    run_dir = save_experiment_run(run, reports_root=tmp_path)
    reproduced = reproduce_experiment(run_dir)
    assert reproduced.rows == run.rows

    fig = plot_baseline_comparison_512d(run.rows, threshold=run.config.threshold)
    assert isinstance(fig, Figure)
    FigureCanvasAgg(fig).draw()
