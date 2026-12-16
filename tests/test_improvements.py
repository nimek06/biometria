"""Testy PCA i LSQ oraz ich eksperymentów i wykresów."""

import numpy as np
import pytest
from matplotlib.figure import Figure

from biometric_sim.attacks import (
    algorithm2,
    algorithm2_lstsq,
    collect_boundary_points,
    fit_pca_basis,
    fit_sphere_center,
)
from biometric_sim.config import ExperimentConfig
from biometric_sim.experiments import (
    ImprovementPopulation,
    load_experiment_run,
    reproduce_experiment,
    run_lsq_noise_experiment,
    run_query_efficiency_experiment,
    save_experiment_run,
)
from biometric_sim.oracle import BiometricOracle
from biometric_sim.visualization import (
    plot_attack_comparison_2d,
    plot_lsq_noise_race,
    plot_query_efficiency,
)


def _sphere_points(center, radius, count, rng):
    directions = rng.normal(size=(count, center.size))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return center + radius * directions


def _setup(dimension, *, noise_sigma=0.0, seed=0):
    config = ExperimentConfig(dimension=dimension, threshold=0.5, noise_sigma=noise_sigma)
    template = np.random.default_rng(seed).normal(size=dimension)
    breaking_set = (template + 0.01)[None, :]
    oracle = BiometricOracle(template, config, rng=np.random.default_rng(seed + 1))
    return config, template, breaking_set, oracle


@pytest.mark.parametrize("dimension", [2, 5, 40])
def test_fit_sphere_center_recovers_center_from_exact_points(dimension):
    rng = np.random.default_rng(1)
    center = rng.normal(size=dimension)
    points = _sphere_points(center, 0.7, dimension + 1, rng)
    np.testing.assert_allclose(fit_sphere_center(points), center, atol=1e-9)


def test_fit_sphere_center_overdetermined_matches_exact_center():
    rng = np.random.default_rng(2)
    center = np.array([1.0, -2.0, 0.5])
    points = _sphere_points(center, 1.3, 50, rng)
    np.testing.assert_allclose(fit_sphere_center(points), center, atol=1e-9)


def test_fit_sphere_center_underdetermined_returns_minimum_norm_solution():
    # Dwa punkty na okręgu o środku w zerze: najmniejsza norma daje dokładnie zero.
    points = np.array([[1.0, 0.0], [-1.0, 0.0]])
    np.testing.assert_allclose(fit_sphere_center(points), np.zeros(2), atol=1e-12)


def test_fit_sphere_center_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_sphere_center(np.zeros((1, 3)))
    with pytest.raises(TypeError):
        fit_sphere_center([[0.0, 1.0], [1.0, 0.0]])


def test_fit_pca_basis_returns_orthonormal_rows_and_is_deterministic():
    background = np.random.default_rng(3).normal(size=(200, 30)) * np.linspace(3.0, 0.1, 30)
    basis = fit_pca_basis(background, 8)
    assert basis.shape == (8, 30)
    np.testing.assert_allclose(basis @ basis.T, np.eye(8), atol=1e-12)
    np.testing.assert_array_equal(basis, fit_pca_basis(background, 8))


def test_fit_pca_basis_finds_dominant_axes():
    rng = np.random.default_rng(4)
    background = np.zeros((300, 10))
    background[:, :2] = rng.normal(size=(300, 2)) * [5.0, 3.0]
    background += rng.normal(scale=1e-3, size=background.shape)
    basis = fit_pca_basis(background, 2)
    projector = basis.T @ basis
    np.testing.assert_allclose(projector[:2, :2], np.eye(2), atol=1e-4)


@pytest.mark.parametrize("n_components", [0, 11])
def test_fit_pca_basis_rejects_invalid_component_count(n_components):
    background = np.random.default_rng(5).normal(size=(20, 10))
    with pytest.raises(ValueError):
        fit_pca_basis(background, n_components)


def test_collect_boundary_points_lie_on_sphere_and_count_queries():
    config, template, breaking_set, oracle = _setup(6)
    directions = np.random.default_rng(6).normal(size=(4, 6))
    points = collect_boundary_points(oracle, config, breaking_set[0], directions)
    distances = np.linalg.norm(points - template, axis=1)
    np.testing.assert_allclose(distances, config.threshold, atol=2.0 * config.threshold / 2**20)
    assert oracle.query_count == 4 * config.bisection_steps


@pytest.mark.parametrize("dimension", [2, 16, 64])
def test_lstsq_with_d_plus_one_points_reconstructs_template(dimension):
    config, template, breaking_set, oracle = _setup(dimension)
    estimate = algorithm2_lstsq(oracle, config, breaking_set, rng=np.random.default_rng(7))
    assert np.linalg.norm(estimate - template) < 1e-3
    assert oracle.query_count == 1 + (dimension + 1) * config.bisection_steps


def test_lstsq_matches_algorithm2_without_noise():
    config, template, breaking_set, oracle = _setup(16)
    exact = algorithm2(oracle, config, breaking_set, rng=np.random.default_rng(8))
    _, _, _, oracle_lsq = _setup(16)
    approx = algorithm2_lstsq(oracle_lsq, config, breaking_set, rng=np.random.default_rng(8))
    np.testing.assert_allclose(approx, exact, atol=1e-4)


def test_lstsq_small_budget_uses_fewer_queries_and_stays_near_start():
    config, template, breaking_set, oracle = _setup(32)
    estimate = algorithm2_lstsq(
        oracle, config, breaking_set, rng=np.random.default_rng(9), n_points=10
    )
    assert oracle.query_count == 1 + 10 * config.bisection_steps
    start_error = np.linalg.norm(breaking_set[0] - template)
    assert np.linalg.norm(estimate - template) <= start_error + 1e-6


def test_pca_attack_is_exact_when_template_offset_lies_in_subspace():
    dimension, m = 40, 5
    rng = np.random.default_rng(10)
    basis = np.linalg.qr(rng.normal(size=(dimension, m)))[0].T
    config = ExperimentConfig(dimension=dimension, threshold=0.5)
    template = rng.normal(size=dimension)
    start = template + basis.T @ np.full(m, 0.05)
    oracle = BiometricOracle(template, config, rng=np.random.default_rng(11))
    estimate = algorithm2_lstsq(
        oracle, config, start[None, :], rng=np.random.default_rng(12), basis=basis
    )
    assert np.linalg.norm(estimate - template) < 1e-4
    assert oracle.query_count == 1 + (m + 1) * config.bisection_steps


def test_more_boundary_points_reduce_error_under_noise():
    dimension, trials = 12, 5
    errors = {}
    for n_points in (dimension + 1, 8 * (dimension + 1)):
        trial_errors = []
        for seed in range(trials):
            config, template, breaking_set, oracle = _setup(dimension, noise_sigma=0.02, seed=seed)
            estimate = algorithm2_lstsq(
                oracle, config, breaking_set, rng=np.random.default_rng(100 + seed), n_points=n_points
            )
            trial_errors.append(np.linalg.norm(estimate - template))
        errors[n_points] = np.median(trial_errors)
    assert errors[8 * (dimension + 1)] < errors[dimension + 1]


def test_lstsq_rejects_single_boundary_point():
    config, _, breaking_set, oracle = _setup(4)
    with pytest.raises(ValueError):
        algorithm2_lstsq(oracle, config, breaking_set, rng=np.random.default_rng(0), n_points=1)


def test_lstsq_rejects_basis_with_wrong_dimension():
    config, _, breaking_set, oracle = _setup(4)
    with pytest.raises(ValueError):
        algorithm2_lstsq(
            oracle, config, breaking_set, rng=np.random.default_rng(0), basis=np.eye(3)
        )


def test_lstsq_raises_without_accepted_start_point():
    config, template, _, oracle = _setup(4)
    far = (template + 10.0)[None, :]
    with pytest.raises(ValueError, match="No accepted point"):
        algorithm2_lstsq(oracle, config, far, rng=np.random.default_rng(0))


SMALL_POPULATION = ImprovementPopulation(
    background_size=120, genuine_size=20, effective_dim=6, calibration_impostor_size=300
)
SMALL_CONFIG = ExperimentConfig(dimension=16, bisection_steps=12)


def test_query_efficiency_experiment_rows_and_reproduction(tmp_path):
    run = run_query_efficiency_experiment(
        base_config=SMALL_CONFIG,
        population=SMALL_POPULATION,
        trial_count=2,
        lstsq_points=(4, 8),
        pca_components=(4,),
        algorithm1_budgets=(50, 100),
        run_id="efficiency",
    )
    methods = {row["method"] for row in run.rows}
    assert {"algorithm1_q50", "algorithm1_q100", "algorithm2", "lstsq_n4", "lstsq_n8", "pca_m4_n5"} <= methods
    assert all(row["reconstruction_error_l2"] is not None for row in run.rows)

    run_dir = save_experiment_run(run, tmp_path)
    assert reproduce_experiment(run_dir).rows == load_experiment_run(run_dir).rows
    assert isinstance(plot_query_efficiency(run.rows, threshold=run.config.threshold), Figure)


def test_lsq_noise_experiment_rows_and_reproduction(tmp_path):
    run = run_lsq_noise_experiment(
        base_config=SMALL_CONFIG,
        population=SMALL_POPULATION,
        trial_count=1,
        noise_ratios=(0.0, 0.1),
        pca_components=4,
        run_id="race",
    )
    assert run.noise_sigmas == [0.0, pytest.approx(0.1 * run.config.threshold)]
    assert {row["method"] for row in run.rows} == {
        "lstsq_n17", "lstsq_n34", "lstsq_n51", "pca_m4_n5", "pca_m4_n15", "pca_m4_n40"
    }
    assert len(run.rows) == 2 * 6

    run_dir = save_experiment_run(run, tmp_path)
    assert reproduce_experiment(run_dir).rows == load_experiment_run(run_dir).rows
    assert isinstance(plot_lsq_noise_race(run.rows, threshold=run.config.threshold), Figure)


def test_plot_attack_comparison_2d_returns_figure():
    center = np.zeros(2)
    boundary = np.array([[0.5, 0.0], [0.0, 0.5], [-0.5, 0.0]])
    figure = plot_attack_comparison_2d(
        center,
        0.5,
        np.array([0.1, 0.1]),
        boundary,
        np.zeros(2),
        boundary * 1.1,
        np.array([0.05, 0.0]),
        noise_sigma=0.05,
    )
    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2
