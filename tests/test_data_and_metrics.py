from pathlib import Path

import numpy as np
import pytest

from biometric_sim.data import (
    create_synthetic_dataset,
    generate_population,
    load_dataset,
    save_dataset,
)
from biometric_sim.experiments import run_noise_defense_experiment
from biometric_sim.metrics import (
    attack_succeeded,
    calibrate_threshold_for_fmr,
    evaluate_biometric_rates,
    evaluate_biometric_rates_deterministic,
    reconstruction_error,
)
from biometric_sim.oracle import BiometricOracle


def test_population_anisotropy_and_unit_norm() -> None:
    pop = generate_population(
        n_samples=1000,
        dimension=512,
        effective_dims=50,
        dominant_variance_ratio=0.95,
        random_seed=42,
        normalize=True,
    )
    assert pop.shape == (1000, 512)
    norms = np.linalg.norm(pop, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)

    variances = np.var(pop, axis=0)
    top50_ratio = float(np.sum(variances[:50]) / np.sum(variances))
    assert 0.90 <= top50_ratio <= 0.98


def test_dataset_save_and_load_roundtrip(tmp_path: Path) -> None:
    ds = create_synthetic_dataset(n_population=50, n_genuine=10, dimension=16, random_seed=11)
    saved = save_dataset(ds, path=tmp_path / "sample.npz")
    loaded = load_dataset(saved)

    assert np.array_equal(ds.victim, loaded.victim)
    assert np.array_equal(ds.genuine_samples, loaded.genuine_samples)
    assert np.array_equal(ds.impostors, loaded.impostors)
    assert ds.random_seed == loaded.random_seed


def test_metrics_hand_checked_small_examples() -> None:
    f = np.array([0.0, 0.0])
    # Genuine distances: 0.1 (accept), 0.4 (accept), 0.6 (reject), 0.9 (reject) -> FRR = 2/4 = 0.5
    genuine = np.array([[0.1, 0.0], [0.4, 0.0], [0.6, 0.0], [0.9, 0.0]])
    # Impostor distances: 0.3 (match), 0.7 (non-match), 1.2 (non-match), 1.5 (non-match) -> FMR = 1/4 = 0.25
    impostors = np.array([[0.3, 0.0], [0.7, 0.0], [1.2, 0.0], [1.5, 0.0]])

    rates = evaluate_biometric_rates_deterministic(
        template=f, genuine_samples=genuine, impostors=impostors, threshold=0.5
    )
    assert rates.false_rejects == 2
    assert rates.genuine_trials == 4
    assert rates.frr == pytest.approx(0.5)
    assert rates.false_matches == 1
    assert rates.impostor_trials == 4
    assert rates.fmr == pytest.approx(0.25)

    # Oracle evaluation at sigma=0 must match deterministic evaluation exactly
    oracle = BiometricOracle(template=f, threshold=0.5, noise_sigma=0.0)
    oracle_rates = evaluate_biometric_rates(oracle, genuine, impostors, repeats=1)
    assert oracle_rates == rates

    assert reconstruction_error(f, np.array([3.0, 4.0])) == pytest.approx(5.0)
    assert attack_succeeded(f, np.array([0.3, 0.4]), threshold=0.5) is True
    assert attack_succeeded(f, np.array([0.3, 0.41]), threshold=0.5) is False


def test_threshold_calibration_respects_target_fmr() -> None:
    ds = create_synthetic_dataset(n_population=500, n_genuine=50, dimension=32, random_seed=7)
    t_1pct = calibrate_threshold_for_fmr(ds.victim, ds.impostors, target_fmr=0.01)
    rates = evaluate_biometric_rates_deterministic(
        ds.victim, ds.genuine_samples, ds.impostors, threshold=t_1pct
    )
    assert t_1pct > 0.0
    assert rates.fmr <= 0.01 + 1e-12


def test_defense_experiment_reproducible_from_seed(tmp_path: Path) -> None:
    ds = create_synthetic_dataset(n_population=80, n_genuine=20, dimension=16, random_seed=99)
    out1 = run_noise_defense_experiment(
        dataset=ds,
        sigma_ratios=(0.0, 0.1),
        n_attack_trials=2,
        rate_repeats=1,
        bisection_steps=14,
        random_seed=99,
        reports_dir=tmp_path / "run1",
    )
    out2 = run_noise_defense_experiment(
        dataset=ds,
        sigma_ratios=(0.0, 0.1),
        n_attack_trials=2,
        rate_repeats=1,
        bisection_steps=14,
        random_seed=99,
        reports_dir=tmp_path / "run2",
    )
    assert out1["records"] == out2["records"]
    assert (tmp_path / "run1" / "noise_defense_results.csv").exists()
    assert (tmp_path / "run1" / "noise_defense_results.json").exists()
