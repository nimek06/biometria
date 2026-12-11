import numpy as np
import pytest

from biometric_sim.attacks import (
    averaging_attack,
    base_geometric_attack,
    fit_pca_subspace,
    lsq_attack,
    pca_attack,
)
from biometric_sim.data import create_synthetic_dataset
from biometric_sim.experiments import make_interior_start_point
from biometric_sim.metrics import attack_succeeded, reconstruction_error
from biometric_sim.oracle import BiometricOracle


def test_oracle_noiseless_behavior_and_query_count() -> None:
    f = np.array([1.0, 0.0, 0.0])
    oracle = BiometricOracle(template=f, threshold=0.5, noise_sigma=0.0)

    assert oracle.query_count == 0
    assert oracle.verify(np.array([1.0, 0.0, 0.0])) is True
    assert oracle.verify(np.array([1.5, 0.0, 0.0])) is True
    assert oracle.verify(np.array([1.6, 0.0, 0.0])) is False
    assert oracle.query_count == 3

    oracle.reset_query_count()
    assert oracle.query_count == 0


def test_oracle_cosine_metric() -> None:
    f = np.array([1.0, 0.0])
    oracle = BiometricOracle(template=f, threshold=0.1, metric="cosine")
    assert oracle.verify(np.array([1.0, 0.0])) is True
    assert oracle.verify(np.array([0.0, 1.0])) is False


def test_oracle_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        BiometricOracle(template=np.array([1.0]), threshold=0.5)
    with pytest.raises(ValueError):
        BiometricOracle(template=np.array([1.0, 0.0]), threshold=0.0)
    with pytest.raises(ValueError):
        BiometricOracle(template=np.array([1.0, 0.0]), threshold=0.5, noise_sigma=-0.1)

    oracle = BiometricOracle(template=np.array([1.0, 0.0]), threshold=0.5)
    with pytest.raises(ValueError):
        oracle.verify(np.array([1.0, 0.0, 0.0]))


def test_base_attack_2d_exact_reconstruction() -> None:
    f = np.array([0.3, -0.4])
    c = np.array([0.1, -0.2])
    oracle = BiometricOracle(template=f, threshold=0.6, noise_sigma=0.0)

    res = base_geometric_attack(
        oracle=oracle, start_point=c, bisection_steps=25, random_seed=42, record_traces=True
    )
    err = reconstruction_error(f, res.estimate)
    assert err < 1e-4
    assert res.query_count == oracle.query_count
    assert res.bisection_traces is not None
    assert len(res.bisection_traces) == 3


def test_base_attack_512d_exact_reconstruction() -> None:
    rng = np.random.default_rng(7)
    f = rng.normal(size=512)
    f /= np.linalg.norm(f)
    threshold = 0.8
    c = make_interior_start_point(f, threshold, offset_fraction=0.4, random_seed=9)

    oracle = BiometricOracle(template=f, threshold=threshold, noise_sigma=0.0)
    res = base_geometric_attack(
        oracle=oracle, start_point=c, bisection_steps=22, initial_step=0.4, random_seed=42
    )
    err = reconstruction_error(f, res.estimate)
    assert err < 1e-3
    assert attack_succeeded(f, res.estimate, threshold)


def test_averaging_lsq_and_pca_attacks() -> None:
    ds = create_synthetic_dataset(
        n_population=200,
        n_genuine=20,
        dimension=32,
        effective_dims=8,
        dominant_variance_ratio=0.95,
        random_seed=42,
    )
    threshold = 0.7
    c = make_interior_start_point(ds.victim, threshold, offset_fraction=0.5, random_seed=5)

    # Averaging baseline
    o_avg = BiometricOracle(ds.victim, threshold=threshold)
    r_avg = averaging_attack(o_avg, c, n_queries=100, step_scale=0.3, random_seed=42)
    assert r_avg.query_count == 100
    assert r_avg.estimate.shape == (32,)

    # Low-budget LSQ
    o_lsq = BiometricOracle(ds.victim, threshold=threshold)
    r_lsq = lsq_attack(o_lsq, c, n_boundary_points=16, bisection_steps=18, random_seed=42)
    assert r_lsq.boundary_points.shape == (16, 32)
    assert reconstruction_error(ds.victim, r_lsq.estimate) < reconstruction_error(ds.victim, c)

    # PCA prior
    _, comps = fit_pca_subspace(ds.impostors, n_components=8)
    o_pca = BiometricOracle(ds.victim, threshold=threshold)
    r_pca = pca_attack(o_pca, c, pca_components=comps, bisection_steps=18, random_seed=42)
    assert r_pca.boundary_points.shape == (9, 32)
    assert reconstruction_error(ds.victim, r_pca.estimate) < reconstruction_error(ds.victim, c)
