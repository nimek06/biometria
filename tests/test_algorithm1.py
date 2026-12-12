import numpy as np
import pytest

from biometric_sim.attacks import algorithm1, algorithm1_local_search, algorithm2
from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle


def test_algorithm1_averages_exact_accepted_probes_without_mutating_input() -> None:
    config = ExperimentConfig(dimension=2, threshold=1.0, noise_sigma=0.0, random_seed=42)
    template = np.array([0.0, 0.0], dtype=np.float64)
    oracle = BiometricOracle(template, config, rng=np.random.default_rng(42))

    probes = np.array(
        [
            [2.0, 0.0],   # rejected
            [0.6, 0.0],   # accepted
            [-0.2, 0.4],  # accepted
            [0.0, 3.0],   # rejected
        ],
        dtype=np.float64,
    )
    probes.setflags(write=False)

    estimate, accepted = algorithm1(oracle, config, probes, return_accepted=True)
    np.testing.assert_allclose(estimate, [0.2, 0.2])
    assert accepted.shape == (2, 2)
    assert oracle.query_count == 4


def test_algorithm1_respects_max_queries_and_raises_on_no_accept() -> None:
    config = ExperimentConfig(dimension=2, threshold=0.5, noise_sigma=0.0, random_seed=7)
    template = np.zeros(2, dtype=np.float64)

    probes = np.array([[5.0, 0.0], [6.0, 0.0], [0.1, 0.0]], dtype=np.float64)
    oracle_short = BiometricOracle(template, config, rng=np.random.default_rng(7))
    with pytest.raises(ValueError, match="No accepted point"):
        algorithm1(oracle_short, config, probes, max_queries=2)
    assert oracle_short.query_count == 2


def test_algorithm1_local_search_tracks_budget_and_is_outperformed_by_algorithm2() -> None:
    config = ExperimentConfig(dimension=16, threshold=0.6, noise_sigma=0.0, random_seed=42, bisection_steps=20)
    template = np.zeros(16, dtype=np.float64)
    start_probe = np.zeros((1, 16), dtype=np.float64)
    start_probe[0, 0] = 0.45  # inside ball of radius 0.6

    oracle1 = BiometricOracle(template, config, rng=np.random.default_rng(1))
    est1, history = algorithm1_local_search(
        oracle1,
        config,
        start_probe,
        rng=np.random.default_rng(2),
        query_budget=340,
        snapshot_queries=(50, 150, 340),
    )
    assert oracle1.query_count == 340
    assert len(history) == 3
    err1 = float(np.linalg.norm(template - est1))

    oracle2 = BiometricOracle(template, config, rng=np.random.default_rng(3))
    est2 = algorithm2(oracle2, config, start_probe, rng=np.random.default_rng(4))
    err2 = float(np.linalg.norm(template - est2))

    # Algorithm 2 achieves near-exact reconstruction (~1e-6) while naive averaging has much higher error.
    assert err2 < 1e-4
    assert err2 < err1
