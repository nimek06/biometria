from pathlib import Path

import numpy as np
import pytest

from biometric_sim.data import (
    PopulationConfig,
    build_anisotropic_variances,
    compute_empirical_variance_summary,
    generate_calibration_impostors,
    generate_population,
    load_population,
    normalize_vector,
    normalize_vectors,
    save_population,
)


def test_normalize_vector_and_matrix_preserve_inputs() -> None:
    vec = np.array([3.0, 4.0], dtype=np.float64)
    mat = np.array([[3.0, 4.0], [0.0, 5.0]], dtype=np.float64)
    vec.setflags(write=False)
    mat.setflags(write=False)

    unit_vec = normalize_vector(vec)
    unit_mat = normalize_vectors(mat)

    np.testing.assert_allclose(unit_vec, [0.6, 0.8])
    np.testing.assert_allclose(unit_mat, [[0.6, 0.8], [0.0, 1.0]])
    assert unit_vec.dtype == np.float64
    assert unit_mat.dtype == np.float64


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([1.0, 0.0], TypeError),
        (np.array([1.0, 0.0], dtype=np.float32), TypeError),
        (np.zeros(2, dtype=np.float64), ValueError),
        (np.array([np.nan, 1.0], dtype=np.float64), ValueError),
        (np.array([np.inf, 1.0], dtype=np.float64), ValueError),
        (np.ones((1, 2), dtype=np.float64), ValueError),
    ],
)
def test_normalize_vector_rejects_invalid_inputs(value: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        normalize_vector(value)


def test_normalize_vectors_rejects_zero_norm_row_and_handles_empty() -> None:
    empty = np.empty((0, 4), dtype=np.float64)
    assert normalize_vectors(empty).shape == (0, 4)

    with_zero = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="zero-norm"):
        normalize_vectors(with_zero)


def test_anisotropic_population_512d_unit_norms_and_variance_concentration() -> None:
    cfg = PopulationConfig(
        dimension=512,
        background_size=1000,
        genuine_size=150,
        impostor_size=400,
        effective_dim=50,
        explained_variance_ratio=0.95,
        genuine_spread=0.35,
    )
    rng = np.random.default_rng(42)
    pop = generate_population(cfg, rng=rng)

    assert pop.template.shape == (512,)
    assert pop.background.shape == (1000, 512)
    assert pop.genuine.shape == (150, 512)
    assert pop.impostors.shape == (400, 512)

    # All vectors lie on the unit hypersphere S^511.
    np.testing.assert_allclose(np.linalg.norm(pop.template), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(pop.background, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(pop.genuine, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(pop.impostors, axis=1), 1.0, atol=1e-12)

    # Theoretical spectrum holds exact 95% variance in the first 50 dimensions.
    spectrum = build_anisotropic_variances(512, effective_dim=50, explained_variance_ratio=0.95)
    assert float(np.sum(spectrum)) == pytest.approx(1.0, abs=1e-12)
    assert float(np.sum(spectrum[:50])) == pytest.approx(0.95, abs=1e-12)

    # Empirical background preserves ~95% anisotropy after unit-sphere normalization.
    summary = compute_empirical_variance_summary(pop.background, 50)
    assert 0.92 <= summary["coordinate_top_k_ratio"] <= 0.98
    assert 0.92 <= summary["pca_top_k_ratio"] <= 0.98

    # Genuine samples are significantly closer to template than impostors.
    gen_dist = np.linalg.norm(pop.genuine - pop.template, axis=1)
    imp_dist = np.linalg.norm(pop.impostors - pop.template, axis=1)
    assert float(np.median(gen_dist)) < 0.6
    assert float(np.median(imp_dist)) > 1.2
    assert float(np.mean(gen_dist)) < float(np.mean(imp_dist))


def test_population_generation_is_deterministic_and_persists(tmp_path: Path) -> None:
    cfg = PopulationConfig(
        dimension=32,
        background_size=60,
        genuine_size=20,
        impostor_size=40,
        effective_dim=8,
    )
    pop_a = generate_population(cfg, rng=np.random.default_rng(123))
    pop_b = generate_population(cfg, rng=np.random.default_rng(123))
    np.testing.assert_array_equal(pop_a.template, pop_b.template)
    np.testing.assert_array_equal(pop_a.background, pop_b.background)
    np.testing.assert_array_equal(pop_a.genuine, pop_b.genuine)
    np.testing.assert_array_equal(pop_a.impostors, pop_b.impostors)

    saved_dir = save_population(pop_a, tmp_path, name="unit_test_pop")
    reloaded = load_population(saved_dir)
    np.testing.assert_array_equal(pop_a.template, reloaded.template)
    np.testing.assert_array_equal(pop_a.background, reloaded.background)
    np.testing.assert_array_equal(pop_a.genuine, reloaded.genuine)
    np.testing.assert_array_equal(pop_a.impostors, reloaded.impostors)
    assert reloaded.metadata["synthetic"] is True


def test_calibration_impostors_are_unit_normalized() -> None:
    tpl, imp = generate_calibration_impostors(16, 100, rng=np.random.default_rng(7))
    assert tpl.shape == (16,)
    assert imp.shape == (100, 16)
    np.testing.assert_allclose(np.linalg.norm(tpl), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(imp, axis=1), 1.0, atol=1e-12)
