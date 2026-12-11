import numpy as np
import pytest

from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle


@pytest.mark.parametrize(
    ("coordinates", "expected"),
    [
        # Trzy przypadki geometryczne: wnętrze, brzeg i zewnętrze obszaru akceptacji.
        pytest.param((3.125, 4.125), True, id="inside"),
        pytest.param((3.5, 4.0), True, id="on-threshold"),
        pytest.param((3.375, 4.375), False, id="outside"),
    ],
)
def test_verify_uses_raw_l2_coordinates(
    coordinates: tuple[float, float], expected: bool
) -> None:
    config = ExperimentConfig(dimension=2)
    rng = np.random.default_rng(config.random_seed)
    template = np.array([3.0, 4.0], dtype=np.float64)
    q = np.array(coordinates, dtype=np.float64)
    # Tablice tylko do odczytu pomagają wykryć przypadkową modyfikację wejścia.
    template.setflags(write=False)
    q.setflags(write=False)
    oracle = BiometricOracle(template, config, rng=rng)

    assert oracle.verify(q) is expected


# Licznik obejmuje obie decyzje i nie może być nadpisany przez publiczną właściwość.
def test_query_count_is_read_only_and_counts_accepts_and_rejects() -> None:
    config = ExperimentConfig(dimension=2)
    rng = np.random.default_rng(config.random_seed)
    template = np.zeros(2, dtype=np.float64)
    oracle = BiometricOracle(template, config, rng=rng)

    assert oracle.query_count == 0
    assert oracle.verify(template) is True
    assert oracle.query_count == 1
    assert oracle.verify(np.ones(2, dtype=np.float64)) is False
    assert oracle.query_count == 2
    with pytest.raises(AttributeError):
        oracle.query_count = 0
    assert oracle.query_count == 2


@pytest.mark.parametrize(
    ("vector", "error"),
    [
        # Błędny typ lub dtype daje TypeError; niepoprawny kształt lub wartości dają ValueError.
        pytest.param([0.0, 0.0], TypeError, id="list"),
        pytest.param(np.zeros(2, dtype=np.float32), TypeError, id="float32"),
        pytest.param(np.zeros(3, dtype=np.float64), ValueError, id="wrong-dimension"),
        pytest.param(np.zeros((1, 2), dtype=np.float64), ValueError, id="matrix"),
        pytest.param(np.array([np.nan, 0.0], dtype=np.float64), ValueError, id="nan"),
        pytest.param(np.array([np.inf, 0.0], dtype=np.float64), ValueError, id="inf"),
        pytest.param(
            np.array([-np.inf, 0.0], dtype=np.float64), ValueError, id="negative-inf"
        ),
    ],
)
def test_invalid_vectors_are_rejected_before_counting_or_sampling(
    vector: object, error: type[Exception]
) -> None:
    config = ExperimentConfig(dimension=2, noise_sigma=0.5)
    rng = np.random.default_rng(config.random_seed)
    # Zapamiętujemy stan generatora, by sprawdzić, czy nie nastąpiło losowanie.
    initial_state = rng.bit_generator.state
    template = np.zeros(2, dtype=np.float64)

    # Każdy błędny wektor sprawdzamy zarówno w konstruktorze, jak i w verify().
    with pytest.raises(error, match="template"):
        BiometricOracle(vector, config, rng=rng)
    oracle = BiometricOracle(template, config, rng=rng)
    with pytest.raises(error, match="^q "):
        oracle.verify(vector)

    assert oracle.query_count == 0
    assert rng.bit_generator.state == initial_state

# Sam seed nie zastępuje wymaganego obiektu Generator.
def test_oracle_requires_a_numpy_generator() -> None:
    config = ExperimentConfig(dimension=2)
    template = np.zeros(2, dtype=np.float64)

    with pytest.raises(TypeError, match="rng"):
        BiometricOracle(template, config, rng=config.random_seed)


@pytest.mark.parametrize(
    "distance",
    [
        pytest.param(0.0, id="negative-effective-threshold"),
        pytest.param(0.75, id="noisy-decisions"),
    ],
)
def test_noisy_decisions_follow_the_seeded_stream(distance: float) -> None:
    config = ExperimentConfig(dimension=2, noise_sigma=0.5)
    rng = np.random.default_rng(config.random_seed)
    # Drugi generator z tym samym ziarnem pozwala niezależnie obliczyć oczekiwaną decyzję.
    reference_rng = np.random.default_rng(config.random_seed)
    template = np.zeros(2, dtype=np.float64)
    q = np.array([distance, 0.0], dtype=np.float64)
    oracle = BiometricOracle(template, config, rng=rng)

    decisions: list[bool] = []
    # Porównujemy kolejne decyzje z tym samym deterministycznym strumieniem szumu.
    for _ in range(12):
        epsilon = reference_rng.normal(0.0, config.noise_sigma)
        decision = oracle.verify(q)
        assert decision is bool(distance <= config.threshold + epsilon)
        decisions.append(decision)

    # W wybranych przypadkach i dla tego seeda występują obie decyzje.
    assert set(decisions) == {True, False}
    assert oracle.query_count == len(decisions)
    assert rng.bit_generator.state == reference_rng.bit_generator.state


# Wyłączenie szumu musi pozostawić stan generatora bez zmian.
def test_noiseless_verification_does_not_consume_random_numbers() -> None:
    config = ExperimentConfig(dimension=2)
    rng = np.random.default_rng(config.random_seed)
    # Zapamiętujemy stan generatora, by sprawdzić, czy nie nastąpiło losowanie.
    initial_state = rng.bit_generator.state
    template = np.zeros(2, dtype=np.float64)
    oracle = BiometricOracle(template, config, rng=rng)

    assert oracle.verify(template) is True
    assert oracle.verify(np.ones(2, dtype=np.float64)) is False
    assert rng.bit_generator.state == initial_state


# Sprawdzamy, czy zewnętrzna modyfikacja tablicy nie zmienia szablonu wyroczni.
def test_oracle_keeps_its_own_template_copy() -> None:
    config = ExperimentConfig()
    rng = np.random.default_rng(config.random_seed)
    template = np.zeros(config.dimension, dtype=np.float64)
    original_template = template.copy()
    oracle = BiometricOracle(template, config, rng=rng)

    # Zmieniamy wyłącznie oryginalną tablicę, już po utworzeniu instancji.
    template[0] = 1.0

    assert oracle.verify(original_template) is True
    assert oracle.verify(template) is False
