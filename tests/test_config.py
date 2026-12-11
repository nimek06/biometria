import pytest

from biometric_sim.config import ExperimentConfig


# Sprawdzenie wartości bazowych uzgodnionych w kontrakcie.
def test_default_config_values() -> None:
    config = ExperimentConfig()
    assert config.dimension == 512
    assert config.threshold == 0.5
    assert config.noise_sigma == 0.0
    assert config.random_seed == 42
    assert config.bisection_steps == 20


# Parametry eksperymentów nie są wpisane na stałe; można podać inne poprawne wartości.
def test_config_accepts_custom_values() -> None:
    config = ExperimentConfig(
        dimension=2,
        threshold=0.75,
        noise_sigma=0.125,
        random_seed=0,
        bisection_steps=1,
    )
    assert config.dimension == 2
    assert config.threshold == 0.75
    assert config.noise_sigma == 0.125
    assert config.random_seed == 0
    assert config.bisection_steps == 1


# Dodanie nowego pola nie może zmienić znaczenia wcześniejszych argumentów pozycyjnych.
def test_config_preserves_existing_positional_arguments() -> None:
    config = ExperimentConfig(3, 1, 0, 7)
    assert config.dimension == 3
    assert config.threshold == 1
    assert config.noise_sigma == 0
    assert config.random_seed == 7
    assert config.bisection_steps == 20


# pytest uruchamia osobny przypadek dla każdej pary (pole, wartość).
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", 1),
        ("threshold", 0.0),
        ("threshold", -0.5),
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("threshold", -float("inf")),
        # Python obsługuje duże int, ale ta wartość przekracza zakres skończonego float.
        ("threshold", 10**400),
        ("noise_sigma", -0.1),
        ("noise_sigma", float("nan")),
        ("noise_sigma", float("inf")),
        ("noise_sigma", -float("inf")),
        ("random_seed", -1),
        ("bisection_steps", 0),
    ],
)
def test_config_rejects_invalid_values(field: str, value: int | float) -> None:
    with pytest.raises(ValueError, match=field):
        # Rozpakowanie słownika przekazuje testowane pole jako argument nazwany.
        ExperimentConfig(**{field: value})


# pytest uruchamia osobny przypadek dla każdej pary (pole, wartość).
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", 2.0),
        # Sprawdzamy też bool, bo w Pythonie jest podtypem int.
        ("dimension", True),
        ("threshold", "0.5"),
        ("threshold", True),
        ("noise_sigma", None),
        ("noise_sigma", False),
        ("random_seed", 42.0),
        ("random_seed", True),
        ("bisection_steps", 20.0),
        ("bisection_steps", True),
    ],
)
def test_config_rejects_invalid_types(field: str, value: object) -> None:
    with pytest.raises(TypeError, match=field):
        # Rozpakowanie słownika przekazuje testowane pole jako argument nazwany.
        ExperimentConfig(**{field: value})
