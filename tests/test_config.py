import pytest

from biometric_sim.config import ExperimentConfig


def test_default_config_is_512_dimensions() -> None:
    config = ExperimentConfig()

    assert config.dimension == 512
    assert config.noise_sigma == 0.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", 1),
        ("threshold", 0.0),
        ("noise_sigma", -0.1),
    ],
)
def test_config_rejects_invalid_values(field: str, value: float) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(**{field: value})
