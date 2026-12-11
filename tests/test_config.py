import pytest

from biometric_sim.config import ExperimentConfig


def test_default_config_is_512_dimensions() -> None:
    config = ExperimentConfig()

    assert config.dimension == 512
    assert config.noise_sigma == 0.0
    assert config.bisection_steps == 20
    assert config.metric == "euclidean"


def test_config_roundtrip_dict() -> None:
    config = ExperimentConfig(
        dimension=64,
        threshold=0.75,
        noise_sigma=0.05,
        random_seed=123,
        bisection_steps=18,
        metric="cosine",
    )
    restored = ExperimentConfig.from_dict(config.to_dict())
    assert restored == config


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dimension", 1),
        ("threshold", 0.0),
        ("noise_sigma", -0.1),
        ("bisection_steps", 0),
        ("metric", "manhattan"),
    ],
)
def test_config_rejects_invalid_values(field: str, value: object) -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(**{field: value})  # type: ignore[arg-type]
