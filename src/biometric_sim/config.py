"""Configuration models for reproducible simulation runs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters shared by simulation experiments."""

    dimension: int = 512
    threshold: float = 0.5
    noise_sigma: float = 0.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.dimension < 2:
            raise ValueError("dimension must be at least 2")
        if self.threshold <= 0:
            raise ValueError("threshold must be positive")
        if self.noise_sigma < 0:
            raise ValueError("noise_sigma cannot be negative")
