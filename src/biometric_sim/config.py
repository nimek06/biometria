"""Configuration models for reproducible simulation runs."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

DistanceMetric = Literal["euclidean", "cosine"]
VALID_METRICS = ("euclidean", "cosine")


@dataclass(frozen=True)
class ExperimentConfig:
    """Parameters shared by simulation experiments."""

    dimension: int = 512
    threshold: float = 0.5
    noise_sigma: float = 0.0
    random_seed: int = 42
    bisection_steps: int = 20
    metric: DistanceMetric = "euclidean"

    def __post_init__(self) -> None:
        if self.dimension < 2:
            raise ValueError("dimension must be at least 2")
        if self.threshold <= 0:
            raise ValueError("threshold must be positive")
        if self.noise_sigma < 0:
            raise ValueError("noise_sigma cannot be negative")
        if self.bisection_steps < 1:
            raise ValueError("bisection_steps must be at least 1")
        if self.metric not in VALID_METRICS:
            raise ValueError(f"metric must be one of {VALID_METRICS}, got {self.metric!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        """Reconstruct configuration from a dictionary."""
        return cls(**data)
