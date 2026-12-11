import numpy as np

from biometric_sim.config import ExperimentConfig
from biometric_sim.oracle import BiometricOracle
from biometric_sim.attacks import algorithm2


config = ExperimentConfig(
    dimension=2,
    threshold=0.5,
    bisection_steps=30,
    noise_sigma=0.0,
)

rng = np.random.default_rng(config.random_seed)

template = np.array([1.0, 2.0])

oracle = BiometricOracle(
    template,
    config,
    rng=rng,
)

breaking_set = np.array([
    [0.0, 0.0],
    [1.1, 2.1],
])

result = algorithm2(
    oracle,
    config,
    breaking_set,
    rng=rng,
)

print("Original:", template)
print("Reconstructed:", result)
print("Error:", np.linalg.norm(result - template))
print("Queries:", oracle.query_count)