from math import sqrt

import numpy as np
import pytest

from biometric_sim.config import ExperimentConfig
from biometric_sim.geometry import bisect_sphere_segment


# Cztery kombinacje: dwa wymiary oraz obie kolejności końców odcinka.
@pytest.mark.parametrize("dimension", [2, 512])
@pytest.mark.parametrize("reverse", [False, True])
def test_sphere_intersection_uses_config(dimension: int, reverse: bool) -> None:
    config = ExperimentConfig(dimension=dimension, threshold=0.5, bisection_steps=10)
    center = np.full(dimension, 0.25, dtype=np.float64)
    start = center.copy()
    end = center.copy()
    start[-1] += 0.25
    end[-1] += 1.0
    # Tablice tylko do odczytu pomagają wykryć przypadkową modyfikację danych.
    center.setflags(write=False)
    start.setflags(write=False)
    end.setflags(write=False)

    # Wzdłuż ostatniej osi promień rośnie z 1/4 do 1 i osiąga 1/2 dla t=1/3.
    expected = 1.0 / 3.0
    # Po odwróceniu odcinka ten sam punkt ma parametr 1-t.
    if reverse:
        start, end = end, start
        expected = 1.0 - expected

    left, right = bisect_sphere_segment(center, start, end, config)

    # Znana analitycznie wartość powinna znaleźć się wewnątrz przedziału.
    assert left < expected < right
    # Początkowa szerokość 1 jest dzielona na pół w każdej iteracji.
    assert right - left == 2.0 ** (-config.bisection_steps)


# Skrajne promienie sprawdzają, czy skalowanie ogranicza przepełnienie i niedomiar.
@pytest.mark.parametrize("radius", [1e-200, 1e200])
def test_off_axis_intersection_is_invariant_to_scale(radius: float) -> None:
    config = ExperimentConfig(dimension=2, threshold=radius)
    center = np.zeros(2, dtype=np.float64)
    start = np.array([0.0, radius / 2.0], dtype=np.float64)
    end = np.array([2.0 * radius, radius / 2.0], dtype=np.float64)

    left, right = bisect_sphere_segment(center, start, end, config)

    # Po podzieleniu przez promień równanie brzegu ma postać (2t)² + (1/2)² = 1.
    assert left < sqrt(3.0) / 4.0 < right


# Przecięcie na początku lub końcu powinno dać przedział o zerowej szerokości.
@pytest.mark.parametrize("reverse", [False, True])
def test_intersection_can_be_at_either_endpoint(reverse: bool) -> None:
    config = ExperimentConfig(dimension=2)
    center = np.zeros(2, dtype=np.float64)
    boundary = np.array([0.0, 0.5], dtype=np.float64)
    outside = np.array([0.0, 1.5], dtype=np.float64)

    if reverse:
        assert bisect_sphere_segment(center, outside, boundary, config) == (1.0, 1.0)
    else:
        assert bisect_sphere_segment(center, boundary, outside, config) == (0.0, 0.0)


# Każdy zestaw danych powinien wywołać określony rodzaj wyjątku.
@pytest.mark.parametrize(
    ("end", "error"),
    [
        (np.zeros(2, dtype=np.float32), TypeError),
        (np.zeros((1, 2), dtype=np.float64), ValueError),
        (np.array([np.inf, 0.0], dtype=np.float64), ValueError),
        (np.zeros(2, dtype=np.float64), ValueError),
        (np.array([0.25, 0.0], dtype=np.float64), ValueError),
    ],
)
def test_invalid_segments_are_rejected(end: np.ndarray, error: type[Exception]) -> None:
    config = ExperimentConfig(dimension=2)
    center = np.zeros(2, dtype=np.float64)

    with pytest.raises(error):
        bisect_sphere_segment(center, center, end, config)


# Funkcja dotyczy wyłącznie geometrii ze stałym promieniem.
def test_model_requires_zero_noise() -> None:
    config = ExperimentConfig(dimension=2, noise_sigma=0.1)
    center = np.zeros(2, dtype=np.float64)
    end = np.array([1.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="noise_sigma"):
        bisect_sphere_segment(center, center, end, config)


# Przy bardzo małym promieniu względem odcinka kontrola ma wykryć utratę dokładności.
def test_reports_precision_loss_in_polynomial() -> None:
    config = ExperimentConfig(dimension=2, threshold=1e-10)
    center = np.zeros(2, dtype=np.float64)
    start = np.array([1.0, 0.0], dtype=np.float64)

    # r² znika przy zaokrągleniu wyrazu wolnego, choć koniec leży wewnątrz kuli.
    with pytest.raises(FloatingPointError):
        bisect_sphere_segment(center, start, center, config)
