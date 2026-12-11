from math import sqrt

import numpy as np
import pytest

from biometric_sim.config import ExperimentConfig
from biometric_sim.numerics import bisect_polynomial, hypersphere_points, solve_linear_system


def test_bisect_polynomial_uses_configured_steps() -> None:
    # Szukamy pierwiastka sqrt(2) wielomianu x^2 - 2 na przedziale [1, 2].
    config = ExperimentConfig(bisection_steps=12)
    coefficients = np.array([1.0, 0.0, -2.0], dtype=np.float64)
    # Sprawdzamy, czy funkcja działa również na danych tylko do odczytu.
    coefficients.setflags(write=False)

    result = bisect_polynomial(coefficients, 1.0, 2.0, steps=config.bisection_steps)
    left, right = result

    assert left < sqrt(2.0) < right
    # Jednostkowy przedział i dwójkowe podziały mają tutaj dokładną szerokość.
    assert right - left == 2.0 ** (-config.bisection_steps)
    # Bisekcja jest deterministyczna: identyczne dane dają identyczny wynik.
    repeated = bisect_polynomial(coefficients, 1.0, 2.0, steps=config.bisection_steps)
    assert repeated == result


@pytest.mark.parametrize(("left", "right"), [(1.0, 2.0), (0.0, 1.0), (0.0, 2.0)])
def test_bisect_polynomial_returns_exact_root(left: float, right: float) -> None:
    # Wielomian x - 1 ma pierwiastek 1: na końcu lub w środku testowanego przedziału.
    coefficients = np.array([1.0, -1.0], dtype=np.float64)

    assert bisect_polynomial(coefficients, left, right, steps=1) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("left", "right", "steps", "error"),
    [
        (2.0, 1.0, 10, ValueError),
        (2.0, 3.0, 10, ValueError),
        (float("nan"), 2.0, 10, ValueError),
        (1.0, 2.0, 0, ValueError),
        (1.0, 2.0, True, TypeError),
    ],
)
def test_bisect_polynomial_rejects_invalid_parameters(
    left: float, right: float, steps: int, error: type[Exception]
) -> None:
    coefficients = np.array([1.0, 0.0, -2.0], dtype=np.float64)

    # Test przechodzi, gdy funkcja zgłosi oczekiwany typ wyjątku.
    with pytest.raises(error):
        bisect_polynomial(coefficients, left, right, steps=steps)


@pytest.mark.parametrize("dimension", [2, 512])
def test_hypersphere_points_use_explicit_geometry(dimension: int) -> None:
    config = ExperimentConfig(dimension=dimension)
    # W 2D i 512D stosujemy tę samą geometrię z jawnie podanym środkiem.
    center = np.full(dimension, 0.25, dtype=np.float64)
    directions = np.zeros((2, dimension), dtype=np.float64)
    # Pierwszy kierunek wskazuje dodatnią pierwszą oś, drugi ujemną ostatnią oś.
    directions[0, 0] = 4.0
    directions[1, -1] = -8.0
    center.setflags(write=False)
    directions.setflags(write=False)

    points = hypersphere_points(center, config.threshold, directions)

    # Budujemy oczekiwane punkty niezależnie, przesuwając odpowiednie współrzędne o promień.
    expected = np.tile(center, (2, 1))
    expected[0, 0] += config.threshold
    expected[1, -1] -= config.threshold
    np.testing.assert_array_equal(points, expected)
    assert points.dtype == np.float64
    assert points.shape == (2, dimension)


@pytest.mark.parametrize("scale", [1e-200, 1e200])
def test_hypersphere_normalizes_directions_across_scales(scale: float) -> None:
    center = np.zeros(2, dtype=np.float64)
    # Bardzo małe i duże kierunki powinny po normalizacji wskazywać ten sam punkt.
    directions = np.array([[3.0 * scale, 4.0 * scale]], dtype=np.float64)

    points = hypersphere_points(center, 1.0, directions)

    # Kilka operacji zmiennoprzecinkowych dla kierunku (3, 4).
    rtol = 8.0 * np.finfo(np.float64).eps
    np.testing.assert_allclose(points, [[0.6, 0.8]], rtol=rtol, atol=0.0)


@pytest.mark.parametrize(
    ("directions", "error"),
    [
        (np.ones((1, 2), dtype=np.float32), TypeError),
        (np.ones((1, 3), dtype=np.float64), ValueError),
        (np.zeros((1, 2), dtype=np.float64), ValueError),
        (np.array([[np.inf, 1.0]], dtype=np.float64), ValueError),
    ],
)
def test_hypersphere_rejects_invalid_directions(
    directions: np.ndarray, error: type[Exception]
) -> None:
    # Test przechodzi, gdy funkcja zgłosi oczekiwany typ wyjątku.
    with pytest.raises(error):
        hypersphere_points(np.zeros(2, dtype=np.float64), 1.0, directions)


def test_hypersphere_reports_unrepresentable_offset() -> None:
    # Przy tak dużych współrzędnych przesunięcie o 0.5 zanika przez zaokrąglenie.
    center = np.full(2, 1e16, dtype=np.float64)
    directions = np.array([[1.0, 0.0]], dtype=np.float64)

    with pytest.raises(FloatingPointError):
        hypersphere_points(center, 0.5, directions)


@pytest.mark.parametrize("dimension", [2, 512])
def test_solves_well_conditioned_linear_system(dimension: int) -> None:
    # Budujemy symetryczną macierz trójdiagonalną z 4 na przekątnej i 1 obok niej.
    matrix = 4.0 * np.eye(dimension)
    matrix += np.eye(dimension, k=-1) + np.eye(dimension, k=1)
    expected = np.linspace(-1.0, 1.0, dimension, dtype=np.float64)
    # Najpierw wybieramy znane rozwiązanie, następnie wyliczamy prawą stronę układu.
    rhs = matrix @ expected
    matrix.setflags(write=False)
    rhs.setflags(write=False)

    solution = solve_linear_system(matrix, rhs)

    # Widmo macierzy mieści się w [2, 6]. Dla |x_i| <= 1 stosujemy margines d*eps.
    atol = 32.0 * dimension * np.finfo(np.float64).eps
    np.testing.assert_allclose(solution, expected, rtol=0.0, atol=atol)


def test_solve_rescales_large_coefficients() -> None:
    # Współczynniki bliskie granicy float64 sprawdzają działanie skalowania.
    matrix = np.array([[1e308, 1e308], [1e308, -1e308]], dtype=np.float64)
    rhs = np.full(2, 1e308, dtype=np.float64)

    np.testing.assert_array_equal(solve_linear_system(matrix, rhs), [1.0, 0.0])


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64),
        np.diag([1.0, np.finfo(np.float64).eps / 4.0]),
        np.zeros((2, 2), dtype=np.float64),
    ],
)
def test_solve_rejects_singular_matrices(matrix: np.ndarray) -> None:
    # Macierz osobliwa lub numerycznie niepełnego rzędu ma zostać odrzucona.
    with pytest.raises(np.linalg.LinAlgError):
        solve_linear_system(matrix, np.ones(2, dtype=np.float64))


def test_solve_rejects_column_rhs() -> None:
    # Kontrakt wymaga wektora (d,), a nie macierzy kolumnowej (d, 1).
    with pytest.raises(ValueError, match="rhs"):
        solve_linear_system(np.eye(2), np.ones((2, 1), dtype=np.float64))
