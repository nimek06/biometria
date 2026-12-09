"""Niezależne operacje numeryczne na jawnie zadanych danych."""

from sys import float_info

import numpy as np

# Epsilon maszynowy: odległość między 1.0 a następną liczbą float64.
_FLOAT64_EPS = np.finfo(np.float64).eps


def _finite_array(value: np.ndarray, name: str) -> np.ndarray:
    # Wymagamy ustalonego typu danych; nie konwertujemy po cichu list ani float32.
    if not isinstance(value, np.ndarray) or value.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    # Uzyskujemy zwykłą tablicę NumPy bez zmieniania danych wejściowych.
    array = np.asarray(value)
    # NaN i nieskończoności uniemożliwiałyby wiarygodne obliczenia.
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _finite_float(value: float, name: str) -> float:
    # bool jest podtypem int w Pythonie, ale nie jest tutaj parametrem liczbowym.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    # Sprawdzamy zakres przed konwersją, także dla bardzo dużych liczb całkowitych.
    if not -float_info.max <= value <= float_info.max:
        raise ValueError(f"{name} must be finite and fit in float64")
    return float(value)


def bisect_polynomial(
    coefficients: np.ndarray, left: float, right: float, *, steps: int
) -> tuple[float, float]:
    """Zwróć przedział dla pierwiastka wielomianu podanego od najwyższej potęgi."""
    coefficients = _finite_array(coefficients, "coefficients")
    left = _finite_float(left, "left")
    right = _finite_float(right, "right")
    # Współczynniki muszą tworzyć wektor opisujący wielomian niestały.
    # coefficients[:-1] pomija wyraz wolny; co najmniej jeden wcześniejszy musi być niezerowy.
    if coefficients.ndim != 1 or not np.any(coefficients[:-1]):
        raise ValueError("coefficients must describe a nonconstant polynomial")
    # Przedział początkowy musi mieć dodatnią długość.
    if left >= right:
        raise ValueError("left must be less than right")
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise TypeError("steps must be an integer")
    if steps < 1:
        raise ValueError("steps must be positive")

    # Błędy arytmetyki zmiennoprzecinkowej w tym bloku zgłaszamy jako wyjątki.
    with np.errstate(over="raise", invalid="raise", under="raise"):
        # np.polyval interpretuje współczynniki od najwyższej potęgi do wyrazu wolnego.
        left_value = np.polyval(coefficients, left)
        # Jeżeli obliczona wartość na końcu przedziału jest zerem, kończymy wcześniej.
        if left_value == 0.0:
            return left, left
        right_value = np.polyval(coefficients, right)
        if right_value == 0.0:
            return right, right

        # Ciągłość wielomianu i przeciwne znaki zapewniają istnienie pierwiastka.
        left_is_negative = left_value < 0.0
        if left_is_negative == (right_value < 0.0):
            raise ValueError("polynomial values must have opposite signs at the endpoints")

        # Każda iteracja dzieli aktualny przedział na połowę.
        for _ in range(steps):
            # Dobór wzoru zapobiega przepełnieniu przy wyznaczaniu środka.
            if left < 0.0 < right:
                midpoint = (left + right) / 2.0
            else:
                midpoint = left + (right - left) / 2.0
            # Przy ograniczonej precyzji środek może zaokrąglić się do jednego z końców.
            if midpoint == left or midpoint == right:
                break

            # Obliczamy wartość wielomianu w środku aktualnego przedziału.
            midpoint_value = np.polyval(coefficients, midpoint)
            if midpoint_value == 0.0:
                return midpoint, midpoint
            # Połówka ze zmianą znaku nadal zawiera co najmniej jeden pierwiastek.
            if (midpoint_value < 0.0) == left_is_negative:
                left = midpoint
            else:
                right = midpoint

    # Zwracamy przedział, nie pojedynczą przybliżoną wartość pierwiastka.
    return left, right


def hypersphere_points(
    center: np.ndarray, radius: float, directions: np.ndarray
) -> np.ndarray:
    """Wyznacz punkty c + r*u dla znanego środka i zadanych kierunków."""
    center = _finite_array(center, "center")
    directions = _finite_array(directions, "directions")
    radius = _finite_float(radius, "radius")
    # Środek ma d współrzędnych, a każdy wiersz directions oznacza osobny kierunek.
    if center.ndim != 1 or center.size < 2:
        raise ValueError("center must have shape (d,) with d >= 2")
    if directions.ndim != 2 or directions.shape[1] != center.size:
        raise ValueError("directions must have shape (n, d) for the given center")
    if radius <= 0.0:
        raise ValueError("radius must be positive")

    # Dla każdego kierunku znajdujemy największą bezwzględną współrzędną.
    # keepdims=True zachowuje kształt (n, 1), potrzebny do dzielenia całych wierszy.
    scales = np.max(np.abs(directions), axis=1, keepdims=True)
    if np.any(scales == 0.0):
        raise ValueError("directions must be nonzero")

    with np.errstate(over="raise", invalid="raise", under="ignore"):
        # Skalowanie przed obliczeniem normy utrzymuje kwadraty w zakresie float64.
        scaled = directions / scales
        # Po podzieleniu przez normę każdy niezerowy kierunek ma długość około 1.
        unit = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
        # Przesuwamy się od znanego środka o promień w zadanych kierunkach.
        points = center + radius * unit

        # Sprawdzamy osiągnięty promień w jednostkach r po dodaniu środka.
        radius_ratios = np.linalg.norm((points - center) / radius, axis=1)

    # Margines 16*d*eps uwzględnia zaokrąglenia operacji na d współrzędnych.
    if np.any(np.abs(radius_ratios - 1.0) > 16.0 * center.size * _FLOAT64_EPS):
        raise FloatingPointError("the requested radius cannot be represented around center")
    return points


def solve_linear_system(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Rozwiąż jawny kwadratowy układ Ax = b o pełnym rzędzie numerycznym."""
    matrix = _finite_array(matrix, "matrix")
    rhs = _finite_array(rhs, "rhs")
    # Rozwiązujemy tylko niepuste układy kwadratowe Ax = b.
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size == 0:
        raise ValueError("matrix must be nonempty and square")
    dimension = matrix.shape[0]
    if rhs.shape != (dimension,):
        raise ValueError("rhs must have shape (d,) for the given matrix")

    # Maksymalny moduł współczynnika służy do wspólnego skalowania A i b.
    matrix_scale = float(np.max(np.abs(matrix)))
    if matrix_scale == 0.0:
        raise np.linalg.LinAlgError("matrix is singular")
    # Błędy arytmetyki zmiennoprzecinkowej w tym bloku zgłaszamy jako wyjątki.
    with np.errstate(over="raise", invalid="raise", under="raise"):
        # Dzielenie obu stron przez tę samą stałą zachowuje rozwiązanie układu.
        scaled_matrix = matrix / matrix_scale
        scaled_rhs = rhs / matrix_scale

    # NumPy porównuje wartości osobliwe z progiem d*eps*s_max.
    if np.linalg.matrix_rank(scaled_matrix) != dimension:
        raise np.linalg.LinAlgError("matrix is singular at float64 precision")
    # Biblioteka NumPy oblicza rozwiązanie układu bez jawnego odwracania macierzy.
    solution = np.linalg.solve(scaled_matrix, scaled_rhs)
    if not np.isfinite(solution).all():
        raise FloatingPointError("solution exceeds the float64 range")

    # Mierzymy błąd wsteczny względem skali macierzy, rozwiązania i prawej strony.
    # Małe residuum może współistnieć z dużym błędem przy złym uwarunkowaniu.
    # Dodatkowe skalowanie ogranicza ryzyko przepełnienia przy kontroli residuum.
    solution_scale = max(
        np.linalg.norm(solution, ord=np.inf), np.linalg.norm(scaled_rhs, ord=np.inf)
    )
    if solution_scale > 0.0:
        relative_solution = solution / solution_scale
        relative_rhs = scaled_rhs / solution_scale
        # Residuum to różnica między lewą i prawą stroną przeskalowanego układu.
        residual = scaled_matrix @ relative_solution - relative_rhs
        data_scale = (
            np.linalg.norm(scaled_matrix, ord=np.inf)
            * np.linalg.norm(relative_solution, ord=np.inf)
            + np.linalg.norm(relative_rhs, ord=np.inf)
        )
        # Tolerancja zależy od wymiaru, precyzji float64 oraz skali danych.
        residual_limit = 16.0 * dimension * _FLOAT64_EPS * data_scale
        if np.linalg.norm(residual, ord=np.inf) > residual_limit:
            raise np.linalg.LinAlgError("solution residual exceeds the float64 tolerance")
    return solution
