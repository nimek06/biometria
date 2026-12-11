"""Geometria deterministycznego modelu o jawnie zadanym środku."""

from math import frexp, ldexp

import numpy as np

from biometric_sim.config import ExperimentConfig
from biometric_sim.numerics import _finite_array, bisect_polynomial


def bisect_sphere_segment(
    center: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    config: ExperimentConfig,
) -> tuple[float, float]:
    """Zwróć przedział t dla przecięcia p(t) = (1-t)*start + t*end z hipersferą.

    Końce odcinka leżą po przeciwnych stronach brzegu albo jeden z nich na brzegu.
    """
    # Korzystamy z tych samych parametrów wymiaru, promienia i liczby iteracji co reszta projektu.
    if not isinstance(config, ExperimentConfig):
        raise TypeError("config must be an ExperimentConfig")
    # Model opisuje stałą, jawną hipersferę, a nie losowy próg decyzji.
    if config.noise_sigma != 0.0:
        raise ValueError("sphere geometry requires noise_sigma=0")

    # Sprawdzamy typ float64 i skończoność wszystkich współrzędnych.
    center = _finite_array(center, "center")
    start = _finite_array(start, "start")
    end = _finite_array(end, "end")
    # Środek i oba końce odcinka muszą należeć do tej samej przestrzeni R^d.
    for name, vector in (("center", center), ("start", start), ("end", end)):
        if vector.shape != (config.dimension,):
            raise ValueError(f"{name} must have shape ({config.dimension},)")
    # Odcinek o identycznych końcach nie ma niezerowego kierunku.
    if np.array_equal(start, end):
        raise ValueError("segment endpoints must be distinct")

    # W tym modelu próg konfiguracji pełni rolę promienia.
    radius = float(config.threshold)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        # Przesuwamy układ współrzędnych tak, aby środek znajdował się w zerze.
        start_offset = start - center
        end_offset = end - center
        # Wspólna potęga dwójki ogranicza zakres kwadratów i zachowuje skalę t.
        extent = max(radius, np.max(np.abs(start_offset)), np.max(np.abs(end_offset)))
        # frexp rozkłada liczbę na mantysę i wykładnik; ldexp tworzy potęgę dwójki.
        _, exponent = frexp(extent)
        scale = ldexp(1.0, exponent - 1)
        scaled_start = start_offset / scale
        scaled_end = end_offset / scale
        scaled_radius = np.float64(radius) / scale

        # hypot oblicza normę euklidesową bez jawnego sumowania kwadratów dużych liczb.
        start_norm = np.hypot.reduce(scaled_start)
        # Ujemny margines oznacza wnętrze, dodatni zewnętrze, a zero brzeg.
        start_margin = start_norm - scaled_radius
        end_margin = np.hypot.reduce(scaled_end) - scaled_radius
        # Jeżeli obliczona odległość jest równa promieniowi, zwracamy odpowiedni koniec.
        if start_margin == 0.0:
            return 0.0, 0.0
        if end_margin == 0.0:
            return 1.0, 1.0
        # Bisekcja wymaga zmiany znaku; nie obsługujemy dowolnych przecięć odcinka.
        if (start_margin < 0.0) == (end_margin < 0.0):
            raise ValueError("segment endpoints must straddle the sphere boundary")

        # Rozwinięcie ||scaled_start + t*direction||² - scaled_radius².
        direction = scaled_end - scaled_start
        # Iloczyn skalarny wektora kierunku z samym sobą daje kwadrat jego normy.
        quadratic = direction @ direction
        if quadratic == 0.0:
            raise FloatingPointError("segment direction lost in float64 arithmetic")
        # Współczynniki w kolejności a, b, c dla wielomianu a*t^2 + b*t + c.
        # Wyraz wolny zapisano jako (norma-r)*(norma+r), aby ograniczyć redukcję cyfr.
        coefficients = np.array(
            [
                quadratic,
                2.0 * (scaled_start @ direction),
                start_margin * (start_norm + scaled_radius),
            ],
            dtype=np.float64,
        )

    # Używamy istniejącej bisekcji wielomianu; t należy do przedziału [0, 1].
    try:
        bracket = bisect_polynomial(coefficients, 0.0, 1.0, steps=config.bisection_steps)
    # Walidacja geometrii już się odbyła, więc utrata zmiany znaku sugeruje problem numeryczny.
    except ValueError as error:
        raise FloatingPointError("polynomial lost the endpoint sign change") from error

    # Sprawdzamy promienie bezpośrednio, bo wielomian może stracić znak przez redukcję cyfr.
    # Kształt (2, 1) pozwala obliczyć współrzędne obu końców przez broadcasting.
    parameters = np.asarray(bracket)[:, None]
    offsets = (1.0 - parameters) * scaled_start + parameters * scaled_end
    margins = np.hypot.reduce(offsets, axis=1) - scaled_radius
    # Ujednolicamy orientację sprawdzania dla obu kolejności końców odcinka.
    orientation = 1.0 if start_margin < 0.0 else -1.0
    # Margines d*eps uwzględnia kumulację zaokrągleń w normie w jednostkach promienia.
    tolerance = 16.0 * config.dimension * np.finfo(np.float64).eps * scaled_radius
    if orientation * margins[0] > tolerance or orientation * margins[1] < -tolerance:
        raise FloatingPointError("polynomial bracket disagrees with sphere geometry")
    # Zwracamy parametry odcinka, nie współrzędne punktu ani odległość.
    return bracket
