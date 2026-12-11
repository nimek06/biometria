"""Wizualizacja geometrii 2D na podstawie dostarczonych danych."""

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from biometric_sim.numerics import _finite_array, _finite_float


def _validate_point(value: np.ndarray, name: str) -> np.ndarray:
    # Wspólna walidacja sprawdza typ float64 i skończoność współrzędnych.
    point = _finite_array(value, name)
    # Pojedynczy punkt 2D musi zawierać dokładnie dwie współrzędne: x i y.
    if point.shape != (2,):
        raise ValueError(f"{name} must have shape (2,)")
    return point


def _validate_points(value: np.ndarray, name: str) -> np.ndarray:
    # Każdy wiersz tablicy (n, 2) opisuje jeden punkt (x, y).
    points = _finite_array(value, name)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"{name} must have shape (n, 2)")
    return points


def _validate_circle(center: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
    # Środek to punkt 2D, a promień musi być skończony i dodatni.
    center = _validate_point(center, "center")
    radius = _finite_float(radius, "radius")
    if radius <= 0.0:
        raise ValueError("radius must be positive")
    return center, radius


def _validate_decisions(
    decisions: np.ndarray, points: np.ndarray | None, name: str
) -> np.ndarray:
    # Decyzje są wartościami logicznymi, a nie liczbami 0 i 1.
    if not isinstance(decisions, np.ndarray) or decisions.dtype != np.bool_:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype bool")
    if points is None:
        raise ValueError(f"{name} requires points")
    # Każdemu wierszowi points musi odpowiadać dokładnie jedna decyzja.
    if decisions.shape != (points.shape[0],):
        raise ValueError(f"{name} must have shape (n,) matching the number of points")
    return np.asarray(decisions)


def _draw_geometry_2d(
    axes: Axes,
    center: np.ndarray,
    radius: float,
    points: np.ndarray | None,
    decisions: np.ndarray | None,
    *,
    title: str,
    boundary_points: np.ndarray | None = None,
    estimate: np.ndarray | None = None,
) -> None:
    # Rysujemy obwód okręgu o nominalnym promieniu T, bez wypełnienia.
    axes.add_patch(
        Circle(tuple(center), radius, fill=False, edgecolor="0.35", label="Okrąg (promień T)")
    )

    # Pomijamy brakujące i puste zbiory punktów.
    if points is not None and points.size:
        # Bez dostarczonych decyzji nie klasyfikujemy punktów, tylko rysujemy je na szaro.
        if decisions is None:
            axes.scatter(*points.T, color="tab:gray", label="Punkty bez decyzji")
        else:
            # Maska decisions wybiera True, a ~decisions wybiera False.
            # selected.T rozdziela współrzędne x i y, a * przekazuje je do scatter.
            for mask, color, marker, label in (
                (decisions, "tab:green", "o", "Zaakceptowane"),
                (~decisions, "tab:red", "^", "Odrzucone"),
            ):
                selected = points[mask]
                if selected.size:
                    axes.scatter(*selected.T, color=color, marker=marker, label=label)

    # Dodatkowe punkty brzegowe są opcjonalne; rysujemy otrzymane współrzędne.
    if boundary_points is not None and boundary_points.size:
        axes.scatter(*boundary_points.T, color="tab:blue", marker="s", label="Punkty brzegowe")
    # Wyższy zorder umieszcza znacznik rzeczywistego środka nad pozostałymi punktami.
    axes.scatter(*center, color="black", marker="+", s=90, zorder=4, label="Rzeczywisty środek")
    # Estymata jest dostarczana z zewnątrz; moduł jej nie wyznacza.
    if estimate is not None:
        axes.scatter(*estimate, color="tab:orange", marker="D", zorder=3, label="Estymata środka")
        axes.plot(
            [center[0], estimate[0]],
            [center[1], estimate[1]],
            color="tab:purple",
            linestyle="--",
            zorder=2,
            label="Odcinek błędu L2",
        )

    # Jednostka na osi x ma tę samą długość co jednostka na osi y.
    axes.set_aspect("equal", adjustable="box")
    axes.set(title=title, xlabel="x", ylabel="y")
    axes.grid(True, alpha=0.3)
    # Legenda znajduje się poza obszarem danych, więc nie zasłania punktów.
    axes.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)


def plot_geometry_2d(
    center: np.ndarray,
    radius: float,
    points: np.ndarray | None = None,
    decisions: np.ndarray | None = None,
    boundary_points: np.ndarray | None = None,
    estimate: np.ndarray | None = None,
) -> Figure:
    """Zwróć wykres okręgu oraz dostarczonych punktów i estymaty.

    Środek i estymata mają kształt (2,), a zbiory punktów mają kształt (n, 2).
    Gdy podano decyzje, każda wartość logiczna odpowiada jednemu wierszowi points.
    Punkty podane bez decyzji są rysowane na szaro.
    """
    # Walidujemy argumenty przed utworzeniem figury.
    center, radius = _validate_circle(center, radius)
    if points is not None:
        points = _validate_points(points, "points")
    if decisions is not None:
        decisions = _validate_decisions(decisions, points, "decisions")
    if boundary_points is not None:
        boundary_points = _validate_points(boundary_points, "boundary_points")
    if estimate is not None:
        estimate = _validate_point(estimate, "estimate")

    # Szersza figura mieści legendę z prawej strony. Constrained layout
    # automatycznie rozdziela miejsce między wykres, podpisy i legendę.
    figure = Figure(figsize=(10, 6), layout="constrained")
    axes = figure.subplots()
    _draw_geometry_2d(
        axes,
        center,
        radius,
        points,
        decisions,
        title="Geometria 2D",
        boundary_points=boundary_points,
        estimate=estimate,
    )
    axes.margins(0.08)
    # Zwracamy figurę; wywołujący decyduje o zapisie lub wyświetleniu.
    return figure


def plot_noise_comparison_2d(
    center: np.ndarray,
    radius: float,
    points: np.ndarray,
    decisions_without_noise: np.ndarray,
    decisions_with_noise: np.ndarray,
) -> Figure:
    """Zestaw decyzje bez szumu i z szumem dla tych samych punktów w dwóch panelach."""
    # Walidujemy argumenty przed utworzeniem figury.
    center, radius = _validate_circle(center, radius)
    points = _validate_points(points, "points")
    decisions_without_noise = _validate_decisions(
        decisions_without_noise, points, "decisions_without_noise"
    )
    decisions_with_noise = _validate_decisions(
        decisions_with_noise, points, "decisions_with_noise"
    )

    # Dwa panele potrzebują miejsca na dwie legendy poza obszarami danych.
    figure = Figure(figsize=(16, 6), layout="constrained")
    # Współdzielone osie utrzymują identyczne zakresy w obu panelach.
    left, right = figure.subplots(1, 2, sharex=True, sharey=True)
    _draw_geometry_2d(left, center, radius, points, decisions_without_noise, title="Bez szumu")
    _draw_geometry_2d(right, center, radius, points, decisions_with_noise, title="Z szumem")
    # Zwracamy figurę; wywołujący decyduje o zapisie lub wyświetleniu.
    return figure
