"""Zakładka 7: interaktywna geometria ataku w 3D."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from biometric_sim.experiments import GeometryResult, GeometrySearchMiss, run_geometry_3d_experiment
from biometric_sim.panel.geometry_controls import render_metrics, render_seed


def _paths(curves: list[np.ndarray]) -> np.ndarray:
    """Rozdziel krzywe przerwami, by Plotly nie łączył ich końców."""
    return np.vstack([np.vstack((curve, [np.nan, np.nan, np.nan])) for curve in curves])


def _add_sphere(figure: go.Figure, center: np.ndarray, radius: float) -> None:
    longitude, latitude = np.meshgrid(
        np.linspace(0, 2 * np.pi, 97), np.linspace(-np.pi / 2, np.pi / 2, 49)
    )
    x = center[0] + radius * np.cos(latitude) * np.cos(longitude)
    y = center[1] + radius * np.cos(latitude) * np.sin(longitude)
    z = center[2] + radius * np.sin(latitude)
    figure.add_surface(
        x=x, y=y, z=z,
        colorscale=[[0, "#1673b5"], [0.55, "#39b7cf"], [1, "#b3f0f3"]],
        opacity=0.22, showscale=False, hoverinfo="skip",
        lighting=dict(ambient=0.8, diffuse=0.65, specular=0.35),
        legendgroup="sphere", showlegend=False,
    )

    mesh = np.stack((x, y, z), axis=-1)
    parallels = list(mesh[6:-1:6])
    meridians = [mesh[:, i] for i in range(0, mesh.shape[1] - 1, 8)]
    x, y, z = _paths(parallels + meridians).T
    figure.add_scatter3d(
        x=x, y=y, z=z, mode="lines", name="Kula akceptacji", legendgroup="sphere",
        line=dict(color="#258aa9", width=1.5), opacity=0.4, hoverinfo="skip",
    )


def _markers(points: np.ndarray, label: str, color: str, symbol: str, size: int) -> go.Scatter3d:
    x, y, z = points.T
    return go.Scatter3d(
        x=x, y=y, z=z, mode="markers", name=label,
        marker=dict(size=size, color=color, symbol=symbol, line=dict(color="white", width=1)),
        hovertemplate=(
            "<b>%{fullData.name}</b><br>x = %{x:.8g}<br>y = %{y:.8g}<br>z = %{z:.8g}"
            "<extra></extra>"
        ),
    )


def _add_reconstruction(figure: go.Figure, result: GeometryResult) -> None:
    start = result.points[-1]
    rays = [np.vstack((start, point)) for point in result.boundary_points]
    x, y, z = _paths(rays).T
    figure.add_scatter3d(
        x=x, y=y, z=z, mode="lines", name="Kierunki bisekcji",
        line=dict(color="#265cb6", width=4), hoverinfo="skip",
    )
    x, y, z = np.vstack((result.center, result.estimate)).T
    figure.add_scatter3d(
        x=x, y=y, z=z, mode="lines", name="Błąd L2",
        line=dict(color="#8523ce", width=6, dash="dash"),
        hovertemplate=f"Błąd L2 = {result.error:.6g}<extra></extra>",
    )

    figure.add_trace(_markers(start[None, :], "Punkt startowy", "#008950", "circle", 8))
    figure.add_trace(_markers(result.boundary_points, "Punkty brzegowe", "#2054cc", "square", 6))
    figure.add_trace(_markers(result.estimate[None, :], "Estymata środka", "#f38a19", "diamond", 9))


def _interactive_chart(
    center: np.ndarray,
    radius: float,
    rejected: np.ndarray | None,
    result: GeometryResult | None,
) -> go.Figure:
    figure = go.Figure()
    _add_sphere(figure, center, radius)
    bounds = [center - radius, center + radius]
    if result is not None:
        _add_reconstruction(figure, result)
        bounds.extend([result.points[-1], *result.boundary_points])
        if rejected is not None or result.error <= 2 * radius:
            bounds.append(result.estimate)
    if rejected is not None and rejected.size:
        size = 2 if len(rejected) > 500 else 4
        figure.add_trace(_markers(rejected, "Odrzucone", "#dc4545", "circle", size))
        bounds.extend([rejected.min(axis=0), rejected.max(axis=0)])
    figure.add_trace(_markers(center[None, :], "Rzeczywisty środek", "#101f32", "cross", 9))

    # Jednakowe zakresy osi zachowują kształt kuli przy każdym obrocie.
    lower, upper = np.min(bounds, axis=0), np.max(bounds, axis=0)
    midpoint = (lower + upper) / 2
    half_span = 0.56 * max(upper - lower)
    axes = {
        f"{axis}axis": dict(
            title=axis, range=[value - half_span, value + half_span], nticks=5,
            showbackground=False, showspikes=False, gridcolor="#dce4ec", zeroline=False,
        )
        for axis, value in zip("xyz", midpoint)
    }
    figure.update_layout(
        height=590, margin=dict(t=8, b=0, l=0, r=0),
        scene=dict(
            **axes, aspectmode="cube", dragmode="orbit",
            camera=dict(eye=dict(x=-1.23, y=0.70, z=0.66)),
        ),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=0, yanchor="top", entrywidth=135),
    )
    return figure


@st.fragment
def render() -> None:
    st.subheader("Geometria ataku w 3D")
    chart, controls = st.columns([3, 1])
    with controls:
        show_all = st.toggle("Pokaż wszystkie próby", key="geometry_3d_all")
        radius = st.slider("Promień kuli T", 0.05, 2.0, 1.0, 0.05)
        with_noise = st.toggle("Szum decyzyjny", value=True, key="geometry_3d_noise")
        sigma = st.slider(
            "Szum σ", 0.0, 0.25, 0.05, 0.01, disabled=not with_noise, key="geometry_3d_sigma"
        )
        steps = st.slider("Kroki bisekcji", 4, 30, 25, key="geometry_3d_steps")
        seed = render_seed("geometry_3d_seed")

    try:
        result = run_geometry_3d_experiment(
            radius, sigma if with_noise else 0.0, bisection_steps=steps, seed=seed
        )
    except GeometrySearchMiss as error:
        chart.warning(f"{error} Zwiększ promień lub wylosuj nowy wektor.")
        center, rejected = error.center, error.points
        result = None
    except (np.linalg.LinAlgError, FloatingPointError):
        chart.warning("Nie udało się wyznaczyć środka z punktów brzegowych. Wylosuj nowy wektor.")
        return
    else:
        center, rejected = result.center, result.points[~result.decisions]
        if not show_all and result.error > 2 * radius:
            chart.info("Estymata jest daleko od środka kuli. Włącz „Pokaż wszystkie próby”, aby ją zobaczyć.")

    with chart:
        figure = _interactive_chart(center, radius, rejected if show_all else None, result)
        st.plotly_chart(
            figure, width="stretch", config={"scrollZoom": True, "displaylogo": False}
        )
        st.caption(
            "Przeciągnij, aby obrócić kulę. Rolka zmienia skalę, a ikona domu resetuje widok. "
            "Kliknij serię w legendzie, aby ją ukryć lub pokazać."
        )
    if result is not None:
        render_metrics(result)
