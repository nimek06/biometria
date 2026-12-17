"""Zakładka 6: geometria ataku w 2D."""

from __future__ import annotations

import altair as alt
import numpy as np
import streamlit as st

from biometric_sim.experiments import Geometry2DResult, run_geometry_2d_experiment
from biometric_sim.panel.geometry_controls import render_metrics, render_seed


def _axis_scale(center: float, half_span: float, size: str, other_size: str) -> alt.Scale:
    # Rozszerzamy dziedzinę dłuższej osi, aby jednostka x i y miała tę samą długość.
    extent = f"{half_span} * max(1, {size} / max(1, {other_size}))"
    return alt.Scale(
        domain=alt.ExprRef(expr=f"[{center} - {extent}, {center} + {extent}]"),
        nice=False,
        zero=False,
    )


def _interactive_chart(
    result: Geometry2DResult,
    radius: float,
    *,
    focus: bool,
    show_outside: bool = True,
    show_directions: bool = True,
    show_midpoints: bool = True,
) -> alt.LayerChart:
    angles = np.linspace(0.0, 2.0 * np.pi, 361)
    circle = result.center + radius * np.column_stack((np.cos(angles), np.sin(angles)))
    segment = np.vstack((result.center, result.estimate))
    accepted = result.points[result.decisions]
    rejected = result.points[~result.decisions]
    rejected_size, rejected_opacity = (26, 0.4) if len(rejected) > 500 else (60, 0.8)

    line_series = [
        ("Okrąg (promień T)", circle, "#64748b", [1, 0]),
        ("Odcinek błędu L2", segment, "#8b5cf6", [5, 4]),
    ]
    bounds = [circle, segment, accepted, result.boundary_points]
    if not focus:
        bounds.append(rejected)
    for path in result.bisection_paths:
        if show_directions or show_outside:
            bounds.append(path.outside)
        if show_midpoints:
            bounds.append(path.midpoints)
        if show_directions:
            endpoints = np.stack((path.start, path.outside))
            line_series.append(("Kierunki bisekcji", endpoints, "#748396", [6, 4]))

    colors = {name: color for name, _, color, _ in line_series}
    shapes = {name: "stroke" for name in colors}
    point_rows = []

    def add_point(
        point: np.ndarray,
        name: str,
        color: str,
        shape: str,
        size: int,
        opacity: float = 1.0,
        detail: str = "",
    ) -> None:
        colors[name] = color
        shapes[name] = shape
        point_rows.append({
            "x": point[0], "y": point[1], "series": name, "label": name + detail,
            "size": size, "opacity": opacity,
        })

    for point in rejected:
        add_point(point, "Odrzucone", "#dc4545", "triangle-up", rejected_size, rejected_opacity)
    for point in accepted:
        add_point(point, "Zaakceptowane", "#198754", "circle", 135, detail=" – punkt startowy c")

    for direction, path in enumerate(result.bisection_paths, start=1):
        if show_outside:
            add_point(
                path.outside, "Punkty zewnętrzne", "#ef8315", "diamond", 155,
                detail=f", kierunek {direction}",
            )
        if show_midpoints:
            for step, (q, decision) in enumerate(zip(path.midpoints, path.decisions), start=1):
                name = "Bisekcja – akceptacja" if decision else "Bisekcja – odrzucenie"
                color = "#16a34a" if decision else "#e42f39"
                add_point(q, name, color, "circle", 28, detail=f", kierunek {direction}, krok {step}")

    # Kwadraty rysujemy nad ostatnimi krokami bisekcji.
    for direction, point in enumerate(result.boundary_points, start=1):
        add_point(point, "Punkty brzegowe", "#2563eb", "square", 86, detail=f", kierunek {direction}")
    add_point(result.estimate, "Estymata środka", "#8b5cf6", "triangle-up", 180)
    add_point(result.center, "Rzeczywisty środek", "#475569", "cross", 115)

    visible_points = np.vstack(bounds)
    lower, upper = visible_points.min(axis=0), visible_points.max(axis=0)
    center_x, center_y = (lower + upper) / 2.0
    half_span = 0.55 * max(upper - lower)

    legend = alt.Legend(
        title=None, orient="bottom", columns=alt.ExprRef(expr="clamp(floor(width / 180), 1, 4)"),
        labelLimit=165, symbolSize=75,
    )
    series = alt.selection_point(name="series_selection", fields=["series"], bind="legend", toggle="true")
    viewport = alt.selection_interval(
        name="viewport", encodings=["x", "y"], bind="scales", clear="dblclick"
    )
    chart = alt.Chart().encode(
        x=alt.X("x:Q", scale=_axis_scale(center_x, half_span, "width", "height")),
        y=alt.Y("y:Q", scale=_axis_scale(center_y, half_span, "height", "width")),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=list(colors), range=list(colors.values())),
            legend=legend,
        ),
    )

    line_rows = [
        {"x": x, "y": y, "series": name, "path": path_id, "index": index, "dash": dash}
        for path_id, (name, points, _, dash) in enumerate(line_series)
        for index, (x, y) in enumerate(points)
    ]
    lines = (
        chart.mark_line(clip=True, strokeWidth=2)
        .encode(
            order="index:Q",
            detail="path:N",
            strokeDash=alt.StrokeDash("dash:N", scale=None, legend=None),
            opacity=alt.condition(series, alt.value(0.9), alt.value(0.2)),
        )
        .properties(data=alt.Data(values=line_rows))
    )

    points = (
        chart.mark_point(clip=True, filled=True)
        .encode(
            shape=alt.Shape(
                "series:N", scale=alt.Scale(domain=list(shapes), range=list(shapes.values())), legend=legend
            ),
            size=alt.Size("size:Q", scale=None, legend=None),
            opacity=alt.condition(
                series, alt.Opacity("opacity:Q", scale=None, legend=None), alt.value(0.1)
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Punkt"),
                alt.Tooltip("x:Q", format=".10g"),
                alt.Tooltip("y:Q", format=".10g"),
            ],
        )
        .properties(data=alt.Data(values=point_rows))
    )

    return alt.layer(lines, points).add_params(series, viewport).properties(height=660)


@st.fragment
def _render_chart(result: Geometry2DResult, radius: float) -> None:
    c1, c2, c3, c4 = st.columns(4)
    focus = c1.toggle("Zbliżenie na rekonstrukcję")
    show_outside = c2.toggle("Punkty zewnętrzne", value=True)
    show_directions = c3.toggle("Kierunki bisekcji", value=True)
    show_midpoints = c4.toggle("Punkty pośrednie bisekcji", value=True)
    hint = "Rolka zmienia skalę, przeciąganie przesuwa wykres, a dwuklik przywraca widok."
    if show_midpoints:
        hint += " Najedź na kropkę, aby odczytać kierunek i krok bisekcji."
    st.caption(hint)
    chart = _interactive_chart(
        result, radius, focus=focus, show_outside=show_outside,
        show_directions=show_directions, show_midpoints=show_midpoints,
    )
    st.altair_chart(chart, width="stretch")


def render() -> None:
    st.subheader("Geometria ataku w 2D")
    view = st.radio(
        "Wykres",
        options=["Rekonstrukcja bez szumu", "Rekonstrukcja z szumem"],
        horizontal=True,
    )
    with_noise = view == "Rekonstrukcja z szumem"

    c1, c2, c3, c4 = st.columns(4)
    radius = c1.slider("Promień okręgu T", min_value=0.05, max_value=2.0, value=0.5, step=0.05)
    sigma = c2.slider(
        "Szum σ", min_value=0.0, max_value=0.25, value=0.05, step=0.01, disabled=not with_noise
    )
    steps = c3.slider("Kroki bisekcji", min_value=4, max_value=30, value=25)
    with c4:
        seed = render_seed("geometry_2d_seed")

    noise_sigma = sigma if with_noise else 0.0
    try:
        result = run_geometry_2d_experiment(
            radius, noise_sigma, bisection_steps=steps, seed=seed
        )
    except RuntimeError as error:
        st.warning(str(error))
        return
    except (np.linalg.LinAlgError, FloatingPointError):
        st.warning("Nie udało się wyznaczyć środka z punktów brzegowych.")
        return

    render_metrics(result)
    _render_chart(result, radius)
