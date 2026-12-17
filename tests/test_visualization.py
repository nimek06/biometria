import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from biometric_sim.attacks import BisectionPath
from biometric_sim.visualization import plot_geometry_2d, plot_noise_comparison_2d


def _markers(axes: Axes) -> dict[str, PathCollection]:
    return {
        artist.get_label(): artist
        for artist in axes.collections
        if isinstance(artist, PathCollection)
    }


def test_geometry_draws_circle_and_center() -> None:
    center = np.array([0.25, -0.5], dtype=np.float64)
    radius = 1.25

    figure = plot_geometry_2d(center, radius)

    assert isinstance(figure, Figure)
    (axes,) = figure.axes
    (circle,) = (patch for patch in axes.patches if isinstance(patch, Circle))
    np.testing.assert_array_equal(circle.center, center)
    assert circle.get_radius() == radius
    markers = _markers(axes)
    assert set(markers) == {"Rzeczywisty środek"}
    np.testing.assert_array_equal(markers["Rzeczywisty środek"].get_offsets(), [center])
    assert axes.get_aspect() == 1.0
    assert axes.get_title()
    assert axes.get_xlabel() and axes.get_ylabel()
    assert any(line.get_visible() for line in axes.get_xgridlines())
    assert any(line.get_visible() for line in axes.get_ygridlines())
    legend = axes.get_legend()
    assert legend is not None
    assert {label.get_text() for label in legend.get_texts()} == {
        circle.get_label(),
        "Rzeczywisty środek",
    }


def test_geometry_draws_points_according_to_supplied_decisions() -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.array([[1.1, 0.0], [0.2, 0.0], [0.0, 0.5]], dtype=np.float64)
    # Decyzje dla dwóch pierwszych punktów celowo różnią się od progu nominalnego.
    decisions = np.array([True, False, True], dtype=np.bool_)

    figure = plot_geometry_2d(center, 1.0, points, decisions)

    markers = _markers(figure.axes[0])
    accepted = markers["Zaakceptowane"]
    rejected = markers["Odrzucone"]
    np.testing.assert_array_equal(accepted.get_offsets(), points[[0, 2]])
    np.testing.assert_array_equal(rejected.get_offsets(), points[[1]])
    np.testing.assert_allclose(accepted.get_facecolors()[0], to_rgba("tab:green"))
    np.testing.assert_allclose(rejected.get_facecolors()[0], to_rgba("tab:red"))


def test_geometry_draws_unlabelled_points_boundary_and_estimate() -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.array([[0.5, 0.5], [2.0, 0.0]], dtype=np.float64)
    boundary = np.array([[1.1, 0.0], [0.0, 0.95]], dtype=np.float64)
    estimate = np.array([0.2, -0.1], dtype=np.float64)

    figure = plot_geometry_2d(center, 1.0, points, boundary_points=boundary, estimate=estimate)

    markers = _markers(figure.axes[0])
    for label, coordinates, color in (
        ("Punkty bez decyzji", points, "tab:gray"),
        ("Punkty brzegowe", boundary, "tab:blue"),
        ("Estymata środka", estimate[None, :], "tab:orange"),
    ):
        np.testing.assert_array_equal(markers[label].get_offsets(), coordinates)
        np.testing.assert_allclose(markers[label].get_facecolors()[0], to_rgba(color))


def test_geometry_draws_recorded_bisection_paths() -> None:
    start = np.zeros(2)
    paths = (
        BisectionPath(
            start=start,
            outside=np.array([2.0, 0.0]),
            midpoints=np.array([[1.0, 0.0], [0.5, 0.0]]),
            decisions=np.array([False, True]),
        ),
        BisectionPath(
            start=start,
            outside=np.array([0.0, -2.0]),
            midpoints=np.array([[0.0, -1.0], [0.0, -1.5]]),
            decisions=np.array([True, False]),
        ),
    )
    figure = plot_geometry_2d(
        center=np.array([0.1, 0.0]),
        radius=1.0,
        boundary_points=np.array([[0.75, 0.0], [0.0, -1.25]]),
        estimate=np.array([0.2, 0.1]),
        bisection_paths=paths,
    )
    axes = figure.axes[0]
    markers = _markers(axes)
    for label, coordinates, color in (
        ("Punkty zewnętrzne", [path.outside for path in paths], "tab:orange"),
        ("Bisekcja – akceptacja", [[0.5, 0.0], [0.0, -1.0]], "tab:green"),
        ("Bisekcja – odrzucenie", [[1.0, 0.0], [0.0, -1.5]], "tab:red"),
    ):
        np.testing.assert_array_equal(markers[label].get_offsets(), coordinates)
        np.testing.assert_allclose(markers[label].get_facecolors()[0], to_rgba(color))
    directions = [line for line in axes.lines if line.get_label() != "Odcinek błędu L2"]
    for line, path in zip(directions, paths, strict=True):
        np.testing.assert_array_equal(line.get_xydata(), [start, path.outside])
        assert line.get_linestyle() == "--"
    assert markers["Punkty brzegowe"].get_zorder() > markers["Bisekcja – akceptacja"].get_zorder()
    labels = [label.get_text() for label in axes.get_legend().get_texts()]
    assert labels.count("Kierunki bisekcji") == 1
    assert axes.get_aspect() == 1.0
    assert axes.get_xlim()[1] > 2.0 and axes.get_ylim()[0] < -2.0


def test_geometry_accepts_empty_point_sets() -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.empty((0, 2), dtype=np.float64)
    decisions = np.empty(0, dtype=np.bool_)

    figure = plot_geometry_2d(center, 1.0, points, decisions, boundary_points=points)

    assert set(_markers(figure.axes[0])) == {"Rzeczywisty środek"}


def test_noise_comparison_uses_supplied_decisions_and_shared_scale() -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.array([[-1.2, 0.0], [-0.8, 0.0], [0.2, 0.3], [1.1, 0.0]], dtype=np.float64)
    without_noise = np.array([False, True, True, False], dtype=np.bool_)
    with_noise = np.array([True, False, True, False], dtype=np.bool_)

    figure = plot_noise_comparison_2d(center, 1.0, points, without_noise, with_noise)

    assert isinstance(figure, Figure)
    left, right = figure.axes
    assert left.get_title() == "Bez szumu"
    assert right.get_title() == "Z szumem"
    for axes, accepted, rejected in ((left, [1, 2], [0, 3]), (right, [0, 2], [1, 3])):
        markers = _markers(axes)
        np.testing.assert_array_equal(markers["Zaakceptowane"].get_offsets(), points[accepted])
        np.testing.assert_array_equal(markers["Odrzucone"].get_offsets(), points[rejected])

    # Agg oblicza położenia paneli i skalę w pikselach bez otwierania okna.
    FigureCanvasAgg(figure).draw()
    assert left.get_position().x1 < right.get_position().x0
    assert left.get_xlim() == right.get_xlim()
    assert left.get_ylim() == right.get_ylim()
    left_scale = left.transData.transform((1, 1)) - left.transData.transform((0, 0))
    right_scale = right.transData.transform((1, 1)) - right.transData.transform((0, 0))
    assert left_scale[0] == pytest.approx(left_scale[1])
    np.testing.assert_allclose(left_scale, right_scale)


@pytest.mark.parametrize("name", ["center", "estimate"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([0.0, 0.0], TypeError),
        (np.zeros(2, dtype=np.float32), TypeError),
        (np.zeros(3, dtype=np.float64), ValueError),
        (np.zeros((1, 2), dtype=np.float64), ValueError),
        (np.array([np.nan, 0.0], dtype=np.float64), ValueError),
    ],
)
def test_geometry_rejects_invalid_vectors(
    name: str, value: object, error: type[Exception]
) -> None:
    arguments = {"center": np.zeros(2, dtype=np.float64), name: value}

    with pytest.raises(error, match=name):
        plot_geometry_2d(radius=1.0, **arguments)


@pytest.mark.parametrize("name", ["points", "boundary_points"])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([[0.0, 0.0]], TypeError),
        (np.zeros((1, 2), dtype=np.int64), TypeError),
        (np.zeros(2, dtype=np.float64), ValueError),
        (np.zeros((2, 3), dtype=np.float64), ValueError),
        (np.array([[np.inf, 0.0]], dtype=np.float64), ValueError),
    ],
)
def test_geometry_rejects_invalid_point_sets(
    name: str, value: object, error: type[Exception]
) -> None:
    center = np.zeros(2, dtype=np.float64)

    with pytest.raises(error, match=name):
        plot_geometry_2d(center, 1.0, **{name: value})


@pytest.mark.parametrize(
    ("decisions", "error"),
    [
        ([True, False], TypeError),
        (np.array([1, 0]), TypeError),
        (np.array([[True], [False]]), ValueError),
        (np.array([True]), ValueError),
    ],
)
def test_geometry_rejects_invalid_decisions(decisions: object, error: type[Exception]) -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.zeros((2, 2), dtype=np.float64)

    with pytest.raises(error, match="decisions"):
        plot_geometry_2d(center, 1.0, points, decisions)


def test_geometry_requires_points_when_decisions_are_supplied() -> None:
    with pytest.raises(ValueError, match="decisions requires points"):
        plot_geometry_2d(np.zeros(2, dtype=np.float64), 1.0, decisions=np.array([True]))


@pytest.mark.parametrize("name", ["decisions_without_noise", "decisions_with_noise"])
def test_noise_comparison_checks_both_decision_arrays(name: str) -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.zeros((2, 2), dtype=np.float64)
    decisions = np.array([True, False], dtype=np.bool_)
    arguments = {"decisions_without_noise": decisions, "decisions_with_noise": decisions}
    arguments[name] = decisions[:1]

    with pytest.raises(ValueError, match=name):
        plot_noise_comparison_2d(center, 1.0, points, **arguments)


@pytest.mark.parametrize(
    ("radius", "error"),
    [
        (0.0, ValueError),
        (-1.0, ValueError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
        (float("-inf"), ValueError),
        (True, TypeError),
        ("1.0", TypeError),
    ],
)
def test_geometry_rejects_invalid_radius(radius: object, error: type[Exception]) -> None:
    with pytest.raises(error, match="radius"):
        plot_geometry_2d(np.zeros(2, dtype=np.float64), radius)


def test_plotting_preserves_input_arrays() -> None:
    center = np.zeros(2, dtype=np.float64)
    points = np.array([[0.5, 0.0], [1.2, 0.0]], dtype=np.float64)
    boundary = np.array([[1.0, 0.0]], dtype=np.float64)
    estimate = np.array([0.1, 0.2], dtype=np.float64)
    without_noise = np.array([True, False], dtype=np.bool_)
    with_noise = np.array([False, True], dtype=np.bool_)
    inputs = (center, points, boundary, estimate, without_noise, with_noise)
    originals = [array.copy() for array in inputs]
    # Tablice tylko do odczytu wykrywają również próbę zapisu tej samej wartości.
    for array in inputs:
        array.setflags(write=False)

    plot_geometry_2d(
        center, 1.0, points, without_noise, boundary_points=boundary, estimate=estimate
    )
    plot_noise_comparison_2d(center, 1.0, points, without_noise, with_noise)

    for array, original in zip(inputs, originals):
        np.testing.assert_array_equal(array, original)
        assert not array.flags.writeable
