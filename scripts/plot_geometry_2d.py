"""Zapisz przykład geometrii 2D na jawnie zadanych danych syntetycznych."""

from pathlib import Path

import numpy as np

from biometric_sim.visualization import plot_geometry_2d


def main() -> None:
    center = np.array([0.25, -0.25], dtype=np.float64)
    radius = 1.0
    points = np.array(
        [
            [-0.25, -0.55],
            [0.75, -0.55],
            [0.45, 0.35],
            [-0.9, 0.45],
            [1.3, 0.4],
            [0.1, -1.45],
        ],
        dtype=np.float64,
    )
    decisions = np.array([True, True, True, False, False, False], dtype=np.bool_)
    boundary_points = np.array([[1.25, -0.25], [0.25, 0.75], [-0.75, -0.25]], dtype=np.float64)
    example_estimate = np.array([0.43, -0.05], dtype=np.float64)

    figure = plot_geometry_2d(
        center,
        radius,
        points=points,
        decisions=decisions,
        boundary_points=boundary_points,
        estimate=example_estimate,
    )
    figure.axes[0].set_title("Geometria 2D na danych syntetycznych\nEstymata zadana ręcznie")
    output = Path(__file__).resolve().parents[1] / "reports" / "geometry_2d.png"
    output.parent.mkdir(exist_ok=True)
    # Wyższa rozdzielczość i dopasowanie obszaru zapisu zapobiegają obcięciu legendy.
    figure.savefig(output, dpi=300, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
