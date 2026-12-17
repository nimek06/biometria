"""Wizualizacja geometrii 2D oraz wyników eksperymentów 512D i obrony szumem."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from scipy.stats import gaussian_kde

from biometric_sim.attacks import BisectionPath
from biometric_sim.data import SyntheticPopulation, compute_empirical_variance_summary
from biometric_sim.metrics import aggregate_by_group, compute_roc_det_eer, expected_noisy_rates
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


def _draw_bisection_paths(axes: Axes, paths: Sequence[BisectionPath]) -> None:
    for index, path in enumerate(paths):
        axes.plot(
            *np.stack((path.start, path.outside)).T,
            color="0.45",
            linestyle="--",
            linewidth=1.2,
            zorder=0.9,
            label="Kierunki bisekcji" if index == 0 else None,
        )
    outside = np.stack([path.outside for path in paths])
    axes.scatter(*outside.T, color="tab:orange", marker="D", s=50, zorder=2, label="Punkty zewnętrzne")

    # Przy szumie decyzja zależy od konkretnego zapytania.
    midpoints = np.concatenate([path.midpoints for path in paths])
    decisions = np.concatenate([path.decisions for path in paths])
    for mask, color, label in (
        (decisions, "tab:green", "Bisekcja – akceptacja"),
        (~decisions, "tab:red", "Bisekcja – odrzucenie"),
    ):
        if mask.any():
            axes.scatter(
                *midpoints[mask].T, color=color, marker="o", s=12, linewidths=0, zorder=2, label=label
            )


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
    bisection_paths: Sequence[BisectionPath] = (),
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

    if bisection_paths:
        _draw_bisection_paths(axes, bisection_paths)

    # Kwadraty powinny być widoczne nad ostatnimi krokami bisekcji.
    if boundary_points is not None and boundary_points.size:
        axes.scatter(*boundary_points.T, color="tab:blue", marker="s", zorder=3, label="Punkty brzegowe")
    # Wyższy zorder umieszcza znacznik rzeczywistego środka nad pozostałymi punktami.
    axes.scatter(*center, color="black", marker="+", s=90, zorder=4, label="Rzeczywisty środek")
    # Estymata jest dostarczana z zewnątrz; moduł jej nie wyznacza.
    if estimate is not None:
        if bisection_paths:
            axes.scatter(
                *estimate, color="tab:purple", marker="^", s=80, zorder=3, label="Estymata środka"
            )
        else:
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
    *,
    bisection_paths: Sequence[BisectionPath] = (),
) -> Figure:
    """Zwróć wykres okręgu oraz dostarczonych punktów i estymaty.

    Środek i estymata mają kształt (2,), a zbiory punktów mają kształt (n, 2).
    Gdy podano decyzje, każda wartość logiczna odpowiada jednemu wierszowi points.
    Punkty podane bez decyzji są rysowane na szaro.
    Opcjonalne bisection_paths zawierają przebieg bisekcji zapisany przez algorytm.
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
    for path in bisection_paths:
        _validate_point(path.start, "bisection_paths.start")
        _validate_point(path.outside, "bisection_paths.outside")
        _validate_points(path.midpoints, "bisection_paths.midpoints")
        _validate_decisions(path.decisions, path.midpoints, "bisection_paths.decisions")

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
        bisection_paths=bisection_paths,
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


def _apply_clean_style(axes: Axes) -> None:
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.grid(True, alpha=0.25, linestyle="--", linewidth=0.7)


def plot_population_anisotropy(
    population: SyntheticPopulation,
    *,
    max_components_shown: int | None = None,
) -> Figure:
    """Visualize anisotropic variance spectrum and 2D PCA projection of a synthetic population."""
    if not isinstance(population, SyntheticPopulation):
        raise TypeError("population must be a SyntheticPopulation")

    dim = population.dimension
    eff_dim = int(population.metadata.get("config", {}).get("effective_dim", min(50, dim - 1)))
    summary = compute_empirical_variance_summary(population.background, eff_dim)

    figure = Figure(figsize=(14, 5.6), layout="constrained")
    ax_var, ax_pca = figure.subplots(1, 2)

    # Panel 1: Scree spectrum + cumulative variance
    spectrum = population.variance_spectrum
    n_show = min(dim, max_components_shown or min(dim, max(eff_dim * 3, 120)))
    xs = np.arange(1, n_show + 1)

    ax_var.semilogy(
        xs,
        spectrum[:n_show],
        color="#1d4ed8",
        linewidth=2.0,
        label="Wariancja teoretyczna (widmo)",
    )
    coord_vars = summary["coordinate_variances"]
    if coord_vars:
        cv = np.asarray(coord_vars[:n_show], dtype=np.float64)
        cv_norm = cv / max(float(np.sum(coord_vars)), 1e-12)
        ax_var.semilogy(
            xs,
            np.maximum(cv_norm, 1e-8),
            color="#0ea5e9",
            alpha=0.75,
            linestyle=":",
            linewidth=1.6,
            label=f"Wariancja empiryczna tła (n={population.background.shape[0]})",
        )
    ax_var.axvline(
        eff_dim,
        color="#dc2626",
        linestyle="--",
        linewidth=1.4,
        label=f"Wymiar efektywny k = {eff_dim}",
    )
    ax_var.set_xlabel("Indeks składowej / wymiaru")
    ax_var.set_ylabel("Udział wariancji (skala log)", color="#1d4ed8")
    ax_var.set_title(f"Anizotropia populacji syntetycznej ({dim}D)")
    _apply_clean_style(ax_var)

    ax_cum = ax_var.twinx()
    cum_theo = np.cumsum(spectrum)[:n_show] * 100.0
    ax_cum.plot(
        xs,
        cum_theo,
        color="#059669",
        linewidth=2.0,
        label="Skumulowana wariancja teoretyczna [%]",
    )
    pca_cum = summary["pca_cumulative_ratios"]
    if pca_cum:
        m = min(n_show, len(pca_cum))
        ax_cum.plot(
            np.arange(1, m + 1),
            np.asarray(pca_cum[:m]) * 100.0,
            color="#f59e0b",
            linestyle="--",
            linewidth=1.8,
            label="Skumulowana wariancja PCA (empir.) [%]",
        )
    ax_cum.axhline(95.0, color="#6b7280", linestyle=":", linewidth=1.1, label="Próg 95% wariancji")
    ax_cum.set_ylabel("Skumulowana wariancja [%]", color="#059669")
    ax_cum.set_ylim(0.0, 105.0)
    ax_cum.spines["top"].set_visible(False)

    h1, l1 = ax_var.get_legend_handles_labels()
    h2, l2 = ax_cum.get_legend_handles_labels()
    ax_var.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8, framealpha=0.92)

    # Panel 2: 2D PCA projection of background, impostors, genuine, template
    if population.background.shape[0] >= 2:
        mean_vec = np.mean(population.background, axis=0)
        centered_bg = population.background - mean_vec
        _, _, vt = np.linalg.svd(centered_bg, full_matrices=False)
        basis = vt[:2].T  # (d, 2)

        bg_2d = centered_bg @ basis
        ax_pca.scatter(
            bg_2d[:, 0],
            bg_2d[:, 1],
            s=14,
            alpha=0.28,
            color="#64748b",
            label=f"Tło (n={population.background.shape[0]})",
        )
        if population.impostors.shape[0] > 0:
            imp_2d = (population.impostors - mean_vec) @ basis
            ax_pca.scatter(
                imp_2d[:, 0],
                imp_2d[:, 1],
                s=14,
                alpha=0.25,
                color="#ef4444",
                marker="^",
                label=f"Impostorzy (n={population.impostors.shape[0]})",
            )
        if population.genuine.shape[0] > 0:
            gen_2d = (population.genuine - mean_vec) @ basis
            ax_pca.scatter(
                gen_2d[:, 0],
                gen_2d[:, 1],
                s=22,
                alpha=0.72,
                color="#10b981",
                marker="o",
                label=f"Autentyczne (n={population.genuine.shape[0]})",
            )
        tpl_2d = (population.template - mean_vec) @ basis
        ax_pca.scatter(
            tpl_2d[0],
            tpl_2d[1],
            s=150,
            color="#111827",
            marker="*",
            zorder=5,
            label="Ukryty szablon f",
        )

    coord_r = summary["coordinate_top_k_ratio"]
    pca_r = summary["pca_top_k_ratio"]
    subtitle = (
        f"Rzut PCA 2D | top-{eff_dim}: współrz.={coord_r * 100:.1f}%, PCA={pca_r * 100:.1f}%"
        if coord_r is not None and pca_r is not None
        else "Rzut PCA 2D populacji syntetycznej"
    )
    ax_pca.set_title(subtitle)
    ax_pca.set_xlabel("PC1")
    ax_pca.set_ylabel("PC2")
    _apply_clean_style(ax_pca)
    ax_pca.legend(loc="best", fontsize=8, framealpha=0.92)

    figure.suptitle(
        f"Diagnostyka syntetycznej populacji biometrycznej (dane syntetyczne, ||x||₂ = 1, d = {dim})",
        fontsize=12,
        fontweight="bold",
    )
    return figure


def plot_distance_distributions(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
    *,
    threshold: float,
    noise_sigma: float = 0.0,
    eer_threshold: float | None = None,
    title: str = "Rozkład odległości L2: próby autentyczne vs impostorzy (dane syntetyczne)",
) -> Figure:
    """Plot genuine vs impostor L2 distance histograms, KDEs, threshold T, and noise band."""
    gen = _finite_array(genuine_distances, "genuine_distances")
    imp = _finite_array(impostor_distances, "impostor_distances")
    t_val = _finite_float(threshold, "threshold")
    sigma = _finite_float(noise_sigma, "noise_sigma")
    if t_val <= 0.0:
        raise ValueError("threshold must be positive")
    if sigma < 0.0:
        raise ValueError("noise_sigma must be nonnegative")

    figure = Figure(figsize=(10.5, 5.4), layout="constrained")
    ax = figure.subplots()

    all_vals = np.concatenate([v for v in (gen, imp) if v.size > 0])
    if all_vals.size == 0:
        ax.set_title(title)
        return figure

    low = max(0.0, float(np.min(all_vals)) - 0.08)
    high = float(np.max(all_vals)) + 0.08
    bins = np.linspace(low, high, 42)
    grid = np.linspace(low, high, 300)

    if gen.size > 0:
        ax.hist(
            gen,
            bins=bins,
            density=True,
            alpha=0.35,
            color="#10b981",
            edgecolor="#059669",
            linewidth=0.6,
            label=f"Autentyczne (n={gen.size}, mediana={np.median(gen):.3f})",
        )
        if gen.size > 2 and float(np.std(gen)) > 1e-9:
            kde_g = gaussian_kde(gen)
            y_g = kde_g(grid)
            ax.plot(grid, y_g, color="#047857", linewidth=2.0)
            mask_frr = grid > t_val
            if np.any(mask_frr):
                ax.fill_between(
                    grid[mask_frr],
                    0,
                    y_g[mask_frr],
                    color="#f59e0b",
                    alpha=0.28,
                    label="Obszar FRR (fałszywe odrzucenia)",
                )

    if imp.size > 0:
        ax.hist(
            imp,
            bins=bins,
            density=True,
            alpha=0.35,
            color="#ef4444",
            edgecolor="#b91c1c",
            linewidth=0.6,
            label=f"Impostorzy (n={imp.size}, mediana={np.median(imp):.3f})",
        )
        if imp.size > 2 and float(np.std(imp)) > 1e-9:
            kde_i = gaussian_kde(imp)
            y_i = kde_i(grid)
            ax.plot(grid, y_i, color="#b91c1c", linewidth=2.0)
            mask_fmr = grid <= t_val
            if np.any(mask_fmr):
                ax.fill_between(
                    grid[mask_fmr],
                    0,
                    y_i[mask_fmr],
                    color="#7c3aed",
                    alpha=0.28,
                    label="Obszar FMR (fałszywe dopasowania)",
                )

    if sigma > 0.0:
        ax.axvspan(
            max(0.0, t_val - 2.0 * sigma),
            t_val + 2.0 * sigma,
            color="#3b82f6",
            alpha=0.14,
            label=f"Pasmo szumu T ± 2σ (σ={sigma:.4f})",
        )

    ax.axvline(
        t_val,
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label=f"Próg bazowy T = {t_val:.4f}",
    )
    if eer_threshold is not None:
        ax.axvline(
            eer_threshold,
            color="#6366f1",
            linestyle=":",
            linewidth=1.6,
            label=f"Próg EER = {eer_threshold:.4f}",
        )

    rates = expected_noisy_rates(gen, imp, threshold=t_val, noise_sigma=sigma)
    frr_txt = f"{rates['expected_frr'] * 100:.2f}%" if rates["expected_frr"] is not None else "n/d"
    fmr_txt = f"{rates['expected_fmr'] * 100:.2f}%" if rates["expected_fmr"] is not None else "n/d"
    ax.text(
        0.02,
        0.95,
        f"Oczekiwane przy σ={sigma:.4f}:\nFRR = {frr_txt} | FMR = {fmr_txt}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cbd5e1"},
    )

    ax.set_xlabel("Odległość euklidesowa L2 ||f - q||₂")
    ax.set_ylabel("Gęstość prawdopodobieństwa")
    ax.set_title(title)
    _apply_clean_style(ax)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.92)
    return figure


def plot_roc_det_curves(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
    *,
    threshold: float | None = None,
    noise_sigmas: Sequence[float] | None = None,
) -> Figure:
    """Plot ROC (TAR vs FMR) and DET (FRR vs FMR) curves with EER and noise overlays."""
    roc = compute_roc_det_eer(genuine_distances, impostor_distances)
    figure = Figure(figsize=(13.5, 5.5), layout="constrained")
    ax_roc, ax_det = figure.subplots(1, 2)

    # Panel 1: ROC curve
    fmr_eps = np.maximum(roc["fmr"], 1e-5)
    ax_roc.semilogx(
        fmr_eps * 100.0,
        roc["tar"] * 100.0,
        color="#1d4ed8",
        linewidth=2.2,
        label=f"σ = 0 (AUC = {roc['auc']:.4f}, EER = {roc['eer'] * 100:.2f}%)",
    )

    # Panel 2: DET curve
    frr_eps = np.maximum(roc["frr"], 1e-5)
    ax_det.loglog(
        fmr_eps * 100.0,
        frr_eps * 100.0,
        color="#1d4ed8",
        linewidth=2.2,
        label="σ = 0 (bez szumu)",
    )
    ax_det.plot([0.01, 100.0], [0.01, 100.0], color="#94a3b8", linestyle=":", linewidth=1.2, label="Linia EER (FMR = FRR)")
    ax_det.scatter(
        [max(roc["eer"], 1e-5) * 100.0],
        [max(roc["eer"], 1e-5) * 100.0],
        color="#dc2626",
        s=65,
        zorder=5,
        label=f"EER = {roc['eer'] * 100:.2f}% (T={roc['eer_threshold']:.3f})",
    )

    if noise_sigmas:
        palette = ["#f59e0b", "#ef4444", "#7c3aed", "#059669"]
        thresholds = roc["thresholds"]
        for idx, sigma in enumerate(s for s in noise_sigmas if s > 0.0):
            noisy_fmr = np.empty_like(thresholds)
            noisy_frr = np.empty_like(thresholds)
            for t_i, t_val in enumerate(thresholds):
                if t_val <= 0.0:
                    noisy_fmr[t_i] = 0.0
                    noisy_frr[t_i] = 1.0
                else:
                    rates = expected_noisy_rates(
                        genuine_distances,
                        impostor_distances,
                        threshold=float(t_val),
                        noise_sigma=float(sigma),
                    )
                    noisy_fmr[t_i] = float(rates["expected_fmr"] or 0.0)
                    noisy_frr[t_i] = float(rates["expected_frr"] or 0.0)
            color = palette[idx % len(palette)]
            ax_roc.semilogx(
                np.maximum(noisy_fmr, 1e-5) * 100.0,
                (1.0 - noisy_frr) * 100.0,
                color=color,
                linestyle="--",
                linewidth=1.6,
                label=f"σ = {sigma:.4f} (teoret.)",
            )
            ax_det.loglog(
                np.maximum(noisy_fmr, 1e-5) * 100.0,
                np.maximum(noisy_frr, 1e-5) * 100.0,
                color=color,
                linestyle="--",
                linewidth=1.6,
                label=f"σ = {sigma:.4f} (teoret.)",
            )

    if threshold is not None and threshold > 0.0:
        op = expected_noisy_rates(
            genuine_distances, impostor_distances, threshold=threshold, noise_sigma=0.0
        )
        op_fmr = max(float(op["expected_fmr"] or 0.0), 1e-5) * 100.0
        op_frr = max(float(op["expected_frr"] or 0.0), 1e-5) * 100.0
        op_tar = (1.0 - float(op["expected_frr"] or 0.0)) * 100.0
        ax_roc.scatter([op_fmr], [op_tar], color="#111827", s=80, marker="D", zorder=6, label=f"Punkt pracy T={threshold:.3f}")
        ax_det.scatter([op_fmr], [op_frr], color="#111827", s=80, marker="D", zorder=6, label=f"Punkt pracy T={threshold:.3f}")

    ax_roc.set_xlabel("FMR [%] (skala log)")
    ax_roc.set_ylabel("TAR = 1 - FRR [%]")
    ax_roc.set_ylim(-2.0, 103.0)
    ax_roc.set_title("Krzywa ROC")
    _apply_clean_style(ax_roc)
    ax_roc.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

    ax_det.set_xlabel("FMR [%] (skala log)")
    ax_det.set_ylabel("FRR [%] (skala log)")
    ax_det.set_xlim(0.01, 100.0)
    ax_det.set_ylim(0.01, 100.0)
    ax_det.set_title("Krzywa DET (kompromis FRR vs FMR)")
    _apply_clean_style(ax_det)
    ax_det.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    figure.suptitle(
        f"Ewaluacja biometryczna ROC / DET (dane syntetyczne, N_gen={genuine_distances.size}, N_imp={impostor_distances.size})",
        fontsize=12,
        fontweight="bold",
    )
    return figure


def plot_noise_defense_tradeoff(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    theoretical_curves: Sequence[Mapping[str, Any]] | None = None,
    mode: str = "dual_axis",
    log_error: bool = True,
) -> Figure:
    """Plot decision-noise defense trade-off in multiple selectable view modes.

    Supported ``mode`` values:
    - ``"dual_axis"``: Classic two-axis presentation plot (Attack L2 error vs FRR/FMR).
    - ``"panels"``: Three-panel breakdown (L2 error, break-in rate %, FRR & FMR %).
    - ``"pareto"``: Security-vs-usability Pareto scatter parameterized by ``sigma / T``.
    """
    t_val = _finite_float(threshold, "threshold")
    if t_val <= 0.0:
        raise ValueError("threshold must be positive")
    if mode not in ("dual_axis", "panels", "pareto"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    grouped = aggregate_by_group(rows, ("noise_index", "noise_sigma", "method"))
    by_method: dict[str, list[dict[str, Any]]] = {}
    for entry in grouped:
        by_method.setdefault(str(entry["method"]), []).append(entry)
    for entries in by_method.values():
        entries.sort(key=lambda item: float(item["noise_sigma"]))

    ver_rows = by_method.get("verification", [])
    alg2_rows = by_method.get("algorithm2", [])
    alg1_rows = by_method.get("algorithm1", []) or by_method.get("algorithm1_probe", [])

    n_trials = max((int(r.get("trial_index", 0)) for r in rows), default=0) + 1 if rows else 0
    dim = int(rows[0].get("dimension", 512)) if rows else 512

    if mode == "dual_axis":
        figure = Figure(figsize=(11.5, 5.8), layout="constrained")
        ax_err = figure.subplots()
        ax_rate = ax_err.twinx()

        if alg2_rows:
            xs = np.array([float(r["noise_sigma"]) for r in alg2_rows], dtype=np.float64)
            med = np.array([r["reconstruction_error_l2_median"] if r["reconstruction_error_l2_median"] is not None else np.nan for r in alg2_rows], dtype=np.float64)
            q25 = np.array([r["reconstruction_error_l2_q25"] if r["reconstruction_error_l2_q25"] is not None else np.nan for r in alg2_rows], dtype=np.float64)
            q75 = np.array([r["reconstruction_error_l2_q75"] if r["reconstruction_error_l2_q75"] is not None else np.nan for r in alg2_rows], dtype=np.float64)
            ax_err.plot(xs, med, color="#1d4ed8", marker="o", linewidth=2.3, label="Błąd ataku Alg. 2 (mediana ||f - f̂||₂)")
            ax_err.fill_between(xs, q25, q75, color="#3b82f6", alpha=0.18, label="Alg. 2 IQR (25–75%)")

        if alg1_rows:
            xs1 = np.array([float(r["noise_sigma"]) for r in alg1_rows], dtype=np.float64)
            med1 = np.array([r["reconstruction_error_l2_median"] if r["reconstruction_error_l2_median"] is not None else np.nan for r in alg1_rows], dtype=np.float64)
            ax_err.plot(xs1, med1, color="#64748b", marker="s", linestyle="-.", linewidth=1.7, label="Błąd bazowy Alg. 1 (uśrednianie)")

        ax_err.axhline(t_val, color="#111827", linestyle="--", linewidth=1.5, label=f"Próg akceptacji T = {t_val:.4f}")
        if log_error:
            ax_err.set_yscale("log")
        ax_err.set_xlabel("Odchylenie standardowe szumu decyzyjnego σ (jednostki L2)")
        ax_err.set_ylabel("Błąd rekonstrukcji ||f - f̂||₂" + (" (skala log)" if log_error else ""), color="#1d4ed8")
        _apply_clean_style(ax_err)

        if ver_rows:
            xv = np.array([float(r["noise_sigma"]) for r in ver_rows], dtype=np.float64)
            frr = np.array([(r["frr"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            fmr = np.array([(r["fmr"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            frr_lo = np.array([(r["frr_ci95_low"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            frr_hi = np.array([(r["frr_ci95_high"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            fmr_lo = np.array([(r["fmr_ci95_low"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            fmr_hi = np.array([(r["fmr_ci95_high"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            ax_rate.errorbar(
                xv,
                frr,
                yerr=[np.maximum(0.0, frr - frr_lo), np.maximum(0.0, frr_hi - frr)],
                color="#dc2626",
                marker="^",
                linewidth=2.0,
                capsize=3,
                label="FRR empiryczne [%] (95% CI)",
            )
            ax_rate.errorbar(
                xv,
                fmr,
                yerr=[np.maximum(0.0, fmr - fmr_lo), np.maximum(0.0, fmr_hi - fmr)],
                color="#f59e0b",
                marker="D",
                linewidth=2.0,
                capsize=3,
                label="FMR empiryczne [%] (95% CI)",
            )

        if theoretical_curves:
            xt = np.array([float(c["noise_sigma"]) for c in theoretical_curves], dtype=np.float64)
            t_frr = np.array([(c["expected_frr"] or 0.0) * 100.0 for c in theoretical_curves], dtype=np.float64)
            t_fmr = np.array([(c["expected_fmr"] or 0.0) * 100.0 for c in theoretical_curves], dtype=np.float64)
            ax_rate.plot(xt, t_frr, color="#dc2626", linestyle=":", linewidth=1.4, alpha=0.8, label="FRR teoretyczne Φ((d-T)/σ)")
            ax_rate.plot(xt, t_fmr, color="#f59e0b", linestyle=":", linewidth=1.4, alpha=0.8, label="FMR teoretyczne Φ((T-d)/σ)")

        ax_rate.set_ylabel("Wskaźniki błędów systemu FRR / FMR [%]", color="#dc2626")
        ax_rate.set_ylim(bottom=-1.0)
        ax_rate.spines["top"].set_visible(False)

        # Secondary top axis showing relative noise sigma / T
        sec_ax = ax_err.secondary_xaxis(
            "top",
            functions=(lambda s: s / t_val, lambda ratio: ratio * t_val),
        )
        sec_ax.set_xlabel("Względny poziom szumu σ / T")

        h1, l1 = ax_err.get_legend_handles_labels()
        h2, l2 = ax_rate.get_legend_handles_labels()
        figure.legend(
            h1 + h2,
            l1 + l2,
            loc="outside lower center",
            ncol=3,
            fontsize=8.3,
            framealpha=0.95,
        )
        figure.suptitle(
            f"Skuteczność obrony szumem decyzyjnym T + ε (dane syntetyczne, d={dim}, próby={n_trials}, T={t_val:.4f})",
            fontsize=11.5,
            fontweight="bold",
        )
        return figure

    if mode == "panels":
        figure = Figure(figsize=(14.5, 4.8), layout="constrained")
        ax1, ax2, ax3 = figure.subplots(1, 3, sharex=True)

        # Panel 1: L2 error
        for label, series, color, marker in (
            ("Atak Alg. 2 (bisekcja + solve)", alg2_rows, "#1d4ed8", "o"),
            ("Baza Alg. 1 (uśrednianie)", alg1_rows, "#64748b", "s"),
        ):
            if not series:
                continue
            xs = np.array([float(r["noise_sigma"]) / t_val for r in series], dtype=np.float64)
            med = np.array([r["reconstruction_error_l2_median"] if r["reconstruction_error_l2_median"] is not None else np.nan for r in series], dtype=np.float64)
            q25 = np.array([r["reconstruction_error_l2_q25"] if r["reconstruction_error_l2_q25"] is not None else np.nan for r in series], dtype=np.float64)
            q75 = np.array([r["reconstruction_error_l2_q75"] if r["reconstruction_error_l2_q75"] is not None else np.nan for r in series], dtype=np.float64)
            ax1.plot(xs, med, color=color, marker=marker, linewidth=2.0, label=label)
            ax1.fill_between(xs, q25, q75, color=color, alpha=0.16)
        ax1.axhline(t_val, color="#111827", linestyle="--", linewidth=1.4, label=f"Próg T={t_val:.3f}")
        if log_error:
            ax1.set_yscale("log")
        ax1.set_title("1. Błąd rekonstrukcji ||f - f̂||₂")
        ax1.set_xlabel("Szum względny σ / T")
        ax1.set_ylabel("Błąd L2")
        _apply_clean_style(ax1)
        ax1.legend(loc="best", fontsize=8)

        # Panel 2: Attack break-in rate
        for label, series, color, marker in (
            ("Atak Alg. 2", alg2_rows, "#1d4ed8", "o"),
            ("Baza Alg. 1", alg1_rows, "#64748b", "s"),
        ):
            if not series:
                continue
            xs = np.array([float(r["noise_sigma"]) / t_val for r in series], dtype=np.float64)
            rate = np.array([(r["within_threshold_rate"] or 0.0) * 100.0 for r in series], dtype=np.float64)
            ax2.plot(xs, rate, color=color, marker=marker, linewidth=2.0, label=label)
        ax2.set_title("2. Skuteczność włamania (||f - f̂||₂ ≤ T)")
        ax2.set_xlabel("Szum względny σ / T")
        ax2.set_ylabel("Odsetek udanych włamań [%]")
        ax2.set_ylim(-5.0, 105.0)
        _apply_clean_style(ax2)
        ax2.legend(loc="best", fontsize=8)

        # Panel 3: FRR & FMR
        if ver_rows:
            xv = np.array([float(r["noise_sigma"]) / t_val for r in ver_rows], dtype=np.float64)
            frr = np.array([(r["frr"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            fmr = np.array([(r["fmr"] or 0.0) * 100.0 for r in ver_rows], dtype=np.float64)
            ax3.plot(xv, frr, color="#dc2626", marker="^", linewidth=2.0, label="FRR empiryczne [%]")
            ax3.plot(xv, fmr, color="#f59e0b", marker="D", linewidth=2.0, label="FMR empiryczne [%]")
        if theoretical_curves:
            xt = np.array([float(c["noise_sigma"]) / t_val for c in theoretical_curves], dtype=np.float64)
            ax3.plot(xt, [(c["expected_frr"] or 0.0) * 100.0 for c in theoretical_curves], color="#dc2626", linestyle=":", linewidth=1.4, label="FRR teoret.")
            ax3.plot(xt, [(c["expected_fmr"] or 0.0) * 100.0 for c in theoretical_curves], color="#f59e0b", linestyle=":", linewidth=1.4, label="FMR teoret.")
        ax3.set_title("3. Koszt użyteczności (FRR i FMR)")
        ax3.set_xlabel("Szum względny σ / T")
        ax3.set_ylabel("Wskaźnik błędu [%]")
        ax3.set_ylim(bottom=-1.0)
        _apply_clean_style(ax3)
        ax3.legend(loc="best", fontsize=8)

        figure.suptitle(
            f"Rozbicie 3-panelowe obrony szumem T + ε (dane syntetyczne, d={dim}, próby={n_trials}, T={t_val:.4f})",
            fontsize=11.5,
            fontweight="bold",
        )
        return figure

    # mode == "pareto": Security vs Usability trade-off frontier
    figure = Figure(figsize=(9.5, 5.6), layout="constrained")
    ax = figure.subplots()
    ver_by_idx = {int(r["noise_index"]): r for r in ver_rows}
    alg_by_idx = {int(r["noise_index"]): r for r in alg2_rows}
    common_idxs = sorted(set(ver_by_idx).intersection(alg_by_idx))

    if common_idxs:
        usability_cost = np.array(
            [((ver_by_idx[i]["frr"] or 0.0) + (ver_by_idx[i]["fmr"] or 0.0)) * 100.0 for i in common_idxs],
            dtype=np.float64,
        )
        attack_error = np.array(
            [alg_by_idx[i]["reconstruction_error_l2_median"] or np.nan for i in common_idxs],
            dtype=np.float64,
        )
        ratios = np.array([float(ver_by_idx[i]["noise_sigma"]) / t_val for i in common_idxs], dtype=np.float64)

        ax.plot(usability_cost, attack_error, color="#94a3b8", linestyle="--", linewidth=1.3, zorder=2)
        scatter = ax.scatter(
            usability_cost,
            attack_error,
            c=ratios,
            cmap="viridis",
            s=95,
            edgecolors="#111827",
            linewidth=0.8,
            zorder=4,
        )
        for idx, (cost, err, ratio) in enumerate(zip(usability_cost, attack_error, ratios)):
            if np.isfinite(err):
                y_off = 9 if idx % 2 == 0 else -15
                ax.annotate(
                    f"σ/T={ratio:.3f}" if ratio < 0.05 and ratio > 0 else f"σ/T={ratio:.2f}",
                    (cost, err),
                    textcoords="offset points",
                    xytext=(6, y_off),
                    fontsize=8.2,
                )
        cbar = figure.colorbar(scatter, ax=ax)
        cbar.set_label("Względny poziom szumu σ / T")

    ax.axhline(t_val, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Próg T = {t_val:.4f} (powyżej = atak zablokowany)")
    if log_error:
        ax.set_yscale("log")
    ax.set_xlabel("Łączny koszt użyteczności systemu: FRR + FMR [%]")
    ax.set_ylabel("Mediana błędu ataku Alg. 2 ||f - f̂||₂" + (" (skala log)" if log_error else ""))
    ax.set_title(f"Krzywa Pareto: bezpieczeństwo vs użyteczność (dane syntetyczne, d={dim}, próby={n_trials})")
    _apply_clean_style(ax)
    ax.legend(loc="lower right", fontsize=8.5)
    return figure


def plot_baseline_comparison_512d(
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
) -> Figure:
    """Plot query-count vs L2 reconstruction error comparing Algorithm 1 vs Algorithm 2."""
    t_val = _finite_float(threshold, "threshold")
    if t_val <= 0.0:
        raise ValueError("threshold must be positive")

    grouped = aggregate_by_group(rows, ("method",))
    alg1_points = [g for g in grouped if str(g["method"]).startswith("algorithm1")]
    alg1_points.sort(key=lambda item: float(item["query_count_mean"] or 0.0))
    alg2_points = [g for g in grouped if str(g["method"]) == "algorithm2"]

    figure = Figure(figsize=(10.2, 5.4), layout="constrained")
    ax = figure.subplots()

    if alg1_points:
        q1 = np.array([float(g["query_count_mean"] or 0.0) for g in alg1_points], dtype=np.float64)
        e1_med = np.array([float(g["reconstruction_error_l2_median"] or np.nan) for g in alg1_points], dtype=np.float64)
        e1_q25 = np.array([float(g["reconstruction_error_l2_q25"] or np.nan) for g in alg1_points], dtype=np.float64)
        e1_q75 = np.array([float(g["reconstruction_error_l2_q75"] or np.nan) for g in alg1_points], dtype=np.float64)
        ax.plot(q1, e1_med, color="#f59e0b", marker="s", linewidth=2.2, label="Algorithm 1 — naiwne uśrednianie (mediana + IQR)")
        ax.fill_between(q1, e1_q25, e1_q75, color="#f59e0b", alpha=0.2)

    if alg2_points:
        g2 = alg2_points[0]
        q2 = float(g2["query_count_mean"] or 0.0)
        e2 = float(g2["reconstruction_error_l2_median"] or np.nan)
        ax.scatter(
            [q2],
            [e2],
            color="#1d4ed8",
            s=140,
            marker="*",
            zorder=6,
            label=f"Algorithm 2 — bisekcja + układ liniowy (Q≈{int(round(q2))}, błąd={e2:.2e})",
        )
        if np.isfinite(e2):
            ax.annotate(
                f"Alg. 2: {e2:.2e}\n({int(round(q2))} zapytań)",
                (q2, e2),
                textcoords="offset points",
                xytext=(-95, 16),
                fontsize=8.8,
                arrowprops={"arrowstyle": "->", "color": "#1d4ed8"},
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "#eff6ff", "edgecolor": "#93c5fd"},
            )

    ax.axhline(t_val, color="#dc2626", linestyle="--", linewidth=1.6, label=f"Próg akceptacji T = {t_val:.4f}")
    ax.set_yscale("log")
    ax.set_xlabel("Liczba zapytań do wyroczni (query_count)")
    ax.set_ylabel("Błąd rekonstrukcji ||f - f̂||₂ (skala log)")
    dim = int(rows[0].get("dimension", 512)) if rows else 512
    n_trials = max((int(r.get("trial_index", 0)) for r in rows), default=0) + 1 if rows else 0
    ax.set_title(
        f"Porównanie dokładności w {dim}D: uśrednianie (Alg. 1) vs atak bazowy (Alg. 2) — dane syntetyczne (próby={n_trials})"
    )
    _apply_clean_style(ax)
    ax.legend(loc="best", fontsize=8.8, framealpha=0.92)
    return figure


def plot_person_b_dashboard(run: Any) -> Figure:
    """Create a 2x2 executive summary dashboard combining all Person B modules."""
    figure = Figure(figsize=(15, 10), layout="constrained")
    (ax_pop, ax_dist), (ax_err, ax_rates) = figure.subplots(2, 2)

    t_val = float(run.config.threshold)
    dim = int(run.config.dimension)
    diagnostics = getattr(run, "diagnostics", {}) or {}
    first_pop = diagnostics.get("first_population")
    gen_d = diagnostics.get("genuine_distances")
    imp_d = diagnostics.get("impostor_distances")
    theo = diagnostics.get("theoretical_curves")

    # (1,1) Anisotropy spectrum
    if first_pop is not None:
        eff_dim = int(first_pop.metadata.get("config", {}).get("effective_dim", min(50, dim - 1)))
        n_show = min(dim, max(eff_dim * 2, 100))
        xs = np.arange(1, n_show + 1)
        ax_pop.semilogy(xs, first_pop.variance_spectrum[:n_show], color="#1d4ed8", linewidth=2.0, label="Widmo wariancji")
        ax_pop.axvline(eff_dim, color="#dc2626", linestyle="--", linewidth=1.3, label=f"k = {eff_dim} (95% wariancji)")
        ax_pop_r = ax_pop.twinx()
        ax_pop_r.plot(xs, np.cumsum(first_pop.variance_spectrum)[:n_show] * 100.0, color="#059669", linewidth=1.8, label="Skumulowana [%]")
        ax_pop_r.set_ylabel("Skumulowana [%]", color="#059669")
        ax_pop_r.set_ylim(0, 105)
        ax_pop_r.spines["top"].set_visible(False)
        ax_pop.set_title(f"A. Anizotropia przestrzeni cech ({dim}D)")
        ax_pop.set_xlabel("Indeks wymiaru")
        ax_pop.set_ylabel("Wariancja (log)")
        _apply_clean_style(ax_pop)
        h1, l1 = ax_pop.get_legend_handles_labels()
        h2, l2 = ax_pop_r.get_legend_handles_labels()
        ax_pop.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    else:
        ax_pop.text(0.5, 0.5, "Brak danych populacji w pamięci", ha="center", va="center")
        ax_pop.set_title("A. Anizotropia przestrzeni cech")

    # (1,2) Genuine vs Impostor distances
    if gen_d is not None and imp_d is not None and len(gen_d) > 0 and len(imp_d) > 0:
        low = max(0.0, float(min(np.min(gen_d), np.min(imp_d))) - 0.05)
        high = float(max(np.max(gen_d), np.max(imp_d))) + 0.05
        bins = np.linspace(low, high, 36)
        ax_dist.hist(gen_d, bins=bins, density=True, alpha=0.45, color="#10b981", label=f"Autentyczne (n={len(gen_d)})")
        ax_dist.hist(imp_d, bins=bins, density=True, alpha=0.45, color="#ef4444", label=f"Impostorzy (n={len(imp_d)})")
        ax_dist.axvline(t_val, color="#111827", linestyle="--", linewidth=1.8, label=f"Próg T = {t_val:.4f}")
        ax_dist.set_title("B. Rozkład odległości L2 i kalibracja progu")
        ax_dist.set_xlabel("Odległość ||f - q||₂")
        ax_dist.set_ylabel("Gęstość")
        _apply_clean_style(ax_dist)
        ax_dist.legend(loc="best", fontsize=8)
    else:
        ax_dist.text(0.5, 0.5, "Brak zapisanych dystansów próbek", ha="center", va="center")
        ax_dist.set_title("B. Rozkład odległości L2")

    grouped = aggregate_by_group(run.rows, ("noise_index", "noise_sigma", "method"))
    by_method: dict[str, list[dict[str, Any]]] = {}
    for g in grouped:
        by_method.setdefault(str(g["method"]), []).append(g)
    for vals in by_method.values():
        vals.sort(key=lambda item: float(item["noise_sigma"]))

    # (2,1) Attack error & break-in rate
    alg2_rows = by_method.get("algorithm2", [])
    alg1_rows = by_method.get("algorithm1", []) or by_method.get("algorithm1_probe", [])
    if alg2_rows:
        xs = np.array([float(r["noise_sigma"]) / t_val for r in alg2_rows], dtype=np.float64)
        med = np.array([r["reconstruction_error_l2_median"] if r["reconstruction_error_l2_median"] is not None else np.nan for r in alg2_rows], dtype=np.float64)
        ax_err.semilogy(xs, med, color="#1d4ed8", marker="o", linewidth=2.1, label="Alg. 2 (błąd L2)")
    if alg1_rows:
        xs1 = np.array([float(r["noise_sigma"]) / t_val for r in alg1_rows], dtype=np.float64)
        med1 = np.array([r["reconstruction_error_l2_median"] if r["reconstruction_error_l2_median"] is not None else np.nan for r in alg1_rows], dtype=np.float64)
        ax_err.semilogy(xs1, med1, color="#64748b", marker="s", linestyle="-.", linewidth=1.7, label="Alg. 1 (uśrednianie)")
    ax_err.axhline(t_val, color="#111827", linestyle="--", linewidth=1.4, label=f"T = {t_val:.4f}")
    ax_err.set_title("C. Degradacja ataku rekonstrukcyjnego vs szum")
    ax_err.set_xlabel("Szum względny σ / T")
    ax_err.set_ylabel("Błąd ||f - f̂||₂ (skala log)")
    _apply_clean_style(ax_err)
    ax_err.legend(loc="best", fontsize=8)

    # (2,2) FRR & FMR vs sigma
    ver_rows = by_method.get("verification", [])
    if ver_rows:
        xv = np.array([float(r["noise_sigma"]) / t_val for r in ver_rows], dtype=np.float64)
        ax_rates.plot(xv, [(r["frr"] or 0.0) * 100.0 for r in ver_rows], color="#dc2626", marker="^", linewidth=2.0, label="FRR empiryczne [%]")
        ax_rates.plot(xv, [(r["fmr"] or 0.0) * 100.0 for r in ver_rows], color="#f59e0b", marker="D", linewidth=2.0, label="FMR empiryczne [%]")
    if theo:
        xt = np.array([float(c["noise_sigma"]) / t_val for c in theo], dtype=np.float64)
        ax_rates.plot(xt, [(c["expected_frr"] or 0.0) * 100.0 for c in theo], color="#dc2626", linestyle=":", linewidth=1.4, label="FRR teoret.")
        ax_rates.plot(xt, [(c["expected_fmr"] or 0.0) * 100.0 for c in theo], color="#f59e0b", linestyle=":", linewidth=1.4, label="FMR teoret.")
    if alg2_rows:
        xa = np.array([float(r["noise_sigma"]) / t_val for r in alg2_rows], dtype=np.float64)
        ax_rates.plot(xa, [(r["within_threshold_rate"] or 0.0) * 100.0 for r in alg2_rows], color="#1d4ed8", linestyle="--", marker="o", linewidth=1.6, label="Skuteczność włamania Alg. 2 [%]")
    ax_rates.set_title("D. Kompromis użyteczności (FRR / FMR) i włamań")
    ax_rates.set_xlabel("Szum względny σ / T")
    ax_rates.set_ylabel("Odsetek [%]")
    ax_rates.set_ylim(-3.0, 105.0)
    _apply_clean_style(ax_rates)
    ax_rates.legend(loc="best", fontsize=8)

    figure.suptitle(
        f"Podsumowanie Modułów 2 i 3 (Osoba B) — dane syntetyczne | d={dim}, T={t_val:.4f}, próby={run.trial_count}, seed={run.config.random_seed}",
        fontsize=13,
        fontweight="bold",
    )
    return figure


def _plot_error_line(
    ax: Axes, groups: Sequence[Mapping[str, Any]], x: Sequence[float], *, band_alpha: float, **style: Any
) -> None:
    """Narysuj medianę błędu i pasmo między kwartylami."""
    # dtype=float zamienia None (nieudany atak) na NaN, czyli przerwę w linii.
    median, q25, q75 = (
        np.array([g[f"reconstruction_error_l2_{name}"] for g in groups], dtype=float)
        for name in ("median", "q25", "q75")
    )
    ax.plot(x, median, linewidth=2, **style)
    ax.fill_between(x, q25, q75, color=style["color"], alpha=band_alpha)


def _point_count(group: Mapping[str, Any]) -> int:
    """Odczytaj n z nazwy metody, np. pca_m64_n520."""
    return int(group["method"].rsplit("_n", 1)[1])


def plot_attack_comparison_2d(
    center: np.ndarray,
    radius: float,
    start: np.ndarray,
    boundary_clean: np.ndarray,
    estimate_clean: np.ndarray,
    boundary_noisy: np.ndarray,
    estimate_noisy: np.ndarray,
    *,
    noise_sigma: float,
) -> Figure:
    """Wykres 1: Algorithm 2 w 2D bez szumu i z szumem progu."""
    figure = Figure(figsize=(15, 6), layout="constrained")
    panels = figure.subplots(1, 2, sharex=True, sharey=True)
    noisy_title = f"Z szumem (σ = {noise_sigma:.3g}, σ/T = {noise_sigma / radius:.2f})"
    variants = (
        ("Bez szumu (σ = 0)", boundary_clean, estimate_clean),
        (noisy_title, boundary_noisy, estimate_noisy),
    )
    for axes, (title, boundary, estimate) in zip(panels, variants):
        for index, point in enumerate(boundary):
            axes.plot(
                [start[0], point[0]],
                [start[1], point[1]],
                color="0.6",
                linewidth=1.0,
                label="Strzał bisekcji" if index == 0 else None,
            )
        axes.scatter(*start, color="tab:green", marker="o", s=60, zorder=4, label="Punkt startowy c")
        error = np.linalg.norm(estimate - center)
        _draw_geometry_2d(
            axes,
            center,
            radius,
            None,
            None,
            title=f"{title}\nbłąd ||f - f̂||₂ = {error:.2e}",
            boundary_points=boundary,
            estimate=estimate,
        )
    figure.suptitle("Wykres 1. Geometria ataku 1-bitowego w 2D (dane syntetyczne)")
    return figure


def plot_query_efficiency(rows: Sequence[Mapping[str, Any]], *, threshold: float) -> Figure:
    """Wykres 2: błąd rekonstrukcji a liczba zapytań do wyroczni."""
    groups = sorted(aggregate_by_group(rows, ("method",)), key=lambda g: g["query_count_mean"])
    figure = Figure(figsize=(10.5, 6), layout="constrained")
    ax = figure.subplots()

    for prefix, label, color, marker in (
        ("algorithm1", "Alg. 1: uśrednianie zaakceptowanych próbek", "tab:orange", "s"),
        ("lstsq", "LSQ: n < d+1 punktów brzegowych", "tab:blue", "o"),
        ("pca", "PCA: bisekcja w m składowych (n = m+1)", "tab:green", "D"),
    ):
        series = [g for g in groups if g["method"].startswith(prefix)]
        queries = [g["query_count_mean"] for g in series]
        _plot_error_line(ax, series, queries, band_alpha=0.15, color=color, marker=marker, label=label)

    for group in groups:
        position = (group["query_count_mean"], group["reconstruction_error_l2_median"])
        if group["method"] == "algorithm2":
            ax.scatter(
                *position,
                color="tab:red",
                marker="*",
                s=220,
                zorder=5,
                label="Alg. 2: d+1 punktów, dokładny układ",
            )
        elif group["method"].startswith("pca"):
            m = group["method"].split("_")[1][1:]
            ax.annotate(
                f"m={m}", position, textcoords="offset points", xytext=(6, 6), fontsize=8, color="tab:green"
            )

    ax.axhline(
        threshold, color="black", linestyle="--", linewidth=1.2, label=f"Próg akceptacji T = {threshold:.3f}"
    )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Liczba zapytań do wyroczni (skala log)")
    ax.set_ylabel("Błąd rekonstrukcji ||f - f̂||₂ (skala log)")
    trials = len({row["trial_index"] for row in rows})
    ax.set_title(
        f"Wykres 2. Dokładność ataków w {rows[0]['dimension']}D, σ = 0 "
        f"(dane syntetyczne, mediana i IQR z {trials} prób)"
    )
    _apply_clean_style(ax)
    ax.legend(loc="lower left", fontsize=9)
    return figure


def plot_lsq_noise_race(rows: Sequence[Mapping[str, Any]], *, threshold: float) -> Figure:
    """Wykres 4: błąd LSQ a liczba punktów brzegowych, osobna linia dla każdego σ."""
    groups = aggregate_by_group(rows, ("noise_sigma", "method"))
    sigmas = sorted({g["noise_sigma"] for g in groups})
    colors = matplotlib.colormaps["viridis"](np.linspace(0.0, 0.85, len(sigmas)))
    dimension = rows[0]["dimension"]
    trials = len({row["trial_index"] for row in rows})

    figure = Figure(figsize=(14, 5.8), layout="constrained")
    ax_full, ax_pca = figure.subplots(1, 2, sharey=True)
    for ax, prefix in ((ax_full, "lstsq"), (ax_pca, "pca")):
        family = sorted((g for g in groups if g["method"].startswith(prefix)), key=_point_count)
        for sigma, color in zip(sigmas, colors):
            series = [g for g in family if g["noise_sigma"] == sigma]
            points = [_point_count(g) for g in series]
            label = f"σ/T = {sigma / threshold:.2f}"
            _plot_error_line(ax, series, points, band_alpha=0.12, color=color, marker="o", label=label)
        square = _point_count(family[0])
        ax.axvline(square, color="0.5", linestyle=":", linewidth=1.2, label=f"układ kwadratowy (n = {square})")
        ax.axhline(threshold, color="black", linestyle="--", linewidth=1.2, label=f"Próg T = {threshold:.3f}")
        ax.set_yscale("log")
        ax.set_xlabel("Liczba punktów brzegowych n (zapytania ≈ n · kroki bisekcji)")
        _apply_clean_style(ax)
        ax.legend(loc="upper right", fontsize=8.5)

    m = family[0]["method"].split("_")[1][1:]
    ax_full.set_title(f"lstsq w pełnej przestrzeni ({dimension} niewiadomych)")
    ax_pca.set_title(f"lstsq w podprzestrzeni PCA (m = {m})")
    ax_full.set_ylabel("Błąd rekonstrukcji ||f - f̂||₂ (skala log)")
    figure.suptitle(
        "Wykres 4. Nadmiarowe punkty brzegowe przeciw szumowi decyzyjnemu T + ε "
        f"(dane syntetyczne, d = {dimension}, mediana i IQR z {trials} prób)"
    )
    return figure
