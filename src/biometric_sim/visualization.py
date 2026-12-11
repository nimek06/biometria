"""Matplotlib plotting helpers for all 4 project charts (Modules 1 and 6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

from biometric_sim.attacks import AttackResult
from biometric_sim.experiments import Geometry2DResults


def _draw_2d_panel(
    ax: plt.Axes,
    true_f: np.ndarray,
    threshold: float,
    result: AttackResult,
    title: str,
) -> None:
    circle = Circle(
        (float(true_f[0]), float(true_f[1])),
        threshold,
        fill=True,
        facecolor="#dbeafe",
        edgecolor="#2563eb",
        linewidth=2.0,
        alpha=0.55,
        label=f"Obszar akceptacji (T={threshold:.2f})",
    )
    ax.add_patch(circle)

    c = result.start_point
    ax.scatter([c[0]], [c[1]], color="#16a34a", s=65, zorder=5, label="Start c (TAK)")

    # Rays and bisection traces
    for idx, q in enumerate(result.boundary_points):
        ax.plot(
            [c[0], q[0]],
            [c[1], q[1]],
            color="#64748b",
            linestyle="--",
            linewidth=1.1,
            alpha=0.8,
            label="Promienie bisekcji" if idx == 0 else None,
        )
        if result.bisection_traces is not None and idx < len(result.bisection_traces):
            trace = result.bisection_traces[idx]
            ax.scatter(
                trace[:, 0],
                trace[:, 1],
                color="#94a3b8",
                s=10,
                alpha=0.55,
                zorder=3,
            )

    ax.scatter(
        result.boundary_points[:, 0],
        result.boundary_points[:, 1],
        color="#f59e0b",
        edgecolor="#78350f",
        s=55,
        zorder=6,
        label="Punkty brzegowe q_i",
    )
    ax.scatter(
        [true_f[0]],
        [true_f[1]],
        color="#dc2626",
        marker="x",
        s=110,
        linewidths=2.5,
        zorder=7,
        label="Prawdziwy szablon f",
    )
    est = result.estimate
    err = float(np.linalg.norm(true_f - est))
    ax.scatter(
        [est[0]],
        [est[1]],
        facecolors="none",
        edgecolors="#111827",
        marker="o",
        s=140,
        linewidths=2.0,
        zorder=8,
        label=f"Rekonstrukcja f_hat (błąd={err:.4f})",
    )

    pad = threshold * 1.45
    ax.set_xlim(float(true_f[0]) - pad, float(true_f[0]) + pad)
    ax.set_ylim(float(true_f[1]) - pad, float(true_f[1]) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.set_xlabel("Wymiar 1 (dane syntetyczne)")
    ax.set_ylabel("Wymiar 2 (dane syntetyczne)")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)


def plot_2d_geometry(
    results: Geometry2DResults,
    save_path: Path | str | None = None,
) -> Figure:
    """Chart 1: 2D geometry of base attack without noise vs with decision noise."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=150)
    _draw_2d_panel(
        axes[0],
        results.true_template,
        results.threshold,
        results.clean_result,
        "Bez obrony (sigma = 0)",
    )
    _draw_2d_panel(
        axes[1],
        results.true_template,
        results.threshold,
        results.noisy_result,
        f"Z obroną szumem (sigma = {results.noisy_sigma:.3f})",
    )
    fig.suptitle(
        "Wykres 1: Geometria 1-bitowego ataku rekonstrukcyjnego w 2D (dane syntetyczne)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_512d_comparison(
    experiment_output: dict[str, Any],
    save_path: Path | str | None = None,
) -> Figure:
    """Chart 2: 512D reconstruction error (log scale) vs oracle query count."""
    records = experiment_output["records"]
    cfg = experiment_output["config"]
    threshold = float(cfg["calibrated_threshold"])

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)

    style_map = {
        "averaging": ("Uśrednianie (Alg. 1)", "#64748b", "o", "-"),
        "lsq_low_budget": ("Aproksymacja LSQ (niski budżet)", "#ea580c", "s", "--"),
        "pca": ("Wiedza a priori (PCA)", "#16a34a", "^", "-."),
        "base_geometric": ("Atak bazowy 512D (Alg. 2)", "#2563eb", "*", ""),
    }

    for family, (label, color, marker, linestyle) in style_map.items():
        subset = [r for r in records if r["family"] == family]
        if not subset:
            continue
        subset.sort(key=lambda r: r["query_count"])
        xs = [r["query_count"] for r in subset]
        ys = [max(r["reconstruction_error"], 1e-12) for r in subset]
        if linestyle:
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=linestyle, linewidth=2.0, markersize=7)
        else:
            ax.scatter(xs, ys, label=label, color=color, marker=marker, s=160, zorder=6)

        for r in subset:
            if family in ("pca", "lsq_low_budget"):
                ax.annotate(
                    f"{r['param']}",
                    (r["query_count"], max(r["reconstruction_error"], 1e-12)),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                    color=color,
                )

    ax.axhline(
        threshold,
        color="#dc2626",
        linestyle=":",
        linewidth=1.6,
        label=f"Próg akceptacji T = {threshold:.3f} (FMR={cfg['target_fmr']:.1%})",
    )
    ax.set_yscale("log")
    ax.set_xlabel("Liczba zapytań do wyroczni (query_count)")
    ax.set_ylabel("Błąd rekonstrukcji ||f - f_hat||_2 (skala log)")
    ax.set_title(
        f"Wykres 2: Porównanie dokładności w {cfg['dimension']}D "
        f"(dane syntetyczne, N_imp={cfg['n_impostors']})"
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_noise_defense(
    experiment_output: dict[str, Any],
    save_path: Path | str | None = None,
) -> Figure:
    """Chart 3: Dual-axis trade-off between attack error and biometric FRR/FMR vs sigma."""
    records = experiment_output["records"]
    cfg = experiment_output["config"]

    sigmas = [r["sigma_ratio"] for r in records]
    mean_err = [r["mean_reconstruction_error"] for r in records]
    frr = [r["frr"] * 100.0 for r in records]
    fmr = [r["fmr"] * 100.0 for r in records]

    fig, ax1 = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    color_err = "#2563eb"
    l1 = ax1.plot(
        sigmas,
        mean_err,
        color=color_err,
        marker="o",
        linewidth=2.2,
        label="Błąd rekonstrukcji ||f - f_hat||_2",
    )
    ax1.axhline(
        float(cfg["threshold"]),
        color=color_err,
        linestyle=":",
        alpha=0.6,
        label=f"Próg T = {cfg['threshold']:.3f}",
    )
    ax1.set_xlabel("Poziom szumu decyzyjnego sigma / T")
    ax1.set_ylabel("Błąd rekonstrukcji ||f - f_hat||_2", color=color_err)
    ax1.tick_params(axis="y", labelcolor=color_err)
    ax1.grid(True, linestyle=":", alpha=0.5)

    ax2 = ax1.twinx()
    l2 = ax2.plot(
        sigmas,
        frr,
        color="#dc2626",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="FRR (%)",
    )
    l3 = ax2.plot(
        sigmas,
        fmr,
        color="#16a34a",
        marker="^",
        linestyle="-.",
        linewidth=2.0,
        label="FMR (%)",
    )
    ax2.set_ylabel("Wskaźniki błędów biometrycznych FRR / FMR (%)")

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left", fontsize=9)
    ax1.set_title(
        f"Wykres 3: Skuteczność obrony szumem T + eps vs FRR/FMR "
        f"(dane syntetyczne, d={cfg['dimension']}, próby={cfg['n_attack_trials']})"
    )
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig


def plot_arms_race(
    experiment_output: dict[str, Any],
    save_path: Path | str | None = None,
) -> Figure:
    """Chart 4: Arms race — overdetermined LSQ error vs number of boundary points under noise."""
    records = experiment_output["records"]
    cfg = experiment_output["config"]
    threshold = float(cfg["calibrated_threshold"])

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=150)
    sigma_ratios = sorted({r["sigma_ratio"] for r in records})
    colors = ["#2563eb", "#ea580c", "#7c3aed", "#16a34a"]

    for idx, ratio in enumerate(sigma_ratios):
        subset = sorted(
            [r for r in records if r["sigma_ratio"] == ratio],
            key=lambda r: r["n_boundary_points"],
        )
        xs = [r["n_boundary_points"] for r in subset]
        ys = [r["reconstruction_error"] for r in subset]
        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=f"Szum sigma = {ratio:.2f} * T",
        )

    ax.axhline(
        threshold,
        color="#dc2626",
        linestyle=":",
        linewidth=1.8,
        label=f"Próg akceptacji T = {threshold:.3f}",
    )
    ax.axvline(
        int(cfg["dimension"]) + 1,
        color="#64748b",
        linestyle="--",
        linewidth=1.3,
        label=f"Granica układu kwadratowego (d+1={int(cfg['dimension']) + 1})",
    )
    ax.set_xlabel("Liczba punktów brzegowych w układzie nadokreślonym LSQ")
    ax.set_ylabel("Błąd rekonstrukcji ||f - f_hat||_2")
    ax.set_title(
        f"Wykres 4: Wyścig zbrojeń — nadokreślone LSQ vs zaszumiony próg "
        f"(dane syntetyczne, d={cfg['dimension']})"
    )
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight")
    return fig
