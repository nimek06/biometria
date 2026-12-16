"""Metrics for reconstruction error, simulated acceptance behavior, and calibration.

Implements the metric contract defined in INTERFACES.md:
- FRR (False Reject Rate) and FMR (False Match Rate) with explicit counts and
  ``None`` on zero denominators.
- L2 reconstruction error ``||f - f_hat||_2`` and base-threshold containment.
- Pooled aggregation over summed numerators and denominators (never unweighted
  averages of per-trial ratios).
- Threshold calibration on a separate synthetic impostor set at ``noise_sigma = 0``.
- ROC/DET/EER curves and closed-form analytical FRR/FMR under Gaussian decision noise.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from typing import Any

import numpy as np
from scipy.special import ndtr


def _validate_vector(vector: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(vector, np.ndarray) or vector.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a nonempty 1D array with shape (d,)")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return vector


def _validate_matrix(matrix: np.ndarray, dimension: int, name: str) -> np.ndarray:
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    if matrix.ndim != 2 or matrix.shape[1] != dimension:
        raise ValueError(f"{name} must have shape (n, {dimension})")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return matrix


def _validate_decisions(decisions: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(decisions, np.ndarray) or decisions.dtype != np.bool_:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype bool")
    if decisions.ndim != 1:
        raise ValueError(f"{name} must have shape (n,)")
    return decisions


def _validate_threshold(threshold: float, name: str = "threshold") -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    value = float(threshold)
    if not isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _validate_nonnegative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int or float")
    numeric = float(value)
    if not isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"{name} must be nonnegative and finite")
    return numeric


def _validate_distances(distances: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(distances, np.ndarray) or distances.dtype != np.float64:
        raise TypeError(f"{name} must be a numpy.ndarray with dtype float64")
    if distances.ndim != 1:
        raise ValueError(f"{name} must have shape (n,)")
    if not np.isfinite(distances).all() or np.any(distances < 0.0):
        raise ValueError(f"{name} must contain only finite nonnegative values")
    return distances


def compute_pairwise_distances(template: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Compute Euclidean L2 distances from ``template`` to every row in ``samples``."""
    ref = _validate_vector(template, "template")
    matrix = _validate_matrix(samples, ref.shape[0], "samples")
    if matrix.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(np.linalg.norm(matrix - ref[None, :], axis=1), dtype=np.float64)


def reconstruction_error_l2(template: np.ndarray, estimate: np.ndarray) -> float:
    """Compute the Euclidean reconstruction error ``||template - estimate||_2``."""
    ref = _validate_vector(template, "template")
    est = _validate_vector(estimate, "estimate")
    if ref.shape != est.shape:
        raise ValueError("template and estimate must have the same dimension")
    return float(np.linalg.norm(ref - est))


def is_within_threshold(
    template: np.ndarray, estimate: np.ndarray, threshold: float
) -> bool:
    """Return True iff ``||template - estimate||_2 <= threshold`` (closed ball)."""
    radius = _validate_threshold(threshold)
    return bool(reconstruction_error_l2(template, estimate) <= radius)


def compute_verification_metrics(
    genuine_decisions: np.ndarray,
    impostor_decisions: np.ndarray,
) -> dict[str, int | float | None]:
    """Compute FRR, FMR, and exact numerator/denominator counts from boolean decisions.

    Per INTERFACES.md, ``True`` means accepted and ``False`` means rejected.
    When a denominator is zero, the corresponding rate is ``None``.
    """
    genuine = _validate_decisions(genuine_decisions, "genuine_decisions")
    impostors = _validate_decisions(impostor_decisions, "impostor_decisions")

    genuine_count = int(genuine.shape[0])
    false_reject_count = int(np.sum(~genuine)) if genuine_count > 0 else 0
    frr = float(false_reject_count / genuine_count) if genuine_count > 0 else None

    impostor_count = int(impostors.shape[0])
    false_match_count = int(np.sum(impostors)) if impostor_count > 0 else 0
    fmr = float(false_match_count / impostor_count) if impostor_count > 0 else None

    return {
        "genuine_count": genuine_count,
        "false_reject_count": false_reject_count,
        "frr": frr,
        "impostor_count": impostor_count,
        "false_match_count": false_match_count,
        "fmr": fmr,
    }


def compute_reconstruction_metrics(
    template: np.ndarray,
    estimate: np.ndarray,
    threshold: float,
    *,
    query_count: int | None = None,
) -> dict[str, Any]:
    """Compute reconstruction L2 error, base-threshold pass flag, and query count."""
    radius = _validate_threshold(threshold)
    error = reconstruction_error_l2(template, estimate)
    passed = bool(error <= radius)

    if query_count is not None:
        if isinstance(query_count, bool) or not isinstance(query_count, int):
            raise TypeError("query_count must be an integer or None")
        if query_count < 0:
            raise ValueError("query_count must be nonnegative")

    return {
        "reconstruction_error_l2": error,
        "within_threshold": passed,
        "within_threshold_rate": 1.0 if passed else 0.0,
        "query_count": query_count,
    }


def compute_metrics(
    *,
    genuine_decisions: np.ndarray | None = None,
    impostor_decisions: np.ndarray | None = None,
    template: np.ndarray | None = None,
    estimate: np.ndarray | None = None,
    threshold: float | None = None,
    query_count: int | None = None,
) -> dict[str, Any]:
    """Compute a unified contract dictionary containing available biometric metrics."""
    result: dict[str, Any] = {
        "genuine_count": None,
        "false_reject_count": None,
        "frr": None,
        "impostor_count": None,
        "false_match_count": None,
        "fmr": None,
        "reconstruction_error_l2": None,
        "within_threshold": None,
        "within_threshold_rate": None,
        "query_count": None,
    }

    if query_count is not None:
        if isinstance(query_count, bool) or not isinstance(query_count, int):
            raise TypeError("query_count must be an integer or None")
        if query_count < 0:
            raise ValueError("query_count must be nonnegative")
        result["query_count"] = query_count

    if genuine_decisions is not None or impostor_decisions is not None:
        gen = (
            np.empty(0, dtype=np.bool_)
            if genuine_decisions is None
            else genuine_decisions
        )
        imp = (
            np.empty(0, dtype=np.bool_)
            if impostor_decisions is None
            else impostor_decisions
        )
        result.update(compute_verification_metrics(gen, imp))

    if template is not None or estimate is not None:
        if template is None or estimate is None or threshold is None:
            raise ValueError(
                "template, estimate, and threshold must all be provided together"
            )
        rec = compute_reconstruction_metrics(
            template, estimate, threshold, query_count=query_count
        )
        result.update(rec)

    return result


def wilson_confidence_interval(
    successes: int, total: int, *, z: float = 1.959963984540054
) -> tuple[float | None, float | None]:
    """Compute a 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return None, None
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half_width = (z / denom) * sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _summarize_numeric(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def aggregate_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate metric rows using pooled numerator/denominator sums.

    Per INTERFACES.md, aggregated FRR and FMR are always computed from summed
    error counts divided by summed sample counts.
    """
    genuine_total = 0
    false_reject_total = 0
    impostor_total = 0
    false_match_total = 0
    within_total = 0
    within_success = 0
    errors: list[float] = []
    queries: list[float] = []

    for row in rows:
        gen_c = row.get("genuine_count")
        fr_c = row.get("false_reject_count")
        if gen_c is not None and fr_c is not None:
            genuine_total += int(gen_c)
            false_reject_total += int(fr_c)

        imp_c = row.get("impostor_count")
        fm_c = row.get("false_match_count")
        if imp_c is not None and fm_c is not None:
            impostor_total += int(imp_c)
            false_match_total += int(fm_c)

        within = row.get("within_threshold")
        if within is not None:
            within_total += 1
            if bool(within):
                within_success += 1

        err = row.get("reconstruction_error_l2")
        if err is not None:
            errors.append(float(err))

        q_count = row.get("query_count")
        if q_count is not None:
            queries.append(float(q_count))

    frr = float(false_reject_total / genuine_total) if genuine_total > 0 else None
    fmr = float(false_match_total / impostor_total) if impostor_total > 0 else None
    within_rate = float(within_success / within_total) if within_total > 0 else None

    frr_ci = wilson_confidence_interval(false_reject_total, genuine_total)
    fmr_ci = wilson_confidence_interval(false_match_total, impostor_total)
    within_ci = wilson_confidence_interval(within_success, within_total)

    err_stats = _summarize_numeric(errors)
    query_stats = _summarize_numeric(queries)

    return {
        "row_count": len(rows),
        "genuine_count": genuine_total,
        "false_reject_count": false_reject_total,
        "frr": frr,
        "frr_ci95_low": frr_ci[0],
        "frr_ci95_high": frr_ci[1],
        "impostor_count": impostor_total,
        "false_match_count": false_match_total,
        "fmr": fmr,
        "fmr_ci95_low": fmr_ci[0],
        "fmr_ci95_high": fmr_ci[1],
        "attack_count": within_total,
        "within_threshold_count": within_success,
        "within_threshold_rate": within_rate,
        "within_threshold_ci95_low": within_ci[0],
        "within_threshold_ci95_high": within_ci[1],
        "reconstruction_error_l2_mean": err_stats["mean"],
        "reconstruction_error_l2_std": err_stats["std"],
        "reconstruction_error_l2_median": err_stats["median"],
        "reconstruction_error_l2_q25": err_stats["q25"],
        "reconstruction_error_l2_q75": err_stats["q75"],
        "reconstruction_error_l2_min": err_stats["min"],
        "reconstruction_error_l2_max": err_stats["max"],
        "query_count_mean": query_stats["mean"],
        "query_count_std": query_stats["std"],
        "query_count_median": query_stats["median"],
        "query_count_min": query_stats["min"],
        "query_count_max": query_stats["max"],
    }


def aggregate_by_group(
    rows: Sequence[Mapping[str, Any]],
    group_keys: tuple[str, ...] = ("noise_index", "noise_sigma", "method"),
) -> list[dict[str, Any]]:
    """Group rows by ``group_keys`` and return pooled metric summaries."""
    buckets: dict[tuple[Any, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        buckets.setdefault(key, []).append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(buckets.keys(), key=lambda item: tuple("" if v is None else v for v in item)):
        entry = dict(zip(group_keys, key))
        entry.update(aggregate_metrics(buckets[key]))
        summaries.append(entry)
    return summaries


@dataclass(frozen=True)
class CalibrationResult:
    """Result and diagnostics of impostor-based threshold calibration at sigma=0."""

    threshold: float
    target_fmr: float
    achieved_fmr: float
    false_match_count: int
    impostor_count: int
    method: str
    min_distance: float
    median_distance: float
    max_distance: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calibrate_threshold(
    template: np.ndarray,
    calibration_impostors: np.ndarray,
    *,
    target_fmr: float,
    method: str = "empirical_quantile",
) -> CalibrationResult:
    """Calibrate base threshold T on an independent impostor set at ``noise_sigma = 0``.

    Supported methods:
    - ``"empirical_quantile"`` (default): uses order statistics so the closed-ball
      empirical FMR ``mean(d <= T)`` is at most ``target_fmr`` (exact ``floor(target_fmr*n)/n``
      when distances are distinct).
    - ``"linear_quantile"``: uses NumPy linear interpolation quantile ``np.quantile(d, target_fmr)``.
    """
    ref = _validate_vector(template, "template")
    impostors = _validate_matrix(calibration_impostors, ref.shape[0], "calibration_impostors")
    if impostors.shape[0] == 0:
        raise ValueError("calibration_impostors must contain at least one sample")

    if isinstance(target_fmr, bool) or not isinstance(target_fmr, (int, float)):
        raise TypeError("target_fmr must be an int or float")
    fmr_target = float(target_fmr)
    if not isfinite(fmr_target) or not (0.0 <= fmr_target < 1.0):
        raise ValueError("target_fmr must be in [0.0, 1.0)")

    distances = np.sort(compute_pairwise_distances(ref, impostors))
    n = int(distances.shape[0])

    if method == "empirical_quantile":
        k = int(np.floor(fmr_target * n))
        if k <= 0:
            threshold = float(0.95 * distances[0]) if distances[0] > 0.0 else 1e-12
        elif k >= n:
            threshold = float(distances[-1])
        else:
            left = float(distances[k - 1])
            right = float(distances[k])
            threshold = 0.5 * (left + right) if left < right else left
            if threshold <= 0.0:
                threshold = max(right * 0.5, 1e-12)
    elif method == "linear_quantile":
        threshold = float(np.quantile(distances, fmr_target, method="linear"))
        if threshold <= 0.0:
            positive = distances[distances > 0.0]
            threshold = float(0.5 * positive[0]) if positive.size > 0 else 1e-12
    else:
        raise ValueError(f"Unknown calibration method: {method!r}")

    false_matches = int(np.sum(distances <= threshold))
    achieved_fmr = float(false_matches / n)

    return CalibrationResult(
        threshold=threshold,
        target_fmr=fmr_target,
        achieved_fmr=achieved_fmr,
        false_match_count=false_matches,
        impostor_count=n,
        method=method,
        min_distance=float(distances[0]),
        median_distance=float(np.median(distances)),
        max_distance=float(distances[-1]),
    )


def compute_roc_det_eer(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
    *,
    num_thresholds: int = 250,
) -> dict[str, Any]:
    """Compute ROC (TAR vs FMR), DET (FRR vs FMR), EER, and AUC from L2 distances."""
    gen = _validate_distances(genuine_distances, "genuine_distances")
    imp = _validate_distances(impostor_distances, "impostor_distances")
    if gen.size == 0 or imp.size == 0:
        raise ValueError("Both genuine_distances and impostor_distances must be nonempty")
    if isinstance(num_thresholds, bool) or not isinstance(num_thresholds, int) or num_thresholds < 2:
        raise ValueError("num_thresholds must be an integer >= 2")

    low = float(min(np.min(gen), np.min(imp)))
    high = float(max(np.max(gen), np.max(imp)))
    span = max(high - low, 1e-6)
    thresholds = np.linspace(max(0.0, low - 0.05 * span), high + 0.05 * span, num_thresholds, dtype=np.float64)

    # Closed acceptance rule: distance <= threshold
    fmr = np.mean(imp[None, :] <= thresholds[:, None], axis=1)
    frr = np.mean(gen[None, :] > thresholds[:, None], axis=1)
    tar = 1.0 - frr

    # EER via minimum |FMR - FRR| with linear interpolation where curves cross.
    diff = fmr - frr
    sign_changes = np.where(np.sign(diff[:-1]) * np.sign(diff[1:]) <= 0)[0]
    if sign_changes.size > 0:
        idx = int(sign_changes[0])
        d0, d1 = float(diff[idx]), float(diff[idx + 1])
        alpha = 0.0 if d1 == d0 else -d0 / (d1 - d0)
        eer_threshold = float(thresholds[idx] + alpha * (thresholds[idx + 1] - thresholds[idx]))
        eer = float(fmr[idx] + alpha * (fmr[idx + 1] - fmr[idx]))
    else:
        idx = int(np.argmin(np.abs(diff)))
        eer_threshold = float(thresholds[idx])
        eer = float(0.5 * (fmr[idx] + frr[idx]))

    # np.trapezoid jest dopiero w NumPy 2.0, a projekt wspiera 1.26.
    order = np.lexsort((tar, fmr))
    x, y = fmr[order], tar[order]
    auc = float(np.sum(np.diff(x) * (y[1:] + y[:-1])) / 2.0)

    return {
        "thresholds": thresholds,
        "fmr": fmr,
        "frr": frr,
        "tar": tar,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "auc": auc,
    }


def expected_noisy_rates(
    genuine_distances: np.ndarray,
    impostor_distances: np.ndarray,
    *,
    threshold: float,
    noise_sigma: float,
) -> dict[str, float | None]:
    """Closed-form expected FRR and FMR under threshold noise ``eps ~ N(0, sigma^2)``.

    For each sample at distance ``d``:
      - ``P(accept) = P(d <= T + eps) = Phi((T - d) / sigma)``
      - ``P(reject) = P(d >  T + eps) = Phi((d - T) / sigma)``
    """
    gen = _validate_distances(genuine_distances, "genuine_distances")
    imp = _validate_distances(impostor_distances, "impostor_distances")
    t = _validate_threshold(threshold)
    sigma = _validate_nonnegative_float(noise_sigma, "noise_sigma")

    if sigma == 0.0:
        frr = float(np.mean(gen > t)) if gen.size > 0 else None
        fmr = float(np.mean(imp <= t)) if imp.size > 0 else None
        return {"expected_frr": frr, "expected_fmr": fmr}

    frr = float(np.mean(ndtr((gen - t) / sigma))) if gen.size > 0 else None
    fmr = float(np.mean(ndtr((t - imp) / sigma))) if imp.size > 0 else None
    return {"expected_frr": frr, "expected_fmr": fmr}
