import numpy as np
import pytest

from biometric_sim.metrics import (
    aggregate_metrics,
    calibrate_threshold,
    compute_metrics,
    compute_reconstruction_metrics,
    compute_roc_det_eer,
    compute_verification_metrics,
    expected_noisy_rates,
    is_within_threshold,
    reconstruction_error_l2,
)


def test_verification_metrics_on_hand_verified_examples() -> None:
    # 5 genuine attempts: 3 accepted, 2 falsely rejected => FRR = 2/5 = 0.4
    genuine = np.array([True, False, True, True, False], dtype=np.bool_)
    # 4 impostor attempts: 1 falsely matched, 3 rejected => FMR = 1/4 = 0.25
    impostors = np.array([False, True, False, False], dtype=np.bool_)
    genuine.setflags(write=False)
    impostors.setflags(write=False)

    res = compute_verification_metrics(genuine, impostors)
    assert res == {
        "genuine_count": 5,
        "false_reject_count": 2,
        "frr": pytest.approx(0.4),
        "impostor_count": 4,
        "false_match_count": 1,
        "fmr": pytest.approx(0.25),
    }


def test_verification_metrics_handles_empty_sets_with_none() -> None:
    empty = np.empty(0, dtype=np.bool_)
    nonempty = np.array([True, False], dtype=np.bool_)

    res_both_empty = compute_verification_metrics(empty, empty)
    assert res_both_empty["genuine_count"] == 0
    assert res_both_empty["frr"] is None
    assert res_both_empty["impostor_count"] == 0
    assert res_both_empty["fmr"] is None

    res_one_empty = compute_verification_metrics(nonempty, empty)
    assert res_one_empty["frr"] == pytest.approx(0.5)
    assert res_one_empty["fmr"] is None


def test_reconstruction_metrics_and_closed_threshold_boundary() -> None:
    template = np.array([1.0, 2.0], dtype=np.float64)
    estimate_on_edge = np.array([1.3, 2.4], dtype=np.float64)  # distance = 0.5 exactly
    estimate_outside = np.array([1.6, 2.8], dtype=np.float64)  # distance = 1.0
    template.setflags(write=False)
    estimate_on_edge.setflags(write=False)

    assert reconstruction_error_l2(template, estimate_on_edge) == pytest.approx(0.5)
    assert is_within_threshold(template, estimate_on_edge, 0.5) is True
    assert is_within_threshold(template, estimate_outside, 0.5) is False

    rec = compute_reconstruction_metrics(template, estimate_on_edge, 0.5, query_count=42)
    assert rec["reconstruction_error_l2"] == pytest.approx(0.5)
    assert rec["within_threshold"] is True
    assert rec["within_threshold_rate"] == 1.0
    assert rec["query_count"] == 42


def test_aggregate_metrics_uses_pooled_sums_not_mean_of_ratios() -> None:
    # Trial 0: FRR = 1/2 = 0.5, FMR = 1/10 = 0.1
    # Trial 1: FRR = 1/8 = 0.125, FMR = 0/90 = 0.0
    # Unweighted mean FRR would be 0.3125, but pooled FRR MUST be (1+1)/(2+8) = 0.2!
    # Unweighted mean FMR would be 0.05, but pooled FMR MUST be (1+0)/(10+90) = 0.01!
    rows = [
        {
            "genuine_count": 2,
            "false_reject_count": 1,
            "impostor_count": 10,
            "false_match_count": 1,
            "within_threshold": True,
            "reconstruction_error_l2": 0.1,
            "query_count": 100,
        },
        {
            "genuine_count": 8,
            "false_reject_count": 1,
            "impostor_count": 90,
            "false_match_count": 0,
            "within_threshold": False,
            "reconstruction_error_l2": 0.9,
            "query_count": 200,
        },
    ]

    agg = aggregate_metrics(rows)
    assert agg["genuine_count"] == 10
    assert agg["false_reject_count"] == 2
    assert agg["frr"] == pytest.approx(0.2)
    assert agg["impostor_count"] == 100
    assert agg["false_match_count"] == 1
    assert agg["fmr"] == pytest.approx(0.01)
    assert agg["within_threshold_rate"] == pytest.approx(0.5)
    assert agg["reconstruction_error_l2_mean"] == pytest.approx(0.5)
    assert agg["query_count_mean"] == pytest.approx(150.0)


@pytest.mark.parametrize("target_fmr", [0.01, 0.001, 0.0])
def test_calibrate_threshold_achieves_target_fmr(target_fmr: float) -> None:
    template = np.zeros(2, dtype=np.float64)
    # 1000 impostors with exact L2 distances 0.001, 0.002, ..., 1.000
    distances = np.arange(1, 1001, dtype=np.float64) / 1000.0
    impostors = np.column_stack((distances, np.zeros_like(distances)))

    cal = calibrate_threshold(template, impostors, target_fmr=target_fmr)
    assert cal.impostor_count == 1000
    assert cal.achieved_fmr <= target_fmr + 1e-12
    assert cal.achieved_fmr == pytest.approx(target_fmr)
    assert cal.threshold > 0.0


def test_roc_det_eer_and_analytical_noisy_rates() -> None:
    gen = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64)
    imp = np.array([0.6, 0.7, 0.8, 0.9], dtype=np.float64)

    roc = compute_roc_det_eer(gen, imp)
    assert roc["auc"] == pytest.approx(1.0)
    assert roc["eer"] == pytest.approx(0.0, abs=0.05)

    clean = expected_noisy_rates(gen, imp, threshold=0.5, noise_sigma=0.0)
    assert clean["expected_frr"] == pytest.approx(0.0)
    assert clean["expected_fmr"] == pytest.approx(0.0)

    noisy = expected_noisy_rates(gen, imp, threshold=0.5, noise_sigma=0.2)
    assert 0.0 < noisy["expected_frr"] < 0.5
    assert 0.0 < noisy["expected_fmr"] < 0.5


@pytest.mark.parametrize(
    ("bad_decisions", "error"),
    [
        ([True, False], TypeError),
        (np.array([1, 0], dtype=np.int64), TypeError),
        (np.array([[True], [False]], dtype=np.bool_), ValueError),
    ],
)
def test_metrics_rejects_invalid_decision_arrays(bad_decisions: object, error: type[Exception]) -> None:
    valid = np.array([True, False], dtype=np.bool_)
    with pytest.raises(error):
        compute_verification_metrics(bad_decisions, valid)


def test_compute_metrics_unified_interface() -> None:
    tpl = np.zeros(3, dtype=np.float64)
    est = np.array([0.3, 0.4, 0.0], dtype=np.float64)
    res = compute_metrics(
        genuine_decisions=np.array([True, True], dtype=np.bool_),
        impostor_decisions=np.array([False, True], dtype=np.bool_),
        template=tpl,
        estimate=est,
        threshold=0.5,
        query_count=10,
    )
    assert res["frr"] == 0.0
    assert res["fmr"] == 0.5
    assert res["within_threshold"] is True
    assert res["query_count"] == 10
