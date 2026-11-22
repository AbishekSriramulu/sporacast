"""Analytic losses and complete, explicit reduction contracts."""

import importlib.util
import json

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec("sporacast.evaluation") is not None, (
        "Evaluation primitive is absent"
    )
    from sporacast.evaluation import Evaluation

    return Evaluation


def test_rmsse_roots_each_case_before_mean():
    Evaluation = api()
    e = Evaluation(metric="rmsse", scale="naive")
    history = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    np.testing.assert_array_equal(e.scale(history), [1.0, 1.0])
    np.testing.assert_array_equal(
        e.case_losses([[1.0], [3.0]], [[0.0], [0.0]], history), [1.0, 3.0]
    )
    assert e.score([[1.0], [3.0]], [[0.0], [0.0]], history) == 2.0


def test_mase_and_naive_seasonal_lag_are_declared():
    Evaluation = api()
    e = Evaluation(metric="mase", scale="naive")
    assert e.score([[3.0]], [[0.0]], [[0.0, 2.0, 0.0]]) == 1.5
    lag = Evaluation(metric="rmsse", scale="naive", seasonal_lag=2)
    assert np.isnan(lag.scale([[0.0, 2.0, 0.0, 2.0]])[0])
    with pytest.raises(ValueError):
        Evaluation(metric="rmsse", scale="naive", undefined_scale="raise").score(
            [[1.0]], [[0.0]], [[0.0, 0.0]]
        )


def test_exclusions_remain_positions_and_invalid_prediction_never_shrinks_mask():
    Evaluation = api()
    e = Evaluation(metric="rmsse", scale="naive", undefined_scale="exclude")
    losses = e.case_losses([[7.0], [3.0]], [[0.0], [0.0]], [[0.0, 0.0], [0.0, 1.0]])
    assert np.isnan(losses[0]) and losses[1] == 3.0
    assert e.score_origins([{"losses": [None, 3.0]}, {"losses": [1.0, 1.0]}]) == 2.0
    with pytest.raises(ValueError):
        e.case_losses([[7.0], [3.0]], [[float("nan")], [0.0]], [[0.0, 0.0], [0.0, 1.0]])


def test_crps_orientation_and_explicit_activity_floor():
    Evaluation = api()
    e = Evaluation(metric="crps9", scale="activity", floor=1.0)
    q = np.arange(1.0, 10.0).reshape(1, 1, 9)
    assert e.score([[0.0]], q, [[2.0, 2.0]]) == pytest.approx(11.0 / 6.0)
    with pytest.raises(ValueError):
        Evaluation(metric="crps9", scale="activity").score([[0.0]], q, [[0.0, 0.0]])
    with pytest.raises(ValueError):
        e.case_losses([[0.0]], q[..., ::-1], [[2.0, 2.0]])


def test_grouped_reference_final_median_is_not_median_of_origin_medians():
    Evaluation = api()
    e = Evaluation(
        metric="crps9",
        scale="none",
        aggregation="median",
        groups=("a", "a", "b", "b"),
        zero_reference=True,
        reference_quantile=0.1,
        reference_floor=0.001,
    )
    records = [
        {"losses": [0.0, 0.0, 2.0, 2.0], "zero_losses": [1.0, 1.0, 2.0, 2.0]},
        {"losses": [10.0, 10.0, 100.0, 100.0], "zero_losses": [2.0, 2.0, 10.0, 10.0]},
    ]
    assert e.score_origins(records) == 3.0
    restored = Evaluation.from_dict(json.loads(json.dumps(e.to_dict())))
    assert restored.score_origins(records) == 3.0
    with pytest.raises(ValueError):
        e.score_origins([{"losses": [0.0, 1.0], "zero_losses": [1.0, 1.0]}])


def test_all_zero_reference_requires_explicit_floor_and_loss_records_are_json_safe():
    Evaluation = api()
    e = Evaluation(
        metric="crps9", scale="none", aggregation="median", groups=("g",), zero_reference=True
    )
    with pytest.raises(ValueError):
        e.score_origins([{"losses": [0.0], "zero_losses": [0.0]}])
    e = Evaluation(metric="rmsse", scale="naive")
    record = e.loss_record([[1.0], [2.0]], [[0.0], [0.0]], [[0.0, 0.0], [0.0, 1.0]])
    assert record["losses"][0] is None
    json.dumps(record, allow_nan=False)


def test_finite_overflow_cannot_turn_a_bad_prediction_into_an_exclusion():
    Evaluation = api()
    e = Evaluation(metric="rmsse", scale="none")
    history = [[0.0, 1.0], [0.0, 1.0]]
    actual = [[1e200], [1.0]]
    assert e.score(actual, [[1e200], [0.0]], history) == 0.5
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="overflow|nonfinite"),
    ):
        e.score(actual, [[0.0], [1.0]], history)


@pytest.mark.parametrize("operation", ["training_scale", "normalization"])
def test_numerical_overflow_is_not_a_floor_or_an_exclusion(operation):
    Evaluation = api()
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="overflow|nonfinite"),
    ):
        if operation == "training_scale":
            Evaluation(metric="rmsse", scale="naive", floor=1.0).scale([[0.0, 1e200]])
        else:
            Evaluation(metric="mase", scale="activity").score(
                [[1e308], [1.0]], [[0.0], [1.0]], [[1e-300, 1e-300], [1.0, 1.0]]
            )


@pytest.mark.parametrize("metric", ["mae", "mse", "wape", "custom"])
def test_version_one_rejects_unqualified_metric_families(metric):
    with pytest.raises(ValueError, match="metric"):
        api()(metric=metric)
