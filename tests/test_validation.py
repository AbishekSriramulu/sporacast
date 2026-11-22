"""Explicit UTC source clocks and strict receipt-aware maturity."""

import importlib.util
import json

import pandas as pd
import polars as pl
import pytest


def api():
    assert importlib.util.find_spec("sporacast.validation") is not None, (
        "Validation primitive is absent"
    )
    from sporacast.validation import ValidationOrigin, ValidationPlan

    return ValidationOrigin, ValidationPlan


def test_strict_availability_and_delayed_receipt_boundaries():
    Origin, _ = api()
    a = Origin("2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z")
    assert not a.mature_at("2024-01-03T00:00:00Z")
    assert a.mature_at("2024-01-03T00:00:00.000000001Z")
    delayed = Origin(a.train_end, a.issue_at, a.target_available_at, "2024-01-04T00:00:00Z")
    assert not delayed.mature_at("2024-01-03T12:00:00Z")
    assert delayed.mature_at("2024-01-04T00:00:00Z")
    with pytest.raises(ValueError):
        Origin("2024-01-01", "2024-01-02", "2024-01-03")


def test_stage_order_and_state_are_explicit():
    Origin, Plan = api()
    a = Origin("2024-01-01T00:00:00Z", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z")
    b = Origin("2024-01-03T00:00:00Z", "2024-01-04T00:00:00Z", "2024-01-05T00:00:00Z")
    plan = Plan(v1=(a,), v2=(b,))
    assert Plan.from_dict(json.loads(json.dumps(plan.to_dict()))).to_dict() == plan.to_dict()
    with pytest.raises(ValueError):
        Plan(v1=(b,), v2=(a,))
    with pytest.raises(ValueError):
        Plan(v1=(a,), v2=(a,))


def test_split_uses_only_calendar_and_requires_source_timing():
    _, Plan = api()
    frame = pl.DataFrame({"ds": pd.date_range("2024-01-01", periods=11, freq="D"), "y": range(11)})
    a = Plan.from_frame(frame, freq="D", horizon=2, source_timing="timestamp")
    b = Plan.from_frame(
        frame.with_columns(pl.lit(999).alias("y")), freq="D", horizon=2, source_timing="timestamp"
    )
    assert a.to_dict() == b.to_dict() and a.v1 and a.v2
    assert a.v2[-1].target_available_at == pd.Timestamp("2024-01-10T00:00:00Z")
    assert a.unscored_dates == (pd.Timestamp("2024-01-11T00:00:00Z"),)
    with pytest.raises(TypeError):
        Plan.from_frame(frame, freq="D", horizon=2)


def test_default_whole_windows_leave_an_explicit_unscored_tail():
    from sporacast import Evaluation, Sporacast

    _, Plan = api()
    frame = pl.DataFrame(
        {
            "unique_id": ["one"] * 27,
            "ds": pd.date_range("2024-01-01", periods=27, freq="D"),
            "y": [0.25] * 27,
        }
    )
    plan = Plan.from_frame(frame.tail(7), freq="D", horizon=3, source_timing="timestamp")
    assert len(plan.v1) == len(plan.v2) == 1
    assert plan.unscored_dates == (pd.Timestamp("2024-01-27T00:00:00Z"),)
    restored = Plan.from_dict(json.loads(json.dumps(plan.to_dict())))
    assert restored.to_dict() == plan.to_dict()
    # The convenience planner must satisfy the public knowledge boundary
    # without fitting a model or moving any issuance clock.
    model = Sporacast(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"))
    panel = model._panel(frame)
    for origin in plan.v1 + plan.v2:
        model._validate_prefix(panel.prefix(origin.train_end), panel.ticks[19], origin, plan)


def test_explicit_overlap_origins_are_not_silently_pruned():
    Origin, Plan = api()
    times = pd.date_range("2024-01-21", periods=7, freq="D", tz="UTC")
    rows = tuple(
        Origin(times[k] - pd.Timedelta(days=1), times[k] - pd.Timedelta(1, "ns"), times[k + 2])
        for k in (0, 3, 4)
    )
    plan = Plan(rows[:1], rows[1:])
    assert len(plan.v1 + plan.v2) == 3
    assert Plan.from_dict(plan.to_dict()).to_dict() == plan.to_dict()
