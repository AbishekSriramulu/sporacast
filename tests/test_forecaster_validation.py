import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest


def data(length=40):
    return pl.DataFrame(
        {
            "unique_id": [key for key in ("a", "b") for _ in range(length)],
            "ds": [date(2024, 1, 1) + timedelta(days=i) for _ in range(2) for i in range(length)],
            # Noninteger targets exercise the general route, without count-law fitting.
            "y": [0.25 + (i % 3) for i in range(length)] + [0.1 + (i % 4) for i in range(length)],
        }
    )


@pytest.mark.parametrize(
    "reference,calendar,raw_value,native_value,v2_count,expected_recipe,expected_correction",
    [
        ("direct", False, 10.0, 10.0, 4, "hurdle:q50", "identity"),
        ("direct", False, 14.0, 10.0, 4, "direct", "identity"),
        ("direct", False, 12.0, 10.0, 4, "direct", "identity"),
        ("parent", False, 14.0, 10.0, 4, "parent:q50", "law:native"),
        ("parent", True, 14.0, 10.0, 4, "calendar_parent:q50", "law:native"),
        ("parent", True, 10.0, 12.0, 4, "hurdle:q50", "identity"),
        ("direct", False, 10.0, 10.0, 2, "direct", "identity"),
    ],
)
def test_standalone_hurdle_keeps_complete_v2_reference(
    monkeypatch,
    reference,
    calendar,
    raw_value,
    native_value,
    v2_count,
    expected_recipe,
    expected_correction,
):
    from sporacast import Sporacast, ValidationOrigin, ValidationPlan

    length = 30 + v2_count
    dates = pd.date_range("2024-01-01", periods=length, freq="D")
    clocks = dates.tz_localize("UTC")
    frame = pl.DataFrame({"unique_id": ["arbitrary"] * length, "ds": dates, "y": [10.0] * length})
    origins = tuple(
        ValidationOrigin(
            clocks[27 + i],
            clocks[28 + i] + pd.Timedelta(hours=1),
            clocks[28 + i] + pd.Timedelta(hours=2),
        )
        for i in range(2 + v2_count)
    )
    # The second V1 outcome is unavailable at the selection boundary. Its
    # deliberately poor raw forecast must not overturn the first V1 result.
    from dataclasses import replace

    origins = (
        origins[0],
        replace(
            origins[1],
            target_available_at=origins[2].issue_at,
            received_at=origins[2].issue_at,
        ),
        *origins[2:],
    )
    plan = ValidationPlan(origins[:2], origins[2:])
    model = Sporacast(freq="D", horizon=1, metric="scaled_crps9", residual_backend=object())
    search = model.search_space
    reference_name = (
        "direct" if reference == "direct" else f"{'calendar_' if calendar else ''}parent:q50"
    )
    native_name = f"{'calendar_' if calendar else ''}native:q50"

    def supported(train):
        search(train)
        assert any(c["name"] == "hurdle:q50" and c["eligible"] for c in model._candidates)
        for c in model._candidates:
            c["eligible"] = c["name"] in (
                ("hurdle:q50", "direct")
                if reference == "direct"
                else ("hurdle:q50", reference_name, native_name)
            )
        return model._candidates

    class Engine:
        def __init__(self):
            self.backend = object()

        def observe(self, *args):
            pass

        def freeze(self):
            pass

    engine, calendar_engine = Engine(), Engine()
    reference_backend = calendar_engine.backend
    monkeypatch.setattr(model, "search_space", supported)
    monkeypatch.setattr(
        model,
        "_new_engines",
        lambda: {False: engine, **({True: calendar_engine} if calendar else {})},
    )
    monkeypatch.setattr(model, "_fit_current", lambda *args: None)

    def forecasts(prefix, *, origin_id, names=None, **kwargs):
        v1 = origin_id.startswith("v1:")
        raw = (10.0 if origin_id == "v1:0" else 100.0) if v1 else raw_value
        laws = {"hurdle": raw, "parent": 12.0, "native": 30.0 if v1 else native_value}
        arrays = {k: np.full((len(prefix.ids), 1, 9), v) for k, v in laws.items()}
        outputs = {}
        for c in model._candidates:
            if not c["eligible"] or (names is not None and c["name"] not in names):
                continue
            q = arrays[c["variant"]] if c["kind"] == "law" else np.full((1, 1, 9), 12.0)
            outputs[c["name"]] = dict(quantiles=q, point=q[..., 4])
        return (
            outputs,
            None,
            {key: {"quantiles": arrays} for key in ([False, True] if calendar else [False])},
        )

    monkeypatch.setattr(model, "_forecast_all", forecasts)
    issued = []
    model.fit(
        frame.head(28),
        validation=frame.tail(2 + v2_count),
        validation_plan=plan,
        issue_at=clocks[-1] + pd.Timedelta(hours=3),
        forecast_observer=lambda **event: issued.append(event),
    )
    selected = model.selected_recipe()
    assert selected["recipe"] == expected_recipe
    assert selected["correction"] == expected_correction
    assert selected["v1_finalists"] == ["hurdle:q50", reference_name]
    raw_rows = [r for r in issued if r["stage"] == "v2" and r["recipe"] == "hurdle:q50"]
    assert len(raw_rows) == v2_count
    assert all(r["correction"] == "identity" for r in raw_rows)
    for row in raw_rows:
        np.testing.assert_array_equal(row["forecast"]["q50"].to_numpy(), [raw_value])
    expected_engines = (
        set() if expected_recipe == "direct" else {expected_recipe.startswith("calendar_")}
    )
    assert set(model._engines) == expected_engines
    if calendar:
        assert engine.backend is None
        assert calendar_engine.backend is reference_backend
    if v2_count < 3:
        assert "hurdle" in selected["correction_exclusions"]


@pytest.mark.parametrize("freq", ["D", "W-SUN", "MS"])
def test_standalone_hurdle_requires_the_studied_probability_capability(freq):
    from sporacast import Covariates, Sporacast

    counts = data().with_columns(
        pl.col("y").floor(),
        pl.Series("ds", list(pd.date_range("2024-01-07", periods=40, freq=freq)) * 2),
    )
    for metric in ("rmsse", "mase", "scaled_crps9"):
        model = Sporacast(freq=freq, horizon=1, metric=metric)
        candidates = model.search_space(counts)
        raw = next(c for c in candidates if c["name"] == "hurdle:q50")
        assert raw["eligible"] == (metric == "scaled_crps9")
        assert raw["requires_v2"]
    with_covariate = counts.with_columns(pl.lit("category").alias("attribute"))
    model = Sporacast(
        freq=freq, horizon=1, metric="scaled_crps9", covariates=Covariates(static=("attribute",))
    )
    raw = next(c for c in model.search_space(with_covariate) if c["name"] == "hurdle:q50")
    assert not raw["eligible"]


def test_standalone_hurdle_cannot_replace_v1_reference_without_v2(monkeypatch):
    from sporacast import Sporacast, ValidationPlan

    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    frame = pl.DataFrame({"unique_id": ["one"] * 30, "ds": dates, "y": [10.0] * 30})
    plan = ValidationPlan.from_frame(frame.tail(2), freq="D", horizon=1, source_timing="timestamp")
    plan = ValidationPlan(plan.v1 + plan.v2, ())
    model = Sporacast(freq="D", horizon=1, metric="scaled_crps9")
    search = model.search_space

    def candidates(train):
        search(train)
        for item in model._candidates:
            item["eligible"] = item["name"] in ("direct", "hurdle:q50")
        return model._candidates

    def forecasts(prefix, **kwargs):
        return (
            {
                name: dict(quantiles=np.full((1, 1, 9), value), point=np.full((1, 1), value))
                for name, value in [("direct", 12.0), ("hurdle:q50", 10.0)]
            },
            None,
            {},
        )

    monkeypatch.setattr(model, "search_space", candidates)
    monkeypatch.setattr(model, "_new_engines", lambda: {})
    monkeypatch.setattr(model, "_forecast_all", forecasts)
    monkeypatch.setattr(model, "_fit_current", lambda *args: None)
    model.fit(frame.head(28), validation=frame.tail(2), validation_plan=plan)
    assert model.selected_recipe()["recipe"] == "direct"
    assert "v1_finalists" not in model.selected_recipe()


def test_standalone_hurdle_state_and_updates_need_no_residual_worker(tmp_path):
    from sporacast import Sporacast

    class ForbiddenResidualBackend:
        lightgbm_version = "4.7.0"

        def fit_issued_quantiles(self, *args, **kwargs):
            raise AssertionError("raw hurdle must not fit parent residuals")

        def fit_bagged_quantiles(self, *args, **kwargs):
            raise AssertionError("raw hurdle must not fit a residual bag")

    dates = pd.date_range("2024-01-01", periods=22, freq="D")
    frame = pl.DataFrame(
        {"unique_id": ["one"] * 22, "ds": dates, "y": [0.0, 2.0, 1.0, 0.0, 3.0] * 4 + [1.0, 2.0]}
    )
    model = Sporacast(freq="D", horizon=1, metric="scaled_crps9").fit(frame.head(20))
    # Isolate a particular admitted producer's persistence and update mechanics;
    # the policy-choice cases above test actual V1/V2 routing separately.
    model.residual_backend = ForbiddenResidualBackend()
    model._engines = {False: model._new_engines()[False]}
    model._selected.update(
        recipe="hurdle:q50", correction="identity", v1_law_variant="hurdle", law_variant="hurdle"
    )
    model._fit_current(model._issue_at + pd.Timedelta(1, "ns"))
    model._engines[False].freeze()
    assert model._engines[False].backend is None
    assert model.explain()["fitted_parameters"]["source_family"] == "conditional_hurdle"
    assert model.explain()["fitted_parameters"]["bag"] is None
    model.save(tmp_path / "raw")
    plain = Sporacast.load(tmp_path / "raw")
    explicit = Sporacast.load(tmp_path / "raw", residual_backend=ForbiddenResidualBackend())
    assert plain.predict().equals(explicit.predict())
    observation = frame.slice(20, 1)
    model.update(observation)
    plain.update(observation)
    explicit.update(observation)
    assert model.predict().equals(plain.predict())
    assert model.predict().equals(explicit.predict())
    assert explicit._engines[False].backend is None


@pytest.mark.parametrize(
    "freq,horizon,delayed,v2_count",
    [("D", 1, False, 3), ("D", 3, False, 3), ("W-SUN", 1, True, 3), ("D", 1, False, 2)],
)
def test_point_calibration_can_use_mature_selected_v1_laws(
    monkeypatch, tmp_path, freq, horizon, delayed, v2_count
):
    from dataclasses import replace

    from sporacast import Covariates, Sporacast, ValidationPlan

    validation_length = (3 + v2_count) * horizon
    length = 20 + validation_length
    dates = pd.date_range("2024-01-07", periods=length, freq=freq)
    frame = pl.DataFrame(
        {
            "unique_id": ["any_name"] * length,
            "ds": dates,
            "y": [0.0, 2.0] * 10 + [0.0] * validation_length,
            "attribute": [1.0] * length,
        }
    )
    train, validation = frame.head(20), frame.tail(validation_length)
    plan = ValidationPlan.from_frame(
        validation, freq=freq, horizon=horizon, source_timing="timestamp"
    )
    origins = plan.v1 + plan.v2
    plan = replace(plan, v1=origins[:3], v2=origins[3:])
    if delayed:
        plan = replace(
            plan,
            v1=(
                *plan.v1[:-1],
                replace(
                    plan.v1[-1],
                    target_available_at=plan.v2[0].issue_at,
                    received_at=plan.v2[0].issue_at,
                ),
            ),
        )
    model = Sporacast(
        freq=freq, horizon=horizon, metric="rmsse", covariates=Covariates(static=("attribute",))
    )

    def issued_forecast(prefix, **kwargs):
        # Hold the base fixed to isolate the public validation/calibration flow.
        q = np.full((len(prefix.ids), horizon, 9), 0.75)
        return {"direct": dict(quantiles=q, point=q[..., 4])}, None, {}

    monkeypatch.setattr(model, "_forecast_all", issued_forecast)
    observed = []
    model.fit(
        train,
        validation=validation,
        validation_plan=plan,
        forecast_observer=lambda **row: observed.append(row),
    )
    history = [row for row in observed if row["correction"] == "history_calibrated_distribution"]
    assert len(history) == v2_count
    columns = [f"q{j}" for j in range(10, 100, 10)]
    for index, row in enumerate(history):
        np.testing.assert_array_equal(row["forecast"].select(columns).to_numpy(), 0.75)
        expected = 0.75 if delayed and index == 0 else 0.0
        np.testing.assert_array_equal(row["forecast"]["point"].to_numpy(), expected)
    expected_policy = "history_calibrated_distribution" if v2_count >= 3 else "identity"
    assert model.selected_recipe()["correction"] == expected_policy
    receipt = model.explain()["fitted_parameters"]["calibration"]
    if v2_count >= 3:
        assert receipt["origins"] == 6
        assert set(receipt["fitting_origin_keys"]) == {
            f"{stage}:{i}" for stage in ("v1", "v2") for i in range(3)
        }
    else:
        assert receipt is None
    model.save(tmp_path / "model")
    restored = Sporacast.load(tmp_path / "model")
    assert restored.predict().equals(model.predict())
    assert restored.explain()["fitted_parameters"]["calibration"] == receipt
    update = frame.tail(1).with_columns(
        pl.Series("ds", [pd.date_range(dates[-1], periods=2, freq=freq)[1]]), pl.lit(1.0).alias("y")
    )
    model.update(update)
    restored.update(update)
    assert restored.predict().equals(model.predict())
    assert restored.explain()["fitted_parameters"]["calibration"] == receipt


def test_v2_can_select_a_law_that_only_becomes_supported_after_v1(monkeypatch):
    from sporacast import Evaluation, Sporacast, ValidationOrigin, ValidationPlan

    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    clocks = dates.tz_localize("UTC")
    frame = pl.DataFrame({"unique_id": ["one"] * 20, "ds": dates, "y": [10.0] * 20})
    origins = tuple(
        ValidationOrigin(
            clocks[13 + i],
            clocks[14 + i] + pd.Timedelta(hours=1),
            clocks[14 + i] + pd.Timedelta(hours=2),
        )
        for i in range(6)
    )
    plan = ValidationPlan(origins[:2], origins[2:])

    class DelayedLaw:
        def __init__(self):
            self.issued, self.received = {}, set()

        def issue(self, history, ticks, ids, origin_id, issue_at, target_available_at, **kwargs):
            parent = np.full((len(ids), 1, 9), float(history[0, -1]) * 2)
            # This stand-in models a correction requiring three mature origins.
            native = parent.copy() if len(self.received) < 3 else parent / 2
            self.issued[origin_id] = pd.Timestamp(target_available_at)
            return {
                "quantiles": dict(
                    parent=parent,
                    hurdle=parent,
                    native=native,
                    bag=native,
                    downonly=native,
                    floor=native,
                )
            }

        def observe(self, origin_id, actual, received_at):
            assert origin_id not in self.received
            assert pd.Timestamp(received_at) >= self.issued[origin_id]
            self.received.add(origin_id)

        def freeze(self):
            pass

    model = Sporacast(
        freq="D",
        horizon=1,
        evaluation=Evaluation(metric="crps9", scale="activity"),
        residual_backend=object(),
    )
    engine = DelayedLaw()
    monkeypatch.setattr(model, "_new_engines", lambda: {False: engine})

    def issued_forecast(prefix, *, names=None, **kwargs):
        law = engine.issue(prefix.history, prefix.ticks, prefix.ids, **kwargs)
        outputs = {}
        for candidate in model._candidates:
            if not candidate["eligible"] or (names is not None and candidate["name"] not in names):
                continue
            q = (
                law["quantiles"][candidate["variant"]]
                if candidate["kind"] == "law"
                else np.full((1, 1, 9), 30.0)
            )
            outputs[candidate["name"]] = dict(quantiles=q, point=q[..., 4])
        return outputs, None, {False: law}

    monkeypatch.setattr(model, "_forecast_all", issued_forecast)
    model.fit(
        frame.head(14),
        validation=frame.tail(6),
        validation_plan=plan,
        issue_at=clocks[-1] + pd.Timedelta(hours=3),
    )
    assert model.selected_recipe()["recipe"] == "parent:q50"
    assert model.selected_recipe()["correction"] == "law:native"
    results = model.validation_results("v2")
    for name in ("identity", "law:native", "law:bag", "law:downonly", "law:floor"):
        assert len([row for row in results if row["correction"] == name]) == 4
    native = [row["score"] for row in results if row["correction"] == "law:native"]
    np.testing.assert_allclose(native, [1.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(model.predict()["q50"].to_numpy(), [10.0])


def test_new_calibration_loses_an_aggregate_tie_to_an_existing_law(monkeypatch):
    from sporacast import Evaluation, Sporacast

    dates = pd.date_range("2024-01-01", periods=26, freq="D")
    frame = pl.DataFrame({"unique_id": ["one"] * 26, "ds": dates, "y": [0.0, 2.0] * 10 + [0.0] * 6})

    class Law:
        def issue(
            self, history, ticks, series_ids, origin_id, issue_at, target_available_at, **kwargs
        ):
            origin = origin_id
            value = (
                [1.75, 1.75, 4.75][int(origin.split(":")[1])] if origin.startswith("v2:") else 0.75
            )
            return {
                "quantiles": {
                    "parent": np.full((len(history), 1, 9), value),
                    "native": np.full((len(history), 1, 9), 2.0),
                }
            }

        def observe(self, *args):
            pass

        def freeze(self):
            pass

    model = Sporacast(
        freq="D",
        horizon=1,
        evaluation=Evaluation(metric="rmsse", scale="none"),
        residual_backend=object(),
    )
    search = model.search_space

    def one_family(train):
        search(train)
        for candidate in model._candidates:
            candidate["eligible"] = (
                candidate["kind"] == "law"
                and not candidate["calendar"]
                and candidate["variant"] in ("parent", "native")
            )
        return model._candidates

    monkeypatch.setattr(model, "search_space", one_family)
    monkeypatch.setattr(model, "_new_engines", lambda: {False: Law()})
    model.fit(frame.head(20), validation=frame.tail(6))
    results = model.validation_results("v2")
    history = [
        row["score"] for row in results if row["correction"] == "history_calibrated_distribution"
    ]
    native = [row["score"] for row in results if row["correction"] == "law:native"]
    np.testing.assert_array_equal(history, [1.0, 1.0, 4.0])
    np.testing.assert_array_equal(native, [2.0, 2.0, 2.0])
    # Two block gains do not establish aggregate improvement over this control.
    assert model.selected_recipe()["correction"] == "law:native"


@pytest.mark.skipif(
    os.environ.get("SPORACAST_CORE_BACKEND_SMOKE") != "1", reason="explicit isolated 4.7 smoke"
)
def test_selected_law_survives_real_state_restore_and_new_observations(monkeypatch, tmp_path):
    from sporacast import ResidualBackend, Sporacast

    dates = pd.date_range("2024-01-01", periods=24, freq="D")
    counts = [0, 2, 0, 5, 1, 0, 4, 0, 3, 0, 8, 1, 0, 5, 0, 2, 0, 9, 20, 0, 3, 12, 1, 4]
    frame = pl.DataFrame({"unique_id": ["one"] * 24, "ds": dates, "y": np.array(counts, float)})
    backend = ResidualBackend(os.environ["SPORACAST_CORE_47_PYTHON"])
    model = Sporacast(freq="D", horizon=1, metric="scaled_crps9", residual_backend=backend)
    search = model.search_space

    def one_law_family(train):
        search(train)
        for candidate in model._candidates:
            if candidate["kind"] != "law" or candidate["calendar"]:
                candidate["eligible"] = False
        return model._candidates

    monkeypatch.setattr(model, "search_space", one_law_family)
    model.fit(frame.head(18), validation=frame.tail(6))
    # Exercise an admitted action without making the wiring test depend on
    # which particular law won this small panel's validation.
    base = model.selected_recipe()["v1_law_variant"]
    variant = "native" if base == "floor" else "floor"
    model._selected.update(correction=f"law:{variant}", law_variant=variant)
    model._fit_current(model._issue_at + pd.Timedelta(1, "ns"))
    laws = model._engines[False]._last_result["quantiles"]
    assert np.any(laws[variant] != laws[base])
    columns = [f"q{j}" for j in range(10, 100, 10)]
    np.testing.assert_array_equal(model.predict().select(columns).to_numpy(), laws[variant][:, 0])
    model.save(tmp_path / "model")
    restored = Sporacast.load(tmp_path / "model", residual_backend=backend)
    assert restored.predict().equals(model.predict())
    observation = pl.DataFrame(
        {"unique_id": ["one"], "ds": [dates[-1] + pd.Timedelta(days=1)], "y": [6.0]}
    )
    model.update(observation)
    restored.update(observation)
    assert restored.predict().equals(model.predict())
    assert restored.explain()["fitted_parameters"]["variant"] == variant
    np.testing.assert_array_equal(
        restored.predict().select(columns).to_numpy(),
        restored._engines[False]._last_result["quantiles"][variant][:, 0],
    )

    # A restored model needs the backend for its effective law, independent
    # of the different law that V1 originally selected.
    parent = next(
        item
        for item in model._candidates
        if item["kind"] == "law"
        and not item["calendar"]
        and item["variant"] == "parent"
        and item["readout"] == "q50"
    )
    residual = next(
        item
        for item in model._candidates
        if item["kind"] == "law"
        and not item["calendar"]
        and item["variant"] == variant
        and item["readout"] == "q50"
    )
    model._selected.update(recipe=parent["name"], v1_law_variant="parent")
    model.save(tmp_path / "effective_residual")
    without_backend = Sporacast.load(tmp_path / "effective_residual")
    before = without_backend.predict()
    next_observation = observation.with_columns(pl.col("ds") + pl.duration(days=1))
    with pytest.raises(ValueError, match="residual_backend"):
        without_backend.update(next_observation)
    assert without_backend.predict().equals(before)

    model._selected.update(
        recipe=residual["name"],
        v1_law_variant=variant,
        law_variant="parent",
        correction="law:parent",
    )
    model._fit_current(model._issue_at + pd.Timedelta(1, "ns"))
    model.save(tmp_path / "effective_parent")
    parent_only = Sporacast.load(tmp_path / "effective_parent")
    parent_only.update(next_observation)
    assert parent_only.selected_recipe()["law_variant"] == "parent"
    assert parent_only.explain()["fitted_parameters"]["variant"] == "parent"


def test_update_cannot_ignore_new_explicit_source_information_times():
    from sporacast import Evaluation, Sporacast

    frame = data(5).filter(pl.col("unique_id") == "a")
    model = Sporacast(freq="D", horizon=1, evaluation=Evaluation(metric="mase", scale="none")).fit(
        frame.head(4)
    )
    before = model.predict()
    with pytest.raises(ValueError, match="follow all included observations"):
        model.update(
            frame.tail(1),
            issue_at="2024-01-05T12:00:00Z",
            information_times=np.array(["2024-01-07"], dtype="datetime64[ns]"),
        )
    assert model.predict().equals(before)
    assert model._source_times is None
    model.update(
        frame.tail(1),
        issue_at="2024-01-05T12:00:00Z",
        information_times=np.array(["2024-01-05T10:00:00"], dtype="datetime64[ns]"),
    )
    assert model._source_times[str(np.datetime64("2024-01-05", "ns"))] == str(
        np.datetime64("2024-01-05T10:00:00", "ns")
    )


def test_count_only_corrections_cannot_use_partial_validation_membership(monkeypatch):
    from sporacast import Covariates, Evaluation, Sporacast

    dates = pd.date_range("2024-01-01", periods=18, freq="D")
    frame = pl.DataFrame(
        {
            "unique_id": ["one"] * 18,
            "ds": dates,
            "y": [0.0, 1.0] * 6 + [1.0, 1.0, 1.0, 0.5, 1.0, 1.0],
            "known": [1.0] * 18,
        }
    )
    model = Sporacast(
        freq="D",
        horizon=1,
        covariates=Covariates(static=("known",)),
        evaluation=Evaluation(metric="rmsse", scale="naive"),
    )

    def issued_forecast(prefix, **kwargs):
        quantiles = np.full((len(prefix.ids), 1, 9), 0.25)
        return {"direct": dict(quantiles=quantiles, point=quantiles[..., 4])}, None, {}

    monkeypatch.setattr(model, "_forecast_all", issued_forecast)
    monkeypatch.setattr(model, "_fit_current", lambda *args, **kwargs: None)
    model.fit(frame.head(12), validation=frame.tail(6))
    assert model.selected_recipe()["correction"] == "identity"
    results = model.validation_results("v2")
    for correction in ("identity", "distribution", "calibrated_distribution"):
        assert len([row for row in results if row["correction"] == correction]) == 3
    assert any(row.get("eligible") is False for row in results)


def test_v2_targets_cannot_change_v1_predictions_or_selection():
    from sporacast import Evaluation, Sporacast, ValidationPlan

    frame = data()
    train = frame.filter(pl.col("ds") < pl.date(2024, 1, 29))
    validation = frame.filter(pl.col("ds") >= pl.date(2024, 1, 29))
    plan = ValidationPlan.from_frame(validation, freq="D", horizon=3, source_timing="timestamp")
    boundary = plan.v2[0].train_end.tz_localize(None).to_datetime64()
    changed = validation.with_columns(
        pl.when(pl.col("ds") > pl.lit(boundary))
        .then(pl.col("y") + 100)
        .otherwise(pl.col("y"))
        .alias("y")
    )
    arguments = dict(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"))
    first = Sporacast(**arguments).fit(train, validation=validation, validation_plan=plan)
    second = Sporacast(**arguments).fit(train, validation=changed, validation_plan=plan)
    assert first.validation_results("v1") == second.validation_results("v1")
    assert first.selected_recipe()["recipe"] == second.selected_recipe()["recipe"]


def test_inspecting_new_search_space_cannot_mutate_fitted_policy():
    from sporacast import Evaluation, Sporacast

    model = Sporacast(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none")).fit(
        data()
    )
    before, profile = model.predict(), model.profile_report()
    model.search_space(data(12))
    assert model.profile_report() == profile
    assert model.predict().equals(before)


def test_categorical_future_model_runs_and_roundtrips(tmp_path):
    from sporacast import Covariates, Evaluation, Sporacast

    frame = data().with_columns(
        pl.when(pl.col("unique_id") == "a")
        .then(pl.lit("first"))
        .otherwise(pl.lit("second"))
        .alias("group"),
        (pl.col("ds").dt.day() % 2).cast(pl.String).alias("promo"),
    )
    model = Sporacast(
        freq="D",
        horizon=2,
        evaluation=Evaluation(metric="mase", scale="none"),
        covariates=Covariates(static=("group",), future=("promo",)),
    ).fit(frame)
    future = pl.DataFrame(
        {
            "unique_id": ["a", "a", "b", "b"],
            "ds": [date(2024, 2, 10), date(2024, 2, 11)] * 2,
            "promo": ["unseen", "1", "0", "1"],
        }
    )
    output = model.predict(future=future)
    assert output.height == 4 and np.isfinite(output["point"].to_numpy()).all()
    model.save(tmp_path)
    assert output.equals(Sporacast.load(tmp_path).predict(future=future))


def test_numeric_ids_keep_covariate_values_and_reject_incomplete_future():
    from sporacast import Covariates, Evaluation, Sporacast
    from sporacast._direct import supervised_rows
    from sporacast.data import Panel

    frame = data().with_columns(
        pl.when(pl.col("unique_id") == "a").then(7).otherwise(9).alias("unique_id"),
        pl.lit(4.0).alias("known"),
    )
    roles = Covariates(future=("known",))
    prepared = Panel.from_frame(frame, "D", covariates=roles)
    design, _, _, names = supervised_rows(prepared, horizon=1, lags=(1,), windows=(2,))
    assert np.all(design[:, names.index("future:known")] == 4.0)
    model = Sporacast(
        freq="D", horizon=2, evaluation=Evaluation(metric="mase", scale="none"), covariates=roles
    ).fit(frame)
    future = pl.DataFrame(
        {
            "unique_id": [7, 7, 9, 9],
            "ds": [date(2024, 2, 10), date(2024, 2, 11)] * 2,
            "known": [4.0] * 4,
        }
    )
    assert model.predict(future).height == 4
    for invalid in (
        future.head(3),
        future.with_columns(pl.lit(float("inf")).alias("known")),
        future.with_columns(pl.lit(None).alias("known")),
        future.with_columns(pl.lit(100.0).alias("y")),
    ):
        with pytest.raises(ValueError, match="future"):
            model.predict(invalid)


def test_failed_update_preserves_previous_forecast_and_clock():
    from sporacast import Evaluation, Sporacast

    frame = data()
    train, new = (
        frame.filter(pl.col("ds") < pl.date(2024, 2, 5)),
        frame.filter(pl.col("ds") >= pl.date(2024, 2, 5)),
    )
    model = Sporacast(freq="D", horizon=2, evaluation=Evaluation(metric="mase", scale="none")).fit(
        train
    )
    output = model.predict()
    with pytest.raises(ValueError, match="issue_at"):
        model.update(new, issue_at="2024-01-01T00:00:00Z")
    assert output.equals(model.predict())
    model.update(new)
    assert not output.equals(model.predict())


def test_only_engines_that_issued_an_origin_receive_its_outcome():
    from sporacast import Evaluation, Sporacast

    frame = data(28).with_columns(pl.lit(0.0).alias("y"))
    train = frame.filter(pl.col("ds") < pl.date(2024, 1, 21))
    validation = frame.filter(pl.col("ds") >= pl.date(2024, 1, 21))
    model = Sporacast(freq="D", horizon=2, evaluation=Evaluation(metric="mase", scale="none")).fit(
        train, validation=validation
    )
    assert model.selected_recipe()["recipe"] == "empirical"
    assert np.all(model.predict()["point"].to_numpy() == 0.0)


def test_direct_route_cannot_declare_a_future_target_mature_early():
    from dataclasses import replace

    import pandas as pd

    from sporacast import Evaluation, Sporacast, ValidationPlan

    frame = data()
    train = frame.filter(pl.col("ds") < pl.date(2024, 1, 29))
    validation = frame.filter(pl.col("ds") >= pl.date(2024, 1, 29))
    plan = ValidationPlan.from_frame(validation, freq="D", horizon=3, source_timing="timestamp")
    first = replace(
        plan.v1[0],
        target_available_at=plan.v1[0].issue_at + pd.Timedelta(1, "ns"),
        received_at=None,
    )
    invalid = ValidationPlan((first, *plan.v1[1:]), plan.v2)
    with pytest.raises(ValueError, match="availability"):
        Sporacast(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none")).fit(
            train, validation=validation, validation_plan=invalid
        )


def test_declared_history_retention_is_shared_and_persisted(tmp_path):
    from sporacast import Evaluation, Sporacast

    frame = data()
    model = Sporacast(
        freq="D", horizon=2, evaluation=Evaluation(metric="mase", scale="none"), history_window=20
    ).fit(frame)
    assert model.profile_report()["support"]["grid_periods"] == 20
    assert model.explain()["data_policy"]["history_window"] == 20
    model.save(tmp_path)
    restored = Sporacast.load(tmp_path)
    assert restored.explain()["data_policy"] == model.explain()["data_policy"]
    assert restored.predict().equals(model.predict())


def test_names_and_row_order_do_not_define_the_recipe_or_forecast():
    from sporacast import Covariates, Evaluation, Sporacast

    frame = data().with_columns(pl.lit(2.0).alias("attribute"))
    arguments = dict(freq="D", horizon=2, evaluation=Evaluation(metric="mase", scale="none"))
    original = Sporacast(**arguments, covariates=Covariates(static=("attribute",))).fit(frame)
    renamed = (
        frame.with_columns(
            pl.when(pl.col("unique_id") == "a")
            .then(pl.lit("zz"))
            .otherwise(pl.lit("aa"))
            .alias("unique_id")
        )
        .rename({"unique_id": "key", "ds": "time", "y": "value", "attribute": "x"})
        .reverse()
    )
    other = Sporacast(
        **arguments,
        covariates=Covariates(static=("x",)),
        id_col="key",
        time_col="time",
        target_col="value",
    ).fit(renamed)
    restored = (
        other.predict()
        .with_columns(
            pl.when(pl.col("key") == "zz").then(pl.lit("a")).otherwise(pl.lit("b")).alias("key")
        )
        .rename({"key": "unique_id", "time": "ds"})
        .sort(["unique_id", "ds"])
    )
    assert original.selected_recipe()["recipe"] == other.selected_recipe()["recipe"]
    np.testing.assert_allclose(
        original.predict().drop("unique_id", "ds").to_numpy(),
        restored.drop("unique_id", "ds").to_numpy(),
        rtol=0,
        atol=1e-12,
    )


def test_forecast_observer_receives_detached_issued_predictions_only():
    from sporacast import Evaluation, Sporacast

    frame = data()
    train = frame.filter(pl.col("ds") < pl.date(2024, 1, 29))
    validation = frame.filter(pl.col("ds") >= pl.date(2024, 1, 29))
    calls = []

    def observer(**event):
        calls.append(event)
        assert "y" not in event["forecast"].columns
        assert "actual" not in event
        event["forecast"] = event["forecast"].with_columns(pl.lit(10000.0).alias("point"))
        return event["forecast"]

    parameters = dict(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"))
    ordinary = Sporacast(**parameters).fit(train, validation=validation)
    inspected = Sporacast(**parameters).fit(
        train, validation=validation, forecast_observer=observer
    )
    assert calls and {event["stage"] for event in calls} == {"v1", "v2"}
    assert inspected.predict().equals(ordinary.predict())


def test_explanation_shows_actual_fitted_coordinates_and_coefficients():
    from sporacast import Covariates, Evaluation, Sporacast

    frame = data().with_columns(pl.lit(2.0).alias("attribute"))
    model = Sporacast(
        freq="D",
        horizon=2,
        covariates=Covariates(static=("attribute",)),
        evaluation=Evaluation(metric="mase", scale="none"),
    ).fit(frame)
    details = model.explain()["fitted_parameters"]
    assert details["kind"] == "direct"
    assert details["supervised_rows"] > 0
    assert details["feature_names"] and details["quantile_levels"] == [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
    ]
    assert details["calibration"] is None
