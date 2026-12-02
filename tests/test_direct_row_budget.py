import numpy as np
import polars as pl
import pytest


def test_direct_budget_covers_available_leads_and_keeps_full_history(tmp_path):
    from sporacast import Sporacast

    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 24), eager=True)
    frame = pl.DataFrame(
        {
            "unique_id": ["a"] * 24 + ["b"] * 24,
            "ds": pl.concat([dates, dates]),
            "y": [20 + i + 0.1 for i in range(24)] + [40 + i + 0.2 for i in range(24)],
        }
    )
    model = Sporacast(
        freq="D",
        horizon=4,
        metric="scaled_crps9",
        direct_row_budget=64,
        lags=(1, 2),
    ).fit(
        frame.filter(pl.col("ds") <= dates[-6]),
        validation=frame.filter((pl.col("ds") > dates[-6]) & (pl.col("ds") <= dates[-2])),
    )
    details = model.explain()["fitted_parameters"]
    assert model.profile_report()["support"]["grid_periods"] == 19
    assert details["supervised_rows"] == 64
    report = details["supervised_row_support"]
    assert report["budget_binding"]
    assert report["available_by_lead"] == [42, 40, 38, 36]
    assert sum(report["fitted_by_lead"]) == 64
    assert min(report["fitted_by_lead"]) >= 1
    assert report["positive_weight_by_lead"] == report["fitted_by_lead"]
    assert all(a >= b for a, b in zip(report["available_by_lead"], report["fitted_by_lead"]))

    forecast = model.predict()
    model.save(tmp_path)
    restored = Sporacast.load(tmp_path)
    assert restored.predict().equals(forecast)
    assert restored.explain()["fitted_parameters"]["supervised_row_support"] == report
    new = frame.filter(pl.col("ds") == dates[-1])
    model.update(new)
    restored.update(new)
    assert restored.predict().equals(model.predict())
    assert restored.explain()["fitted_parameters"]["supervised_rows"] == 64


def test_binding_direct_row_budget_preserves_fit_under_id_relabeling():
    from sporacast._direct import DirectTrees
    from sporacast.data import Covariates, Panel
    from sporacast.evaluation import Evaluation

    rng = np.random.default_rng(42)
    frame = pl.DataFrame(
        {
            "unique_id": np.repeat(["a", "b", "c"], 50),
            "ds": np.tile(np.datetime64("2024-01-01", "D") + np.arange(50), 3).astype("datetime64[ns]"),
            "y": np.tile(rng.poisson(2.0, size=50).astype(float), 3),
            "attribute": np.arange(150, dtype=np.float64),
        }
    )
    options = dict(horizon=7, lags=(1, 2), windows=(7,), period=7, row_budget=90)
    evaluation = Evaluation(metric="crps9", scale="activity", floor=1)
    original = Panel.from_frame(frame, "D", covariates=Covariates(historical=("attribute",)))
    renamed = Panel.from_frame(
        frame.with_columns(pl.col("unique_id").replace_strict({"a": "z", "b": "y", "c": "x"}))
        .reverse()
        .rename({"unique_id": "series", "ds": "time", "y": "value", "attribute": "signal"}),
        "D",
        "series",
        "time",
        "value",
        Covariates(historical=("signal",)),
    )
    a, b = (DirectTrees(**options).fit(panel, evaluation) for panel in (original, renamed))
    np.testing.assert_array_equal(a.predict(original), b.predict(renamed)[::-1])
    assert a.models == b.models


def test_nonbinding_direct_budget_keeps_default_covariate_forecasts():
    from sporacast._direct import DirectTrees
    from sporacast.data import Covariates, Panel
    from sporacast.evaluation import Evaluation

    frame = pl.DataFrame(
        {
            "unique_id": ["a"] * 20,
            "ds": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 20), eager=True),
            "y": [float(i % 4) for i in range(20)],
            "group": ["one"] * 20,
        }
    )
    panel = Panel.from_frame(frame, "D", covariates=Covariates(static=("group",)))
    options = dict(horizon=3, lags=(1,), windows=(3,))
    evaluation = Evaluation(metric="crps9", scale="none")
    original = DirectTrees(**options).fit(panel, evaluation)
    nonbinding = DirectTrees(**options, row_budget=64).fit(panel, evaluation)
    assert original.models == nonbinding.models
    np.testing.assert_array_equal(original.predict(panel), nonbinding.predict(panel))
    with pytest.raises(ValueError, match="numeric covariates"):
        DirectTrees(**options, row_budget=12).fit(panel, evaluation)


def test_binding_budget_reports_unavailable_leads_and_rejects_undefined_scales():
    from sporacast._direct import DirectTrees
    from sporacast.data import Panel
    from sporacast.evaluation import Evaluation

    series = [0, 2, 0, 2, 0]
    frame = pl.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], 5),
            "ds": np.tile(np.datetime64("2024-01-01", "D") + np.arange(5), 2).astype("datetime64[ns]"),
            "y": [*series, *series],
        }
    )
    panel = Panel.from_frame(frame, "D")
    options = dict(horizon=5, lags=(2,), windows=(2,), row_budget=5)
    model = DirectTrees(**options).fit(panel, Evaluation(metric="crps9", scale="none"))
    assert model.row_support["available_by_lead"] == [6, 4, 2, 0, 0]
    assert model.row_support["fitted_by_lead"] == [2, 2, 1, 0, 0]
    assert model.predict(panel).shape == (2, 5, 9)
    with pytest.raises(ValueError, match="positive finite scale"):
        DirectTrees(**options).fit(
            panel, Evaluation(metric="crps9", scale="naive", seasonal_lag=2)
        )
