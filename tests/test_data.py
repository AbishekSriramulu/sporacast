"""Public regular-panel and role contracts."""

import importlib.util
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest


def api():
    assert importlib.util.find_spec("sporacast.data") is not None, "Panel primitive is absent"
    from sporacast.data import Covariates, Panel

    return Covariates, Panel


def frame():
    return pl.DataFrame(
        {
            "unique_id": ["b", "a", "b", "a", "b", "a"],
            "ds": [
                "2024-01-01",
                "2024-01-01",
                "2024-01-02",
                "2024-01-02",
                "2024-01-03",
                "2024-01-03",
            ],
            "y": [None, 0.0, 2.0, 1.0, 0.0, 0.0],
        }
    )


def test_polars_and_pandas_canonical_history_keep_unknown_distinct_from_zero():
    _, Panel = api()
    original = frame()
    a = Panel.from_frame(original, "D")
    b = Panel.from_frame(pd.DataFrame(original.to_dict(as_series=False)), "D")
    assert a.ids == ("a", "b")
    np.testing.assert_array_equal(a.history, [[0.0, 1.0, 0.0], [np.nan, 2.0, 0.0]])
    np.testing.assert_array_equal(a.history, b.history)
    assert a.history.dtype == np.float64 and a.ticks.dtype == np.dtype("datetime64[ns]")
    assert a.original.equals(original)


@pytest.mark.parametrize(
    "kind", ["duplicate", "negative", "infinite", "interior_unknown", "interior_gap"]
)
def test_invalid_history_never_compresses_or_fills(kind):
    _, Panel = api()
    data = frame()
    if kind == "duplicate":
        data = pl.concat([data, data.head(1)])
    elif kind == "negative":
        data = data.with_columns(
            pl.when(pl.col("y") == 2).then(-1.0).otherwise(pl.col("y")).alias("y")
        )
    elif kind == "infinite":
        data = data.with_columns(
            pl.when(pl.col("y") == 2).then(float("inf")).otherwise(pl.col("y")).alias("y")
        )
    elif kind == "interior_unknown":
        data = data.with_columns(
            pl.when((pl.col("unique_id") == "a") & (pl.col("ds") == "2024-01-02"))
            .then(None)
            .otherwise(pl.col("y"))
            .alias("y")
        )
    else:
        data = data.filter(~((pl.col("unique_id") == "a") & (pl.col("ds") == "2024-01-02")))
    with pytest.raises(ValueError):
        Panel.from_frame(data, "D")


def test_ragged_leading_start_prefix_future_dates_and_state():
    _, Panel = api()
    data = frame().filter(~((pl.col("unique_id") == "b") & (pl.col("ds") == "2024-01-01")))
    panel = Panel.from_frame(data, "D")
    assert np.isnan(panel.history[1, 0])
    prefix = panel.prefix("2024-01-02T00:00:00Z")
    assert prefix.history.shape == (2, 2)
    np.testing.assert_array_equal(
        prefix.future_dates(2), np.array(["2024-01-03", "2024-01-04"], dtype="datetime64[ns]")
    )
    restored = Panel.from_dict(json.loads(json.dumps(panel.to_dict(), allow_nan=False)))
    assert restored.frame.equals(panel.frame)
    np.testing.assert_array_equal(restored.history, panel.history)


def test_month_grid_roles_static_and_schema_are_explicit():
    Covariates, Panel = api()
    data = pl.DataFrame(
        {
            "key": [7, 7, 7],
            "time": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "value": [0.0, 1.0, 0.0],
            "kind": ["x"] * 3,
            "past": [1.0, 2.0, 3.0],
            "plan": ["l", "h", "l"],
        }
    )
    roles = Covariates(static=("kind",), historical=("past",), future=("plan",))
    panel = Panel.from_frame(
        data, "MS", id_col="key", time_col="time", target_col="value", covariates=roles
    )
    assert panel.ids == (7,) and panel.covariates == roles
    assert set(panel.categorical_schema) == {"kind", "plan"}
    assert panel.future_dates(1)[0] == np.datetime64("2024-04-01", "ns")
    with pytest.raises(ValueError):
        Covariates(static=("x",), future=("x",))
    with pytest.raises(ValueError):
        Panel.from_frame(
            data.with_columns(pl.Series("kind", ["x", "y", "x"])),
            "MS",
            id_col="key",
            time_col="time",
            target_col="value",
            covariates=roles,
        )


def test_nan_series_identifier_is_missing_not_a_new_series():
    _, Panel = api()
    data = pl.DataFrame(
        {
            "unique_id": [1.0, 1.0, float("nan"), float("nan")],
            "ds": ["2024-01-01", "2024-01-02"] * 2,
            "y": [0.0, 1.0, 0.0, 1.0],
        }
    )
    with pytest.raises(ValueError):
        Panel.from_frame(data, "D")
