"""User column names and supported schemas survive explicit state storage."""

import numpy as np
import polars as pl
import pytest

from sporacast import Covariates, Evaluation, Sporacast
from sporacast.data import Panel
from sporacast.persistence import read_state, write_state


def frame():
    return pl.DataFrame(
        {
            "unique_id": ["a"] * 4,
            "ds": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            "y": [0.25, 1.25, 0.25, 2.25],
        }
    )


@pytest.mark.parametrize("name", ["__array__", "__tuple__", "__mapping__"])
def test_public_model_accepts_reserved_tag_column_names(tmp_path, name):
    model = Sporacast(
        freq="D", horizon=1, target_col=name, evaluation=Evaluation(metric="mase", scale="none")
    ).fit(frame().rename({"y": name}))
    # This profile-only control performs no direct/native fitting.
    assert model.explain()["fitted_parameters"]["kind"] == "empirical"
    model.save(tmp_path)
    restored = Sporacast.load(tmp_path)
    assert restored.predict().equals(model.predict())


@pytest.mark.parametrize("dtype", [pl.Float64, pl.String, pl.Categorical, pl.Enum(["a", "b"])])
def test_all_null_supported_covariate_keeps_its_schema(tmp_path, dtype):
    panel = Panel.from_frame(
        frame().with_columns(pl.lit(None, dtype=dtype).alias("past")),
        "D",
        covariates=Covariates(historical=("past",)),
    )
    write_state(tmp_path, {"panel": panel.to_dict()})
    restored = Panel.from_dict(read_state(tmp_path)["panel"])
    assert restored.frame.schema == panel.frame.schema
    assert restored.frame.equals(panel.frame)


def test_panel_preserves_numeric_ids_covariates_and_nan_null_distinction(tmp_path):
    data = frame().with_columns(
        pl.Series("unique_id", [2**63 + 123] * 4, dtype=pl.UInt64),
        pl.Series("static", [7] * 4, dtype=pl.Int8),
        pl.Series("past", [None, np.nan, 1.25, 2.5], dtype=pl.Float32),
        pl.Series("plan", ["a", "b", "a", "b"], dtype=pl.Enum(["b", "a", "unused"])),
    )
    panel = Panel.from_frame(
        data, "D", covariates=Covariates(static=("static",), historical=("past",), future=("plan",))
    )
    write_state(tmp_path, {"panel": panel.to_dict()})
    restored = Panel.from_dict(read_state(tmp_path)["panel"])
    assert restored.frame.schema == panel.frame.schema
    assert restored.frame.equals(panel.frame)
    assert restored.ids == (2**63 + 123,)
    np.testing.assert_equal(restored.history, panel.history)


def test_panel_preserves_nanosecond_calendar(tmp_path):
    data = frame().with_columns(
        pl.Series("ds", np.arange(4, dtype=np.int64) * 1_000_000_000 + 123, dtype=pl.Datetime("ns"))
    )
    panel = Panel.from_frame(data, "s")
    np.testing.assert_array_equal(panel.ticks, data["ds"].to_numpy())
    write_state(tmp_path, {"panel": panel.to_dict()})
    restored = Panel.from_dict(read_state(tmp_path)["panel"])
    np.testing.assert_array_equal(restored.ticks, panel.ticks)
    assert restored.frame.equals(panel.frame)


def test_panel_state_does_not_accept_arbitrary_dtype_names():
    state = Panel.from_frame(frame(), "D").to_dict()
    state["frame"]["y"]["dtype"] = {"kind": "Object"}
    with pytest.raises(ValueError, match="unsupported panel-state dtype"):
        Panel.from_dict(state)
