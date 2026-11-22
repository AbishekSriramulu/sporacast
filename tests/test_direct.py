import numpy as np
import pandas as pd
import polars as pl


def test_categorical_features_use_only_prior_observations():
    from sporacast._direct import supervised_rows
    from sporacast.data import Covariates, Panel

    frame = pl.DataFrame(
        {
            "unique_id": ["a"] * 6,
            "ds": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 6), eager=True),
            "y": [1.0, 3.0, 5.0, 7.0, 9.0, 11.0],
            "category": ["x"] * 6,
        }
    )
    data = Panel.from_frame(frame, freq="D", covariates=Covariates(future=("category",)))
    x, y, _, names = supervised_rows(data, horizon=1, lags=(1,), windows=(2,))
    index = names.index("future:category:mean")
    # First eligible issuance has observed 1 and 3; its future 5 is absent.
    assert x[0, index] == 2.0
    assert y[0] == 5.0
    changed = Panel.from_frame(
        frame.with_columns(
            pl.when(pl.col("ds") >= pl.date(2024, 1, 3))
            .then(1000.0)
            .otherwise(pl.col("y"))
            .alias("y")
        ),
        freq="D",
        covariates=Covariates(future=("category",)),
    )
    x2, _, _, _ = supervised_rows(changed, horizon=1, lags=(1,), windows=(2,))
    assert x2[0, index] == x[0, index]


def test_empirical_law_is_supported_and_ordered():
    from sporacast._direct import empirical_law

    quantiles = empirical_law(np.array([[np.nan, 0.0, 0.0, 2.0], [3.0, 3.0, 3.0, 3.0]]), 2)
    assert quantiles.shape == (2, 2, 9)
    assert np.all(np.diff(quantiles, axis=-1) >= 0)
    assert np.all(quantiles[1] == 3.0)


def test_ragged_direct_design_preserves_shape_and_issuance_order():
    from sporacast._direct import supervised_rows
    from sporacast.data import Panel

    dates = pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 6), eager=True)
    frame = pl.DataFrame(
        {
            "unique_id": ["a"] * 6 + ["b"] * 4 + ["c"] * 2,
            "ds": pl.concat([dates, dates[2:], dates[4:]]),
            "y": [0, 1, 0, 2, 0, 4, None, 8, 0, 16, 32, 64],
        }
    )
    design, labels, members, names = supervised_rows(
        Panel.from_frame(frame, "D"), horizon=4, lags=(2,), windows=(3,)
    )
    np.testing.assert_array_equal(members, [0] * 9 + [1, 1, 0, 1, 2])
    np.testing.assert_array_equal(labels, [0, 2, 0, 4, 2, 0, 4, 0, 4, 0, 16, 4, 16, 64])
    np.testing.assert_array_equal(
        design[:, names.index("lead")], [1, 2, 3, 4, 1, 2, 3, 1, 2, 1, 2, 1, 1, 1]
    )
    assert np.isnan(design[9, names.index("lag:2")])


def test_direct_covariates_keep_submicrosecond_history_and_future_keys():
    from sporacast import Sporacast
    from sporacast._direct import _checked_future, _design, supervised_rows
    from sporacast.data import Covariates, Panel

    ticks = (
        np.datetime64("2024-01-01", "ns")
        + np.timedelta64(321, "ns")
        + np.arange(10) * np.timedelta64(1, "h")
    )
    observed = pl.DataFrame(
        {
            "unique_id": ["a"] * 9,
            "ds": ticks[:-1],
            "y": np.arange(9),
            "past": np.arange(9),
            "future": np.arange(9) + 20,
        }
    )
    panel = Panel.from_frame(
        observed, "h", covariates=Covariates(historical=("past",), future=("future",))
    )
    options = dict(horizon=1, lags=(1,), windows=(3,))
    x, _, _, names = supervised_rows(panel, **options)
    np.testing.assert_array_equal(x[:, names.index("historical:past")], np.arange(1, 8))
    np.testing.assert_array_equal(x[:, names.index("future:future")], np.arange(22, 29))

    future = pl.DataFrame({"unique_id": ["a"], "ds": ticks[-1:], "future": [29]})
    prepared = _checked_future(panel, 1, future)
    features, _, _, _ = _design(panel, **options, future=prepared, training=False)
    assert features[0, names.index("future:future")] == 29

    model = Sporacast(freq="h", horizon=1, covariates=panel.covariates, lags=(1,))
    model.fit(observed[:6], validation=observed[6:])
    prediction = model.predict(future)
    np.testing.assert_array_equal(prediction["ds"].to_numpy(), ticks[-1:])

    zoned = observed.with_columns(pl.col("ds").dt.convert_time_zone("Australia/Sydney"))
    equivalent = Sporacast(freq="h", horizon=1, covariates=panel.covariates, lags=(1,))
    equivalent.fit(zoned[:6], validation=zoned[6:])
    assert equivalent.predict(future).equals(prediction)

    # Time-zone aware Pandas inputs represent the same UTC instants.
    columns = observed.to_dict(as_series=False)
    columns["ds"] = pd.DatetimeIndex(ticks[:-1], tz="UTC").tz_convert("Australia/Sydney")
    pandas_history = pd.DataFrame(columns)
    pandas_future = pd.DataFrame(
        {"unique_id": ["a"], "ds": pd.DatetimeIndex(ticks[-1:], tz="UTC"), "future": [29]}
    )
    equivalent = Sporacast(freq="h", horizon=1, covariates=panel.covariates, lags=(1,))
    equivalent.fit(pandas_history.iloc[:6], validation=pandas_history.iloc[6:])
    assert equivalent.predict(pandas_future).equals(prediction)
