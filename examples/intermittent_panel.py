"""Small synthetic consumer; no benchmark or private input is needed."""

import argparse
from datetime import date, timedelta

import numpy as np
import polars as pl

from sporacast import Covariates, Evaluation, Sporacast


def main(with_covariates=False):
    rng = np.random.default_rng(17)
    length, series = 70, 4
    values = rng.poisson(0.6, (series, length)).astype(float)
    frame = pl.DataFrame(
        {
            "unique_id": np.repeat([f"series-{i}" for i in range(series)], length),
            "ds": [
                date(2024, 1, 1) + timedelta(days=t) for _ in range(series) for t in range(length)
            ],
            "y": values.ravel(),
        }
    )
    covariates, future = Covariates(), None
    if with_covariates:
        frame = frame.with_columns(
            pl.Series("segment", np.repeat(["a", "b", "a", "b"], length)),
            pl.Series("observed_signal", np.tile(np.linspace(0, 1, length), series)),
            pl.col("ds").dt.weekday().cast(pl.String).alias("calendar"),
        )
        covariates = Covariates(
            static=("segment",), historical=("observed_signal",), future=("calendar",)
        )
        dates = [frame["ds"].max() + timedelta(days=h) for h in range(1, 8)]
        future = pl.DataFrame(
            {
                "unique_id": np.repeat([f"series-{i}" for i in range(series)], 7),
                "ds": dates * series,
            }
        ).with_columns(pl.col("ds").dt.weekday().cast(pl.String).alias("calendar"))
    train = frame.filter(pl.col("ds") < pl.date(2024, 2, 26))
    validation = frame.filter(pl.col("ds") >= pl.date(2024, 2, 26))
    model = Sporacast(
        freq="D",
        horizon=7,
        covariates=covariates,
        evaluation=Evaluation(metric="mase", scale="naive", seasonal_lag=7, floor=0.01),
    )
    model.fit(train, validation=validation)
    print(model.selected_recipe())
    with pl.Config(tbl_formatting="ASCII_FULL"):
        print(model.predict(future=future))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--covariates", action="store_true")
    main(parser.parse_args().covariates)
