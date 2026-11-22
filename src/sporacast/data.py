"""Canonical Polars preparation for nonnegative regular panels."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd
import polars as pl


def as_polars(frame) -> pl.DataFrame:
    """Detach a Polars or pandas frame without requiring a pandas Arrow bridge."""
    if isinstance(frame, pl.DataFrame):
        return frame.clone()
    if isinstance(frame, pd.DataFrame):
        columns = {}
        for name, values in frame.items():
            if pd.api.types.is_datetime64_any_dtype(values.dtype):
                # NumPy keeps nanoseconds and represents timezone-aware values in UTC.
                columns[str(name)] = pl.Series(str(name), values.to_numpy(dtype="datetime64[ns]"))
            else:
                columns[str(name)] = [
                    None if pd.isna(value) else value for value in values.tolist()
                ]
        return pl.DataFrame(columns, infer_schema_length=None)
    raise TypeError("expected a Polars or pandas DataFrame")


def _utc_ticks(values) -> np.ndarray:
    values = values.to_numpy() if isinstance(values, pl.Series) else list(values)
    result = pd.to_datetime(values, utc=True, errors="raise", format="mixed")
    if result.isna().any():
        raise ValueError("timestamps cannot be missing")
    return result.tz_localize(None).to_numpy(dtype="datetime64[ns]")


def _json_value(value):
    if isinstance(value, (datetime, date, pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


_SCALAR_DTYPES = {
    str(dtype): dtype
    for dtype in (
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.Int128,
        pl.UInt8,
        pl.UInt16,
        pl.UInt32,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
        pl.Boolean,
        pl.String,
        pl.Categorical,
        pl.Binary,
        pl.Date,
        pl.Time,
    )
}


def _column_state(series):
    dtype = series.dtype
    kind = str(dtype.base_type())
    description = {"kind": kind}
    if isinstance(dtype, pl.Enum):
        description["categories"] = dtype.categories.to_list()
    elif isinstance(dtype, (pl.Datetime, pl.Duration)):
        description["unit"] = dtype.time_unit
        if isinstance(dtype, pl.Datetime):
            description["zone"] = dtype.time_zone
    elif isinstance(dtype, pl.Decimal):
        description.update(precision=dtype.precision, scale=dtype.scale)
    elif kind not in _SCALAR_DTYPES:
        raise ValueError(f"unsupported panel-state dtype: {dtype}")
    values = series.to_physical().to_list() if dtype.is_temporal() else series.to_list()
    if dtype == pl.Binary:
        values = [None if value is None else value.hex() for value in values]
    elif isinstance(dtype, pl.Decimal):
        values = [None if value is None else str(value) for value in values]
    return {
        "dtype": description,
        "values": [_json_value(value) for value in values],
        "nan": np.flatnonzero(series.is_nan().fill_null(False).to_numpy()).tolist()
        if dtype in (pl.Float32, pl.Float64)
        else [],
    }


def _column_from_state(name, state):
    description = state["dtype"]
    kind = description["kind"]
    if kind in _SCALAR_DTYPES:
        dtype = _SCALAR_DTYPES[kind]
    elif kind == "Enum":
        categories = description["categories"]
        if not isinstance(categories, list) or any(not isinstance(v, str) for v in categories):
            raise ValueError("invalid panel-state enum")
        dtype = pl.Enum(categories)
    elif kind in ("Datetime", "Duration"):
        if description["unit"] not in ("ms", "us", "ns"):
            raise ValueError("invalid panel-state temporal unit")
        dtype = (
            pl.Datetime(description["unit"], description["zone"])
            if kind == "Datetime"
            else pl.Duration(description["unit"])
        )
    elif kind == "Decimal":
        dtype = pl.Decimal(description["precision"], description["scale"])
    else:
        raise ValueError(f"unsupported panel-state dtype: {kind}")
    values = list(state["values"])
    positions = state["nan"]
    if positions and dtype not in (pl.Float32, pl.Float64):
        raise ValueError("only floating panel columns may contain NaN")
    for position in positions:
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or not 0 <= position < len(values)
        ):
            raise ValueError("invalid panel-state NaN position")
        if values[position] is not None:
            raise ValueError("invalid panel-state NaN value")
        values[position] = np.nan
    if dtype.is_temporal():
        return pl.Series(name, values, dtype=pl.Int64).cast(dtype)
    if dtype == pl.Binary:
        values = [None if value is None else bytes.fromhex(value) for value in values]
    if isinstance(dtype, pl.Decimal):
        return pl.Series(name, values, dtype=pl.String).cast(dtype)
    return pl.Series(name, values, dtype=dtype, strict=True)


@dataclass(frozen=True)
class Covariates:
    static: tuple[str, ...] = ()
    historical: tuple[str, ...] = ()
    future: tuple[str, ...] = ()

    def __post_init__(self):
        for name in ("static", "historical", "future"):
            value = getattr(self, name)
            if isinstance(value, str):
                raise ValueError("covariate roles require sequences of column names")
            value = tuple(value)
            if any(not isinstance(x, str) or not x for x in value):
                raise ValueError("covariate names must be nonempty strings")
            object.__setattr__(self, name, value)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("covariate roles must be unique and disjoint")

    @property
    def columns(self):
        return self.static + self.historical + self.future

    def to_dict(self):
        return {k: list(getattr(self, k)) for k in ("static", "historical", "future")}

    @classmethod
    def from_dict(cls, state):
        return cls(**state)


@dataclass(frozen=True)
class Panel:
    frame: pl.DataFrame
    original: pl.DataFrame
    ids: tuple[Any, ...]
    ticks: np.ndarray
    history: np.ndarray
    freq: str
    id_col: str
    time_col: str
    target_col: str
    covariates: Covariates
    categorical_schema: dict[str, tuple]

    @classmethod
    def from_frame(
        cls, frame, freq, id_col="unique_id", time_col="ds", target_col="y", covariates=Covariates()
    ):
        original = as_polars(frame)
        roles = (
            covariates if isinstance(covariates, Covariates) else Covariates.from_dict(covariates)
        )
        keys = (id_col, time_col, target_col)
        if len(set(keys)) != 3 or set(keys).intersection(roles.columns):
            raise ValueError("id, time, target and covariate roles must be distinct")
        required = set(keys) | set(roles.columns)
        if set(original.columns) != required or not original.height:
            raise ValueError("panel requires a nonempty frame with exactly declared columns")
        if original[id_col].null_count() or (
            original.schema[id_col].is_numeric()
            and not np.isfinite(original[id_col].cast(pl.Float64).to_numpy()).all()
        ):
            raise ValueError("series identifiers cannot be missing or nonfinite")
        try:
            offset = pd.tseries.frequencies.to_offset(freq)
            if offset.n <= 0:
                raise ValueError("frequency must advance time")
            ticks = _utc_ticks(original[time_col])
            data = original.with_columns(
                pl.Series(time_col, ticks), pl.col(target_col).cast(pl.Float64, strict=True)
            )
        except (TypeError, ValueError, pl.exceptions.PolarsError) as error:
            raise ValueError("invalid time grid or numeric target") from error
        if data.select(id_col, time_col).is_duplicated().any():
            raise ValueError("duplicate series/time keys")
        target = data[target_col].to_numpy()
        if np.isinf(target).any() or (target[np.isfinite(target)] < 0).any():
            raise ValueError("observed target must be finite and nonnegative")
        data = data.sort([id_col, time_col])
        ids = tuple(data[id_col].unique(maintain_order=True).to_list())
        grid = pd.date_range(pd.Timestamp(ticks.min()), pd.Timestamp(ticks.max()), freq=offset)
        calendar = grid.to_numpy(dtype="datetime64[ns]")
        if not len(calendar) or calendar[0] != ticks.min() or calendar[-1] != ticks.max():
            raise ValueError("timestamps do not lie on the declared regular grid")
        history = np.full((len(ids), len(calendar)), np.nan, dtype=np.float64)
        for j, group in enumerate(data.partition_by(id_col, maintain_order=True)):
            dates = group[time_col].to_numpy().astype("datetime64[ns]")
            start = int(np.searchsorted(calendar, dates[0]))
            if not np.array_equal(dates, calendar[start:]):
                raise ValueError("interior gaps or incomplete ending periods are not allowed")
            y = group[target_col].to_numpy().astype(np.float64)
            observed = np.flatnonzero(np.isfinite(y))
            if not len(observed) or not np.isfinite(y[observed[0] :]).all():
                raise ValueError("only leading unknown target observations are allowed")
            history[j, start:] = y
            for name in roles.static:
                if group[name].null_count() or group[name].n_unique() != 1:
                    raise ValueError("static covariates must be known and constant within series")
        categorical = {}
        for name in roles.columns:
            dtype = data.schema[name]
            if dtype in (pl.String, pl.Categorical, pl.Boolean) or isinstance(dtype, pl.Enum):
                categorical[name] = tuple(data[name].drop_nulls().unique().sort().to_list())
            elif dtype.is_numeric():
                if np.isinf(data[name].cast(pl.Float64).to_numpy()).any():
                    raise ValueError("covariates cannot contain infinity")
            else:
                raise ValueError("covariates must be numeric or categorical")
        history.setflags(write=False)
        calendar.setflags(write=False)
        return cls(
            data,
            original,
            ids,
            calendar,
            history,
            str(freq),
            id_col,
            time_col,
            target_col,
            roles,
            categorical,
        )

    def prefix(self, end):
        stamp = _utc_ticks([end])[0]
        selected = self.frame.filter(pl.col(self.time_col) <= pl.lit(stamp))
        result = type(self).from_frame(
            selected, self.freq, self.id_col, self.time_col, self.target_col, self.covariates
        )
        if result.ids != self.ids:
            raise ValueError("prefix must retain the complete declared series membership")
        return result

    def future_dates(self, horizon):
        if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        return pd.date_range(
            pd.Timestamp(self.ticks[-1]), periods=int(horizon) + 1, freq=self.freq
        ).to_numpy(dtype="datetime64[ns]")[1:]

    def to_dict(self):
        return {
            "version": 2,
            "freq": self.freq,
            "id_col": self.id_col,
            "time_col": self.time_col,
            "target_col": self.target_col,
            "covariates": self.covariates.to_dict(),
            "frame": {name: _column_state(self.frame[name]) for name in self.frame.columns},
        }

    @classmethod
    def from_dict(cls, state):
        if state.get("version") != 2:
            raise ValueError("unsupported panel state")
        return cls.from_frame(
            pl.DataFrame(
                [_column_from_state(name, value) for name, value in state["frame"].items()]
            ),
            state["freq"],
            state["id_col"],
            state["time_col"],
            state["target_col"],
            Covariates.from_dict(state["covariates"]),
        )
