"""General direct quantile trees and an empirical distribution control.

The categorical statistics are computed at each training issuance. Future-known
categories are looked up in that past snapshot, never in future targets.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import polars as pl

from .data import _utc_ticks, as_polars

DECILES = np.arange(1, 10, dtype=np.float64) / 10


def empirical_law(history, horizon):
    values = np.asarray(history, dtype=np.float64)
    quantiles = np.stack(
        [np.quantile(row[np.isfinite(row)], DECILES, method="inverted_cdf") for row in values]
    )
    return np.repeat(quantiles[:, None, :], horizon, axis=1)


def _covariates(panel, future=None):
    source = panel.frame
    if future is not None:
        future = as_polars(future)
        if future.select(panel.id_col, panel.time_col).is_duplicated().any():
            raise ValueError("future covariate keys must be unique")
    if not panel.covariates.columns:
        return []
    # The canonical frame is grouped by sorted series and each grid is an
    # unbroken suffix. Map each range directly without per-cell dictionaries.
    groups = source[panel.id_col].rle().struct.field("len").to_numpy()
    ends = np.r_[0, np.cumsum(groups, dtype=np.int64)]
    result = []
    for role in ("static", "historical", "future"):
        for column in getattr(panel.covariates, role):
            numeric = source.schema[column].is_numeric()
            future_keys = {}
            if future is not None and role == "future":
                if column not in future.columns:
                    raise ValueError(f"missing future-known covariate: {column}")
                keys = zip(
                    future[panel.id_col].to_list(), future[panel.time_col].to_numpy(), strict=True
                )
                future_keys = dict(zip(keys, future[column].to_list(), strict=True))
            if numeric:
                matrix = np.full(panel.history.shape, np.nan, dtype=np.float64)
                values = source[column].cast(pl.Float64).to_numpy()
            else:
                matrix = np.full(panel.history.shape, None, dtype=object)
                values = source[column].to_list()
            for i, (start, stop) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
                row = matrix[i, -(stop - start) :]
                row[:] = values[start:stop]
            result.append((role, column, numeric, matrix, future_keys))
    return result


def _checked_future(panel, horizon, future):
    if not panel.covariates.future:
        return None
    if future is None:
        raise ValueError("future-known covariates require a complete future frame")
    future = as_polars(future)
    required = {panel.id_col, panel.time_col, *panel.covariates.future}
    if set(future.columns) != required:
        raise ValueError(
            "future frame must contain exactly the keys and declared future-known covariates"
        )
    try:
        dates = _utc_ticks(future[panel.time_col])
        future = future.with_columns(pl.Series(panel.time_col, dates))
    except (ValueError, TypeError) as error:
        raise ValueError("future timestamps are invalid") from error
    keys = list(zip(future[panel.id_col].to_list(), dates, strict=True))
    expected = {(item, tick) for item in panel.ids for tick in panel.future_dates(horizon)}
    if len(keys) != len(expected) or len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("future frame must provide every series/lead exactly once")
    for column in panel.covariates.future:
        values = future[column]
        if values.null_count():
            raise ValueError("future-known covariate values cannot be missing")
        if panel.frame.schema[column].is_numeric():
            try:
                finite = np.isfinite(values.cast(pl.Float64, strict=True).to_numpy()).all()
            except (ValueError, TypeError, pl.exceptions.PolarsError) as error:
                raise ValueError("future-known numeric covariate schema changed") from error
            if not finite:
                raise ValueError("future-known numeric covariates must be finite")
    return future


def _category_key(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ("missing", "")
    return (type(value).__name__, str(value))


def _first_issues(history, support):
    # Panel guarantees an observed suffix for each series. At each lead the
    # last possible issue is that many ticks before the last observation.
    return np.maximum(np.isfinite(history).argmax(axis=1), support - 1)


def _supervised_count(length, horizon):
    leads = np.clip(length - 1, 0, horizon)
    return int(np.sum(leads * length - leads * (leads + 1) // 2))


def _issuance_rows(history, t, horizon, training):
    # This generator preserves the original chronological, series-first order.
    for i in np.flatnonzero(np.isfinite(history[:, t])):
        limit = min(horizon, history.shape[1] - t - 1) if training else horizon
        for lead in range(1, limit + 1):
            yield int(i), lead


def _design(
    panel,
    *,
    horizon,
    lags,
    windows,
    period=1,
    future=None,
    training=True,
):
    history = panel.history
    covariates = _covariates(panel, future)
    names = [f"lag:{lag}" for lag in lags]
    for width in windows:
        names.extend((f"mean:{width}", f"occurrence:{width}", f"spread:{width}"))
    names.extend(("lead", "phase:sin", "phase:cos"))
    for role, column, numeric, _, _ in covariates:
        names.extend(
            (f"{role}:{column}",)
            if numeric
            else (f"{role}:{column}:mean", f"{role}:{column}:count")
        )
    statistics = {
        column: defaultdict(lambda: [0.0, 0])
        for _, column, numeric, _, _ in covariates
        if not numeric
    }
    global_sum, global_count = 0.0, 0
    # Rolling windows use the available prefix while warming up. Requiring
    # the full longest window would discard every training row for an
    # expanding-history feature.
    support = max([2, *lags])
    if training:
        rows = _supervised_count(history.shape[1] - _first_issues(history, support), horizon)
    else:
        rows = len(panel.ids) * horizon if history.shape[1] >= support else 0
    x = np.empty((rows, len(names)), dtype=np.float64)
    y = np.empty(rows if training else 0, dtype=np.float64)
    indices = np.empty(rows, dtype=int)
    row = 0
    future_dates = None if training else panel.future_dates(horizon)
    for t in range(history.shape[1]):
        if statistics:
            observed = np.isfinite(history[:, t])
            observed_indices = np.flatnonzero(observed)
            global_sum += float(history[observed, t].sum())
            global_count += len(observed_indices)
            for _, column, numeric, matrix, _ in covariates:
                if not numeric:
                    for i in observed_indices:
                        slot = statistics[column][_category_key(matrix[i, t])]
                        slot[0] += float(history[i, t])
                        slot[1] += 1
        if t + 1 < support or (not training and t != history.shape[1] - 1):
            continue
        previous = -1
        for i, lead in _issuance_rows(history, t, horizon, training):
            if i != previous:
                past = history[i, : t + 1]
                # These coordinates belong to the issuance, shared by its leads.
                context = [float(past[-lag]) for lag in lags]
                for width in windows:
                    recent = past[-width:]
                    known = recent[np.isfinite(recent)]
                    context.extend(
                        (float(known.mean()), float((known > 0).mean()), float(known.std()))
                        if len(known)
                        else (np.nan, np.nan, np.nan)
                    )
                previous = i
            features = context.copy()
            angle = 2 * np.pi * (t + lead) / max(1, period)
            features.extend((float(lead), float(np.sin(angle)), float(np.cos(angle))))
            for role, column, numeric, matrix, future_keys in covariates:
                if role == "future":
                    if training:
                        value = matrix[i, t + lead]
                    else:
                        key = (panel.ids[i], future_dates[lead - 1])
                        if key not in future_keys:
                            raise ValueError(f"missing future-known covariate row: {column}")
                        value = future_keys[key]
                else:
                    value = matrix[i, t]
                if numeric:
                    features.append(float(value) if value is not None else np.nan)
                else:
                    total, count = statistics[column].get(_category_key(value), (0.0, 0))
                    prior = global_sum / global_count if global_count else 0.0
                    # Ten pseudo-observations give each category the same prior mass.
                    features.extend(((total + 10 * prior) / (count + 10), float(count)))
            x[row] = features
            if training:
                y[row] = history[i, t + lead]
            indices[row] = i
            row += 1
    if row != rows:
        raise RuntimeError("direct design row count differs from its planned size")
    return x, y, indices, tuple(names)


def supervised_rows(panel, *, horizon, lags, windows, period=1):
    return _design(panel, horizon=horizon, lags=lags, windows=windows, period=period)


class DirectTrees:
    """Shared lag/covariate design with nine independently fitted quantile heads."""

    def __init__(self, *, horizon, lags, windows, period=1, num_threads=1, seed=0):
        self.parameters = dict(
            horizon=horizon,
            lags=tuple(lags),
            windows=tuple(windows),
            period=period,
            num_threads=num_threads,
            seed=seed,
        )
        self.models = []

    def fit(self, panel, evaluation):
        import lightgbm as lgb

        if lgb.__version__ != "4.6.0":
            raise RuntimeError("direct trees require the declared LightGBM 4.6.0 runtime")
        design, target, indices, self.feature_names = supervised_rows(
            panel, **{key: self.parameters[key] for key in ("horizon", "lags", "windows", "period")}
        )
        self.rows = len(target)
        if not len(target):
            raise ValueError("insufficient history for the selected lag/covariate design")
        scales = evaluation.scale(panel.history)
        weights = np.divide(
            1.0,
            scales[indices],
            out=np.zeros(len(indices)),
            where=np.isfinite(scales[indices]) & (scales[indices] > 0),
        )
        if not weights.any():
            weights = np.ones(len(indices))
        weights /= weights.mean()
        self.models = []
        for level in DECILES:
            model = lgb.train(
                {
                    "objective": "quantile",
                    "alpha": float(level),
                    "verbosity": -1,
                    "num_leaves": 31,
                    "learning_rate": 0.05,
                    "min_data_in_leaf": max(5, min(128, len(target) // 32)),
                    "lambda_l2": 1.0,
                    "deterministic": True,
                    "force_col_wise": True,
                    "num_threads": self.parameters["num_threads"],
                    "seed": self.parameters["seed"],
                },
                lgb.Dataset(
                    design,
                    label=target,
                    weight=weights,
                    feature_name=[f"f{i}" for i in range(design.shape[1])],
                ),
                num_boost_round=100,
            )
            self.models.append(model.model_to_string())
        return self

    def predict(self, panel, future=None):
        import lightgbm as lgb

        future = _checked_future(panel, self.parameters["horizon"], future)
        design, _, _, names = _design(
            panel,
            future=future,
            training=False,
            **{key: self.parameters[key] for key in ("horizon", "lags", "windows", "period")},
        )
        if names != self.feature_names:
            raise ValueError("covariate feature schema changed after fitting")
        output = np.column_stack(
            [
                lgb.Booster(model_str=model).predict(
                    design, num_threads=self.parameters["num_threads"]
                )
                for model in self.models
            ]
        )
        return np.sort(
            np.maximum(0.0, output.reshape(len(panel.ids), self.parameters["horizon"], 9)), axis=-1
        )

    def state_dict(self):
        return dict(
            parameters=self.parameters,
            models=self.models,
            feature_names=self.feature_names,
            rows=self.rows,
        )

    @classmethod
    def from_state(cls, state):
        result = cls(**state["parameters"])
        result.models, result.feature_names, result.rows = (
            state["models"],
            tuple(state["feature_names"]),
            state["rows"],
        )
        return result
