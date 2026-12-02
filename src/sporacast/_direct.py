"""General direct quantile trees and an empirical distribution control.

The categorical statistics are computed at each training issuance. Future-known
categories are looked up in that past snapshot, never in future targets.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import blake2b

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


def _lead_counts(length, horizon):
    complete = np.bincount(np.clip(length - 1, 0, horizon), minlength=horizon + 1)[1:]
    active = np.cumsum(complete[::-1])[::-1]
    first = np.maximum(length - 1, 0).sum()
    return first - np.r_[0, np.cumsum(active[:-1])]


def _lead_quotas(available, budget):
    # Water filling allocates an equal quota to each lead until the lead
    # exhausts its own observations. Shorter leads get fractional remainders.
    low, high = 0, budget + 1
    while high - low > 1:
        midpoint = (low + high) // 2
        if np.minimum(available, midpoint).sum() <= budget:
            low = midpoint
        else:
            high = midpoint
    quotas = np.minimum(available, low)
    extra = budget - int(quotas.sum())
    quotas[np.flatnonzero(available > low)[:extra]] += 1
    return quotas


def _sample_issues(history, first, available, quotas, seed, series_weight, covariates):
    # Stratify across each lead's full issue span. Seeded draws within strata
    # avoid systematically sampling the same phase of a periodic signal.
    ticks = history.shape[1]
    rng = np.random.default_rng(seed)
    def series_key(i):
        digest = blake2b(history[i].view(np.uint8), digest_size=32)
        for _, _, _, values, _ in covariates:
            digest.update(values[i].view(np.uint8))
        return first[i], digest.digest()

    order = np.asarray(sorted(range(len(history)), key=series_key))
    starts = first[order]
    prefix = np.r_[0, np.cumsum(starts, dtype=np.int64)]
    by_issue = defaultdict(list)
    fit_weights = []
    for lead, (total, take) in enumerate(zip(available, quotas), start=1):
        if not take:
            continue
        boundaries = np.arange(take + 1, dtype=np.int64) * total // take
        ranks = rng.integers(boundaries[:-1], boundaries[1:])
        low = np.full(take, starts[0], dtype=np.int64)
        high = np.full(take, ticks - lead - 1, dtype=np.int64)
        while np.any(low < high):
            mid = (low + high) // 2
            active = np.searchsorted(starts, mid, side="right")
            before_end = active * (mid + 1) - prefix[active]
            earlier = ranks < before_end
            high = np.where(earlier, mid, high)
            low = np.where(earlier, low, mid + 1)
        active_before = np.searchsorted(starts, low, side="left")
        before = active_before * low - prefix[active_before]
        members = order[ranks - before]
        for issue, item, size in zip(low, members, np.diff(boundaries), strict=True):
            by_issue[int(issue)].append((int(item), lead, size * series_weight[item]))
    for rows in by_issue.values():
        rows.sort()
    for issue in sorted(by_issue):
        fit_weights.extend(weight for _, _, weight in by_issue[issue])
    return (
        {issue: [(item, lead) for item, lead, _ in rows] for issue, rows in by_issue.items()},
        np.asarray(fit_weights, dtype=np.float64),
    )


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
    covariates=None,
    selected=None,
    row_count=None,
    zero_shot_features=None,
    information_times=None,
    issue_at=None,
):
    history = panel.history
    covariates = _covariates(panel, future) if covariates is None else covariates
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
    if row_count is None:
        if training:
            row_count = _supervised_count(
                history.shape[1] - _first_issues(history, support), horizon
            )
        else:
            row_count = len(panel.ids) * horizon if history.shape[1] >= support else 0
    rows = row_count
    x = np.empty((rows, len(names)), dtype=np.float64)
    y = np.empty(rows if training else 0, dtype=np.float64)
    indices = np.empty(rows, dtype=int)
    feature_coordinates = [] if zero_shot_features is not None else None
    row = 0
    future_dates = None if training else panel.future_dates(horizon)
    ticks = sorted(selected) if selected is not None and not statistics else range(history.shape[1])
    for t in ticks:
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
        coordinates = (
            _issuance_rows(history, t, horizon, training)
            if selected is None
            else selected.get(t, ())
        )
        previous = -1
        for i, lead in coordinates:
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
            if feature_coordinates is not None:
                feature_coordinates.append((t, i, lead))
            row += 1
    if row != rows:
        raise RuntimeError("direct design row count differs from its planned size")
    if zero_shot_features is not None:
        external = zero_shot_features.augment(
            panel, feature_coordinates, horizon=horizon, training=training, future=future,
            information_times=information_times, issue_at=issue_at,
        )
        x = np.column_stack((x, external))
        names.extend(zero_shot_features.feature_names)
    return x, y, indices, tuple(names)


def supervised_rows(panel, *, horizon, lags, windows, period=1):
    return _design(panel, horizon=horizon, lags=lags, windows=windows, period=period)


class DirectTrees:
    """Shared lag/covariate design with nine independently fitted quantile heads."""

    def __init__(self, *, horizon, lags, windows, period=1, num_threads=1, seed=0, row_budget=None,
                 zero_shot_features=None):
        if row_budget is not None and (
            isinstance(row_budget, bool) or not isinstance(row_budget, int) or row_budget < horizon
        ):
            raise ValueError("direct row budget must be None or at least the forecast horizon")
        self.parameters = dict(
            horizon=horizon,
            lags=tuple(lags),
            windows=tuple(windows),
            period=period,
            num_threads=num_threads,
            seed=seed,
        )
        if row_budget is not None:
            self.parameters["row_budget"] = row_budget
        self.row_support = None
        self.zero_shot_features = zero_shot_features
        self.models = []

    def fit(self, panel, evaluation, *, information_times=None):
        import lightgbm as lgb

        if lgb.__version__ != "4.6.0":
            raise RuntimeError("direct trees require the declared LightGBM 4.6.0 runtime")
        options = {key: self.parameters[key] for key in ("horizon", "lags", "windows", "period")}
        budget = self.parameters.get("row_budget")
        selected, sampled_weights, covariates = None, None, None
        scales = evaluation.scale(panel.history)
        series_weight = np.divide(
            1.0,
            scales,
            out=np.zeros(len(scales)),
            where=np.isfinite(scales) & (scales > 0),
        )
        if budget is not None:
            horizon = options["horizon"]
            ticks = panel.history.shape[1]
            first = _first_issues(panel.history, max([2, *options["lags"]]))
            available = _lead_counts(ticks - first, horizon)
            binding = int(available.sum()) > budget
            quotas = _lead_quotas(available, budget) if binding else available
            if binding:
                if panel.categorical_schema:
                    raise ValueError("binding direct row budgets require numeric covariates")
                if (series_weight == 0).any():
                    raise ValueError(
                        "binding direct row budgets require a positive finite scale for every series"
                    )
                # Compare the numeric prefixes, independent of display IDs. Equal
                # histories yield identical rows regardless of which ID is selected.
                covariates = _covariates(panel)
                selected, sampled_weights = _sample_issues(
                    panel.history, first, available, quotas,
                    self.parameters["seed"], series_weight, covariates,
                )
                row_count = budget
            else:
                row_count = int(available.sum())
            self.row_support = dict(
                budget=budget,
                budget_binding=binding,
                available_by_lead=available.tolist(),
                fitted_by_lead=quotas.tolist(),
            )
        else:
            row_count = None
        design, target, indices, self.feature_names = _design(
            panel, **options, covariates=covariates, selected=selected, row_count=row_count,
            zero_shot_features=self.zero_shot_features, information_times=information_times,
        )
        self.rows = len(target)
        if not self.rows:
            raise ValueError("insufficient history for the selected lag/covariate design")
        weights = series_weight[indices] if sampled_weights is None else sampled_weights
        if selected is not None:
            # LightGBM samples row positions while building feature bins.
            # Give identical numerical rows the same order after ID relabeling.
            order = np.lexsort((weights, target, *design.T[::-1]))
            design, target, weights = design[order], target[order], weights[order]
        if not weights.any():
            weights = np.ones(len(indices))
        weights /= weights.mean()
        if self.row_support is not None:
            lead = design[:, self.feature_names.index("lead")].astype(int)
            self.row_support["positive_weight_by_lead"] = np.bincount(
                lead[weights > 0], minlength=options["horizon"] + 1
            )[1:].tolist()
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

    def predict(self, panel, future=None, *, issue_at=None, information_times=None):
        import lightgbm as lgb

        future = _checked_future(panel, self.parameters["horizon"], future)
        design, _, _, names = _design(
            panel,
            future=future,
            training=False,
            zero_shot_features=self.zero_shot_features,
            issue_at=issue_at,
            information_times=information_times,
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
        state = dict(
            parameters=self.parameters,
            models=self.models,
            feature_names=self.feature_names,
            rows=self.rows,
        )
        if self.row_support is not None:
            state["row_support"] = self.row_support
        if self.zero_shot_features is not None:
            state["zero_shot_forecasts"] = self.zero_shot_features.manifest()
        return state

    @classmethod
    def from_state(cls, state, *, zero_shot_features=None):
        saved = state.get("zero_shot_forecasts")
        if saved is not None:
            if zero_shot_features is None:
                raise ValueError("saved model requires its named zero-shot providers")
            zero_shot_features.verify_manifest(saved)
        elif zero_shot_features is not None:
            raise ValueError("saved base model has no zero-shot provider predictors")
        result = cls(**state["parameters"], zero_shot_features=zero_shot_features)
        result.models, result.feature_names, result.rows = (
            state["models"],
            tuple(state["feature_names"]),
            state["rows"],
        )
        result.row_support = state.get("row_support")
        return result
