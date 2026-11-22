from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from .empirical import empirical_2h, empirical_8h
from .features import _FeatureCache, checked
from .hurdle import Hurdle, _checked_feature_plan
from .local_hurdle import local_substitutions
from .positive_cdf import MODEL_ORDER as CDF_NAMES
from .positive_cdf import fit_predict_pair, prepare
from .selection_math import DONOR_ORDER
from .severity import issue_severity
from .singleton import MODELS as SINGLETON_NAMES
from .singleton import SingletonPair

LAW_ORDER = (
    "empirical_8h",
    "empirical_2h",
    "conditional_hurdle",
    "local_occurrence_hurdle",
    "local_size_hurdle",
    *CDF_NAMES,
    *SINGLETON_NAMES,
    "hurdle_inner_severity_contraction_8",
)


def _calendar(value, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind == "M":
        result = raw.astype("datetime64[ns]")
    elif raw.dtype == object:
        flat = []
        for stamp in raw.flat:
            if (
                not isinstance(stamp, datetime)
                or stamp.tzinfo is None
                or stamp.utcoffset() != timedelta(0)
            ):
                raise ValueError(f"{name} requires UTC datetimes")
            flat.append(np.datetime64(stamp.astimezone(timezone.utc).replace(tzinfo=None), "ns"))
        result = np.asarray(flat, dtype="datetime64[ns]").reshape(raw.shape)
    else:
        raise ValueError(f"{name} requires UTC datetime64 values")
    return result


def _metadata(history, ticks, observed, quality, available_at):
    x = checked(history)
    if x.dtype != np.float64:
        raise AssertionError("checked history must be float64")
    finite = np.isfinite(x)
    values = x[finite]
    if (values > 2**53).any() or (values != np.floor(values)).any():
        raise ValueError("exact nonnegative count history required")
    n, length = x.shape
    calendar = _calendar(ticks, "ticks")
    if (
        calendar.shape != (length,)
        or np.isnat(calendar).any()
        or (not (np.diff(calendar) > np.timedelta64(0, "ns")).all())
    ):
        raise ValueError("strictly increasing complete UTC issue ticks required")
    obs = finite if observed is None else np.asarray(observed)
    if obs.dtype != np.dtype(bool) or obs.shape != x.shape or (not np.array_equal(obs, finite)):
        raise ValueError("observed mask must equal finite count history")
    good = np.where(obs, 1, 0) if quality is None else np.asarray(quality)
    if good.shape != x.shape:
        raise ValueError("quality must cover every original count cell")
    if available_at is None:
        available = np.broadcast_to(calendar, x.shape).copy()
    else:
        provided = _calendar(available_at, "available_at")
        if provided.shape == (length,):
            available = np.broadcast_to(provided, x.shape).copy()
        elif provided.shape == x.shape:
            available = provided.copy()
        else:
            raise ValueError("availability must have T or N,T shape")
    if (
        np.isnat(available[obs]).any()
        or (available[obs] > np.broadcast_to(calendar, x.shape)[obs]).any()
    ):
        raise ValueError("observed values were unavailable at their original issue ticks")
    per_period = calendar.copy()
    for index in range(length):
        if obs[:, index].any():
            per_period[index] = available[obs[:, index], index].max()
    frozen = np.array(x, dtype=np.float64, copy=True)
    frozen.setflags(write=False)
    return (frozen, calendar, obs.copy(), good.copy(), available, per_period)


def _local_lightgbm(required: str) -> str:
    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise RuntimeError(
            f"LightGBM {required} is required for this statistical producer"
        ) from exc
    found = lgb.__version__
    if found != required:
        raise RuntimeError(f"statistical producer requires LightGBM {required}, found {found}")
    return found


def _point(value, shape):
    raw = np.asarray(value)
    if (
        raw.dtype != np.float64
        or raw.shape != shape
        or (not np.isfinite(raw).all())
        or (raw < 0).any()
    ):
        raise ValueError("independent complete float64 nonnegative point_action required")
    copy = np.array(raw, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True, slots=True)
class StatisticalBankForecast:
    point: np.ndarray
    laws: Mapping[str, np.ndarray]
    eligibility: Mapping[str, bool]
    receipts: dict


class StatisticalBank:
    def __init__(
        self,
        frequency,
        horizon,
        period,
        num_threads=1,
        *,
        feature_plan,
    ):
        if not isinstance(frequency, str) or not frequency.strip():
            raise ValueError("task partition required")
        for name, value in (
            ("horizon", horizon),
            ("period", period),
            ("num_threads", num_threads),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 1
            ):
                raise ValueError(name + " must be positive")
        self.frequency, self.horizon, self.period = (
            frequency,
            int(horizon),
            int(period),
        )
        self.num_threads = int(num_threads)
        self.feature_plan = _checked_feature_plan(feature_plan, self.horizon, self.period)
        self._fitted = None
        self._issued = None

    def fit(
        self,
        history,
        *,
        ticks,
        observed=None,
        quality=None,
        available_at=None,
        fit_event=None,
        persist_inner_forecast=None,
        read_inner_target=None,
    ):
        if self._fitted is not None:
            raise RuntimeError("this statistical-bank instance has already fitted")
        if fit_event is not None and (not callable(fit_event)):
            raise TypeError("fit_event must be callable")
        if (persist_inner_forecast is None) != (read_inner_target is None):
            raise ValueError("severity persistence and target callbacks must be supplied together")
        if persist_inner_forecast is not None and (
            not all((callable(cb) for cb in (persist_inner_forecast, read_inner_target)))
        ):
            raise TypeError("severity callbacks must be callable")
        x, calendar, obs, good, available, per_period = _metadata(
            history, ticks, observed, quality, available_at
        )
        version = _local_lightgbm("4.6.0")
        options = {} if self.feature_plan is None else {"feature_plan": self.feature_plan}
        cache = _FeatureCache()
        try:
            hurdle_model = Hurdle(
                horizon=self.horizon,
                period=self.period,
                num_threads=self.num_threads,
                **options,
            ).fit(x, _feature_cache=cache)
            outer_runtime = dict(lightgbm_version=version, backend="local")
            hurdle = hurdle_model.predict(_feature_cache=cache)
            _, e2 = empirical_2h(x, self.horizon)
            _, e8 = empirical_8h(x, self.horizon)
            events = []

            def event_sink(event):
                record = deepcopy(event)
                events.append(record)
                if fit_event is not None:
                    fit_event(deepcopy(record))

            prepared = prepare(x, self.horizon, self.period, _feature_cache=cache, **options)
            if hurdle.probability is None and prepared.supported:
                raise ValueError("supported CDF requires a fitted H occurrence component")
            cdf_output, cdf_receipt, cdf_states = fit_predict_pair(
                prepared,
                hurdle.probability,
                hurdle.quantiles,
                fit_event=lambda item: event_sink(dict(family="positive_cdf", **item)),
                deadline=math.inf,
                return_states=True,
            )
            singleton = SingletonPair.fit(
                x,
                self.horizon,
                parent_receipt=hurdle.receipt,
                period_labels=calendar,
                available_at=per_period,
                decision_at=calendar[-1],
                entered=lambda name, item: event_sink(
                    {"family": "singleton", "stage": "entered", **item}
                ),
                finished=lambda name, item: event_sink(
                    {"family": "singleton", "stage": "finished", **item}
                ),
            )
            self._fitted = dict(
                history=x,
                ticks=calendar,
                observed=obs,
                quality=good,
                available_at=available,
                hurdle=hurdle,
                e2=e2,
                e8=e8,
                cdf_output=cdf_output,
                cdf_receipt=cdf_receipt,
                cdf_states=cdf_states,
                singleton=singleton,
                events=events,
                outer_runtime=outer_runtime,
                persist_inner_forecast=persist_inner_forecast,
                read_inner_target=read_inner_target,
                feature_cache=cache,
            )
        except BaseException:
            cache.clear()
            raise
        return self

    def predict(self, point_action) -> StatisticalBankForecast:
        if self._fitted is None:
            raise RuntimeError("fit the statistical bank before issuance")
        try:
            return self._predict(point_action)
        finally:
            cache = self._fitted.pop("feature_cache", None)
            if cache is not None:
                cache.clear()

    def _predict(self, point_action) -> StatisticalBankForecast:
        data = self._fitted
        n = len(data["history"])
        point = _point(point_action, (n, self.horizon))
        if self._issued is not None:
            if not np.array_equal(point.view(np.uint64), self._issued.point.view(np.uint64)):
                raise ValueError("one fitted bank cannot issue two different points")
            return self._issued
        hurdle = data["hurdle"]
        local = local_substitutions(data["history"], hurdle, point_action=point)
        laws = {
            "empirical_8h": data["e8"],
            "empirical_2h": data["e2"],
            "conditional_hurdle": hurdle.quantiles,
            "local_occurrence_hurdle": (
                hurdle.quantiles.copy() if local is None else local.local_occurrence_hurdle
            ),
            "local_size_hurdle": (
                hurdle.quantiles.copy() if local is None else local.local_size_hurdle
            ),
        }
        for name in CDF_NAMES:
            laws[name] = data["cdf_output"][name][1]
        laws.update(data["singleton"].predict(data["history"], hurdle, point_action=point))
        singleton_receipt = data["singleton"].to_state()
        seals = {}
        persist, read = (data["persist_inner_forecast"], data["read_inner_target"])
        persistence_mode = "caller_callbacks_unverified_by_package"
        if persist is None:
            persistence_mode = "in_memory_unsealed"

            def persist(origin, law, scale, metadata):
                token = f"in-memory-inner-{origin}"
                seals[token] = (origin, law, scale, deepcopy(metadata))
                return token

            def read(origin, target_indices, token):
                if token not in seals or seals[token][0] != origin:
                    raise ValueError("inner target must follow its own in-memory forecast")
                return data["history"][:, list(target_indices)].copy()

        inner_horizon = self.horizon
        inner_period = self.period
        inner_options = {} if self.feature_plan is None else {"feature_plan": self.feature_plan}

        def inner(_origin, prefix, tick):
            model = Hurdle(
                horizon=inner_horizon,
                period=inner_period,
                num_threads=self.num_threads,
                **inner_options,
            ).fit(prefix, _feature_cache=data.get("feature_cache"))
            runtime = dict(
                lightgbm_version=data["outer_runtime"]["lightgbm_version"],
                backend="local",
                issue_tick=str(tick),
            )
            return (model.predict(_feature_cache=data.get("feature_cache")), runtime)

        severity_options = {}
        if self.feature_plan is not None:
            severity_options.update(feature_plan=self.feature_plan, period=self.period)
        severity = issue_severity(
            data["history"],
            hurdle,
            frequency=self.frequency,
            point_action=point,
            ticks=data["ticks"],
            observed=data["observed"],
            quality=data["quality"],
            available_at=data["available_at"],
            fit_inner=inner,
            persist_inner_forecast=persist,
            read_inner_target=read,
            **severity_options,
        )
        laws["hurdle_inner_severity_contraction_8"] = severity.quantiles
        if tuple(laws) != LAW_ORDER:
            raise AssertionError("source ten-law family order differs")
        immutable_laws = {}
        for name, law in laws.items():
            q = np.array(law, dtype=np.float64, copy=True)
            if (
                q.shape != (n, self.horizon, 9)
                or not np.isfinite(q).all()
                or (q < 0).any()
                or (np.diff(q, axis=-1) < 0).any()
            ):
                raise ValueError("complete ordered law required for every source family")
            q.setflags(write=False)
            immutable_laws[name] = q
        component_support = {name: dict(eligible=True, reasons=[]) for name in DONOR_ORDER}
        component_support["conditional_hurdle"]["fallback"] = hurdle.receipt.get("fallback")
        for name in ("local_occurrence_hurdle", "local_size_hurdle"):
            if local.fallback:
                component_support[name].update(
                    eligible=False,
                    reasons=["parent occurrence/positive-size components unavailable"],
                )
        for name in CDF_NAMES:
            state = data["cdf_states"][name]
            component_support[name].update(
                eligible=state.supported, reasons=list(state.structural_reasons)
            )
        for name in SINGLETON_NAMES:
            supported = data["singleton"].receipt["status"] == "complete"
            reason = data["singleton"].receipt.get("backoff_reason")
            component_support[name].update(
                eligible=supported,
                reasons=([] if supported else [reason or "singleton structural fallback"]),
            )
        reason = severity.receipt.get("fallback")
        component_support["hurdle_inner_severity_contraction_8"].update(
            eligible=reason is None, reasons=[] if reason is None else [reason]
        )
        eligibility = {name: item["eligible"] for name, item in component_support.items()}
        result = StatisticalBankForecast(
            point,
            immutable_laws,
            eligibility,
            dict(
                hurdle=deepcopy(hurdle.receipt),
                outer_runtime=deepcopy(data["outer_runtime"]),
                positive_cdf=deepcopy(data["cdf_receipt"]),
                singleton=deepcopy(singleton_receipt),
                severity=deepcopy(severity.receipt),
                severity_persistence=persistence_mode,
                fit_events=deepcopy(data["events"]),
                source_law_order=list(LAW_ORDER),
                eligibility=deepcopy(eligibility),
            ),
        )
        result.receipts.update(
            component_policy="support",
            component_support=deepcopy(component_support),
        )
        if self.feature_plan is not None:
            result.receipts["feature_plan"] = self.feature_plan.to_dict()
        self._issued = result
        return result
