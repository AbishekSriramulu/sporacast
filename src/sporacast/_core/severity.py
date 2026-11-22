from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .features import _scales, checked, inner_origins
from .hurdle import QS, HurdleForecast, _checked_feature_plan


def _quantiles(value):
    q = np.asarray(value, dtype=np.float64)
    if (
        q.ndim < 2
        or q.shape[-1] != 9
        or (not q.size)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
    ):
        raise ValueError("finite ordered nonnegative nine-quantile grid required")
    return q


def _weighted_inputs(values, weights):
    z = np.asarray(values, dtype=np.float64)
    b = np.asarray(weights, dtype=np.float64)
    if (
        z.ndim != 1
        or z.shape != b.shape
        or (not z.size)
        or (not np.isfinite(z).all())
        or (not np.isfinite(b).all())
        or (b < 0).any()
    ):
        raise ValueError("finite values and nonnegative weights required")
    active = b > 0
    if not active.any():
        raise ValueError("positive total quantile weight required")
    return (z, b, active)


def _dyadic_integers(values):
    ratios = [float(v).as_integer_ratio() for v in values]
    exponents = [denominator.bit_length() - 1 for _, denominator in ratios]
    exponent = max(exponents)
    return (
        [
            numerator << exponent - power
            for (numerator, _), power in zip(ratios, exponents, strict=True)
        ],
        exponent,
    )


def _upper_from_integer_mass(values, masses, target_numerator, target_power):
    total = sum(masses)
    if not 0 < target_numerator < total << target_power:
        raise ValueError("exact target mass must be interior")
    cumulative = 0
    for index in np.argsort(values, kind="stable"):
        cumulative += masses[index]
        if cumulative << target_power > target_numerator:
            return float(values[index])
    raise ArithmeticError("interior weighted quantile was not found")


def solve_contraction(quantiles, actual, scales, weights):
    q = _quantiles(quantiles)
    y, s, w = (np.asarray(v, dtype=np.float64) for v in (actual, scales, weights))
    if any((a.shape != q.shape[:-1] for a in (y, s, w))):
        raise ValueError("actual, scale and weight shapes must match every row/lead")
    if (
        not all((np.isfinite(a).all() for a in (y, s, w)))
        or (y < 0).any()
        or (y != np.floor(y)).any()
        or (s < 1).any()
        or (w < 0).any()
        or (not (w > 0).any())
    ):
        raise ValueError("valid count targets, canonical scales and cohort weights required")
    direction = np.maximum(q - 1.0, 0.0)
    active = (direction > 0) & (w[..., None] > 0)
    result = {
        "a": 1.0,
        "status": "identity_inactive_direction",
        "active_terms": int(active.sum()),
        "upper_minimizer": None,
        "theta": None,
        "direction_weight": 0.0,
        "input_weight_sum": math.fsum(w.ravel()),
    }
    if not active.any():
        return result
    b = (2 * w[..., None] * direction / (9 * s[..., None]))[active]
    numerator = np.broadcast_to(y[..., None] - 1.0, q.shape)[active]
    z = numerator / direction[active]
    tau = np.broadcast_to(QS, q.shape)[active]
    z, b, nonzero = _weighted_inputs(z, b)
    masses, mass_power = _dyadic_integers(b[nonzero])
    tau_integers, tau_power = _dyadic_integers(tau[nonzero])
    total_integer = sum(masses)
    target_integer = sum((mass * level for mass, level in zip(masses, tau_integers, strict=True)))
    theta = target_integer / (total_integer << tau_power)
    total = total_integer / (1 << mass_power)
    upper = _upper_from_integer_mass(z[nonzero], masses, target_integer, tau_power)
    result.update(upper_minimizer=upper, theta=theta, direction_weight=total)
    if upper <= 0:
        result["status"] = "identity_nonpositive_minimizer"
    else:
        result.update(
            a=min(1.0, upper),
            status="optimized" if upper < 1 else "identity_upper_bound",
        )
    return result


def apply_contraction(quantiles, a):
    q = _quantiles(quantiles)
    if not np.isscalar(a) or not np.isfinite(a) or (not 0 < a <= 1):
        raise ValueError("severity scale must be in (0,1]")
    out = q.copy()
    if a != 1:
        active = q > 1
        out[active] = 1 + float(a) * (q[active] - 1)
    if not np.isfinite(out).all():
        raise ArithmeticError("nonfinite transformed quantiles")
    return out


def _structural_arrays(observed, quality, available_at, ticks):
    obs = np.asarray(observed)
    good = np.asarray(quality)
    if (
        obs.ndim != 2
        or not obs.size
        or obs.dtype != np.dtype(bool)
        or (good.shape != obs.shape)
        or (available_at is None)
        or (ticks is None)
    ):
        raise ValueError("full-cohort observed/quality/availability/calendar keys required")
    available = np.asarray(available_at, dtype="datetime64[ns]")
    calendar = np.asarray(ticks, dtype="datetime64[ns]")
    if (
        available.shape != obs.shape
        or calendar.shape != (obs.shape[1],)
        or np.isnat(calendar).any()
        or (not np.all(np.diff(calendar) > np.timedelta64(0, "ns")))
    ):
        raise ValueError("strictly increasing issue calendar and availability shape required")
    return (obs, good, available, calendar)


def select_calibration_origins(observed, quality, available_at, ticks, *, horizon=1):
    obs, good, available, calendar = _structural_arrays(observed, quality, available_at, ticks)
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("positive integer calibration horizon required")
    schedule = [int(v) for v in inner_origins(obs.shape[1], horizon)]
    valid, excluded = ([], [])
    for origin in schedule:
        target = slice(origin + 1, origin + horizon + 1)
        reasons = []
        if not np.all(obs[:, origin] & (good[:, origin] == 1)):
            reasons.append("incomplete_latest_cohort")
        if not np.all(obs[:, target] & (good[:, target] == 1)):
            reasons.append("incomplete_target_cohort")
        if not np.all(~np.isnat(available[:, target]) & (available[:, target] < calendar[-1])):
            reasons.append("target_not_strictly_matured_or_availability_unknown")
        if reasons:
            excluded.append({"origin": origin, "reasons": reasons})
        else:
            valid.append(origin)
    return {
        "schedule": schedule,
        "valid_origins": valid,
        "valid_count": len(valid),
        "selected_origins": valid[-8:] if len(valid) >= 8 else [],
        "excluded": excluded,
        "status": ("ready" if len(valid) >= 8 else "identity_fewer_than_eight_valid_origins"),
    }


@dataclass(frozen=True)
class SeverityIssue:
    quantiles: np.ndarray
    parent_quantiles: np.ndarray
    point: np.ndarray
    a: float
    receipt: dict

    def __post_init__(self):
        q = _quantiles(self.quantiles)
        parent = _quantiles(self.parent_quantiles)
        point = np.asarray(self.point, dtype=np.float64)
        if q.ndim != 3 or q.shape != parent.shape or point.shape != q.shape[:2]:
            raise ValueError("severity, parent and independent point axes differ")
        if not np.isfinite(point).all() or (point < 0).any():
            raise ValueError("independent point action must be nonnegative and finite")
        if not np.array_equal(q, apply_contraction(parent, self.a)):
            raise ValueError("severity law differs from the declared pushforward")
        for name, value in (
            ("quantiles", q),
            ("parent_quantiles", parent),
            ("point", point),
        ):
            copy = np.array(value, dtype=np.float64, copy=True)
            copy.setflags(write=False)
            object.__setattr__(self, name, copy)
        object.__setattr__(self, "receipt", deepcopy(self.receipt))


def _check_prefix_asof(history, observed, quality, available, ticks, origin):
    prefix = history[:, : origin + 1]
    obs = observed[:, : origin + 1]
    if not np.array_equal(np.isfinite(prefix), obs):
        raise ValueError("prefix observed metadata differs from its numeric history")
    known = ~np.isnat(available[:, : origin + 1])
    timely = available[:, : origin + 1] <= ticks[None, : origin + 1]
    if not np.all(~obs | known & timely & (quality[:, : origin + 1] == 1)):
        raise ValueError("parent prefix lacks quality or own-issue availability support")
    checked(prefix)
    return prefix


def issue_severity(
    history,
    parent,
    *,
    frequency,
    point_action,
    ticks=None,
    observed=None,
    quality=None,
    available_at=None,
    fit_inner=None,
    persist_inner_forecast=None,
    read_inner_target=None,
    feature_plan=None,
    period=None,
):
    if (
        not isinstance(history, np.ndarray)
        or history.dtype != np.dtype(np.float64)
        or history.ndim != 2
        or (not history.size)
        or history.flags.writeable
    ):
        raise ValueError("caller must supply nonempty immutable float64 history")
    if not isinstance(parent, HurdleForecast):
        raise TypeError("a fitted same-context HurdleForecast is required")
    if not isinstance(frequency, str) or not frequency.strip():
        raise ValueError("unknown frequency")
    horizon = parent.quantiles.shape[1]
    if feature_plan is not None:
        if period is None:
            period = (
                feature_plan.get("period")
                if isinstance(feature_plan, Mapping)
                else feature_plan.period
            )
        plan = _checked_feature_plan(feature_plan, horizon, period)
    else:
        plan = None
    n, length = history.shape
    if parent.quantiles.shape != (n, horizon, 9) or parent.receipt.get("focal_index") != length - 1:
        raise ValueError("parent shape or focal index differs from caller")
    point = np.asarray(point_action, dtype=np.float64)
    if point.shape != (n, horizon) or not np.isfinite(point).all() or (point < 0).any():
        raise ValueError("complete independent caller point required")
    receipt = {
        "frequency": frequency,
        "law": "increasing_excess_above_one_pushforward_of_exact_parent",
        "nested_parent_count": 0,
        "component_fit_count": 0,
        "scalar_fit_count": 0,
        "inner_forecasts": [],
        "selection": None,
        "scalar": None,
        "independent_origins_claim": False,
        "fallback": None,
    }
    receipt["component_policy"] = "support"
    if plan is not None:
        receipt["feature_plan"] = plan.to_dict()
        if parent.receipt.get("feature_plan") != plan.to_dict():
            raise ValueError("severity feature plan differs from parent schema")
    obs, good, available, calendar = _structural_arrays(observed, quality, available_at, ticks)
    if obs.shape != history.shape:
        raise ValueError("severity metadata shape differs from immutable history")
    selection = select_calibration_origins(obs, good, available, calendar, horizon=horizon)
    receipt["selection"] = selection
    if selection["status"] != "ready":
        receipt["fallback"] = selection["status"]
        return SeverityIssue(parent.quantiles, parent.quantiles, point, 1.0, receipt)
    if not all((callable(cb) for cb in (fit_inner, persist_inner_forecast, read_inner_target))):
        raise ValueError("real fitter, durable forecast seal and target callback required")
    forecasts, targets, scales = ([], [], [])
    row_weight = 1 / (8 * n * horizon)
    for origin in selection["selected_origins"]:
        prefix = _check_prefix_asof(history, obs, good, available, calendar, origin)
        law, runtime_receipt = fit_inner(origin, prefix, calendar[origin])
        if not isinstance(law, HurdleForecast) or not isinstance(runtime_receipt, Mapping):
            raise ValueError("nested fitter must return a fitted H law and runtime receipt")
        if law.quantiles.shape != (n, horizon, 9) or law.receipt.get("focal_index") != origin:
            raise ValueError("nested H changed the full cohort or focal index")
        if plan is not None and law.receipt.get("feature_plan") != plan.to_dict():
            raise ValueError("nested H feature plan differs from outer schema")
        fits = law.receipt.get("physical_fit_count")
        if type(fits) is not int or not 0 <= fits <= 8:
            raise ValueError("nested H lacks bounded physical fit accounting")
        historical_scale = np.array(
            np.repeat(_scales(prefix)[0][:, None], horizon, axis=1),
            dtype=np.float64,
            copy=True,
        )
        historical_scale.setflags(write=False)
        target_indices = tuple(range(origin + 1, origin + horizon + 1))
        metadata = {
            "origin_index": origin,
            "issue_tick": str(calendar[origin]),
            "outer_issue_tick": str(calendar[-1]),
            "target_indices": list(target_indices),
            "target_tick": str(calendar[origin + 1]),
            "origin_mass": 1 / 8,
            "row_weight": row_weight,
            "parent_receipt": deepcopy(law.receipt),
            "runtime_receipt": deepcopy(dict(runtime_receipt)),
        }
        metadata["target_ticks"] = [str(calendar[index]) for index in target_indices]
        token = persist_inner_forecast(origin, law, historical_scale, deepcopy(metadata))
        if not isinstance(token, str) or not token.strip():
            raise ValueError("nested forecast must be durably acknowledged before target read")
        actual = np.asarray(read_inner_target(origin, target_indices, token), dtype=np.float64)
        if (
            actual.shape != (n, horizon)
            or not np.isfinite(actual).all()
            or (actual < 0).any()
            or (actual != np.floor(actual)).any()
            or (not np.array_equal(actual, history[:, target_indices]))
        ):
            raise ValueError("inner target differs from bound complete count cohort")
        forecasts.append(law.quantiles)
        targets.append(actual.copy())
        scales.append(historical_scale)
        receipt["inner_forecasts"].append(
            {"origin": origin, "forecast_receipt": token, "metadata": metadata}
        )
        receipt["nested_parent_count"] += 1
        receipt["component_fit_count"] += fits
    if receipt["nested_parent_count"] != 8 or receipt["component_fit_count"] > 64:
        raise ValueError("severity replay missed or exceeded eight nested H laws")
    scalar = solve_contraction(
        np.stack(forecasts),
        np.stack(targets),
        np.stack(scales),
        np.full((8, n, horizon), row_weight),
    )
    receipt["scalar"] = scalar
    receipt["scalar_fit_count"] = 1
    return SeverityIssue(
        apply_contraction(parent.quantiles, scalar["a"]),
        parent.quantiles,
        point,
        scalar["a"],
        receipt,
    )
