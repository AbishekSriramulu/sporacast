from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

PROTOCOL = "count_prefix_recipe_features_v1"
AGE_BANDS = ("unknown_left_censored", "a/H=0", "0<a/H<=1", "1<a/H<=2", "a/H>2")
HAAR_WIDTHS = (2, 4, 8, 16, 32)
_ACF_ROLES = ("lag1", "horizon", "period")
_PACF_ROLES = ("lag1", "horizon_capped32", "period_capped32")
_RESIDUAL_ROLES = (
    "count",
    "bias_scaled",
    "mae_scaled",
    "sd_scaled",
    "lag1_correlation",
    "lag1_pair_count",
)
FEATURE_NAMES = (
    "observed_count",
    "observed_fraction",
    "positive_count",
    "full_positive_fraction",
    "recent_observed_count",
    "recent_positive_count",
    "recent_occurrence_fraction",
    "recent_zero_fraction",
    "log1p_level",
    "log1p_positive_mean",
    "positive_cv_squared",
    "positive_size_supported",
    "positive_dispersion_supported",
    "age_since_positive",
    "age_over_horizon",
    "age_left_censored",
    "relative_recent_level_change",
    "seasonal_pair_count",
    "seasonal_complete_cycles",
    "seasonal_normalized_absolute_change",
    "seasonal_supported",
    *(name for role in _ACF_ROLES for name in (f"acf_{role}", f"acf_{role}_pair_count")),
    *(name for role in _PACF_ROLES for name in (f"pacf_{role}", f"pacf_{role}_pair_count")),
    *(
        name
        for width in HAAR_WIDTHS
        for name in (f"haar_energy_fraction_w{width}", f"haar_complete_blocks_w{width}")
    ),
    *(
        f"{kind}_residual_{role}"
        for kind in ("naive", "seasonal_naive")
        for role in _RESIDUAL_ROLES
    ),
)


@dataclass(frozen=True, slots=True)
class ProfileRecipeFeatures:
    values: np.ndarray
    feature_names: tuple[str, ...]
    known: np.ndarray
    age_band_codes: np.ndarray
    receipt: dict[str, Any]


def _positive_integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a positive integer")
    result = int(value)
    if result < 1:
        raise ValueError(f"{name} must be positive")
    return result


def _checked_history(history: object) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(history)
    if raw.ndim != 2 or not all(raw.shape):
        raise ValueError("history must be a nonempty N-by-T matrix")
    if raw.dtype.kind not in "fiu":
        raise TypeError("history must contain numeric counts, not Boolean/string values")
    if np.any(raw > 2**53):
        raise ValueError("counts exceed the exact binary64 integer domain")
    x = np.array(raw, dtype=np.float64, order="C", copy=True)
    if np.isinf(x).any():
        raise ValueError("infinite counts are invalid")
    observed = np.isfinite(x)
    if not observed[:, -1].all():
        raise ValueError("every series needs an observed final value")
    if np.any(observed[:, :-1] & ~observed[:, 1:]):
        raise ValueError("only leading missing observations are supported")
    supported = x[observed]
    if np.any(supported < 0) or np.any(supported != np.floor(supported)):
        raise ValueError("observations must be nonnegative integral counts")
    return (x, observed)


def _ratio(numerator, denominator, valid=None):
    allowed = np.asarray(denominator) > 0
    if valid is not None:
        allowed &= valid
    return np.divide(
        numerator,
        denominator,
        out=np.full(np.broadcast_shapes(np.shape(numerator), np.shape(denominator)), np.nan),
        where=allowed,
    )


def _acf_pacf(centered, observed_count, horizon, period):
    n, length = centered.shape
    energy = np.sum(centered * centered, axis=1)
    acf_lags = {"lag1": 1, "horizon": horizon, "period": period}
    pacf_lags = {
        "lag1": 1,
        "horizon_capped32": min(horizon, 32),
        "period_capped32": min(period, 32),
    }
    maximum = max(pacf_lags.values())
    raw_acf = {}
    for lag in sorted(set(acf_lags.values()) | set(range(1, maximum + 1))):
        product = (
            np.sum(centered[:, lag:] * centered[:, :-lag], axis=1) if lag < length else np.zeros(n)
        )
        raw_acf[lag] = _ratio(product, energy)
    columns = {}
    for role, lag in acf_lags.items():
        pairs = np.maximum(observed_count - lag, 0)
        columns[f"acf_{role}"] = np.where(pairs >= 2, raw_acf[lag], np.nan)
        columns[f"acf_{role}_pair_count"] = pairs
    coefficients = np.zeros((n, maximum))
    innovation = np.ones(n)
    valid = energy > 0
    pacf = {}
    tolerance = 64 * np.finfo(np.float64).eps
    for order in range(1, maximum + 1):
        cross = np.zeros(n)
        for j in range(1, order):
            cross += coefficients[:, j - 1] * np.nan_to_num(raw_acf[order - j])
        reflection = _ratio(raw_acf[order] - cross, innovation, valid & (innovation > tolerance))
        valid &= np.isfinite(reflection) & (np.abs(reflection) < 1)
        safe = np.where(valid, reflection, 0)
        next_innovation = innovation * (1 - safe * safe)
        valid &= next_innovation > tolerance
        pacf[order] = np.where(valid & (observed_count >= 2 * order + 2), reflection, np.nan)
        if order > 1:
            old = coefficients[:, : order - 1].copy()
            coefficients[:, : order - 1] = old - safe[:, None] * old[:, ::-1]
        coefficients[:, order - 1] = safe
        innovation = np.where(valid, next_innovation, 0)
    for role, lag in pacf_lags.items():
        columns[f"pacf_{role}"] = pacf[lag]
        columns[f"pacf_{role}_pair_count"] = np.maximum(observed_count - lag, 0)
    return (columns, acf_lags, pacf_lags, energy)


def _haar(normalized, observed, energy):
    n, length = normalized.shape
    columns = {}
    for width in HAAR_WIDTHS:
        block_count = length // width
        if not block_count:
            complete_count = np.zeros(n, dtype=np.int64)
            fraction = np.full(n, np.nan)
        else:
            blocks = normalized[:, -block_count * width :].reshape(n, block_count, width)
            complete = (
                observed[:, -block_count * width :].reshape(n, block_count, width).all(axis=2)
            )
            complete_count = complete.sum(axis=1)
            contrast = blocks[:, :, : width // 2].sum(axis=2) - blocks[:, :, width // 2 :].sum(
                axis=2
            )
            detail_energy = np.sum(np.where(complete, contrast * contrast / width, 0), axis=1)
            fraction = _ratio(detail_energy, energy, complete_count > 0)
            fraction = np.where((complete_count > 0) & (energy == 0), 0, fraction)
        columns[f"haar_energy_fraction_w{width}"] = fraction
        columns[f"haar_complete_blocks_w{width}"] = complete_count
    return columns


def _residuals(values, observed, scale, lag):
    n, length = values.shape
    if lag >= length:
        zero = np.zeros(n)
        unknown = np.full(n, np.nan)
        return dict(
            zip(
                _RESIDUAL_ROLES,
                (zero, unknown, unknown, unknown, unknown, zero),
                strict=True,
            )
        )
    mask = observed[:, lag:] & observed[:, :-lag]
    residual = (values[:, lag:] - values[:, :-lag]) / scale[:, None]
    residual = np.where(mask, residual, 0)
    count = mask.sum(axis=1)
    bias = _ratio(residual.sum(axis=1), count)
    mae = _ratio(np.abs(residual).sum(axis=1), count)
    centered = np.where(mask, residual - np.nan_to_num(bias)[:, None], 0)
    variance = _ratio(np.sum(centered * centered, axis=1), count, count >= 2)
    pair_mask = mask[:, 1:] & mask[:, :-1]
    pairs = pair_mask.sum(axis=1)
    left = np.where(pair_mask, residual[:, :-1], 0)
    right = np.where(pair_mask, residual[:, 1:], 0)
    left_mean = np.nan_to_num(_ratio(left.sum(axis=1), pairs))
    right_mean = np.nan_to_num(_ratio(right.sum(axis=1), pairs))
    left = np.where(pair_mask, left - left_mean[:, None], 0)
    right = np.where(pair_mask, right - right_mean[:, None], 0)
    denominator = np.sqrt(np.sum(left * left, axis=1) * np.sum(right * right, axis=1))
    correlation = _ratio(np.sum(left * right, axis=1), denominator, pairs >= 2)
    return dict(
        zip(
            _RESIDUAL_ROLES,
            (count, bias, mae, np.sqrt(variance), correlation, pairs),
            strict=True,
        )
    )


def build_profile_recipe_features(history, horizon, period) -> ProfileRecipeFeatures:
    started = time.perf_counter()
    horizon = _positive_integer(horizon, "horizon")
    period = _positive_integer(period, "period")
    x, observed = _checked_history(history)
    times = {"validation": time.perf_counter() - started}
    family_started = time.perf_counter()
    n, length = x.shape
    values = np.where(observed, x, 0)
    count = observed.sum(axis=1)
    positive = values > 0
    positive_count = positive.sum(axis=1)
    has_positive = positive_count > 0
    maximum = values.max(axis=1)
    normalized = np.divide(
        values, maximum[:, None], out=np.zeros_like(values), where=maximum[:, None] > 0
    )
    mean_fraction = normalized.sum(axis=1) / count
    level = maximum * mean_fraction
    scale = np.maximum(level, 1)
    recent_steps = min(length, 4 * horizon)
    recent_count = observed[:, -recent_steps:].sum(axis=1)
    recent_positive = positive[:, -recent_steps:].sum(axis=1)
    recent_level = maximum * (normalized[:, -recent_steps:].sum(axis=1) / recent_count)
    positive_mean_fraction = _ratio(normalized.sum(axis=1), positive_count)
    positive_centered = np.where(
        positive, normalized - np.nan_to_num(positive_mean_fraction)[:, None], 0
    )
    positive_variance = _ratio(
        np.sum(positive_centered * positive_centered, axis=1),
        positive_count,
        positive_count >= 2,
    )
    positive_cv = _ratio(positive_variance, positive_mean_fraction**2)
    age_raw = np.argmax(positive[:, ::-1], axis=1)
    age = np.where(has_positive, age_raw, np.nan)
    age_codes = np.where(
        ~has_positive,
        0,
        np.where(
            age_raw == 0,
            1,
            np.where(age_raw <= horizon, 2, np.where(age_raw <= 2 * horizon, 3, 4)),
        ),
    )
    seasonal_pairs = np.maximum(count - period, 0)
    if period < length:
        pair_mask = observed[:, period:] & observed[:, :-period]
        absolute_change = np.sum(
            np.where(pair_mask, np.abs(values[:, period:] - values[:, :-period]), 0),
            axis=1,
        )
        seasonal_change = _ratio(absolute_change, seasonal_pairs) / scale
    else:
        seasonal_change = np.full(n, np.nan)
    columns = {
        "observed_count": count,
        "observed_fraction": count / length,
        "positive_count": positive_count,
        "full_positive_fraction": positive_count / count,
        "recent_observed_count": recent_count,
        "recent_positive_count": recent_positive,
        "recent_occurrence_fraction": recent_positive / recent_count,
        "recent_zero_fraction": (recent_count - recent_positive) / recent_count,
        "log1p_level": np.log1p(level),
        "log1p_positive_mean": np.log1p(maximum * positive_mean_fraction),
        "positive_cv_squared": positive_cv,
        "positive_size_supported": has_positive,
        "positive_dispersion_supported": positive_count >= 2,
        "age_since_positive": age,
        "age_over_horizon": age / horizon,
        "age_left_censored": ~has_positive,
        "relative_recent_level_change": (recent_level - level) / scale,
        "seasonal_pair_count": seasonal_pairs,
        "seasonal_complete_cycles": count // period,
        "seasonal_normalized_absolute_change": seasonal_change,
        "seasonal_supported": seasonal_pairs > 0,
    }
    centered = np.where(observed, normalized - mean_fraction[:, None], 0)
    times["count_age_size"] = time.perf_counter() - family_started
    family_started = time.perf_counter()
    correlation, acf_lags, pacf_lags, energy = _acf_pacf(centered, count, horizon, period)
    columns.update(correlation)
    times["acf_pacf"] = time.perf_counter() - family_started
    family_started = time.perf_counter()
    columns.update(_haar(normalized, observed, energy))
    times["haar"] = time.perf_counter() - family_started
    family_started = time.perf_counter()
    for kind, lag in (("naive", 1), ("seasonal_naive", period)):
        columns.update(
            {
                f"{kind}_residual_{key}": value
                for key, value in _residuals(values, observed, scale, lag).items()
            }
        )
    times["naive_residuals"] = time.perf_counter() - family_started
    family_started = time.perf_counter()
    result = np.ascontiguousarray(
        np.column_stack([columns[name] for name in FEATURE_NAMES]), dtype=np.float64
    )
    if np.isinf(result).any():
        raise ArithmeticError("profile arithmetic produced infinity; no partial profile")
    known = np.isfinite(result)
    codes = np.ascontiguousarray(age_codes, dtype=np.int8)
    for array in (result, known, codes):
        array.setflags(write=False)
    times["assembly"] = time.perf_counter() - family_started
    receipt = {
        "protocol": PROTOCOL,
        "series_count": n,
        "history_grid_count": length,
        "horizon": horizon,
        "period": period,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": list(FEATURE_NAMES),
        "age_bands": list(AGE_BANDS),
        "recent_window_steps": 4 * horizon,
        "recent_available_grid_steps": recent_steps,
        "recent_window_rule": "4*horizon, not max(8,4*horizon)",
        "missing_policy": "leading absence excluded; unknown coordinate NaN with known=False",
        "age_censoring": "no observed positive: age unknown; observed_count is a lower bound",
        "count_domain": "nonnegative integral binary64 values at most 2**53",
        "acf_lags": acf_lags,
        "pacf_lags": pacf_lags,
        "haar_widths": list(HAAR_WIDTHS),
        "pacf_minimum_observations": "2*order+2; positive nonsingular prediction variance",
        "seasonality_scope": "descriptive support and residuals, no seasonal admission claim",
        "physical_model_fits": 0,
        "optimizer_calls": 0,
        "runtime_scope": "one complete function call, all series",
        "runtime_cap_seconds": None,
        "family_seconds": times,
        "output_array_bytes": result.nbytes + known.nbytes + codes.nbytes,
    }
    receipt["elapsed_seconds"] = time.perf_counter() - started
    return ProfileRecipeFeatures(result, FEATURE_NAMES, known, codes, receipt)
