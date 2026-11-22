from __future__ import annotations

import hashlib
import json
import warnings
from collections import OrderedDict
from copy import deepcopy

import numpy as np

from .feature_plan import PanelFeaturePlan

SEED = 20260912


def checked(history):
    x = np.asarray(history, dtype=np.float64)
    if x.ndim != 2 or not x.size or np.isinf(x).any():
        raise ValueError("nonempty finite-or-leading-missing history required")
    observed = np.isfinite(x)
    if (x[observed] < 0).any() or not observed[:, -1].all():
        raise ValueError("invalid counts or absent latest observation")
    if (np.diff(observed.astype(np.int8), axis=1) < 0).any():
        raise ValueError("interior missing observations require separate qualification")
    return x


class _FeatureCache:
    """Bound raw feature reuse to one statistical-bank fit and issuance."""

    _LIMIT_BYTES = 1 << 30

    def __init__(self):
        self._blocks = OrderedDict()
        self._bytes = 0

    def get(self, history, horizon, period, feature_plan):
        plan = _coerce_feature_plan(feature_plan, horizon, period)
        x = checked(history)
        digest = hashlib.sha256(
            json.dumps([x.shape, plan.to_dict()], sort_keys=True).encode()
        )
        digest.update(memoryview(np.ascontiguousarray(x)))
        key = digest.digest()
        if key in self._blocks:
            self._blocks.move_to_end(key)
            block, _ = self._blocks[key]
        else:
            block = features(x, horizon, period, feature_plan=plan)
            size = 0
            for value in block.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
                    size += value.nbytes
            if size <= self._LIMIT_BYTES:
                while self._blocks and self._bytes + size > self._LIMIT_BYTES:
                    _, (_, removed) = self._blocks.popitem(last=False)
                    self._bytes -= removed
                self._blocks[key] = (block, size)
                self._bytes += size
        return {
            name: value if isinstance(value, np.ndarray) else deepcopy(value)
            for name, value in block.items()
        }

    def clear(self):
        self._blocks.clear()
        self._bytes = 0


def inner_origins(length, horizon):
    minimum = max(8, 2 * horizon)
    return np.arange(length - horizon - 2, minimum - 2, -(horizon + 1), dtype=int)[:40][::-1]


def _scales(x):
    level = np.maximum(np.nanmean(x, axis=1), 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        diff = np.nanmean(np.abs(np.diff(x, axis=1)), axis=1)
    return (level, np.maximum(np.nan_to_num(diff, nan=0.0), 0.01))


def _surrogate(x, *, seed=SEED):
    out = x.copy()
    lengths = np.isfinite(x).sum(axis=1)
    for length in np.unique(lengths):
        rows = np.flatnonzero(lengths == length)
        permutation = np.random.default_rng(
            np.random.SeedSequence([seed, int(length)])
        ).permutation(length)
        start = x.shape[1] - length
        out[rows, start:] = x[rows, start:][:, permutation]
    return out


def training_matrix(history, horizon, period, *, feature_plan=None, _feature_cache=None):
    plan = None if feature_plan is None else _coerce_feature_plan(feature_plan, horizon, period)
    x = checked(history)
    chunks = {
        k: []
        for k in (
            "base",
            "ordered",
            "order_null",
            "raw_y",
            "normalized_y",
            "raw_weight",
            "point_weight",
            "origin_weight",
        )
    }
    if plan is not None:
        chunks["cdf_basis"] = []
    origins = []
    ends = []
    for origin in inner_origins(x.shape[1], horizon):
        prefix = x[:, : origin + 1]
        truth = x[:, origin + 1 : origin + horizon + 1]
        eligible = np.isfinite(prefix[:, -1]) & np.isfinite(truth).all(axis=1)
        eligible &= np.isfinite(prefix).sum(axis=1) >= max(8, 2 * horizon)
        if not eligible.any():
            continue
        f = (
            features(prefix[eligible], horizon, period)
            if plan is None
            else features(
                prefix[eligible], horizon, period, feature_plan=plan, _feature_cache=_feature_cache
            )
        )
        y = truth[eligible].reshape(-1)
        for k in ("base", "ordered", "order_null"):
            chunks[k].append(f[k])
        if plan is not None:
            chunks["cdf_basis"].append(f["cdf_basis"])
        chunks["raw_y"].append(y.astype(np.float32))
        chunks["normalized_y"].append((y / f["scale"]).astype(np.float32))
        mass = np.full(len(y), 1 / len(y))
        chunks["raw_weight"].append((mass / f["mase_scale"]).astype(np.float32))
        chunks["point_weight"].append((mass * f["scale"] / f["mase_scale"]).astype(np.float32))
        chunks["origin_weight"].append(mass.astype(np.float32))
        origins.append(int(origin))
        ends.append(int(origin + horizon))
    if not origins:
        empty = {"origins": [], "target_end_indices": []}
        if plan is not None:
            f = features(x, horizon, period, feature_plan=plan, _feature_cache=_feature_cache)
            empty.update(
                {key: f[key] for key in ("base_names", "cdf_basis_names", "cdf_basis_info")}
            )
            empty["cdf_basis"] = np.empty((0, len(CDF_BASIS_NAMES)), dtype=np.float32)
        return empty
    result = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    common_scale = len(result["raw_y"]) / len(origins)
    for key in ("raw_weight", "point_weight", "origin_weight"):
        result[key] *= common_scale
    columns = [result["ordered"], result["order_null"], result["raw_y"]]
    if plan is not None:
        columns.append(result["cdf_basis"])
    canon = np.ascontiguousarray(np.column_stack(columns), dtype=np.float32)
    order = np.argsort(
        canon.view(np.dtype((np.void, canon.dtype.itemsize * canon.shape[1]))).ravel(),
        kind="stable",
    )
    result = {k: v[order] for k, v in result.items()}
    if plan is not None:
        result.update({key: f[key] for key in ("base_names", "cdf_basis_names", "cdf_basis_info")})
    return result | {"origins": origins, "target_end_indices": ends}


CDF_BASIS_NAMES = (
    "log_level",
    "log_mase_ratio",
    "log_latest_normalized",
    "log_short_mean_normalized",
    "log_long_mean_normalized",
    "log_long_positive_mean_normalized",
    "short_occurrence",
    "long_occurrence",
    "gap_fraction",
    "lead_fraction",
)


def _coerce_feature_plan(feature_plan, horizon, period):
    plan = (
        feature_plan
        if isinstance(feature_plan, PanelFeaturePlan)
        else PanelFeaturePlan.from_dict(feature_plan)
    )
    if plan.horizon != horizon or plan.period != period:
        raise ValueError("feature-plan horizon or period mismatch")
    return plan


def _planned_patch_features(x, plan, scale):
    n, t = x.shape
    blocks = []
    recent = min(2 * plan.horizon, plan.patch_limit)
    for age in range(recent):
        value = x[:, t - 1 - age] if age < t else np.full(n, np.nan)
        observed = np.isfinite(value)
        blocks.extend(
            (
                observed.astype(float),
                np.where(observed, value > 0, False).astype(float),
                np.log1p(np.nan_to_num(value, nan=0.0) / scale),
            )
        )
    start = width = recent
    while start < plan.patch_limit:
        stop = min(plan.patch_limit, start + width)
        value = x[:, max(0, t - stop) : max(0, t - start)]
        observed = np.isfinite(value)
        positive = observed & (value > 0)
        count = observed.sum(axis=1)
        positive_count = positive.sum(axis=1)
        logged = np.where(positive, np.log1p(np.nan_to_num(value, nan=0.0) / scale[:, None]), 0.0)
        mean = logged.sum(axis=1) / np.maximum(positive_count, 1)
        variance = (logged * logged).sum(axis=1) / np.maximum(positive_count, 1) - mean * mean
        blocks.extend(
            (
                count / (stop - start),
                positive_count / np.maximum(count, 1),
                mean,
                np.sqrt(np.maximum(variance, 0.0)),
            )
        )
        start, width = (stop, 2 * width)
    return np.column_stack(blocks)


def _planned_features(history, horizon, period, feature_plan):
    plan = _coerce_feature_plan(feature_plan, horizon, period)
    x = checked(history)
    n, t = x.shape
    scale, mase = _scales(x)
    blocks, names = ([], [])
    lag_occurrences = {}
    for lag in plan.lags:
        lag_occurrences[lag] = lag_occurrences.get(lag, 0) + 1
        prefix = f"lag_{lag}"
        if lag_occurrences[lag] > 1:
            prefix += f"_repeat_{lag_occurrences[lag]}"
        value = x[:, -lag] if lag <= t else np.full(n, np.nan)
        observed = np.isfinite(value)
        filled = np.nan_to_num(value, nan=0.0)
        blocks.extend((np.log1p(filled), filled / scale, observed.astype(float)))
        names.extend((f"{prefix}_{name}" for name in ("log1p", "normalized", "observed")))
    window_stats = {}
    for window in plan.windows:
        value = x[:, -window:]
        observed = np.isfinite(value)
        count = observed.sum(axis=1)
        positive_count = (observed & (value > 0)).sum(axis=1)
        mean = np.nansum(value, axis=1) / count
        blocks.extend(
            (
                mean / scale,
                np.nanmedian(value, axis=1) / scale,
                np.nanstd(value, axis=1) / scale,
                (count - positive_count) / count,
                np.nanmax(value, axis=1) / scale,
                count / window,
            )
        )
        names.extend(
            (
                f"window_{window}_{name}"
                for name in ("mean", "median", "std", "zero_fraction", "max", "support")
            )
        )
        window_stats[window] = (mean, count, positive_count)
    observed_count = np.isfinite(x).sum(axis=1)
    active = np.isfinite(x) & (x > 0)
    gap = np.where(active.any(axis=1), np.argmax(active[:, ::-1], axis=1), observed_count)
    gap_fraction = gap / observed_count
    blocks.extend(
        (
            np.log1p(scale),
            mase / scale,
            observed_count / plan.patch_limit,
            gap_fraction,
            active.sum(axis=1) / observed_count,
        )
    )
    names.extend(
        (
            "history_log_level",
            "history_mase_ratio",
            "history_observed_over_patch_limit",
            "history_gap_fraction",
            "history_positive_fraction",
        )
    )
    base = np.repeat(np.column_stack(blocks), horizon, axis=0)
    leads = np.tile(np.arange(1, horizon + 1), n)
    phase = []
    for lead in range(1, horizon + 1):
        indices = t - 1 + lead - period * np.arange(1, plan.seasonal_repeats + 1)
        indices = indices[(indices >= 0) & (indices < t)]
        if len(indices):
            value = x[:, indices]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(value, axis=1)
            last = value[:, 0]
            support = np.isfinite(value).sum(axis=1) / plan.seasonal_repeats
        else:
            median = last = np.full(n, np.nan)
            support = np.zeros(n)
        phase.append(
            np.column_stack(
                (
                    np.nan_to_num(median, nan=0.0) / scale,
                    np.nan_to_num(last, nan=0.0) / scale,
                    support,
                )
            )
        )
    base = np.column_stack(
        (
            base,
            np.stack(phase, axis=1).reshape(n * horizon, 3),
            leads / horizon,
            np.sin(2 * np.pi * leads / horizon),
            np.cos(2 * np.pi * leads / horizon),
        )
    )
    names.extend(
        (
            "seasonal_median",
            "seasonal_last",
            "seasonal_support",
            "lead_fraction",
            "lead_sin",
            "lead_cos",
        )
    )
    short, long = (plan.windows[0], plan.windows[-1])
    short_mean, short_count, short_positive = window_stats[short]
    long_mean, long_count, long_positive = window_stats[long]
    positive_mean = np.divide(
        long_mean * long_count, long_positive, out=np.zeros(n), where=long_positive > 0
    )
    cdf = np.repeat(
        np.column_stack(
            (
                np.log1p(scale),
                np.log1p(mase / scale),
                np.log1p(x[:, -1] / scale),
                np.log1p(short_mean / scale),
                np.log1p(long_mean / scale),
                np.log1p(positive_mean / scale),
                (short_positive + 0.5) / (short_count + 1),
                (long_positive + 0.5) / (long_count + 1),
                gap_fraction,
            )
        ),
        horizon,
        axis=0,
    )
    cdf = np.column_stack((cdf, leads / horizon))
    extra = np.repeat(_planned_patch_features(x, plan, scale), horizon, axis=0)
    null = np.repeat(
        _planned_patch_features(_surrogate(x, seed=plan.seed), plan, scale),
        horizon,
        axis=0,
    )
    return {
        "base": base.astype(np.float32),
        "ordered": np.column_stack((base, extra)).astype(np.float32),
        "order_null": np.column_stack((base, null)).astype(np.float32),
        "scale": np.repeat(scale, horizon),
        "mase_scale": np.repeat(mase, horizon),
        "base_names": tuple(names),
        "cdf_basis": cdf.astype(np.float32),
        "cdf_basis_names": CDF_BASIS_NAMES,
        "cdf_basis_info": {
            "short_window": short,
            "long_window": long,
            "window_reuse_reason": "single_supported_window" if short == long else None,
        },
    }


def features(history, horizon, period, *, feature_plan=None, _feature_cache=None):
    if feature_plan is None:
        raise ValueError("explicit frozen feature plan required")
    if _feature_cache is not None:
        return _feature_cache.get(history, horizon, period, feature_plan)
    return _planned_features(history, horizon, period, feature_plan)
