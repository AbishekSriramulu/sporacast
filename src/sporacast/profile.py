"""Training-only support diagnostics and frozen feature proposals."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Profile:
    period: int
    lags: tuple[int, ...]
    windows: tuple[int, ...]
    support: dict
    reasons: tuple[str, ...]

    def to_dict(self):
        return {
            "period": self.period,
            "lags": list(self.lags),
            "windows": list(self.windows),
            "support": self.support,
            "reasons": list(self.reasons),
        }

    @classmethod
    def from_dict(cls, state):
        return cls(
            int(state["period"]),
            tuple(state["lags"]),
            tuple(state["windows"]),
            dict(state["support"]),
            tuple(state["reasons"]),
        )


def _calendar_period(freq):
    offset = pd.tseries.frequencies.to_offset(freq)
    if offset.n < 1:
        raise ValueError("frequency must advance time")
    if offset.n != 1:
        return 1
    for kind, period in (
        (pd.offsets.Day, 7),
        (pd.offsets.Week, 52),
        (pd.offsets.MonthBegin, 12),
        (pd.offsets.MonthEnd, 12),
        (pd.offsets.Hour, 24),
        (pd.offsets.QuarterBegin, 4),
        (pd.offsets.QuarterEnd, 4),
    ):
        if type(offset) is kind:
            return period
    return 1


def profile(history, freq, horizon, lags="auto") -> Profile:
    """Propose support-based coordinates, never a dataset-specific winner.

    Nominal calendar periods are feature priors, not evidence of seasonality.
    They require two cycles in the median observed history. ACF support only
    proposes dependence lags: a large decaying ACF does not establish a cycle.
    """
    x = np.asarray(history, dtype=np.float64)
    if x.ndim != 2 or not x.size or np.isinf(x).any() or (x[np.isfinite(x)] < 0).any():
        raise ValueError("history must be a nonnegative N-by-T array")
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    histories = []
    for row in x:
        indexes = np.flatnonzero(np.isfinite(row))
        if not indexes.size or not np.isfinite(row[indexes[0] :]).all():
            raise ValueError("only leading unknown history is supported")
        histories.append(row[indexes[0] :])
    counts = np.array([len(row) for row in histories])
    q1 = max(1, int(np.quantile(counts, 0.25)))
    median_support = float(np.median(counts))
    nominal = _calendar_period(freq)
    limit = max(1, min(q1 // 3, max(int(horizon), int(math.sqrt(median_support)))))
    evidence = []
    for lag in range(1, limit + 1):
        correlations, pairs = [], []
        for row in histories:
            if len(row) < 2 * lag + 2:
                continue
            centered = row - row.mean()
            energy = float(centered @ centered)
            if energy > 0:
                correlations.append(abs(float(centered[:-lag] @ centered[lag:]) / energy))
                pairs.append(len(row) - lag)
        strength = float(np.median(correlations) * np.sqrt(np.median(pairs))) if pairs else 0.0
        evidence.append(
            {"lag": lag, "supported_series": len(pairs), "support_adjusted_strength": strength}
        )
    ranked = sorted(
        (v for v in evidence if v["lag"] > 1 and v["support_adjusted_strength"] > 1.0),
        key=lambda v: (-v["support_adjusted_strength"], v["lag"]),
    )
    if isinstance(lags, str):
        if lags != "auto":
            raise ValueError("lags must be 'auto' or positive integer lags")
        selected = tuple(sorted({1, *(v["lag"] for v in ranked[:2])}))
    else:
        selected = tuple(lags)
        if not selected or any(
            isinstance(v, bool)
            or not isinstance(v, (int, np.integer))
            or v < 1
            or v >= counts.max()
            for v in selected
        ):
            raise ValueError("manual lags require positive integer observed support")
        selected = tuple(int(v) for v in selected)
    # Two complete nominal cycles are a support requirement for a calendar
    # prior, not a seasonality test. The median prevents a few long padded
    # histories from supplying that support for the representative series.
    calendar_supported = nominal > 1 and median_support >= 2 * nominal
    period = nominal if calendar_supported else 1
    patch_capacity, window_capacity = 4096, 8
    endpoint = min(q1, patch_capacity)
    first_window = min(int(horizon), endpoint)
    windows = {first_window, endpoint}
    window = first_window
    while window <= endpoint:
        windows.add(window)
        window *= 2
    if period <= endpoint:
        windows.add(period)
    protected = {first_window, endpoint}
    if period <= endpoint:
        protected.add(period)
    # Remove the closest logarithmic neighbour deterministically. Preserve the
    # horizon, supported period and longest resource-supported context.
    while len(windows) > window_capacity:
        ordered = sorted(windows)
        candidates = []
        for j, value in enumerate(ordered):
            if value in protected:
                continue
            distance = min(
                math.log2(value / ordered[j - 1]) if j else math.inf,
                math.log2(ordered[j + 1] / value) if j + 1 < len(ordered) else math.inf,
            )
            candidates.append((distance, -value, value))
        windows.remove(min(candidates)[2])
    positives = [row[row > 0] for row in histories]
    positive_events = int(sum(len(v) for v in positives))
    positive_cv = [float(np.var(v) / np.mean(v) ** 2) for v in positives if len(v) > 1]
    bursts, residuals, rate_errors = [], [], []
    for row in histories:
        bursts.append(
            float(np.sort(row)[-max(1, math.ceil(0.1 * len(row))) :].sum() / row.sum())
            if row.sum()
            else 0.0
        )
        if len(row) > 1:
            residuals.append(float(np.square(np.diff(row)).mean()))
            expanding = np.cumsum(row[:-1]) / np.arange(1, len(row))
            rate_errors.append(float(np.square(row[1:] - expanding).mean()))
    count_target = bool(all(np.equal(row, np.floor(row)).all() for row in histories))
    reasons = []
    if positive_events == 0:
        reasons.append("no positive events; retain an observed-zero baseline")
    if not ranked:
        reasons.append("no additional dependence lag exceeds the support heuristic")
    if calendar_supported:
        reasons.append(
            "seasonal period is a supported nominal calendar prior, not detected seasonality"
        )
    elif nominal > 1:
        reasons.append("nominal calendar period lacks two-cycle representative observed support")
    elif ranked:
        reasons.append("dependence lags do not establish a seasonal period")
    if not count_target:
        reasons.append("integer-count law is unsupported; retain continuous direct alternatives")
    support = {
        "patch_capacity": patch_capacity,
        "window_capacity": window_capacity,
        "manual_lags_exceed_patch_capacity": max(selected) > patch_capacity,
        "series": len(x),
        "grid_periods": x.shape[1],
        "observed_min": int(counts.min()),
        "observed_q1": q1,
        "observed_median": median_support,
        "observed_max": int(counts.max()),
        "positive_events": positive_events,
        "count_target": count_target,
        "zero_fraction_median": float(np.median([np.mean(row == 0) for row in histories])),
        "positive_cv2_median": float(np.median(positive_cv)) if positive_cv else None,
        "burst_share_top10_median": float(np.median(bursts)),
        "naive_mse_median": float(np.median(residuals)) if residuals else None,
        "expanding_rate_mse_median": float(np.median(rate_errors)) if rate_errors else None,
        "nominal_calendar_period": nominal,
        "calendar_min_cycles": 2,
        "calendar_cycles_median": median_support / nominal if nominal > 1 else None,
        "period_source": "calendar_prior" if calendar_supported else "nonseasonal_fallback",
        "lag_evidence": evidence,
        "lag_source": "training-prefix ACF" if lags == "auto" else "caller",
        "period_is_accuracy_claim": False,
    }
    return Profile(int(period), selected, tuple(sorted(windows)), support, tuple(reasons))
