from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EXPERTS = ("identity", "lower_support_atom", "lower_unconditional_2h", "lower_kt_2h")
QUANTILES = np.arange(1, 10, dtype=np.float64) / 10.0
IDENTITY_WEIGHTS = (1.0, 0.0, 0.0, 0.0)


def _readonly(value):
    result = np.array(value, copy=True)
    result.flags.writeable = False
    return result


def _floats(value, role: str, *, counts: bool = False) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{role} must contain real numeric values")
    if counts and np.any(raw > 2**53):
        raise ValueError(f"{role} cannot contain counts above 2**53 before conversion")
    return np.asarray(raw, dtype=np.float64)


def _empirical_quantiles(
    values: np.ndarray, levels: np.ndarray, *, method: str, empty_value: float
) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("empirical samples must be a finite vector")
    if samples.size == 0:
        return np.full(levels.size, float(empty_value), dtype=np.float64)
    return np.asarray(np.quantile(samples, levels, method=method), dtype=np.float64)


def _kt_hurdle_quantiles(
    positive_values: np.ndarray,
    *,
    positive_count: int,
    sample_count: int,
    levels: np.ndarray,
    support_lower: float,
    method: str,
) -> np.ndarray:
    if sample_count <= 0 or not 0 <= positive_count <= sample_count:
        raise ValueError("invalid occurrence counts")
    probability = (positive_count + 0.5) / (sample_count + 1.0)
    result = np.full(levels.size, float(support_lower), dtype=np.float64)
    positive = np.asarray(positive_values, dtype=np.float64)
    if positive.size == 0:
        return result
    mask = levels > 1.0 - probability
    if np.any(mask):
        component = (levels[mask] - (1.0 - probability)) / probability
        result[mask] = _empirical_quantiles(
            positive, component, method=method, empty_value=support_lower
        )
    return np.maximum(result, float(support_lower))


@dataclass(frozen=True, slots=True)
class LowerTailBank:
    quantiles: np.ndarray
    proper_scale: np.ndarray
    supported: np.ndarray
    receipt: dict


@dataclass(frozen=True, slots=True)
class LowerTailPrediction:
    point: np.ndarray
    quantiles: np.ndarray
    receipt: dict


def issue_bank(history, parent_quantiles) -> LowerTailBank:
    x = _floats(history, "history", counts=True)
    q = _floats(parent_quantiles, "parent_quantiles")
    if x.ndim != 2 or not x.shape[0] or x.shape[1] < 2:
        raise ValueError("history needs N series and at least two calendar times")
    observed = np.isfinite(x)
    values = x[observed]
    if (
        np.isinf(x).any()
        or not observed[:, -1].all()
        or (np.diff(observed.astype(np.int8), axis=1) < 0).any()
        or (values < 0).any()
        or (values > 2**53).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("history must be counts with leading missingness only")
    if (
        q.ndim != 3
        or q.shape[0] != len(x)
        or q.shape[1] < 1
        or (q.shape[2] != 9)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=2) < 0).any()
    ):
        raise ValueError("parent must be a complete nonnegative ordered N,H,9 law")
    horizon = q.shape[1]
    span = 2 * horizon
    supported = observed.sum(axis=1) >= span
    result = np.stack([q.copy() for _ in EXPERTS])
    for i in np.flatnonzero(supported):
        full = x[i, observed[i]]
        recent = full[-span:]
        positive = recent[recent > 0]
        if not positive.size:
            positive = full[full > 0]
        proposals = (
            np.zeros(4),
            np.quantile(recent, QUANTILES[:4], method="nearest"),
            _kt_hurdle_quantiles(
                positive,
                positive_count=int(np.sum(recent > 0)),
                sample_count=span,
                levels=QUANTILES[:4],
                support_lower=0.0,
                method="nearest",
            ),
        )
        for expert, lower in enumerate(proposals, start=1):
            result[expert, i, :, :4] = np.sort(
                np.minimum(np.maximum(lower, 0.0), q[i, :, 4, None]), axis=1
            )
    scales = np.maximum(np.nanmean(x, axis=1), 1.0)
    receipt = dict(
        expert_ids=list(EXPERTS),
        n_series=len(x),
        horizon=horizon,
        span=span,
        empirical_method="nearest",
        observed_support_required=span,
        supported_series=int(supported.sum()),
        q50_and_upper="bit_exact_parent_copy",
        physical_model_fits=0,
    )
    return LowerTailBank(_readonly(result), _readonly(scales), _readonly(supported), receipt)


def _check_bank(bank: LowerTailBank) -> None:
    if not isinstance(bank, LowerTailBank):
        raise TypeError("bank must be a LowerTailBank")
    q, scale, support = (bank.quantiles, bank.proper_scale, bank.supported)
    if (
        not isinstance(q, np.ndarray)
        or q.dtype != np.float64
        or q.ndim != 4
        or (q.shape[0] != 4)
        or (q.shape[-1] != 9)
        or (min(q.shape[1:3]) < 1)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
        or (not isinstance(scale, np.ndarray))
        or (scale.dtype != np.float64)
        or (scale.shape != (q.shape[1],))
        or (not np.isfinite(scale).all())
        or (scale < 1).any()
        or (not isinstance(support, np.ndarray))
        or (support.dtype != bool)
        or (support.shape != scale.shape)
    ):
        raise ValueError("bank law, scale or support contract differs")
    for candidate in q[1:]:
        if not np.array_equal(
            candidate[..., 4:].view(np.uint64), q[0, ..., 4:].view(np.uint64)
        ) or not np.array_equal(
            candidate[~support].view(np.uint64), q[0, ~support].view(np.uint64)
        ):
            raise ValueError("locked or unsupported parent quantiles changed")


def apply_weights(bank: LowerTailBank, weights, *, point_action=None) -> LowerTailPrediction:
    _check_bank(bank)
    w = np.asarray(weights, dtype=float)
    if (
        w.shape != (4,)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (abs(math.fsum(w) - 1) > 8 * np.finfo(float).eps)
    ):
        raise ValueError("one complete convex four-vector required")
    parent = bank.quantiles[0]
    result = parent.copy()
    if tuple((float(value) for value in w)) != IDENTITY_WEIGHTS:
        lower = sum(
            (float(weight) * bank.quantiles[k, ..., :4] for k, weight in enumerate(w) if weight > 0)
        )
        result[..., :4] = np.sort(np.minimum(np.maximum(lower, 0.0), parent[..., 4, None]), axis=2)
        active = bank.quantiles[w > 0, ..., :4].view(np.uint64)
        same = np.all(active == parent[None, ..., :4].view(np.uint64), axis=(0, 3))
        result[..., :4][same] = parent[..., :4][same]
        result[~bank.supported] = parent[~bank.supported]
        result[..., 4:] = parent[..., 4:]
    own_median = result[..., 4]
    action = own_median if point_action is None else np.asarray(point_action)
    if (
        action.dtype != np.float64
        or action.shape != own_median.shape
        or (not np.isfinite(action).all())
        or (action < 0).any()
    ):
        raise ValueError("complete independent float64 point action required")
    return LowerTailPrediction(
        _readonly(action),
        _readonly(result),
        dict(
            weights=[float(value) for value in w],
            q50_and_upper="bit_exact_parent_copy",
            unsupported_identity=True,
        ),
    )
