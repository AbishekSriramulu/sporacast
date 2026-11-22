from __future__ import annotations

import numpy as np

NONMEDIAN_HEADS = (0, 1, 2, 3, 5, 6, 7, 8)
FEATURE_COUNT = 120


def checked_point_scale(point, scale):
    p, s = (np.asarray(point), np.asarray(scale))
    if (
        p.ndim != 2
        or s.shape != (len(p),)
        or (not p.size)
        or (p.dtype != np.float64)
        or (s.dtype != np.float64)
        or (not np.isfinite(p).all())
        or (not np.isfinite(s).all())
        or (p < 0).any()
        or (s < 1).any()
    ):
        raise ValueError("finite original nonnegative float64 point and scale>=1 required")
    return (p, s)


def base_features(values, known, point, scale):
    p, s = checked_point_scale(point, scale)
    v, k = (np.asarray(values), np.asarray(known))
    if (
        v.shape != (len(p), 55)
        or k.shape != v.shape
        or k.dtype != bool
        or (v.dtype != np.float64)
        or np.isinf(v).any()
        or (not np.array_equal(k, np.isfinite(v)))
    ):
        raise ValueError("exact 55 float64 profile values and boolean finite-known mask required")
    h = p.shape[1]
    base = np.column_stack((np.where(k, v, 0.0), k.astype(np.float64)))
    result = np.column_stack(
        (
            np.repeat(base, h, axis=0),
            (p / s[:, None]).reshape(-1),
            np.tile(np.arange(1, h + 1) / h, len(p)),
        )
    )
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite issued feature row")
    return result


def features120(values, known, point, scale, quantiles):
    base = base_features(values, known, point, scale)
    p, s, q = (np.asarray(point), np.asarray(scale), np.asarray(quantiles))
    if (
        q.dtype != np.float64
        or q.shape != (*p.shape, 9)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
    ):
        raise ValueError("finite nonnegative ordered float64 issued nine-decile law required")
    if not np.array_equal(p, q[..., 4]):
        raise ValueError("feature point must equal its own issued protected median")
    law = (q[..., NONMEDIAN_HEADS] / s[:, None, None]).reshape(-1, 8)
    result = np.column_stack((base, law))
    if result.shape != (p.size, FEATURE_COUNT) or not np.isfinite(result).all():
        raise ArithmeticError("nonfinite or misaligned 120-column issued-law design")
    return result
