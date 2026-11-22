from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .issued_history import _utc


def _quantiles(value) -> np.ndarray:
    q = np.asarray(value)
    if (
        q.dtype != np.float64
        or q.ndim != 3
        or q.shape[-1] != 9
        or (not q.size)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
    ):
        raise ValueError("complete ordered nonnegative float64 quantiles required")
    return q


@dataclass(frozen=True)
class UpperCalibrationOrigin:
    case_id: str
    issue_at: str
    target_available_at: str
    received_at: str
    quantiles: np.ndarray
    scale: np.ndarray
    actual: np.ndarray

    def __post_init__(self) -> None:
        q = _quantiles(self.quantiles)
        s, y = map(np.asarray, (self.scale, self.actual))
        if (
            not self.case_id
            or s.dtype != np.float64
            or y.dtype != np.float64
            or (s.shape != (len(q),))
            or (y.shape != q.shape[:2])
            or (not np.isfinite(s).all())
            or (not np.isfinite(y).all())
            or (s < 1).any()
            or (y < 0).any()
        ):
            raise ValueError("complete aligned float64 scale and outcome required")
        if _utc(self.target_available_at) <= _utc(self.issue_at):
            raise ValueError("target must mature after its own issue")
        if _utc(self.received_at) < _utc(self.target_available_at):
            raise ValueError("outcome received before its declared availability")
        for field in ("quantiles", "scale", "actual"):
            array = np.array(getattr(self, field), copy=True)
            array.setflags(write=False)
            object.__setattr__(self, field, array)


@dataclass(frozen=True)
class CalibratedQuantileForecast:
    quantiles: np.ndarray
    point: np.ndarray
    receipt: dict

    def __post_init__(self) -> None:
        for field in ("quantiles", "point"):
            array = np.array(getattr(self, field), dtype=np.float64, copy=True)
            array.setflags(write=False)
            object.__setattr__(self, field, array)
        object.__setattr__(self, "receipt", deepcopy(self.receipt))
