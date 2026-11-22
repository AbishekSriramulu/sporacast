"""Explicit per-case losses and serializable, metadata-only reducers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def _label(value):
    if isinstance(value, list):
        return tuple(_label(x) for x in value)
    if isinstance(value, tuple):
        return tuple(_label(x) for x in value)
    if not isinstance(value, (str, int, float, bool, type(None))):
        raise ValueError("evaluation group labels must be JSON scalars or tuples")
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("evaluation group labels must be finite")
    return value


@dataclass(frozen=True, init=False)
class Evaluation:
    """RMSSE roots each case before reduction; groups are never model features.

    ``scale`` is a constructor keyword; ``scale(history)`` returns denominators
    in target units. ``reference_floor`` is used only for a group whose Zero
    losses have no positive values, not as a universal denominator floor.
    """

    metric: str
    scale_kind: str
    seasonal_lag: int
    floor: float
    aggregation: str
    undefined_scale: str
    groups: tuple | None
    zero_reference: bool
    reference_quantile: float | None
    reference_floor: float

    def __init__(
        self,
        metric="rmsse",
        scale="naive",
        seasonal_lag=1,
        floor=0.0,
        aggregation="mean",
        undefined_scale="exclude",
        *,
        groups=None,
        zero_reference=False,
        reference_quantile=None,
        reference_floor=0.0,
    ):
        if metric not in {"rmsse", "mase", "crps9"}:
            raise ValueError("version one supports rmsse, mase and crps9 metric families")
        if scale not in {"naive", "activity", "none"}:
            raise ValueError("scale must be naive, activity or none")
        if isinstance(seasonal_lag, bool) or not isinstance(seasonal_lag, int) or seasonal_lag < 1:
            raise ValueError("seasonal_lag must be a positive integer")
        if not np.isfinite(floor) or floor < 0:
            raise ValueError("floor must be finite and nonnegative")
        if aggregation not in {"mean", "median"} or undefined_scale not in {"exclude", "raise"}:
            raise ValueError("invalid aggregation or undefined-scale policy")
        if (
            not isinstance(zero_reference, bool)
            or not np.isfinite(reference_floor)
            or reference_floor < 0
        ):
            raise ValueError("invalid reference contract")
        if reference_quantile is not None and (
            not np.isfinite(reference_quantile) or not 0 <= reference_quantile <= 1
        ):
            raise ValueError("reference_quantile must lie in [0,1]")
        if groups is not None:
            if isinstance(groups, (str, dict)):
                raise ValueError("groups must be an ordered per-series label sequence")
            groups = tuple(_label(x) for x in groups)
            if not groups:
                raise ValueError("groups cannot be empty")
        if zero_reference and groups is None:
            raise ValueError("Zero normalization requires explicit evaluation groups")
        if not zero_reference and (reference_quantile is not None or reference_floor):
            raise ValueError("reference options require zero_reference=True")
        for key, value in dict(
            metric=metric,
            scale_kind=scale,
            seasonal_lag=seasonal_lag,
            floor=float(floor),
            aggregation=aggregation,
            undefined_scale=undefined_scale,
            groups=groups,
            zero_reference=zero_reference,
            reference_quantile=reference_quantile,
            reference_floor=float(reference_floor),
        ).items():
            object.__setattr__(self, key, value)

    def scale(self, history):
        """Return one training-only denominator in target units per series."""
        x = np.asarray(history, dtype=np.float64)
        if x.ndim != 2 or not x.shape[1] or np.isinf(x).any() or (x[np.isfinite(x)] < 0).any():
            raise ValueError("history must be a nonnegative N-by-T array with NaN unknowns")
        if self.scale_kind == "none":
            return np.ones(len(x))
        if self.scale_kind == "activity":
            finite = np.isfinite(x)
            count = finite.sum(axis=1)
            total = np.where(finite, x, 0.0).sum(axis=1)
            values = np.divide(total, count, out=np.full(len(x), np.nan), where=count > 0)
        else:
            lag = self.seasonal_lag
            values = np.full(len(x), np.nan)
            if x.shape[1] > lag:
                delta = x[:, lag:] - x[:, :-lag]
                for j, row in enumerate(delta):
                    row = row[np.isfinite(row)]
                    if row.size:
                        values[j] = (
                            math.sqrt(float(np.mean(row * row)))
                            if self.metric == "rmsse"
                            else float(np.mean(np.abs(row)))
                        )
        if np.isinf(values).any():
            raise ValueError("numerical overflow produced a nonfinite training scale")
        if self.floor:
            values = np.where(np.isfinite(values), np.maximum(values, self.floor), self.floor)
        return np.where(np.isfinite(values) & (values > 0), values, np.nan)

    def case_losses(self, actual, prediction, history):
        y, p = np.asarray(actual, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
        if y.ndim != 2 or not y.size or not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("actual must contain complete nonnegative N-by-H paths")
        if not np.isfinite(p).all() or (p < 0).any():
            raise ValueError("predictions must be complete, finite and nonnegative")
        if self.metric == "crps9":
            if p.shape != (*y.shape, 9) or (np.diff(p, axis=-1) < 0).any():
                raise ValueError("crps9 requires nine ordered quantiles for every case and lead")
            tau = np.arange(1, 10, dtype=np.float64) / 10.0
            residual = y[..., None] - p
            losses = 2.0 * np.maximum(tau * residual, (tau - 1.0) * residual).mean(axis=(1, 2))
        else:
            if p.shape != y.shape:
                raise ValueError("point prediction axes do not match actual")
            residual = y - p
            losses = (
                np.sqrt(np.square(residual).mean(axis=1))
                if self.metric == "rmsse"
                else np.abs(residual).mean(axis=1)
            )
        scales = self.scale(history)
        if scales.shape != (len(y),):
            raise ValueError("history and forecast series membership differ")
        eligible = np.isfinite(scales)
        if not eligible.all() and self.undefined_scale == "raise":
            raise ValueError(
                "undefined training scale; choose an explicit floor or exclusion policy"
            )
        result = np.divide(losses, scales, out=np.full(len(y), np.nan), where=eligible)
        if not np.isfinite(result[eligible]).all():
            raise ValueError("numerical overflow produced a nonfinite loss for an eligible case")
        return result

    def loss_record(self, actual, prediction, history):
        losses = self.case_losses(actual, prediction, history)
        result = {"losses": [float(x) if np.isfinite(x) else None for x in losses]}
        if self.zero_reference:
            zero = self.case_losses(
                actual, np.zeros_like(np.asarray(prediction, dtype=float)), history
            )
            result["zero_losses"] = [float(x) if np.isfinite(x) else None for x in zero]
        return result

    def score(self, actual, prediction, history):
        return self.score_origins([self.loss_record(actual, prediction, history)])

    def score_origins(self, records):
        """Equal-origin means, or final median of all declared group-origin cells."""
        cells, means = [], []
        for record in records:
            raw = record["losses"] if isinstance(record, dict) else record
            values = np.asarray([np.nan if x is None else x for x in raw], dtype=float)
            if (
                values.ndim != 1
                or not values.size
                or np.isinf(values).any()
                or (values[np.isfinite(values)] < 0).any()
            ):
                raise ValueError("invalid case loss record")
            valid = np.isfinite(values)
            if not valid.all() and self.undefined_scale == "raise":
                raise ValueError("undefined case losses are not excluded by this contract")
            if not valid.any():
                raise ValueError("every origin needs supported cases")
            if self.groups is None:
                cells.extend(values[valid].tolist())
                means.append(float(np.mean(values[valid])))
                continue
            if len(self.groups) != len(values):
                raise ValueError("complete declared group membership required")
            zero = None
            if self.zero_reference:
                zero = np.asarray(
                    [np.nan if x is None else x for x in record.get("zero_losses", ())], dtype=float
                )
                if (
                    zero.shape != values.shape
                    or not np.array_equal(np.isfinite(zero), valid)
                    or (zero[valid] < 0).any()
                ):
                    raise ValueError("Zero reference must use identical complete eligible cases")
            origin_cells = []
            for group in dict.fromkeys(self.groups):
                mask = np.array([x == group for x in self.groups]) & valid
                if not mask.any():
                    raise ValueError("each declared group needs supported cases")
                value = float(np.median(values[mask]))
                if zero is not None:
                    reference = zero[mask]
                    positive = reference[reference > 0]
                    denominator = float(np.median(reference))
                    if positive.size and self.reference_quantile is not None:
                        denominator = max(
                            denominator,
                            float(np.quantile(positive, self.reference_quantile, method="linear")),
                        )
                    elif not positive.size:
                        denominator = max(denominator, self.reference_floor)
                    if denominator <= 0:
                        raise ValueError(
                            "Zero reference needs an explicit positive denominator rule"
                        )
                    value /= denominator
                origin_cells.append(value)
            cells.extend(origin_cells)
            means.append(float(np.mean(origin_cells)))
        if not means:
            raise ValueError("at least one completed origin is required")
        return float(np.median(cells)) if self.aggregation == "median" else float(np.mean(means))

    def to_dict(self):
        return {
            "metric": self.metric,
            "scale": self.scale_kind,
            "seasonal_lag": self.seasonal_lag,
            "floor": self.floor,
            "aggregation": self.aggregation,
            "undefined_scale": self.undefined_scale,
            "groups": self.groups,
            "zero_reference": self.zero_reference,
            "reference_quantile": self.reference_quantile,
            "reference_floor": self.reference_floor,
        }

    @classmethod
    def from_dict(cls, state):
        return cls(**state)
