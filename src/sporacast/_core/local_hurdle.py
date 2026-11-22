from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .empirical import checked_history, empirical_8h
from .hurdle import POS_QS, HurdleForecast, hurdle_quantiles


def local_law(history, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, (int, np.integer))
        or horizon < 1
    ):
        raise ValueError("positive integer horizon required")
    x = checked_history(history)
    recent = x[:, -2 * horizon :]
    observed = np.isfinite(recent)
    count = observed.sum(axis=1)
    probability = ((recent > 0).sum(axis=1) + 0.5) / (count + 1.0)
    positive = np.ones((x.shape[0], len(POS_QS)))
    for i, row in enumerate(x[:, -8 * horizon :]):
        vals = row[np.isfinite(row) & (row > 0)]
        if len(vals):
            positive[i] = np.quantile(vals, POS_QS, method="inverted_cdf")
    return (
        np.repeat(probability[:, None], horizon, axis=1),
        np.repeat(positive[:, None, :], horizon, axis=1),
    )


@dataclass(frozen=True)
class LocalHurdleSubstitutions:
    point: np.ndarray
    local_occurrence_hurdle: np.ndarray
    local_size_hurdle: np.ndarray
    local_probability: np.ndarray | None
    local_positive_quantiles: np.ndarray | None
    fallback: bool

    def __post_init__(self) -> None:
        for name in (
            "point",
            "local_occurrence_hurdle",
            "local_size_hurdle",
            "local_probability",
            "local_positive_quantiles",
        ):
            value = getattr(self, name)
            if value is not None:
                copied = np.array(value, dtype=np.float64, copy=True)
                copied.setflags(write=False)
                object.__setattr__(self, name, copied)


def local_substitutions(
    history, hurdle_forecast: HurdleForecast, *, point_action
) -> LocalHurdleSubstitutions:
    if not isinstance(hurdle_forecast, HurdleForecast):
        raise TypeError("a complete Hurdle forecast is required")
    q = hurdle_forecast.quantiles
    h = q.shape[1]
    x = checked_history(history)
    if len(x) != len(q):
        raise ValueError("history and issued hurdle cohort axes differ")
    point = np.asarray(point_action)
    if (
        point.dtype != np.float64
        or point.shape != q.shape[:2]
        or (not np.isfinite(point).all())
        or (point < 0).any()
    ):
        raise ValueError("complete independent float64 point action required")
    if hurdle_forecast.probability is None:
        e8 = empirical_8h(x, h)[1]
        if not np.array_equal(q.view(np.uint64), e8.view(np.uint64)):
            raise ValueError("component-free hurdle fallback must equal E8")
        return LocalHurdleSubstitutions(point, q, q, None, None, True)
    local_probability, local_positive = local_law(x, h)
    occurrence = hurdle_quantiles(local_probability, hurdle_forecast.positive_quantiles)
    size = hurdle_quantiles(hurdle_forecast.probability, local_positive)
    if (
        not np.isfinite(occurrence).all()
        or not np.isfinite(size).all()
        or (occurrence < 0).any()
        or (size < 0).any()
        or (np.diff(occurrence, axis=-1) < 0).any()
        or (np.diff(size, axis=-1) < 0).any()
    ):
        raise ArithmeticError("invalid ordered local hurdle substitution")
    return LocalHurdleSubstitutions(
        point, occurrence, size, local_probability, local_positive, False
    )
