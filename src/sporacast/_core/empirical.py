from __future__ import annotations

import numpy as np

QUANTILES = np.arange(1, 10, dtype=np.float64) / 10


def checked_history(history) -> np.ndarray:
    x = np.asarray(history, dtype=np.float64)
    if x.ndim != 2 or not x.size or np.isinf(x).any():
        raise ValueError("nonempty finite-or-leading-missing history required")
    observed = np.isfinite(x)
    if (x[observed] < 0).any() or not observed[:, -1].all():
        raise ValueError("invalid counts or absent latest observation")
    if (np.diff(observed.astype(np.int8), axis=1) < 0).any():
        raise ValueError("interior missing observations require separate qualification")
    return x


def empirical_forecast(history, horizon: int, window: int):
    if (
        isinstance(horizon, (bool, np.bool_))
        or isinstance(window, (bool, np.bool_))
        or (not isinstance(horizon, (int, np.integer)))
        or (not isinstance(window, (int, np.integer)))
        or (horizon < 1)
        or (window < 1)
    ):
        raise ValueError("positive integer horizon and window required")
    x = checked_history(history)[:, -window:]
    q = np.nanquantile(x, QUANTILES, axis=1, method="inverted_cdf").T
    q = np.repeat(q[:, None, :], horizon, axis=1)
    return (q[:, :, 4].copy(), q)


def empirical_2h(history, horizon: int):
    return empirical_forecast(history, horizon, 2 * horizon)


def empirical_8h(history, horizon: int):
    return empirical_forecast(history, horizon, 8 * horizon)
