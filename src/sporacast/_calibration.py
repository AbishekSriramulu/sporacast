"""Prequential adjacent-count calibration with explicit issuance clocks."""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit_count_calibrator(records, issue_at):
    from ._core.count_calibration import FractionCDF
    from ._core.upper_calibration import UpperCalibrationOrigin

    now = pd.Timestamp(issue_at)
    origins = []
    for row in records:
        if (
            pd.Timestamp(row["target_available_at"]) >= now
            or pd.Timestamp(row["received_at"]) > now
        ):
            continue
        quantiles = np.asarray(row["quantiles"], dtype=np.float64)
        actual = np.asarray(row["actual"], dtype=np.float64)
        origins.append(
            UpperCalibrationOrigin(
                row["origin_id"],
                row["issue_at"],
                row["target_available_at"],
                row["received_at"],
                quantiles.reshape(-1, 1, 9),
                np.ones(actual.size, dtype=np.float64),
                actual.reshape(-1, 1),
            )
        )
    return FractionCDF().fit(tuple(origins), issue_at=now.isoformat())


def auxiliary_quantiles(calibrator, quantiles):
    if calibrator is None or calibrator.receipt_["fallback"] is not None:
        return quantiles
    shape = quantiles.shape
    action = quantiles[..., 4].reshape(-1, 1).copy()
    forecast = calibrator.predict(quantiles.reshape(-1, 1, 9), point_action=action)
    return np.asarray(forecast.quantiles, dtype=np.float64).reshape(shape)
