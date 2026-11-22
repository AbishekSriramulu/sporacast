from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, xlogy

from .upper_calibration import (
    CalibratedQuantileForecast,
    UpperCalibrationOrigin,
    _quantiles,
    _utc,
)

TAU = np.arange(1, 10, dtype=float) / 10
LOGIT_TAU = np.log(TAU / (1 - TAU))
PRIOR = np.array([0.0, 2.0, 0.0, 0.0])
RIDGE = 0.005
MIN_ORIGINS = 3


def count_projections(quantiles) -> dict[str, np.ndarray]:
    q = _quantiles(quantiles)
    nearest = np.floor(q + 0.5)
    return dict(
        Bag=q.copy(),
        Nearest=nearest,
        DownOnly=np.minimum(q, nearest),
        Floor=np.floor(q),
    )


def _design(q: np.ndarray, y: np.ndarray | None = None):
    k = np.floor(q)
    fraction = q - k
    eligible = (fraction > 1e-09) & (fraction < 1 - 1e-09)
    levels = np.broadcast_to(TAU, q.shape)
    offset = np.broadcast_to(LOGIT_TAU, q.shape)
    x = np.stack((np.ones_like(q), 0.5 - fraction, np.log1p(k), levels - 0.5), axis=-1)
    target = (
        None if y is None else np.broadcast_to(y[:, :, None] <= k, q.shape)[eligible].astype(float)
    )
    return (x[eligible], offset[eligible], target, eligible, k)


class FractionCDF:
    state_version = 1

    def __init__(self) -> None:
        self.beta_ = PRIOR.copy()
        self.shape_ = None
        self.receipt_ = None

    def fit(self, origins: tuple[UpperCalibrationOrigin, ...], *, issue_at: str) -> FractionCDF:
        now = _utc(issue_at)
        if any((not isinstance(r, UpperCalibrationOrigin) for r in origins)):
            raise TypeError("received issued-law origins required")
        if len({r.case_id for r in origins}) != len(origins):
            raise ValueError("duplicate origin must not increase support")
        if any(
            (not _utc(r.target_available_at) < now or _utc(r.received_at) > now for r in origins)
        ):
            raise ValueError("only strictly mature, already received outcomes allowed")
        origins = tuple(sorted(origins, key=lambda r: (_utc(r.issue_at), r.case_id)))
        shapes = {r.quantiles.shape for r in origins}
        if len(shapes) > 1:
            raise ValueError("one common series/lead order and shape required")
        self.shape_ = next(iter(shapes), None)
        self.beta_ = PRIOR.copy()
        self.receipt_ = dict(
            fitting_origin_keys=[r.case_id for r in origins],
            origins=len(origins),
            issue_at=issue_at,
            coefficients=PRIOR.tolist(),
            ridge=RIDGE,
            minimum_origins=MIN_ORIGINS,
            fallback=None,
            objective="equal_origin_Bernoulli_likelihood_with_source_ridge",
        )
        if len(origins) < MIN_ORIGINS:
            self.receipt_["fallback"] = "fewer_than_three_mature_origins"
            return self
        xs, offsets, targets, weights = ([], [], [], [])
        for row in origins:
            x, offset, target, _, _ = _design(row.quantiles, row.actual)
            if len(target) == 0:
                continue
            xs.append(x)
            offsets.append(offset)
            targets.append(target)
            weights.append(np.full(len(target), 1 / (len(origins) * len(target))))
        if not xs:
            self.receipt_["fallback"] = "no_fractional_quantiles"
            return self
        x, offset, target, weight = map(np.concatenate, (xs, offsets, targets, weights))
        x, prior = (x[:, :2], PRIOR[:2])

        def objective(beta):
            eta = np.clip(offset + x @ beta, -35, 35)
            p = expit(eta)
            loss = -np.sum(weight * (xlogy(target, p) + xlogy(1 - target, 1 - p)))
            delta = beta - prior
            value = loss + RIDGE * np.dot(delta, delta) / 2
            gradient = x.T @ (weight * (p - target)) + RIDGE * delta
            return (value, gradient)

        solved = minimize(
            objective,
            prior,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (0, None)],
            options={"maxiter": 80, "ftol": 1e-11},
        )
        if not solved.success or not np.isfinite(solved.x).all():
            self.receipt_.update(fallback="solver_failure", message=str(solved.message))
            return self
        self.beta_[:2] = solved.x
        self.receipt_.update(
            coefficients=self.beta_.tolist(),
            rows=len(target),
            logloss_penalized=float(solved.fun),
        )
        return self

    def predict(self, quantiles, *, point_action) -> CalibratedQuantileForecast:
        if self.receipt_ is None:
            raise RuntimeError("fit calibration before prediction")
        q = _quantiles(quantiles)
        p = np.asarray(point_action)
        if self.shape_ is not None and q.shape != self.shape_:
            raise ValueError("issuance changed fitting case shape")
        if (
            p.dtype != np.float64
            or p.shape != q.shape[:2]
            or (not np.isfinite(p).all())
            or (p < 0).any()
        ):
            raise ValueError("complete independent float64 point action required")
        out = np.floor(q + 0.5)
        if self.receipt_["fallback"] is None:
            x, _, _, eligible, k = _design(q)
            choose_floor = x @ self.beta_ > 0
            out[eligible] = k[eligible] + (~choose_floor).astype(float)
            out = np.sort(out, axis=-1)
        _quantiles(out)
        return CalibratedQuantileForecast(out, p, deepcopy(self.receipt_))

    def to_state(self) -> dict:
        if self.receipt_ is None:
            raise RuntimeError("fit calibration before serialization")
        return dict(
            state_version=self.state_version,
            beta=self.beta_.tolist(),
            shape=None if self.shape_ is None else list(self.shape_),
            receipt=deepcopy(self.receipt_),
        )

    @classmethod
    def from_state(cls, state: dict) -> FractionCDF:
        if not isinstance(state, dict) or state.get("state_version") != cls.state_version:
            raise ValueError("incompatible count calibration state")
        beta = np.asarray(state.get("beta"), dtype=float)
        shape, receipt = (state.get("shape"), state.get("receipt"))
        if (
            beta.shape != (4,)
            or not np.isfinite(beta).all()
            or beta[1] < 0
            or np.count_nonzero(beta[2:])
            or (not isinstance(receipt, dict))
            or (receipt.get("coefficients") != beta.tolist())
            or ("fallback" not in receipt)
            or (
                shape is not None
                and (
                    not isinstance(shape, list)
                    or len(shape) != 3
                    or shape[-1] != 9
                    or any((not isinstance(n, int) or n <= 0 for n in shape))
                )
            )
        ):
            raise ValueError("invalid count calibration state")
        result = cls()
        result.beta_ = beta.copy()
        result.shape_ = None if shape is None else tuple(shape)
        result.receipt_ = deepcopy(receipt)
        return result
