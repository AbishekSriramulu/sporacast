from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from .issued_features import features120
from .issued_quantiles import (
    numeric_hash,
    residual,
)


def _utc(value):
    if isinstance(value, str):
        import pandas as pd

        stamp = pd.Timestamp(value)
        value = stamp if stamp.nanosecond else stamp.to_pydatetime()
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("timezone-aware issue and feedback clocks required")
    return value.astimezone(timezone.utc)


def _frozen(value, dtype):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class IssuedOrigin:
    origin_id: str
    issue_at: datetime
    target_available_at: datetime
    profile_values: np.ndarray
    profile_known: np.ndarray
    quantiles: np.ndarray
    scale: np.ndarray
    point_action: np.ndarray
    design: np.ndarray


class CausalIssuedLawHistory:
    state_version = "causal_issued_law_history_v1"

    def __init__(self, series_ids, *, horizon):
        ids = tuple(series_ids)
        if (
            not ids
            or any((not isinstance(value, str) or not value for value in ids))
            or len(set(ids)) != len(ids)
            or isinstance(horizon, bool)
            or (not isinstance(horizon, int))
            or (horizon < 1)
        ):
            raise ValueError("unique series labels and positive integer horizon required")
        self.series_ids = ids
        self.horizon = horizon
        self._origins = {}
        self._outcomes = {}

    def issue(
        self,
        origin_id,
        *,
        issue_at,
        target_available_at,
        profile_values,
        profile_known,
        quantiles,
        scale,
        point_action=None,
    ):
        if not isinstance(origin_id, str) or not origin_id or origin_id in self._origins:
            raise ValueError("unique nonempty origin label required")
        issue_at, available = (_utc(issue_at), _utc(target_available_at))
        if available <= issue_at:
            raise ValueError("whole future target must become available after issuance")
        if self._origins and issue_at < next(reversed(self._origins.values())).issue_at:
            raise ValueError("register origins chronologically; equal-time issues are allowed")
        v, k, q, s = map(np.asarray, (profile_values, profile_known, quantiles, scale))
        if q.shape != (len(self.series_ids), self.horizon, 9):
            raise ValueError("complete fixed series/lead/nine-decile axes required")
        design = features120(v, k, q[..., 4], s, q)
        point = q[..., 4] if point_action is None else np.asarray(point_action)
        if (
            point.dtype != np.float64
            or point.shape != q.shape[:2]
            or (not np.isfinite(point).all())
            or (point < 0).any()
        ):
            raise ValueError("separate finite nonnegative float64 point action required")
        origin = IssuedOrigin(
            origin_id,
            issue_at,
            available,
            _frozen(v, np.float64),
            _frozen(k, bool),
            _frozen(q, np.float64),
            _frozen(s, np.float64),
            _frozen(point, np.float64),
            _frozen(design, np.float64),
        )
        self._origins[origin_id] = origin
        return origin

    def observe(self, origin_id, actual, *, received_at):
        if origin_id not in self._origins:
            raise ValueError("feedback requires the original issued law")
        if origin_id in self._outcomes:
            raise ValueError("a whole outcome path can be recorded only once")
        origin = self._origins[origin_id]
        received_at = _utc(received_at)
        if received_at < origin.target_available_at:
            raise ValueError("whole path received before declared availability")
        y = np.asarray(actual)
        if (
            y.dtype != np.float64
            or y.shape != (len(self.series_ids), self.horizon)
            or (not np.isfinite(y).all())
            or (y < 0).any()
            or (y != np.floor(y)).any()
        ):
            raise ValueError("complete finite nonnegative float64 count outcomes required")
        self._outcomes[origin_id] = (_frozen(y, np.float64), received_at)

    def training_arrays(self, *, issue_at):
        issue_at = _utc(issue_at)
        admitted = [
            origin
            for origin in self._origins.values()
            if origin.origin_id in self._outcomes
            and origin.target_available_at < issue_at
            and (self._outcomes[origin.origin_id][1] <= issue_at)
        ]
        if admitted:
            x = np.concatenate([origin.design for origin in admitted])
            e = np.concatenate(
                [
                    residual(
                        self._outcomes[origin.origin_id][0],
                        origin.quantiles,
                        origin.scale,
                    )
                    for origin in admitted
                ]
            )
            s = np.concatenate([np.repeat(origin.scale, self.horizon) for origin in admitted])
        else:
            x, e, s = (np.empty((0, 120)), np.empty((0, 9)), np.empty(0))
        receipt = dict(
            issue_at=issue_at.isoformat(),
            training_origin_ids=[origin.origin_id for origin in admitted],
            training_origins=len(admitted),
            training_rows=len(e),
            horizon=self.horizon,
            features_sha256=numeric_hash(x),
            residuals_sha256=numeric_hash(e),
            scales_sha256=numeric_hash(s),
            latest_target_available_at=(
                max((origin.target_available_at for origin in admitted)).isoformat()
                if admitted
                else None
            ),
            history="original actually issued laws and original profile/scale",
        )
        return (x, e, s, receipt)

    def to_state(self):
        origins = []
        for origin in self._origins.values():
            outcome = self._outcomes.get(origin.origin_id)
            origins.append(
                dict(
                    origin_id=origin.origin_id,
                    issue_at=origin.issue_at.isoformat(),
                    target_available_at=origin.target_available_at.isoformat(),
                    profile_values=np.where(
                        origin.profile_known, origin.profile_values, 0.0
                    ).tolist(),
                    profile_known=origin.profile_known.tolist(),
                    quantiles=origin.quantiles.tolist(),
                    scale=origin.scale.tolist(),
                    point_action=origin.point_action.tolist(),
                    actual=outcome[0].tolist() if outcome else None,
                    received_at=outcome[1].isoformat() if outcome else None,
                )
            )
        return dict(
            state_version=self.state_version,
            series_ids=list(self.series_ids),
            horizon=self.horizon,
            origins=origins,
        )

    @classmethod
    def from_state(cls, state):
        if not isinstance(state, dict) or state.get("state_version") != cls.state_version:
            raise ValueError("compatible causal history state required")
        history = cls(state["series_ids"], horizon=state["horizon"])
        for row in state["origins"]:
            k = np.asarray(row["profile_known"], dtype=bool)
            v = np.asarray(row["profile_values"], dtype=np.float64)
            if v.shape != k.shape or not np.isfinite(v).all():
                raise ValueError("JSON profile stores finite placeholders and known bits")
            history.issue(
                row["origin_id"],
                issue_at=row["issue_at"],
                target_available_at=row["target_available_at"],
                profile_values=np.where(k, v, np.nan),
                profile_known=k,
                quantiles=np.asarray(row["quantiles"], dtype=np.float64),
                scale=np.asarray(row["scale"], dtype=np.float64),
                point_action=np.asarray(row["point_action"], dtype=np.float64),
            )
            if (row["actual"] is None) != (row["received_at"] is None):
                raise ValueError("outcome and receipt clock must be stored together")
            if row["actual"] is not None:
                history.observe(
                    row["origin_id"],
                    np.asarray(row["actual"], dtype=np.float64),
                    received_at=row["received_at"],
                )
        return history
