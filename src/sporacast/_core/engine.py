"""Causal count-law engine; identifiers are custody axes, never features.

The statistical bank uses LightGBM 4.6.0 locally. Residual laws require an
explicit 4.7.0 backend. Each issue refits raw-history producers; only actually
issued, strictly mature received outcomes can train probability corrections.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from numbers import Integral

import numpy as np
import pandas as pd

from .bagged_quantiles import BagOrigin
from .count_calibration import count_projections
from .feature_plan import PanelFeaturePlan
from .features import _scales, checked
from .issued_history import CausalIssuedLawHistory, _utc
from .issued_quantiles import residual
from .parent_law import EXTERNAL_DONORS, ParentLawChain
from .point_actions import spatial_action
from .profile import build_profile_recipe_features
from .statistical_bank import StatisticalBank
from .upper_calibration import _quantiles


def q50(quantiles):
    """Exact submitted marginal median; leaves the probability law unchanged."""
    return _quantiles(np.asarray(quantiles)).copy()[..., 4]


def path_norm(quantiles):
    """H=1 exact q50; otherwise frozen 512-Sobol/30-Weiszfeld approximation."""
    q = _quantiles(np.asarray(quantiles))
    return q50(q) if q.shape[1] == 1 else spatial_action(q)


def _count_array(value, shape=None):
    raw = np.asarray(value)
    if raw.dtype != np.float64:
        raise ValueError("float64 count arrays required")
    x = checked(raw)
    finite = x[np.isfinite(x)]
    if (finite > 2**53).any() or (finite != np.floor(finite)).any():
        raise ValueError("exact nonnegative counts at most 2**53 required")
    if shape is not None and x.shape != shape:
        raise ValueError("fixed series/lead axes required")
    return x


def _calendar(ticks, length, freq=None):
    raw = np.asarray(ticks)
    if raw.dtype.kind != "M" or raw.shape != (length,):
        raise ValueError("datetime64 T-vector required")
    t = raw.astype("datetime64[ns]")
    if np.isnat(t).any() or length < 2 or not (np.diff(t) > np.timedelta64(0, "ns")).all():
        raise ValueError("strict complete calendar required")
    if freq is not None:
        frequency = pd.tseries.frequencies.to_offset(freq)
        expected = pd.date_range(t[0], periods=length, freq=frequency).values
        if frequency.n <= 0 or not np.array_equal(t, expected):
            raise ValueError("declared frequency must match the observed calendar")
        return t, frequency
    frequency = pd.infer_freq(pd.DatetimeIndex(t)) if length >= 3 else None
    if frequency is None:
        gaps = np.diff(t)
        if not np.all(gaps == gaps[0]):
            raise ValueError("regular calendar grid required")
        frequency = pd.Timedelta(gaps[0])
    return t, frequency


def _stamp64(value):
    return pd.Timestamp(_utc(value)).tz_localize(None).as_unit("ns").to_datetime64()


class LawEngine:
    """One fixed panel, immutable feature schema and own-issued feedback bank."""

    state_version = "count_law_engine_v1"

    def __init__(
        self,
        horizon,
        period,
        lags,
        windows,
        *,
        num_threads=1,
        seed=0,
        calendar=False,
        backend=None,
        freq=None,
    ):
        for name, value in (
            ("horizon", horizon),
            ("period", period),
            ("num_threads", num_threads),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(name + " must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.horizon, self.period = int(horizon), int(period)
        if freq is not None and (not isinstance(freq, str) or not freq):
            raise ValueError("freq must be a nonempty calendar frequency string")
        self.freq = freq
        self.lags, self.windows = tuple(lags), tuple(windows)
        self.num_threads, self.seed, self.calendar = (
            int(num_threads),
            int(seed),
            bool(calendar),
        )
        # Validate schema independent of a particular prefix; support is bound at first issue.
        PanelFeaturePlan(
            self.horizon,
            self.period,
            self.lags,
            self.windows,
            max(self.windows),
            1,
            seed=self.seed,
        )
        if backend is not None and (
            getattr(backend, "lightgbm_version", None) != "4.7.0"
            or not callable(getattr(backend, "fit_issued_quantiles", None))
            or not callable(getattr(backend, "fit_bagged_quantiles", None))
        ):
            raise TypeError("explicit LightGBM 4.7.0 residual backend required")
        self.backend = backend
        self._plan = None
        self._series_ids = None
        self._eligibility = None
        self._parent = ParentLawChain()
        self._history = None
        self._records = []
        self._outcomes = {}
        self._frozen = False
        self._freeze_boundary = None
        self._last_result = None

    def _first_plan(self, x):
        counts = np.isfinite(x).sum(axis=1)
        support = (int(counts.min()), int(np.quantile(counts, 0.25)), int(counts.max()))
        if support[0] < 2:
            raise ValueError("at least two observed counts per series required")
        patch = min(support[1], PanelFeaturePlan.patch_capacity)
        if max(self.windows) > patch:
            raise ValueError("windows exceed lower-quartile observed support")
        lags = self.lags
        if self.calendar:
            additions = tuple(
                k
                for k in (self.period, 2 * self.period)
                if k not in lags and k <= patch and support[1] >= 2 * k + 2
            )
            lags = (*lags, *additions)
        return PanelFeaturePlan(
            self.horizon,
            self.period,
            lags,
            self.windows,
            patch,
            max(1, min(support[1] // self.period, PanelFeaturePlan.seasonal_capacity)),
            seed=self.seed,
            history_support=support,
        )

    def issue(
        self,
        history,
        ticks,
        series_ids,
        origin_id,
        issue_at,
        target_available_at,
        information_times=None,
    ):
        x = _count_array(history)
        ids = tuple(series_ids)
        if (
            not ids
            or len(ids) != len(x)
            or len(set(ids)) != len(ids)
            or any(not isinstance(v, str) or not v for v in ids)
        ):
            raise ValueError("unique fixed nonempty string series identifiers required")
        if self._series_ids is not None and ids != self._series_ids:
            raise ValueError("series order and membership are fixed")
        if (
            not isinstance(origin_id, str)
            or not origin_id
            or any(r["origin_id"] == origin_id for r in self._records)
        ):
            raise ValueError("new nonempty origin identifier required")
        issue, available = _utc(issue_at), _utc(target_available_at)
        t, frequency = _calendar(ticks, x.shape[1], self.freq)
        info = t.copy() if information_times is None else np.asarray(information_times)
        if info.dtype.kind != "M" or info.shape != t.shape:
            raise ValueError("information_times must be a datetime64 T-vector")
        info = info.astype("datetime64[ns]")
        if (
            np.isnat(info).any()
            or not (np.diff(info) > np.timedelta64(0, "ns")).all()
            or (info < t).any()
            or (info > _stamp64(issue)).any()
        ):
            raise ValueError("history must be observed by its declared information times and issue")
        targets = (
            pd.date_range(pd.Timestamp(t[-1]), periods=self.horizon + 1, freq=frequency)
            .values[1:]
            .astype("datetime64[ns]")
        )
        if available <= issue or _stamp64(available) < targets[-1]:
            raise ValueError("whole future target availability must follow issue and target dates")
        if self._records:
            old = self._records[-1]
            if issue <= _utc(old["issue_at"]):
                raise ValueError("issue clocks must be strictly chronological")
            overlap, current_positions, previous_positions = np.intersect1d(
                t, old["ticks"], assume_unique=True, return_indices=True
            )
            if (
                not len(overlap)
                or t[-1] < old["ticks"][-1]
                or not np.array_equal(
                    x[:, current_positions],
                    old["history"][:, previous_positions],
                    equal_nan=True,
                )
                or not np.array_equal(
                    info[current_positions],
                    old["information_times"][previous_positions],
                )
            ):
                raise ValueError(
                    "retained history requires immutable overlap and nondecreasing terminal time"
                )
        plan = self._plan or self._first_plan(x)
        bank = StatisticalBank(
            "panel", self.horizon, self.period, self.num_threads, feature_plan=plan
        ).fit(x, ticks=info)
        scale, d1 = _scales(x)
        carrier = np.repeat(np.nanmean(x, axis=1)[:, None], self.horizon, axis=1)
        produced = bank.predict(carrier)
        profile = build_profile_recipe_features(x, self.horizon, self.period)
        eligibility = (
            dict(produced.eligibility) if self._eligibility is None else dict(self._eligibility)
        )
        external = {name: produced.laws[name] for name in EXTERNAL_DONORS}
        previous = (
            self._parent._last_issue,
            deepcopy(self._parent._eligibility),
            deepcopy(self._parent._shape),
        )
        history_bank = self._history or CausalIssuedLawHistory(ids, horizon=self.horizon)
        try:
            parent = self._parent.issue(
                case_id=origin_id,
                frequency="panel",
                cutoff=pd.Timestamp(t[-1]).date(),
                issued_at=issue,
                target_available_at=available,
                history=x,
                external_laws=external,
                age_codes=profile.age_band_codes,
                eligibility=eligibility,
                point_action=carrier,
            )
            original = history_bank.issue(
                origin_id,
                issue_at=issue,
                target_available_at=available,
                profile_values=profile.values,
                profile_known=profile.known,
                quantiles=parent.quantiles,
                scale=scale,
                point_action=parent.quantiles[..., 4],
            )
            design, errors, scales, maturity = history_bank.training_arrays(issue_at=issue)
            laws = {
                "parent": np.array(parent.quantiles, copy=True),
                "hurdle": np.array(produced.laws["conditional_hurdle"], copy=True),
            }
            unavailable = {}
            bag_receipt = None
            if self.backend is None:
                unavailable = {
                    name: "requires an explicit isolated LightGBM 4.7.0 residual backend"
                    for name in ("native", "bag", "downonly", "floor")
                }
            else:
                native = laws["parent"].copy()
                if len(errors):
                    learner = self.backend.fit_issued_quantiles(
                        design, errors, scales, mode="scaled9"
                    )
                    native = np.array(
                        learner.predict(
                            original.design,
                            original.quantiles,
                            scale,
                            original.quantiles[..., 4],
                        ).quantiles,
                        copy=True,
                    )
                origins = []
                record_by_id = {r["origin_id"]: r for r in self._records}
                for key in maturity["training_origin_ids"]:
                    old = history_bank._origins[key]
                    actual = history_bank._outcomes[key][0]
                    origins.append(
                        BagOrigin(
                            key,
                            old.issue_at.isoformat(),
                            old.target_available_at.isoformat(),
                            record_by_id[key]["target_dates"],
                            old.design,
                            residual(actual, old.quantiles, old.scale),
                        )
                    )
                bag = self.backend.fit_bagged_quantiles(
                    tuple(origins),
                    issue_at=issue.isoformat(),
                    seed=self.seed,
                    horizon=self.horizon,
                )
                raw = bag.raw_quantiles(original.design, original.quantiles, scale, native)
                projected = count_projections(raw)
                laws.update(
                    native=native,
                    bag=projected["Bag"],
                    downonly=projected["DownOnly"],
                    floor=projected["Floor"],
                )
                bag_receipt = deepcopy(bag.receipt_)
            for law in laws.values():
                _quantiles(law)
        except Exception:
            self._parent._issues.pop(origin_id, None)
            self._parent._last_issue, self._parent._eligibility, self._parent._shape = previous
            history_bank._origins.pop(origin_id, None)
            raise
        record = dict(
            origin_id=origin_id,
            issue_at=issue.isoformat(),
            target_available_at=available.isoformat(),
            ticks=t.copy(),
            information_times=info.copy(),
            target_dates=targets.copy(),
            history=x.copy(),
            scale=scale.copy(),
            mase_scale=d1.copy(),
            carrier=carrier.copy(),
            external_laws={k: np.array(v, copy=True) for k, v in external.items()},
            age_codes=profile.age_band_codes.copy(),
        )
        result = dict(
            quantiles=laws,
            profile=dict(
                values=profile.values.copy(),
                known=profile.known.copy(),
                names=list(profile.feature_names),
                age_codes=profile.age_band_codes.copy(),
                feature_plan=plan.to_dict(),
            ),
            support=dict(
                mature_origin_ids=maturity["training_origin_ids"],
                issued_history=maturity,
                unavailable=unavailable,
                bag=bag_receipt,
                statistical=deepcopy(produced.receipts),
                parent_family=parent.selected_donor,
                frozen_donor_eligibility=dict(eligibility),
                warmup=(not len(errors)),
            ),
            series_ids=ids,
            target_dates=targets,
            origin_id=origin_id,
            issue_at=issue.isoformat(),
            target_available_at=available.isoformat(),
        )
        self._plan, self._series_ids, self._eligibility = plan, ids, eligibility
        self._history = history_bank
        self._records.append(record)
        self._last_result = deepcopy(result)
        return deepcopy(result)

    def observe(self, origin_id, actual, received_at):
        matches = [r for r in self._records if r["origin_id"] == origin_id]
        if not matches or origin_id in self._outcomes:
            raise ValueError("one own-issued, not-yet-observed origin required")
        row = matches[0]
        y = _count_array(actual, (len(self._series_ids), self.horizon))
        if not np.isfinite(y).all():
            raise ValueError("whole actual path must be observed")
        received = _utc(received_at)
        if received < _utc(row["target_available_at"]):
            raise ValueError("feedback cannot precede whole-path availability")
        if self._frozen and _utc(row["issue_at"]) > self._freeze_boundary:
            raise ValueError("deployment feedback is frozen")
        self._parent.feedback(
            origin_id,
            actual=y,
            mase_scale=row["mase_scale"],
            proper_scale=row["scale"],
            received_at=received,
        )
        self._history.observe(origin_id, y, received_at=received)
        self._outcomes[origin_id] = dict(actual=y.copy(), received_at=received.isoformat())

    def freeze(self):
        self._frozen = True
        self._freeze_boundary = (
            _utc(self._records[-1]["issue_at"])
            if self._records
            else datetime.min.replace(tzinfo=timezone.utc)
        )
        return self

    def state_dict(self):
        return deepcopy(
            dict(
                state_version=self.state_version,
                constructor=dict(
                    horizon=self.horizon,
                    period=self.period,
                    lags=self.lags,
                    windows=self.windows,
                    num_threads=self.num_threads,
                    seed=self.seed,
                    calendar=self.calendar,
                    freq=self.freq,
                ),
                feature_plan=None if self._plan is None else self._plan.to_dict(),
                series_ids=self._series_ids,
                eligibility=self._eligibility,
                records=self._records,
                outcomes=self._outcomes,
                issued_history=(None if self._history is None else self._history.to_state()),
                frozen=self._frozen,
                freeze_boundary=(
                    None if self._freeze_boundary is None else self._freeze_boundary.isoformat()
                ),
                last_result=self._last_result,
            )
        )

    @classmethod
    def from_state(cls, state, *, backend=None):
        if state.get("state_version") != cls.state_version:
            raise ValueError("incompatible law-engine state")
        obj = cls(**state["constructor"], backend=backend)
        obj._plan = (
            None
            if state["feature_plan"] is None
            else PanelFeaturePlan.from_dict(state["feature_plan"])
        )
        obj._series_ids = None if state["series_ids"] is None else tuple(state["series_ids"])
        obj._eligibility = deepcopy(state["eligibility"])
        obj._records = deepcopy(state["records"])
        obj._outcomes = deepcopy(state["outcomes"])
        attached = set()

        def attach(key):
            row = next(r for r in obj._records if r["origin_id"] == key)
            out = obj._outcomes[key]
            obj._parent.feedback(
                key,
                actual=out["actual"],
                mase_scale=row["mase_scale"],
                proper_scale=row["scale"],
                received_at=_utc(out["received_at"]),
            )
            attached.add(key)

        for row in obj._records:
            for key, out in obj._outcomes.items():
                if (
                    key not in attached
                    and key in obj._parent._issues
                    and _utc(out["received_at"]) <= _utc(row["issue_at"])
                ):
                    attach(key)
            obj._parent.issue(
                case_id=row["origin_id"],
                frequency="panel",
                cutoff=pd.Timestamp(row["ticks"][-1]).date(),
                issued_at=_utc(row["issue_at"]),
                target_available_at=_utc(row["target_available_at"]),
                history=row["history"],
                external_laws=row["external_laws"],
                age_codes=row["age_codes"],
                eligibility=obj._eligibility,
                point_action=row["carrier"],
            )
        for key in obj._outcomes:
            if key not in attached:
                attach(key)
        obj._history = (
            None
            if state["issued_history"] is None
            else CausalIssuedLawHistory.from_state(state["issued_history"])
        )
        obj._frozen = bool(state["frozen"])
        obj._freeze_boundary = (
            None if state["freeze_boundary"] is None else _utc(state["freeze_boundary"])
        )
        obj._last_result = deepcopy(state["last_result"])
        return obj
