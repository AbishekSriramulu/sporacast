import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from .lower_tail import IDENTITY_WEIGHTS, LowerTailBank, _check_bank

TAUS = np.arange(1, 10, dtype=np.float64) / 10.0


def _utc(value):
    if isinstance(value, str):
        stamp = pd.Timestamp(value)
        value = stamp if stamp.nanosecond else stamp.to_pydatetime()
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("an aware UTC issue/availability/receipt clock is required")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class HedgeState:
    cumulative_losses: tuple[float, ...]
    cumulative_mixability_gap: float = 0.0
    round_count: int = 0
    last_origin_index: int | None = None

    def __post_init__(self):
        if (
            not self.cumulative_losses
            or not all((math.isfinite(v) for v in self.cumulative_losses))
            or (not math.isfinite(self.cumulative_mixability_gap))
            or (self.cumulative_mixability_gap < 0)
            or (len(self.cumulative_losses) == 1 and self.cumulative_mixability_gap != 0)
            or (self.round_count < 0)
            or ((self.round_count == 0) != (self.last_origin_index is None))
        ):
            raise ValueError("valid complete common-coverage Hedge state required")

    @property
    def learning_rate(self):
        if self.cumulative_mixability_gap == 0.0:
            return math.inf
        return math.log(len(self.cumulative_losses)) / self.cumulative_mixability_gap

    def weights(self):
        eta = self.learning_rate
        minimum = min(self.cumulative_losses)
        if math.isinf(eta):
            leaders = tuple((loss == minimum for loss in self.cumulative_losses))
            return tuple((1.0 / sum(leaders) if lead else 0.0 for lead in leaders))
        shifted = tuple((math.exp(-eta * (v - minimum)) for v in self.cumulative_losses))
        denominator = math.fsum(shifted)
        if not math.isfinite(denominator) or denominator <= 0:
            raise ArithmeticError("Hedge normalization is not finite and positive")
        return tuple((v / denominator for v in shifted))

    @staticmethod
    def _potential(eta, cumulative_losses):
        minimum = min(cumulative_losses)
        if math.isinf(eta):
            return minimum
        exponentials = tuple((math.exp(-eta * (v - minimum)) for v in cumulative_losses))
        mean = math.fsum(exponentials) / len(cumulative_losses)
        if not math.isfinite(mean) or mean <= 0:
            raise ArithmeticError("mix potential is not finite and positive")
        return minimum - math.log(mean) / eta

    def update(self, losses, *, origin_index, maturity_index, evidence_cutoff_index):
        losses = tuple((float(v) for v in losses))
        if (
            len(losses) != len(self.cumulative_losses)
            or not all((math.isfinite(v) for v in losses))
            or maturity_index < origin_index
            or (maturity_index > evidence_cutoff_index)
            or (self.last_origin_index is not None and origin_index <= self.last_origin_index)
        ):
            raise ValueError("one complete, strictly mature, unreplayed loss vector required")
        played = self.weights()
        hedge = math.fsum((w * v for w, v in zip(played, losses, strict=True)))
        cumulative = tuple(
            (math.fsum((old, new)) for old, new in zip(self.cumulative_losses, losses, strict=True))
        )
        mix = self._potential(self.learning_rate, cumulative) - self._potential(
            self.learning_rate, self.cumulative_losses
        )
        increment = max(0.0, hedge - mix)
        gap = math.fsum((self.cumulative_mixability_gap, increment))
        if not all((math.isfinite(v) for v in (hedge, mix, increment, gap, *cumulative))):
            raise ArithmeticError("Hedge update is not numerically representable")
        return HedgeState(cumulative, gap, self.round_count + 1, origin_index)


@dataclass(frozen=True)
class LowerTailEvidence:
    origin_id: str
    frequency: str
    issued_at: datetime
    target_available_at: datetime
    received_at: datetime
    bank: LowerTailBank
    actual: np.ndarray


@dataclass(frozen=True)
class LowerTailWeights:
    weights: tuple[float, float, float, float]
    clone_classes: tuple[tuple[int, ...], ...]
    training_origin_ids: tuple[str, ...]
    decision_at: datetime
    per_origin_raw_losses: tuple[tuple[float, ...], ...]
    action_space_bounds: tuple[float, ...]
    reason: str
    hedge_state: HedgeState | None

    def __post_init__(self):
        if (
            len(self.weights) != 4
            or not all((math.isfinite(v) and v >= 0 for v in self.weights))
            or abs(math.fsum(self.weights) - 1) > 8 * np.finfo(float).eps
            or (sorted((i for group in self.clone_classes for i in group)) != list(range(4)))
            or (len(set(self.training_origin_ids)) != len(self.training_origin_ids))
            or (len(self.per_origin_raw_losses) != len(self.training_origin_ids))
            or (len(self.action_space_bounds) != len(self.training_origin_ids))
            or any(
                (
                    len(row) != 4 or not all((math.isfinite(v) and v >= 0 for v in row))
                    for row in self.per_origin_raw_losses
                )
            )
        ):
            raise ValueError("complete lower-tail weights and original origin evidence required")
        _utc(self.decision_at)


def proper_loss_vector(bank, actual):
    _check_bank(bank)
    raw = np.asarray(actual)
    if raw.dtype.kind not in "fiu" or np.any(raw > 2**53):
        raise ValueError("real numeric exact count outcomes required")
    y = np.asarray(raw, dtype=np.float64)
    if (
        y.shape != bank.quantiles.shape[1:3]
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 2**53).any()
        or (y != np.floor(y)).any()
    ):
        raise ValueError("complete finite nonnegative exact count outcomes required")
    values = []
    for q in bank.quantiles:
        error = y[..., None] - q
        per_uid = (
            2 * np.maximum(TAUS * error, (TAUS - 1) * error).mean(axis=(1, 2)) / bank.proper_scale
        )
        values.append(math.fsum((float(v) for v in per_uid)) / len(per_uid))
    return tuple(values)


def _clone_classes(banks):
    classes = []
    for expert in range(4):
        for group in classes:
            if all(
                (
                    np.array_equal(
                        b.quantiles[expert].view(np.uint64),
                        b.quantiles[group[0]].view(np.uint64),
                    )
                    for b in banks
                )
            ):
                group.append(expert)
                break
        else:
            classes.append([expert])
    return tuple((tuple(g) for g in classes))


def _ordinal(moment):
    delta = moment - datetime(1970, 1, 1, tzinfo=timezone.utc)
    micros = (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
    return micros * 1000 + getattr(delta, "nanoseconds", 0)


def fit_weights(cases, *, frequency, decision_at, cohort_size, horizon, training_end=None):
    decision = _utc(decision_at)
    end = _utc(training_end) if training_end is not None else None
    for role, value in (("cohort_size", cohort_size), ("horizon", horizon)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{role} must be a positive integer")
    if end is not None and decision > end:
        raise ValueError("fitting follows declared training_end")
    if not isinstance(frequency, str) or not frequency or cohort_size < 1 or (horizon < 1):
        raise ValueError("frequency and positive cohort/horizon are required")
    seen = set()
    clocks = set()
    selected = []
    for case in cases:
        if not isinstance(case, LowerTailEvidence) or not case.origin_id or case.origin_id in seen:
            raise ValueError("complete distinct issued origin evidence required")
        seen.add(case.origin_id)
        issue, available, received = map(
            _utc, (case.issued_at, case.target_available_at, case.received_at)
        )
        if not issue < available <= received:
            raise ValueError("whole-path availability/receipt precedes issue")
        if end is not None and available >= end:
            raise ValueError("target availability must precede training_end")
        key = (case.frequency, issue)
        if key in clocks:
            raise ValueError("duplicate origin clock cannot add mass")
        clocks.add(key)
        if case.frequency == frequency and available < decision and (received <= decision):
            _check_bank(case.bank)
            if case.bank.quantiles.shape[1:3] != (cohort_size, horizon):
                raise ValueError("whole fixed cohort/horizon membership required")
            selected.append(case)
    selected.sort(key=lambda case: (_utc(case.issued_at), case.origin_id))
    banks = [c.bank for c in selected]
    classes = _clone_classes(banks) if banks else tuple(((i,) for i in range(4)))
    losses = tuple((proper_loss_vector(c.bank, c.actual) for c in selected))
    bounds = []
    for bank, loss in zip(banks, losses, strict=True):
        cells = bank.quantiles[0, ..., 4].mean(axis=1) / bank.proper_scale
        bound = 2.0 * 4.0 / 9.0 * (math.fsum((float(v) for v in cells)) / len(cells))
        bound = math.nextafter(bound, math.inf) if bound else 0.0
        if not math.isfinite(bound):
            raise ArithmeticError("lower action bound is not finite")
        tolerance = 64 * np.finfo(float).eps * max(1.0, bound, *loss)
        if max((abs(v - loss[0]) for v in loss)) > bound + tolerance:
            raise ArithmeticError("proper-loss difference exceeds lower action bound")
        bounds.append(bound)
    weights = IDENTITY_WEIGHTS
    hedge = None
    reason = "no_strictly_matured_evidence" if not selected else "no_discriminating_matured_loss"
    if any((max(row) > min(row) for row in losses)):
        hedge = HedgeState(tuple((0.0 for _ in classes)))
        for case, loss in zip(selected, losses, strict=True):
            hedge = hedge.update(
                [loss[g[0]] - loss[0] for g in classes],
                origin_index=_ordinal(_utc(case.issued_at)),
                maturity_index=_ordinal(_utc(case.target_available_at)),
                evidence_cutoff_index=_ordinal(decision) - 1,
            )
        allocated = [0.0] * 4
        for weight, group in zip(hedge.weights(), classes, strict=True):
            for expert in group:
                allocated[expert] = weight / len(group)
        weights = tuple(allocated)
        reason = "strictly_matured_raw_proper_adahedge"
    return LowerTailWeights(
        weights,
        classes,
        tuple((c.origin_id for c in selected)),
        decision,
        losses,
        tuple(bounds),
        reason,
        hedge,
    )
