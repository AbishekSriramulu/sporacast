"""Explicit UTC training, issuance, availability and receipt clocks."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import _utc_ticks, as_polars


def _utc(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tz is None:
        raise ValueError("validation clocks must be timezone-aware")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True)
class ValidationOrigin:
    train_end: pd.Timestamp
    issue_at: pd.Timestamp
    target_available_at: pd.Timestamp
    received_at: pd.Timestamp | None = None

    def __post_init__(self):
        for field in ("train_end", "issue_at", "target_available_at"):
            object.__setattr__(self, field, _utc(getattr(self, field)))
        received = self.target_available_at if self.received_at is None else _utc(self.received_at)
        object.__setattr__(self, "received_at", received)
        if self.train_end > self.issue_at or self.target_available_at <= self.issue_at:
            raise ValueError("training, issue and availability clocks must be chronological")
        if received < self.target_available_at:
            raise ValueError("outcome receipt cannot precede its declared availability")

    def mature_at(self, issue_at):
        now = _utc(issue_at)
        return self.target_available_at < now and self.received_at <= now

    def to_dict(self):
        return {
            key: getattr(self, key).isoformat()
            for key in ("train_end", "issue_at", "target_available_at", "received_at")
        }

    @classmethod
    def from_dict(cls, state):
        return cls(**state)


@dataclass(frozen=True)
class ValidationPlan:
    v1: tuple[ValidationOrigin, ...] = ()
    v2: tuple[ValidationOrigin, ...] = ()
    source_timing: str = "explicit"
    unscored_dates: tuple[pd.Timestamp, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "v1", tuple(self.v1))
        object.__setattr__(self, "v2", tuple(self.v2))
        tail = tuple(_utc(value) for value in self.unscored_dates)
        if any(first >= later for first, later in zip(tail, tail[1:])):
            raise ValueError("unscored raw timestamps must be strictly chronological")
        object.__setattr__(self, "unscored_dates", tail)
        rows = self.v1 + self.v2
        if any(not isinstance(row, ValidationOrigin) for row in rows):
            raise TypeError("validation stages require ValidationOrigin records")
        if self.v2 and not self.v1:
            raise ValueError("V2 requires preceding V1 origins")
        for first, later in zip(rows, rows[1:]):
            if first.issue_at >= later.issue_at or first.train_end >= later.train_end:
                raise ValueError(
                    "V1 then V2 must be strictly chronological without duplicate origins"
                )
        if self.v2 and not any(row.mature_at(self.v2[0].issue_at) for row in self.v1):
            raise ValueError("V2 requires at least one strictly mature received V1 outcome")

    @classmethod
    def from_frame(cls, frame, *, freq, horizon, source_timing, time_col="ds"):
        """Split complete windows without reading target values.

        Timestamp labels are observation instants: issue just before the first
        target, availability at the last. Period-end sources are issued at the
        first period label and become available one grid step after the last.
        Publication delays require explicit ValidationOrigin records instead.
        Only complete disjoint windows are scored. A partial tail is reported
        in unscored_dates; its observations remain available for final fitting.
        """
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if source_timing not in {"timestamp", "period_end"}:
            raise ValueError("source_timing must be timestamp or period_end")
        data = as_polars(frame)
        if time_col not in data.columns:
            raise ValueError("validation frame needs its declared timestamp column")
        dates = pd.DatetimeIndex(_utc_ticks(data[time_col]), tz="UTC").unique().sort_values()
        if dates.isna().any() or len(dates) < horizon:
            raise ValueError("validation needs complete observed target windows")
        offset = pd.tseries.frequencies.to_offset(freq)
        if offset.n <= 0 or not dates.equals(
            pd.date_range(dates[0], periods=len(dates), freq=offset)
        ):
            raise ValueError("validation timestamps must use a complete regular grid")
        starts = list(range(0, len(dates) - horizon + 1, horizon))
        tail = tuple(dates[len(starts) * horizon :])
        rows = []
        for start in starts:
            first, last = dates[start], dates[start + horizon - 1]
            issue = first - pd.Timedelta(1, "ns") if source_timing == "timestamp" else first
            available = last if source_timing == "timestamp" else last + offset
            rows.append(ValidationOrigin(first - offset, issue, available))
        split = max(1, len(rows) // 2)
        return cls(tuple(rows[:split]), tuple(rows[split:]), source_timing, tail)

    def to_dict(self):
        return {
            "v1": [row.to_dict() for row in self.v1],
            "v2": [row.to_dict() for row in self.v2],
            "source_timing": self.source_timing,
            "unscored_dates": [value.isoformat() for value in self.unscored_dates],
        }

    @classmethod
    def from_dict(cls, state):
        return cls(
            tuple(ValidationOrigin.from_dict(v) for v in state["v1"]),
            tuple(ValidationOrigin.from_dict(v) for v in state["v2"]),
            state.get("source_timing", "explicit"),
            tuple(state.get("unscored_dates", ())),
        )
