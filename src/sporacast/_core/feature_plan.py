from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from numbers import Integral


def _integer(value, name, *, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        qualifier = "positive" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return int(value)


def _integers(values, name):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must contain positive integers")
    try:
        result = tuple((_integer(value, name) for value in values))
    except TypeError as error:
        raise ValueError(f"{name} must contain positive integers") from error
    if not result:
        raise ValueError(f"{name} must contain positive integers")
    return result


@dataclass(frozen=True)
class PanelFeaturePlan:
    horizon: int
    period: int
    lags: tuple[int, ...]
    windows: tuple[int, ...]
    patch_limit: int
    seasonal_repeats: int
    seed: int = 0
    history_support: tuple[int, ...] = ()
    frequency: str | None = None
    lag_mode: str = "manual"
    schema_version: int = 1
    patch_capacity: int = 4096
    window_capacity: int = 8
    seasonal_capacity: int = 32

    def __post_init__(self):
        for name in (
            "horizon",
            "period",
            "patch_limit",
            "seasonal_repeats",
            "schema_version",
            "patch_capacity",
            "window_capacity",
            "seasonal_capacity",
        ):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        object.__setattr__(self, "seed", _integer(self.seed, "seed", minimum=0))
        object.__setattr__(self, "lags", _integers(self.lags, "lags"))
        object.__setattr__(self, "windows", _integers(self.windows, "windows"))
        support = tuple(self.history_support)
        if support:
            support = _integers(support, "history_support")
            if len(support) != 3 or tuple(sorted(support)) != support:
                raise ValueError("history_support must contain min/quartile/max support")
            if max(self.lags) > support[-1] or self.patch_limit > support[-1]:
                raise ValueError("lag or patch exceeds observed history support")
        object.__setattr__(self, "history_support", support)
        if tuple(sorted(set(self.windows))) != self.windows:
            raise ValueError("windows must be distinct increasing positive integers")
        if max(self.windows) > self.patch_limit:
            raise ValueError("window exceeds patch support")
        if self.patch_limit > self.patch_capacity:
            raise ValueError("patch_limit exceeds explicit resource capacity")
        if len(self.windows) > self.window_capacity:
            raise ValueError("windows exceed explicit resource capacity")
        if self.seasonal_repeats > self.seasonal_capacity:
            raise ValueError("seasonal repeats exceed explicit resource capacity")
        if self.schema_version != 1:
            raise ValueError("unsupported feature-plan schema version")
        if self.lag_mode not in ("auto", "manual"):
            raise ValueError("lag_mode must be auto or manual")
        if self.frequency is not None and (
            not isinstance(self.frequency, str) or not self.frequency.strip()
        ):
            raise ValueError("frequency must be a nonempty label or None")

    def to_dict(self):
        payload = asdict(self)
        for name in ("lags", "windows", "history_support"):
            payload[name] = list(payload[name])
        return payload

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, Mapping):
            raise ValueError("feature plan must be a serialized mapping")
        try:
            return cls(**dict(payload))
        except TypeError as error:
            raise ValueError("invalid feature-plan fields") from error
