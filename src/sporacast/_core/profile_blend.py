from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

_TAUS = np.arange(1, 10, dtype=np.float64) / 10.0
_MEDIAN_INDEX = 4


@dataclass(frozen=True, slots=True)
class OriginBlendEvidence:
    origin_id: str
    law0: np.ndarray
    law1: np.ndarray
    actual: np.ndarray
    mase_scale: np.ndarray
    proper_scale: np.ndarray
    profile_mask: np.ndarray | None = None
    origin_mass: float = 1.0


@dataclass(frozen=True, slots=True)
class ProfileRecipeBlendResult:
    weight: float
    feasible_interval: tuple[float, float]
    mase_delta: float
    proper_delta: float
    regularized_mase_delta: float
    regularized_proper_delta: float
    kappa_mase: float
    kappa_proper: float
    mase_lipschitz_bound: float
    proper_lipschitz_bound: float
    input_origin_count: int
    origin_count: int
    supported_origin_count: int
    disagreement_origin_count: int
    point_disagreement_origin_count: int
    cohort_series_count: int
    cohort_cell_count: int
    supported_series_count: int
    supported_cell_count: int
    disagreement_cell_count: int
    point_disagreement_cell_count: int
    quantile_disagreement_count: int
    profile_mask_used: bool
    reason: str

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["feasible_interval"] = list(self.feasible_interval)
        return result


@dataclass(frozen=True, slots=True)
class _ValidatedOrigin:
    origin_id: str
    law0: np.ndarray
    law1: np.ndarray
    actual: np.ndarray
    mase_scale: np.ndarray
    proper_scale: np.ndarray
    mask: np.ndarray
    mask_used: bool
    mass: float


def _float_array(value: object, *, role: str) -> np.ndarray:
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "fiu":
            raise TypeError(f"{role} must contain real numbers")
        array = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{role} must contain finite real numbers") from error
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{role} must contain finite real numbers")
    return array


def _validated_laws(law0: object, law1: object) -> tuple[np.ndarray, np.ndarray]:
    first = _float_array(law0, role="law0")
    second = _float_array(law1, role="law1")
    if (
        first.ndim != 3
        or first.shape[-1] != 9
        or min(first.shape[:2]) < 1
        or (second.shape != first.shape)
    ):
        raise ValueError("law0 and law1 must have the same nonempty (N,H,9) shape")
    if np.any(first[..., 1:] < first[..., :-1]) or np.any(second[..., 1:] < second[..., :-1]):
        raise ValueError("quantile laws must be noncrossing in decile order")
    return (first, second)


def _validate_origin(origin: OriginBlendEvidence) -> _ValidatedOrigin:
    if not isinstance(origin, OriginBlendEvidence):
        raise TypeError("origins must contain OriginBlendEvidence instances")
    if not isinstance(origin.origin_id, str) or not origin.origin_id:
        raise ValueError("origin_id must be a nonempty string")
    law0, law1 = _validated_laws(origin.law0, origin.law1)
    actual = _float_array(origin.actual, role="actual")
    size, horizon, _ = law0.shape
    if actual.shape != (size, horizon):
        raise ValueError("actual must retain the full (N,H) cohort shape")
    scales = []
    for name in ("mase_scale", "proper_scale"):
        scale = _float_array(getattr(origin, name), role=name)
        if scale.shape != (size,) or np.any(scale <= 0.0):
            raise ValueError(f"{name} must have shape (N,) and be strictly positive")
        scales.append(scale)
    mask = np.ones(size, dtype=bool)
    if origin.profile_mask is not None:
        mask = np.asarray(origin.profile_mask)
        if mask.shape != (size,) or mask.dtype.kind != "b":
            raise ValueError("profile_mask must be boolean with full cohort shape (N,)")
    if isinstance(origin.origin_mass, (bool, np.bool_)):
        raise ValueError("origin_mass must be finite and strictly positive")
    try:
        mass = float(origin.origin_mass)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("origin_mass must be finite and strictly positive") from error
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("origin_mass must be finite and strictly positive")
    return _ValidatedOrigin(
        origin.origin_id,
        law0,
        law1,
        actual,
        *scales,
        mask,
        origin.profile_mask is not None,
        mass,
    )


def _same_origin(first: _ValidatedOrigin, second: _ValidatedOrigin) -> bool:
    return (
        first.mass == second.mass
        and first.mask_used == second.mask_used
        and all(
            (
                np.array_equal(getattr(first, name), getattr(second, name))
                for name in (
                    "law0",
                    "law1",
                    "actual",
                    "mase_scale",
                    "proper_scale",
                    "mask",
                )
            )
        )
    )


def _finite_sum(values: Sequence[float] | np.ndarray) -> float:
    try:
        result = math.fsum(values)
    except OverflowError as error:
        raise ArithmeticError("loss geometry is not representable") from error
    if not math.isfinite(result):
        raise ArithmeticError("loss geometry is not representable")
    return result


def _compensated_prefix(values: np.ndarray, initial: float = 0.0) -> np.ndarray:
    result = np.empty(len(values) + 1, dtype=np.float64)
    total = initial
    correction = 0.0
    result[0] = initial
    for index, entry in enumerate(values):
        value = float(entry)
        updated = total + value
        if abs(total) >= abs(value):
            correction += total - updated + value
        else:
            correction += value - updated + total
        total = updated
        result[index + 1] = total + correction
    if not np.all(np.isfinite(result)):
        raise ArithmeticError("loss geometry is not representable")
    return result


@dataclass(frozen=True, slots=True)
class _Curve:
    nodes: np.ndarray
    slopes: np.ndarray
    deltas: np.ndarray
    slope_roundoff: float

    def value(self, weight: float) -> float:
        if weight == 0.0:
            return 0.0
        index = min(
            int(np.searchsorted(self.nodes, weight, side="right")) - 1,
            len(self.slopes) - 1,
        )
        result = _finite_sum(
            (
                float(self.deltas[index]),
                float(self.slopes[index]) * (weight - float(self.nodes[index])),
            )
        )
        return 0.0 if result == 0.0 else result

    def minimum_interval(self, low: float, high: float) -> tuple[float, float]:
        first_nonnegative = int(np.searchsorted(self.slopes, -self.slope_roundoff, side="left"))
        first_positive = int(np.searchsorted(self.slopes, self.slope_roundoff, side="right"))
        left = float(self.nodes[first_nonnegative])
        right = float(self.nodes[first_positive])
        return (min(high, max(low, left)), min(high, max(low, right)))

    def feasible_upper(self) -> float:
        positive = np.flatnonzero(self.deltas > 0.0)
        if not len(positive):
            return 1.0
        right_index = int(positive[0])
        left_index = right_index - 1
        left = float(self.nodes[left_index])
        slope = float(self.slopes[left_index])
        value = float(self.deltas[left_index])
        if value == 0.0:
            return left
        root = left - value / slope
        root = min(float(self.nodes[right_index]), max(left, root))
        if self.value(root) > 0.0:
            root = math.nextafter(root, left)
        return root


class _CurveBuilder:
    def __init__(self) -> None:
        self.initial_slopes: list[float] = []
        self.knots: list[np.ndarray] = []
        self.jumps: list[np.ndarray] = []

    def add(
        self,
        first: np.ndarray,
        difference: np.ndarray,
        actual: np.ndarray,
        coefficients: np.ndarray,
        linear: np.ndarray | float = 0.0,
    ) -> None:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            residual = first - actual
            sign = np.where(residual == 0.0, np.sign(difference), np.sign(residual))
            slopes = coefficients * difference * (sign + linear)
            jumps = 2.0 * coefficients * np.abs(difference)
        if not all((np.all(np.isfinite(array)) for array in (residual, slopes, jumps))):
            raise ArithmeticError("loss geometry is not representable")
        self.initial_slopes.append(_finite_sum(slopes.reshape(-1)))
        crossing = (residual < 0.0) & (difference > -residual) | (residual > 0.0) & (
            difference < -residual
        )
        crossing &= jumps > 0.0
        knots = -residual[crossing] / difference[crossing]
        selected = (knots > 0.0) & (knots < 1.0)
        self.knots.append(knots[selected])
        self.jumps.append(jumps[crossing][selected])

    def finish(self, penalty: float, lipschitz_bound: float) -> _Curve:
        knots = np.concatenate(self.knots) if self.knots else np.empty(0)
        jumps = np.concatenate(self.jumps) if self.jumps else np.empty(0)
        if len(knots):
            order = np.lexsort((jumps, knots))
            knots, jumps = (knots[order], jumps[order])
            starts = np.r_[0, np.flatnonzero(knots[1:] != knots[:-1]) + 1]
            stops = np.r_[starts[1:], len(knots)]
            grouped = np.fromiter(
                (_finite_sum(jumps[left:right]) for left, right in zip(starts, stops, strict=True)),
                dtype=np.float64,
                count=len(starts),
            )
            knots, jumps = (knots[starts], grouped)
        nodes = np.r_[0.0, knots, 1.0]
        slopes = _compensated_prefix(jumps, _finite_sum((*self.initial_slopes, penalty)))
        tolerance = 64.0 * np.finfo(np.float64).eps * lipschitz_bound
        deltas = _compensated_prefix(slopes * np.diff(nodes))
        return _Curve(nodes, slopes, deltas, tolerance)


def blend_recipe_laws(
    law0: np.ndarray, law1: np.ndarray, weight: float
) -> tuple[np.ndarray, np.ndarray]:
    first, second = _validated_laws(law0, law1)
    if isinstance(weight, (bool, np.bool_)):
        raise ValueError("weight must be a finite number in [0,1]")
    try:
        resolved = float(weight)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("weight must be a finite number in [0,1]") from error
    if not math.isfinite(resolved) or not 0.0 <= resolved <= 1.0:
        raise ValueError("weight must be a finite number in [0,1]")
    if resolved == 0.0:
        pooled = first.copy()
    elif resolved == 1.0:
        pooled = second.copy()
    else:
        pooled = (1.0 - resolved) * first + resolved * second
    if not np.all(np.isfinite(pooled)):
        raise ArithmeticError("pooled law is not representable")
    return (pooled, pooled[..., _MEDIAN_INDEX].copy())


def fit_profile_recipe_blend(
    origins: Sequence[OriginBlendEvidence],
) -> ProfileRecipeBlendResult:
    unique: dict[str, _ValidatedOrigin] = {}
    input_count = 0
    for supplied in origins:
        input_count += 1
        origin = _validate_origin(supplied)
        if origin.origin_id in unique:
            if not _same_origin(unique[origin.origin_id], origin):
                raise ValueError(f"conflicting duplicate origin_id: {origin.origin_id!r}")
        else:
            unique[origin.origin_id] = origin
    evidence = list(unique.values())
    largest_mass = max((origin.mass for origin in evidence), default=1.0)
    normalized_mass_sum = _finite_sum([origin.mass / largest_mass for origin in evidence])
    point_builder, proper_builder = (_CurveBuilder(), _CurveBuilder())
    point_bounds: list[float] = []
    proper_bounds: list[float] = []
    counts = dict.fromkeys(
        (
            "supported_origin_count",
            "disagreement_origin_count",
            "point_disagreement_origin_count",
            "cohort_series_count",
            "cohort_cell_count",
            "supported_series_count",
            "supported_cell_count",
            "disagreement_cell_count",
            "point_disagreement_cell_count",
            "quantile_disagreement_count",
        ),
        0,
    )
    for origin in evidence:
        size, horizon = origin.actual.shape
        support = int(np.count_nonzero(origin.mask))
        counts["cohort_series_count"] += size
        counts["cohort_cell_count"] += size * horizon
        counts["supported_series_count"] += support
        counts["supported_cell_count"] += support * horizon
        counts["supported_origin_count"] += int(support > 0)
        alpha = origin.mass / largest_mass / normalized_mass_sum
        if alpha == 0.0:
            raise ArithmeticError("normalized origin mass is not representable")
        if not support:
            point_bounds.append(0.0)
            proper_bounds.append(0.0)
            continue
        first = origin.law0[origin.mask]
        actual = origin.actual[origin.mask]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            difference = origin.law1[origin.mask] - first
            point_coefficient = alpha / size / horizon / origin.mase_scale[origin.mask, None]
            proper_coefficient = (
                alpha / size / horizon / 9 / origin.proper_scale[origin.mask, None, None]
            )
        if not all(
            (
                np.all(np.isfinite(array))
                for array in (difference, point_coefficient, proper_coefficient)
            )
        ):
            raise ArithmeticError("loss geometry is not representable")
        changed = difference != 0.0
        point_changed = changed[..., _MEDIAN_INDEX]
        counts["disagreement_origin_count"] += int(np.any(changed))
        counts["point_disagreement_origin_count"] += int(np.any(point_changed))
        counts["disagreement_cell_count"] += int(np.count_nonzero(np.any(changed, axis=-1)))
        counts["point_disagreement_cell_count"] += int(np.count_nonzero(point_changed))
        counts["quantile_disagreement_count"] += int(np.count_nonzero(changed))
        with np.errstate(over="ignore", invalid="ignore"):
            point_disagreement = point_coefficient * np.abs(difference[..., _MEDIAN_INDEX])
            proper_disagreement = (
                proper_coefficient * (2.0 * np.maximum(_TAUS, 1.0 - _TAUS)) * np.abs(difference)
            )
        point_bounds.append(_finite_sum(point_disagreement.reshape(-1)))
        proper_bounds.append(_finite_sum(proper_disagreement.reshape(-1)))
        point_builder.add(
            first[..., _MEDIAN_INDEX],
            difference[..., _MEDIAN_INDEX],
            actual,
            point_coefficient,
        )
        proper_builder.add(
            first, difference, actual[..., None], proper_coefficient, 1.0 - 2.0 * _TAUS
        )
    kappa_point = math.hypot(*point_bounds)
    kappa_proper = math.hypot(*proper_bounds)
    point_bound = _finite_sum(point_bounds)
    proper_bound = _finite_sum(proper_bounds)
    point_curve = point_builder.finish(kappa_point, point_bound)
    proper_curve = proper_builder.finish(kappa_proper, proper_bound)
    upper = proper_curve.feasible_upper()
    if counts["supported_origin_count"] < 2:
        weight, reason = (0.0, "insufficient_supported_origins")
    elif counts["disagreement_origin_count"] == 0:
        weight, reason = (0.0, "identical_laws")
    else:
        point_minimum = point_curve.minimum_interval(0.0, upper)
        weight = proper_curve.minimum_interval(*point_minimum)[0]
        reason = "identity_optimal" if weight == 0.0 else "fitted"
    point_risk, proper_risk = (point_curve.value(weight), proper_curve.value(weight))
    if proper_risk > 0.0 or point_risk > 0.0:
        weight, reason = (0.0, "numerical_constraint_fallback")
        point_risk = proper_risk = 0.0
    point_delta = _finite_sum((point_risk, -kappa_point * weight))
    proper_delta = _finite_sum((proper_risk, -kappa_proper * weight))
    return ProfileRecipeBlendResult(
        weight=float(weight),
        feasible_interval=(0.0, float(upper)),
        mase_delta=0.0 if point_delta == 0.0 else point_delta,
        proper_delta=0.0 if proper_delta == 0.0 else proper_delta,
        regularized_mase_delta=point_risk,
        regularized_proper_delta=proper_risk,
        kappa_mase=kappa_point,
        kappa_proper=kappa_proper,
        mase_lipschitz_bound=point_bound,
        proper_lipschitz_bound=proper_bound,
        input_origin_count=input_count,
        origin_count=len(evidence),
        **counts,
        profile_mask_used=any((origin.mask_used for origin in evidence)),
        reason=reason,
    )
