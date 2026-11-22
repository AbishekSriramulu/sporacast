from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import numpy as np

from .profile import AGE_BANDS
from .profile_blend import (
    OriginBlendEvidence,
    ProfileRecipeBlendResult,
    _float_array,
    _validated_laws,
    blend_recipe_laws,
    fit_profile_recipe_blend,
)

_POLICIES = ("fallback", "global", "age")
_TAUS = np.arange(1, 10, dtype=np.float64) / 10.0
_ZERO_AGES = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class RecipeValidationCase:
    case_id: str
    frequency: str
    cutoff: date
    issued_at: datetime
    target_available_at: datetime
    law_e2: np.ndarray
    law_e8: np.ndarray
    law_h: np.ndarray
    actual: np.ndarray
    mase_scale: np.ndarray
    proper_scale: np.ndarray
    age_codes: np.ndarray


def _frequency(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("nonempty task partition required")
    return value


def _weight(value: object) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("weights must be finite real numbers in [0,1]")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("weights must be finite real numbers in [0,1]") from error
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError("weights must be finite real numbers in [0,1]")
    return result


@dataclass(frozen=True, slots=True)
class FrozenRecipeParameters:
    frequency: str
    policy: str
    empirical_window: int
    global_weight: float
    age_weights: tuple[float, float, float, float, float]
    validation_case_count: int

    def __post_init__(self) -> None:
        _frequency(self.frequency)
        if self.policy not in _POLICIES:
            raise ValueError("policy must be fallback, global or age")
        if (
            isinstance(self.empirical_window, (bool, np.bool_))
            or not isinstance(self.empirical_window, (int, np.integer))
            or self.empirical_window not in (2, 8)
        ):
            raise ValueError("empirical_window must be 2 or 8")
        if (
            isinstance(self.validation_case_count, (bool, np.bool_))
            or not isinstance(self.validation_case_count, (int, np.integer))
            or self.validation_case_count < 0
        ):
            raise ValueError("validation_case_count must be a nonnegative integer")
        if len(self.age_weights) != len(AGE_BANDS):
            raise ValueError("age_weights must contain five weights")
        ages = tuple((_weight(value) for value in self.age_weights))
        global_weight = _weight(self.global_weight)
        if ages[0] != 0.0:
            raise ValueError("unknown age0 must retain empirical fallback")
        if self.policy != "age" and ages != _ZERO_AGES:
            raise ValueError("inactive age weights must be zero")
        if self.policy != "global" and global_weight != 0.0:
            raise ValueError("inactive global weight must be zero")
        object.__setattr__(self, "age_weights", ages)
        object.__setattr__(self, "global_weight", global_weight)
        object.__setattr__(self, "empirical_window", int(self.empirical_window))
        object.__setattr__(self, "validation_case_count", int(self.validation_case_count))


@dataclass(frozen=True, slots=True)
class RecipePrediction:
    quantiles: np.ndarray
    point: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True, slots=True)
class RecipePolicyIssuance:
    case_id: str
    frequency: str
    issued_at: datetime
    training_case_ids: tuple[str, ...]
    empirical_window: int
    global_weight: float
    age_weights: tuple[float, float, float, float, float]
    fallback: RecipePrediction
    global_blend: RecipePrediction
    age: RecipePrediction
    training_receipt: dict[str, object]


@dataclass(frozen=True, slots=True)
class RecipePrequentialOutput:
    case_id: str
    frequency: str
    cutoff: date
    issued_at: datetime
    target_available_at: datetime
    training_case_ids: tuple[str, ...]
    empirical_window: int
    global_weight: float
    age_weights: tuple[float, float, float, float, float]
    fallback: RecipePrediction
    global_blend: RecipePrediction
    age: RecipePrediction
    fallback_loss: tuple[float, float]
    global_loss: tuple[float, float]
    age_loss: tuple[float, float]
    training_receipt: dict[str, object]


def _utc(value: object, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be a timezone-aware UTC datetime")
    return value.astimezone(timezone.utc)


def _ages(values: object, size: int) -> np.ndarray:
    codes = np.asarray(values)
    if (
        codes.shape != (size,)
        or codes.dtype.kind not in "iu"
        or np.any(codes >= len(AGE_BANDS))
        or np.any(codes < 0)
    ):
        raise ValueError("age_codes must be integer codes0..4 with full cohort shape (N,)")
    return np.asarray(codes, dtype=np.int64)


def _checked_case_metadata(
    case: RecipeValidationCase, boundary: datetime | None
) -> tuple[datetime, datetime]:
    if not isinstance(case, RecipeValidationCase):
        raise TypeError("cases must contain RecipeValidationCase instances")
    if not isinstance(case.case_id, str) or not case.case_id:
        raise ValueError("case_id must be a nonempty string")
    _frequency(case.frequency)
    if not isinstance(case.cutoff, date) or isinstance(case.cutoff, datetime):
        raise ValueError("cutoff must be a date, not a datetime or string")
    issued = _utc(case.issued_at, "issued_at")
    available = _utc(case.target_available_at, "target_available_at")
    if not issued < available:
        raise ValueError("target availability must be strictly after its own issuance")
    if boundary is not None and (available >= boundary or case.cutoff >= boundary.date()):
        raise ValueError("validation cutoff and target availability must precede boundary")
    return (issued, available)


def _checked_case(case: RecipeValidationCase, boundary: datetime | None) -> RecipeValidationCase:
    issued, available = _checked_case_metadata(case, boundary)
    e2, e8 = _validated_laws(case.law_e2, case.law_e8)
    _, hurdle = _validated_laws(e2, case.law_h)
    actual = _float_array(case.actual, role="actual")
    if actual.shape != e2.shape[:2]:
        raise ValueError("actual must retain full (N,H) cohort shape")
    scales = []
    for name in ("mase_scale", "proper_scale"):
        values = _float_array(getattr(case, name), role=name)
        if values.shape != (len(actual),) or np.any(values <= 0):
            raise ValueError(f"{name} must be strictly positive with shape (N,)")
        scales.append(values)
    return RecipeValidationCase(
        case.case_id,
        case.frequency,
        case.cutoff,
        issued,
        available,
        e2,
        e8,
        hurdle,
        actual,
        *scales,
        _ages(case.age_codes, len(actual)),
    )


def _readonly(values: np.ndarray) -> np.ndarray:
    copied = np.array(values, copy=True)
    copied.flags.writeable = False
    return copied


def predict_profile_recipe(
    parameters: FrozenRecipeParameters,
    law_e2: np.ndarray,
    law_e8: np.ndarray,
    law_h: np.ndarray,
    age_codes: np.ndarray,
) -> RecipePrediction:
    if not isinstance(parameters, FrozenRecipeParameters):
        raise TypeError("parameters must be FrozenRecipeParameters")
    e2, e8 = _validated_laws(law_e2, law_e8)
    _, hurdle = _validated_laws(e2, law_h)
    ages = _ages(age_codes, len(e2))
    baseline = e2 if parameters.empirical_window == 2 else e8
    weights = np.zeros(len(baseline), dtype=np.float64)
    if parameters.policy == "global":
        weights[:] = parameters.global_weight
    elif parameters.policy == "age":
        weights = np.asarray(parameters.age_weights)[ages]
    pooled = baseline.copy()
    for weight in np.unique(weights[weights > 0.0]):
        rows = weights == weight
        pooled[rows], _ = blend_recipe_laws(baseline[rows], hurdle[rows], float(weight))
    return RecipePrediction(_readonly(pooled), _readonly(pooled[..., 4]), _readonly(weights))


def _mean(values: Sequence[float] | np.ndarray) -> float:
    count = len(values)
    if not count:
        raise ValueError("cannot average empty loss evidence")
    try:
        mean = math.fsum((float(value) / count for value in values))
    except (ValueError, OverflowError) as error:
        raise ArithmeticError("loss mean is not representable") from error
    if not math.isfinite(mean):
        raise ArithmeticError("loss mean is not representable")
    return mean


def _loss(case: RecipeValidationCase, law: np.ndarray) -> tuple[float, float]:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        point = np.abs(case.actual - law[..., 4]) / case.mase_scale[:, None]
        error = case.actual[..., None] - law
        proper = (
            2.0
            * np.maximum(_TAUS * error, (_TAUS - 1.0) * error)
            / case.proper_scale[:, None, None]
        )
    if not np.all(np.isfinite(point)) or not np.all(np.isfinite(proper)):
        raise ArithmeticError("validation losses are not representable")
    return (_mean(point.reshape(-1)), _mean(proper.reshape(-1)))


def _tolerance(first: float, second: float) -> float:
    return 64.0 * np.finfo(np.float64).eps * max(abs(first), abs(second))


def _compare(first: float, second: float) -> int:
    tolerance = _tolerance(first, second)
    if abs(first - second) <= tolerance:
        return 0
    return -1 if first < second else 1


def _window(cases: Sequence[RecipeValidationCase]) -> tuple[int, dict[str, object]]:
    if not cases:
        return (8, {"case_count": 0, "E2": None, "E8": None})
    scores = {}
    for width, attribute in ((2, "law_e2"), (8, "law_e8")):
        losses = [_loss(case, getattr(case, attribute)) for case in cases]
        scores[width] = tuple((_mean([loss[metric] for loss in losses]) for metric in (0, 1)))
    comparison = _compare(scores[2][0], scores[8][0])
    if comparison == 0:
        comparison = _compare(scores[2][1], scores[8][1])
    return (
        2 if comparison < 0 else 8,
        {"case_count": len(cases), "E2": list(scores[2]), "E8": list(scores[8])},
    )


def _fit_weight(
    cases: Sequence[RecipeValidationCase], width: int, age: int | None = None
) -> ProfileRecipeBlendResult:
    return fit_profile_recipe_blend(
        [
            OriginBlendEvidence(
                origin_id=case.case_id,
                law0=case.law_e2 if width == 2 else case.law_e8,
                law1=case.law_h,
                actual=case.actual,
                mase_scale=case.mase_scale,
                proper_scale=case.proper_scale,
                profile_mask=None if age is None else case.age_codes == age,
            )
            for case in cases
        ]
    )


def _fit_ages(
    cases: Sequence[RecipeValidationCase], width: int
) -> tuple[tuple[float, ...], dict[str, object]]:
    fits = [_fit_weight(cases, width, age) for age in range(1, len(AGE_BANDS))]
    return (
        (0.0, *(fit.weight for fit in fits)),
        {
            "0": {"weight": 0.0, "reason": "unknown_age_no_fit"},
            **{str(age): fit.to_dict() for age, fit in enumerate(fits, start=1)},
        },
    )


def issue_profile_recipe_policies(
    case_id: str,
    frequency: str,
    issued_at: datetime,
    law_e2: np.ndarray,
    law_e8: np.ndarray,
    law_h: np.ndarray,
    age_codes: np.ndarray,
    earlier_cases: Sequence[RecipeValidationCase],
    *,
    training_end: datetime | None = None,
) -> RecipePolicyIssuance:
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case_id must be a nonempty string")
    frequency = _frequency(frequency)
    issued = _utc(issued_at, "issued_at")
    boundary = None if training_end is None else _utc(training_end, "training_end")
    if not isinstance(earlier_cases, Sequence):
        raise TypeError("earlier_cases must be a sequence")
    identifiers: set[str] = set()
    origins: set[datetime] = set()
    cutoffs: set[date] = set()
    for prior in earlier_cases:
        prior_issued, available = _checked_case_metadata(prior, boundary)
        if prior.frequency != frequency:
            raise ValueError("earlier evidence must have the current frequency")
        if available >= issued:
            raise ValueError("earlier targets must mature strictly before issuance")
        if prior.case_id == case_id:
            raise ValueError("current case ID cannot appear in earlier evidence")
        if prior.case_id in identifiers or prior_issued in origins or prior.cutoff in cutoffs:
            raise ValueError("duplicate earlier case ID or issuance/cutoff origin")
        identifiers.add(prior.case_id)
        origins.add(prior_issued)
        cutoffs.add(prior.cutoff)
    e2, e8 = _validated_laws(law_e2, law_e8)
    _, hurdle = _validated_laws(e2, law_h)
    ages = _ages(age_codes, len(e2))
    earlier = sorted(
        (_checked_case(prior, boundary) for prior in earlier_cases),
        key=lambda prior: prior.issued_at,
    )
    window, window_receipt = _window(earlier)
    global_fit = _fit_weight(earlier, window)
    age_weights, age_receipts = _fit_ages(earlier, window)
    predictions = []
    for policy in _POLICIES:
        params = FrozenRecipeParameters(
            frequency,
            policy,
            window,
            global_fit.weight if policy == "global" else 0.0,
            age_weights if policy == "age" else _ZERO_AGES,
            len(earlier),
        )
        predictions.append(predict_profile_recipe(params, e2, e8, hurdle, ages))
    return RecipePolicyIssuance(
        case_id,
        frequency,
        issued,
        tuple((item.case_id for item in earlier)),
        window,
        global_fit.weight,
        age_weights,
        *predictions,
        {"window": window_receipt, "global": global_fit.to_dict(), "age": age_receipts},
    )
