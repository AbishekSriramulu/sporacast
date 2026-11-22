from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType

import numpy as np

from .empirical import checked_history, empirical_2h, empirical_8h
from .lower_tail import LowerTailBank, LowerTailPrediction, apply_weights, issue_bank
from .lower_weights import LowerTailEvidence, LowerTailWeights, fit_weights
from .occurrence import (
    credibility_law,
    empirical_prior_mean,
    fit_credibility,
    local_bayes_law,
    local_prior_rate,
    prefix_moments,
)
from .profile_endpoint import (
    EndpointPolicyIssuance,
    EndpointPolicyShadow,
    attach_endpoint_losses,
    causal_policy,
    issue_endpoint_policies,
    policy_prediction,
)
from .profile_policy import RecipeValidationCase, issue_profile_recipe_policies
from .selection_math import DONOR_ORDER, choose_family, halfwise_admission, law_loss

_LOCAL_DONORS = (
    "fully_local_kt_2h",
    "fully_local_eb_2h",
    "fully_local_eb_credibility_2h",
)
EXTERNAL_DONORS = tuple((d for d in DONOR_ORDER if d not in _LOCAL_DONORS))


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{name} must be an aware UTC datetime")
    return value.astimezone(timezone.utc)


def _readonly(values, *, shape: tuple[int, ...] | None = None, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype != np.float64:
        raise ValueError(f"{name} must be float64")
    if shape is not None and raw.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    out = np.frombuffer(np.ascontiguousarray(raw).tobytes(), dtype=np.float64).reshape(raw.shape)
    return out


def _law(values, shape: tuple[int, int, int], name: str) -> np.ndarray:
    result = _readonly(values, shape=shape, name=name)
    if (np.diff(result, axis=-1) < 0).any():
        raise ValueError(f"{name} must have ordered quantiles")
    return result


@dataclass(frozen=True, slots=True)
class ParentLawIssue:
    case_id: str
    frequency: str
    cutoff: date
    issued_at: datetime
    target_available_at: datetime
    point: np.ndarray
    quantiles: np.ndarray
    parent_quantiles: np.ndarray
    parent_q50: np.ndarray
    age_codes: np.ndarray
    local_prior_rate: float
    laws: Mapping[str, np.ndarray]
    selected_donor: str
    selected_policy: object
    policy_gates: dict[str, dict]
    family_gates: dict[str, dict]
    empirical_prior_mean: float
    prefix_moments: dict
    credibility_state: dict
    lower_bank: LowerTailBank
    lower_weights: LowerTailWeights
    lower_prediction: LowerTailPrediction
    lower_gate: dict
    training_case_ids: tuple[str, ...]
    donor_issuances: Mapping[str, EndpointPolicyIssuance]
    donor_predictions: Mapping[str, np.ndarray]


@dataclass(slots=True)
class _Feedback:
    case: RecipeValidationCase
    received_at: datetime
    donor_shadows: dict[str, EndpointPolicyShadow]
    donor_losses: dict[str, tuple[float, float]]
    lower_donor_proper: float
    lower_identity_proper: float
    lower_evidence: LowerTailEvidence
    prior_record: dict


class ParentLawChain:
    def __init__(self, *, training_end: datetime | None = None) -> None:
        self.training_end = None if training_end is None else _utc(training_end, "training_end")
        self._issues: dict[str, ParentLawIssue] = {}
        self._feedback: dict[str, _Feedback] = {}
        self._eligibility: dict[str, dict[str, bool]] = {}
        self._shape: dict[str, tuple[int, int]] = {}
        self._last_issue: datetime | None = None

    def issue(
        self,
        *,
        case_id: str,
        frequency: str,
        cutoff: date,
        issued_at: datetime,
        target_available_at: datetime,
        history,
        external_laws: Mapping[str, np.ndarray],
        age_codes,
        eligibility: Mapping[str, bool],
        point_action,
    ) -> ParentLawIssue:
        issue = _utc(issued_at, "issued_at")
        available = _utc(target_available_at, "target_available_at")
        if not isinstance(case_id, str) or not case_id or case_id in self._issues:
            raise ValueError("a new nonempty case_id is required")
        if not isinstance(cutoff, date) or isinstance(cutoff, datetime):
            raise ValueError("cutoff must be a date")
        if not issue < available:
            raise ValueError("whole-path availability must follow issuance")
        if self.training_end is not None and issue > self.training_end:
            raise ValueError("issuance follows training_end")
        if self._last_issue is not None and issue < self._last_issue:
            raise ValueError("issuance order must be chronological")
        if not isinstance(frequency, str) or not frequency.strip():
            raise ValueError("unknown frequency")
        if not isinstance(external_laws, Mapping) or set(external_laws) != set(EXTERNAL_DONORS):
            raise ValueError("the complete eight-law external donor bank is required")
        if not isinstance(eligibility, Mapping) or set(eligibility) != set(DONOR_ORDER):
            raise ValueError("eligibility must cover the fixed 11-donor order")
        eligible = dict(eligibility)
        if any((type(v) is not bool for v in eligible.values())) or not eligible[DONOR_ORDER[0]]:
            raise ValueError("boolean eligibility with conditional-hurdle baseline required")
        if frequency in self._eligibility and eligible != self._eligibility[frequency]:
            raise ValueError("donor eligibility changed within a frequency")
        x = checked_history(history)
        if x.shape[1] < 2:
            raise ValueError("at least two history periods required")
        observed = x[np.isfinite(x)]
        if (observed > 2**53).any() or (observed != np.floor(observed)).any():
            raise ValueError("exact nonnegative count history required")
        first_law = np.asarray(external_laws[DONOR_ORDER[0]])
        if first_law.ndim != 3 or first_law.shape[0] != len(x) or first_law.shape[2] != 9:
            raise ValueError("donor law must have N,H,9 shape")
        n, h = (len(x), first_law.shape[1])
        if h < 1 or (frequency in self._shape and self._shape[frequency] != (n, h)):
            raise ValueError("fixed positive cohort and horizon per frequency required")
        point = _readonly(point_action, shape=(n, h), name="point_action")
        laws = {key: _law(external_laws[key], (n, h, 9), key) for key in EXTERNAL_DONORS}
        _, e2 = empirical_2h(x, h)
        _, e8 = empirical_8h(x, h)
        laws["empirical_2h"] = _law(np.asarray(e2, dtype=np.float64), (n, h, 9), "E2")
        laws["empirical_8h"] = _law(np.asarray(e8, dtype=np.float64), (n, h, 9), "E8")
        ages = np.asarray(age_codes)
        if (
            ages.shape != (n,)
            or ages.dtype.kind not in "iu"
            or (ages < 0).any()
            or (ages > 4).any()
        ):
            raise ValueError("original age_codes must be integer codes 0..4")
        ages = np.frombuffer(np.ascontiguousarray(ages, dtype=np.int64).tobytes(), dtype=np.int64)
        earlier = sorted(
            (
                (self._issues[name], feedback)
                for name, feedback in self._feedback.items()
                if self._issues[name].frequency == frequency
                and self._issues[name].target_available_at < issue
                and (feedback.received_at <= issue)
                and (
                    self.training_end is None
                    or self._issues[name].target_available_at < self.training_end
                )
            ),
            key=lambda pair: (pair[0].issued_at, pair[0].case_id),
        )
        previous = [feedback for _, feedback in earlier]
        prior_records = [feedback.prior_record for feedback in previous]
        mu = empirical_prior_mean(prior_records, frequency, issue, training_end=self.training_end)
        moments = prefix_moments(x, h)
        rate = local_prior_rate(x, h)
        credibility = fit_credibility(
            prior_records, frequency, issue, mu, training_end=self.training_end
        )
        laws["fully_local_kt_2h"] = _law(
            np.asarray(local_bayes_law(x, h, 0.5), dtype=np.float64),
            (n, h, 9),
            "fully_local_kt_2h",
        )
        laws["fully_local_eb_2h"] = _law(
            np.asarray(local_bayes_law(x, h, mu), dtype=np.float64),
            (n, h, 9),
            "fully_local_eb_2h",
        )
        laws["fully_local_eb_credibility_2h"] = _law(
            np.asarray(credibility_law(x, h, credibility), dtype=np.float64),
            (n, h, 9),
            "fully_local_eb_credibility_2h",
        )
        issued: dict[str, EndpointPolicyIssuance] = {}
        predictions: dict[str, np.ndarray] = {}
        policy_params: dict[str, object] = {}
        policy_gates: dict[str, dict] = {}
        for donor in DONOR_ORDER:
            if not eligible[donor]:
                continue
            base = issue_profile_recipe_policies(
                case_id,
                frequency,
                issue,
                laws["empirical_2h"],
                laws["empirical_8h"],
                laws[donor],
                ages,
                [replace(fb.case, law_h=old.laws[donor]) for old, fb in earlier],
                training_end=self.training_end,
            )
            now = issue_endpoint_policies(base, laws[donor], training_end=self.training_end)
            params, gate = causal_policy(
                now,
                [fb.donor_shadows[donor] for fb in previous],
                training_end=self.training_end,
            )
            issued[donor] = now
            predictions[donor] = policy_prediction(now, params).quantiles
            policy_params[donor] = params
            policy_gates[donor] = gate
        selected, family_gates = choose_family(
            {donor: [fb.donor_losses[donor] for fb in previous] for donor in issued},
            eligible,
        )
        parent = _law(predictions[selected], (n, h, 9), "causal parent")
        bank = issue_bank(x, parent)
        lower_evidence = [fb.lower_evidence for fb in previous]
        weights = fit_weights(
            lower_evidence,
            frequency=frequency,
            decision_at=issue,
            cohort_size=n,
            horizon=h,
            training_end=self.training_end,
        )
        training_ids = tuple((old.case_id for old, _ in earlier))
        if weights.training_origin_ids != training_ids:
            raise ValueError("parent and lower-tail training inventories differ")
        lower_prediction = apply_weights(bank, weights.weights, point_action=point)
        lower_gate = halfwise_admission(
            [(0.0, fb.lower_donor_proper) for fb in previous],
            [(0.0, fb.lower_identity_proper) for fb in previous],
        )
        final = lower_prediction.quantiles if lower_gate["admitted"] else parent
        final = _law(final, (n, h, 9), "final quantiles")
        if not np.array_equal(final[..., 4:].view(np.uint64), parent[..., 4:].view(np.uint64)):
            raise AssertionError("lower action changed the locked median/upper law")
        parent_q50 = _readonly(parent[..., 4], shape=(n, h), name="parent q50")
        result = ParentLawIssue(
            case_id,
            frequency,
            cutoff,
            issue,
            available,
            point,
            final,
            parent,
            parent_q50,
            ages,
            rate,
            MappingProxyType(laws),
            selected,
            policy_params[selected],
            policy_gates,
            family_gates,
            mu,
            moments,
            credibility,
            bank,
            weights,
            lower_prediction,
            lower_gate,
            training_ids,
            MappingProxyType(issued),
            MappingProxyType(
                {donor: _law(pred, (n, h, 9), donor) for donor, pred in predictions.items()}
            ),
        )
        self._issues[case_id] = result
        self._eligibility.setdefault(frequency, eligible)
        self._shape.setdefault(frequency, (n, h))
        self._last_issue = issue
        return result

    def feedback(
        self, case_id: str, *, actual, mase_scale, proper_scale, received_at: datetime
    ) -> None:
        if case_id not in self._issues or case_id in self._feedback:
            raise ValueError("one previously issued, unscored case_id required")
        issued = self._issues[case_id]
        received = _utc(received_at, "received_at")
        if received < issued.target_available_at:
            raise ValueError("feedback cannot precede whole-path availability")
        n, h = issued.point.shape
        target = _readonly(actual, shape=(n, h), name="actual")
        if (target > 2**53).any() or (target != np.floor(target)).any():
            raise ValueError("actual must be exact count outcomes")
        scales = []
        for name, values in (
            ("mase_scale", mase_scale),
            ("proper_scale", proper_scale),
        ):
            scale = _readonly(values, shape=(n,), name=name)
            if (scale <= 0).any():
                raise ValueError(f"{name} must be positive")
            scales.append(scale)
        case = RecipeValidationCase(
            case_id,
            issued.frequency,
            issued.cutoff,
            issued.issued_at,
            issued.target_available_at,
            issued.laws["empirical_2h"],
            issued.laws["empirical_8h"],
            issued.laws["conditional_hurdle"],
            target,
            *scales,
            issued.age_codes,
        )
        shadows = {
            donor: attach_endpoint_losses(now, replace(case, law_h=issued.laws[donor]))
            for donor, now in issued.donor_issuances.items()
        }
        losses = {
            donor: law_loss(target, issued.donor_predictions[donor], *scales)
            for donor in issued.donor_issuances
        }
        lower_donor = law_loss(target, issued.lower_prediction.quantiles, *scales)[1]
        lower_identity = law_loss(target, issued.parent_quantiles, *scales)[1]
        evidence = LowerTailEvidence(
            case_id,
            issued.frequency,
            issued.issued_at,
            issued.target_available_at,
            received,
            issued.lower_bank,
            target,
        )
        prior = dict(
            case_id=case_id,
            frequency=issued.frequency,
            target_available_at=issued.target_available_at.isoformat(),
            rate=issued.local_prior_rate,
            moments=issued.prefix_moments,
        )
        self._feedback[case_id] = _Feedback(
            case,
            received,
            shadows,
            losses,
            lower_donor,
            lower_identity,
            evidence,
            prior,
        )
