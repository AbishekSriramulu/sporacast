from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from numbers import Real

import numpy as np

from .profile_blend import _validated_laws
from .profile_policy import (
    FrozenRecipeParameters,
    RecipePolicyIssuance,
    RecipePrediction,
    RecipePrequentialOutput,
    RecipeValidationCase,
    _checked_case_metadata,
)
from .selection_math import halfwise_admission, law_loss

ALGORITHM_REVISION = "endpoint_inclusive_v2"
_KINDS = ("fallback", "raw_donor", "global", "age")
_ZERO_AGES = (0.0,) * 5


@dataclass(frozen=True, slots=True)
class EndpointPolicyIssuance:
    base: RecipePolicyIssuance
    raw_donor: RecipePrediction

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)


@dataclass(frozen=True, slots=True)
class EndpointPolicyShadow:
    base: RecipePrequentialOutput
    raw_donor: RecipePrediction
    raw_loss: tuple[float, float]

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)


def _utc(value, role):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(role + " must be an aware UTC datetime")
    return value.astimezone(timezone.utc)


def _current_metadata(value, boundary: datetime | None = None):
    if not isinstance(value, (RecipePolicyIssuance, RecipePrequentialOutput)):
        raise TypeError("an existing recipe issuance or shadow is required")
    if not isinstance(value.case_id, str) or not value.case_id:
        raise ValueError("case identity must be a nonempty string")
    if not isinstance(value.frequency, str) or not value.frequency.strip():
        raise ValueError("unknown frequency")
    issue = _utc(value.issued_at, "issued_at")
    if boundary is not None and issue > boundary:
        raise ValueError("policy fitting cannot follow the selection boundary")
    ids = value.training_case_ids
    if isinstance(ids, (str, bytes)) or not isinstance(ids, Sequence):
        raise ValueError("training case IDs must be a sequence")
    if any((not isinstance(name, str) or not name for name in ids)):
        raise ValueError("training case identity must be a nonempty string")
    if len(set(ids)) != len(ids) or value.case_id in ids:
        raise ValueError("duplicate or current training case identity")
    return (issue, tuple(ids))


def issue_endpoint_policies(base, raw_law, *, training_end: datetime | None = None):
    if not isinstance(base, RecipePolicyIssuance):
        raise TypeError("base must be RecipePolicyIssuance")
    boundary = None if training_end is None else _utc(training_end, "training_end")
    _current_metadata(base, boundary)
    _, raw = _validated_laws(base.fallback.quantiles, raw_law)
    if np.any(raw < 0):
        raise ValueError("raw donor quantiles must be nonnegative")
    q = raw.copy()
    point = q[..., 4].copy()
    weights = np.ones(q.shape[0], dtype=np.float64)
    for array in (q, point, weights):
        array.setflags(write=False)
    return EndpointPolicyIssuance(base, RecipePrediction(q, point, weights))


def attach_endpoint_losses(issued, case, *, selection_end: datetime | None = None):
    if not isinstance(issued, EndpointPolicyIssuance):
        raise TypeError("issued must be EndpointPolicyIssuance")
    boundary = None if selection_end is None else _utc(selection_end, "selection_end")
    _current_metadata(issued.base, boundary)
    if not isinstance(case, RecipeValidationCase):
        raise TypeError("case must be RecipeValidationCase")
    issue, _ = _checked_case_metadata(case, boundary)
    if (
        case.case_id != issued.case_id
        or case.frequency != issued.frequency
        or issue != issued.issued_at
    ):
        raise ValueError("target metadata differs from its issuance identity")

    def loss(prediction):
        return law_loss(case.actual, prediction.quantiles, case.mase_scale, case.proper_scale)

    base = RecipePrequentialOutput(
        issued.case_id,
        issued.frequency,
        case.cutoff,
        issued.issued_at,
        case.target_available_at,
        issued.training_case_ids,
        issued.empirical_window,
        issued.global_weight,
        issued.age_weights,
        issued.fallback,
        issued.global_blend,
        issued.age,
        loss(issued.fallback),
        loss(issued.global_blend),
        loss(issued.age),
        issued.training_receipt,
    )
    return EndpointPolicyShadow(base, issued.raw_donor, loss(issued.raw_donor))


def _earlier_shadows(current, earlier, boundary: datetime | None):
    if not isinstance(current, (EndpointPolicyIssuance, EndpointPolicyShadow)):
        raise TypeError("current must be an endpoint issuance or shadow")
    issue, training_ids = _current_metadata(current.base, boundary)
    if isinstance(earlier, (str, bytes)) or not isinstance(earlier, Sequence):
        raise TypeError("earlier must be a sequence of endpoint shadows")
    seen, origins, cutoffs, checked = (set(), set(), set(), [])
    for out in earlier:
        if not isinstance(out, EndpointPolicyShadow):
            raise TypeError("earlier must contain EndpointPolicyShadow instances")
        previous_issue, _ = _current_metadata(out.base, boundary)
        if out.frequency != current.frequency:
            raise ValueError("earlier frequency differs from current issuance")
        if not isinstance(out.cutoff, date) or isinstance(out.cutoff, datetime):
            raise ValueError("earlier cutoff must be a date")
        if (
            out.case_id in seen
            or previous_issue in origins
            or out.cutoff in cutoffs
            or (out.case_id == current.case_id)
        ):
            raise ValueError("duplicate or current origin in earlier shadows")
        available = _utc(out.target_available_at, "target_available_at")
        if (
            not previous_issue
            < available
            < (min(issue, boundary) if boundary is not None else issue)
        ):
            raise ValueError("earlier target maturity must strictly precede issuance")
        if boundary is not None and out.cutoff >= boundary.date():
            raise ValueError("earlier cutoff must precede the validation boundary")
        seen.add(out.case_id)
        origins.add(previous_issue)
        cutoffs.add(out.cutoff)
        checked.append(out)
    checked.sort(key=lambda out: (out.issued_at, out.case_id))
    if tuple((out.case_id for out in checked)) != training_ids:
        raise ValueError("earlier losses differ from the original training carrier")
    return checked


def _loss(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("loss must contain the complete MASE/proper pair")
    if any(
        (
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Real)
            or (not math.isfinite(float(v)))
            or (v < 0)
            for v in value
        )
    ):
        raise ValueError("paired losses must be finite and nonnegative")
    return tuple((float(v) for v in value))


def causal_policy(current, earlier, *, training_end: datetime | None = None):
    boundary = None if training_end is None else _utc(training_end, "training_end")
    history = _earlier_shadows(current, earlier, boundary)
    fields = {
        "fallback": "fallback_loss",
        "raw_donor": "raw_loss",
        "global": "global_loss",
        "age": "age_loss",
    }
    losses = {kind: [_loss(getattr(out, name)) for out in history] for kind, name in fields.items()}
    selected, gates = ("fallback", {})
    for candidate in _KINDS[1:]:
        gate = halfwise_admission(losses[candidate], losses[selected])
        gates[candidate] = gate | {"reference": selected}
        if gate["admitted"]:
            selected = candidate
    params = FrozenRecipeParameters(
        current.frequency,
        "global" if selected == "raw_donor" else selected,
        current.empirical_window,
        (
            1.0
            if selected == "raw_donor"
            else current.global_weight
            if selected == "global"
            else 0.0
        ),
        current.age_weights if selected == "age" else _ZERO_AGES,
        len(history),
    )
    gates.update(
        chosen_kind=selected,
        algorithm_revision=ALGORITHM_REVISION,
        training_case_ids=[out.case_id for out in history],
    )
    return (params, gates)


def policy_prediction(current, params, chosen_kind=None):
    if not isinstance(current, (EndpointPolicyIssuance, EndpointPolicyShadow)):
        raise TypeError("current must be an endpoint issuance or shadow")
    if not isinstance(params, FrozenRecipeParameters):
        raise TypeError("params must be FrozenRecipeParameters")
    if params.frequency != current.frequency:
        raise ValueError("prediction parameters have the wrong frequency")
    kind = chosen_kind
    if kind is None:
        kind = (
            "raw_donor"
            if params.policy == "global" and params.global_weight == 1.0
            else params.policy
        )
    if kind not in _KINDS:
        raise ValueError("unknown chosen policy kind")
    if kind == "raw_donor":
        consistent = params.policy == "global" and params.global_weight == 1.0
    else:
        consistent = params.policy == kind
    if not consistent:
        raise ValueError("chosen kind differs from frozen parameters")
    return getattr(current, "global_blend" if kind == "global" else kind)
