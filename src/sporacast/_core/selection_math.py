import math

import numpy as np

DONOR_ORDER = (
    "conditional_hurdle",
    "local_occurrence_hurdle",
    "local_size_hurdle",
    "fully_local_kt_2h",
    "fully_local_eb_2h",
    "fully_local_eb_credibility_2h",
    "conditional_positive_cdf",
    "intercept_positive_cdf",
    "singleton_hurdle_conditional_v1",
    "singleton_hurdle_intercept_v1",
    "hurdle_inner_severity_contraction_8",
)
TAUS = np.arange(1, 10, dtype=float) / 10


def mean(values):
    values = list(values)
    if not values or not all((math.isfinite(float(v)) for v in values)):
        raise ValueError("complete finite origin losses required")
    return math.fsum((float(v) / len(values) for v in values))


def law_loss(actual, quantiles, mase_scale, proper_scale):
    actual, q, ms, ps = map(np.asarray, (actual, quantiles, mase_scale, proper_scale))
    if (
        q.shape != (*actual.shape, 9)
        or ms.shape != (len(actual),)
        or ps.shape != (len(actual),)
        or (ms <= 0).any()
        or (ps <= 0).any()
        or (not all((np.isfinite(v).all() for v in (actual, q, ms, ps))))
    ):
        raise ValueError("complete full-cohort probability loss inputs required")
    error = actual[..., None] - q
    point = np.abs(actual - q[..., 4]) / ms[:, None]
    proper = 2 * np.maximum(TAUS * error, (TAUS - 1) * error) / ps[:, None, None]
    return (mean(point.ravel()), mean(proper.ravel()))


def _comparison(candidate, reference):
    a = [mean((row[m] for row in candidate)) for m in (0, 1)]
    b = [mean((row[m] for row in reference)) for m in (0, 1)]
    tolerance = [64 * np.finfo(float).eps * max(abs(x), abs(y)) for x, y in zip(a, b, strict=True)]
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        candidate_mean=a,
        reference_mean=b,
        delta=delta,
        nonworse_both=all((d <= t for d, t in zip(delta, tolerance, strict=True))),
        some_strict=any((d < -t for d, t in zip(delta, tolerance, strict=True))),
        arithmetic_tolerance=tolerance,
    )


def halfwise_admission(candidate, reference):
    if len(candidate) != len(reference):
        raise ValueError("candidate and reference origin inventory differs")
    mid = len(candidate) // 2
    if mid < 2 or len(candidate) - mid < 2:
        return dict(admitted=False, reason="fewer_than_two_origins_in_each_half")
    halves = [
        _comparison(candidate[:mid], reference[:mid]),
        _comparison(candidate[mid:], reference[mid:]),
    ]
    overall = _comparison(candidate, reference)
    return dict(
        admitted=all((r["nonworse_both"] for r in halves)) and overall["some_strict"],
        halves=halves,
        overall=overall,
        original_origin_count=len(candidate),
    )


def choose_family(losses, eligibility):
    selected = DONOR_ORDER[0]
    if selected not in losses or not eligibility.get(selected, False):
        raise ValueError("unchanged conditional-hurdle baseline required")
    audit = {}
    for donor in DONOR_ORDER[1:]:
        if donor not in losses or not eligibility.get(donor, False):
            audit[donor] = dict(eligible=False, admitted=False)
            continue
        gate = halfwise_admission(losses[donor], losses[selected])
        audit[donor] = gate | dict(eligible=True, reference=selected)
        if gate["admitted"]:
            selected = donor
    return (selected, audit)
