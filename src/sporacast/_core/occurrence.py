from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from fractions import Fraction

import numpy as np
import pandas as pd

from .hurdle import _local_law, hurdle_quantiles

PROTOCOL = "occurrence_credibility_1"


def validate_history(history):
    x = np.asarray(history, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or x.shape[1] < 2:
        raise ValueError("history must contain series and at least two times")
    mask = np.isfinite(x)
    if np.isinf(x).any() or (x[mask] < 0).any() or (mask.sum(axis=1) < 2).any():
        raise ValueError("invalid nonnegative history or insufficient observations")
    if not mask[:, -1].all() or (np.diff(mask.astype(np.int8), axis=1) < 0).any():
        raise ValueError("only leading pre-inception missing history is supported")
    return x


def _recipe_utc(value):
    stamp = pd.Timestamp(value)
    stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
    return stamp if stamp.nanosecond else stamp.to_pydatetime()


def _recipe_mean(values):
    values = list(values)
    if not values or not all((math.isfinite(float(v)) for v in values)):
        raise ValueError("complete finite origin losses required")
    return math.fsum((float(v) / len(values) for v in values))


def local_prior_rate(history, horizon):
    x = validate_history(history)[:, -2 * horizon :]
    n = np.isfinite(x).sum(axis=1)
    if not (n > 0).all():
        raise ValueError("every series needs observed local support")
    return _recipe_mean(((x > 0).sum(axis=1) / n).tolist())


def empirical_prior_mean(records, frequency, decision_at, *, training_end=None):
    ceiling = _recipe_utc(decision_at)
    if training_end is not None:
        ceiling = min(ceiling, _utc(training_end))
    eligible_rates = [
        r["rate"]
        for r in records
        if r["frequency"] == frequency and _recipe_utc(r["target_available_at"]) < ceiling
    ]
    return _recipe_mean(eligible_rates) if eligible_rates else 0.5


def local_bayes_law(history, horizon, prior_mean):
    if not math.isfinite(prior_mean) or not 0 <= prior_mean <= 1:
        raise ValueError("prior mean must be a fixed probability")
    x = validate_history(history)
    local = x[:, -2 * horizon :]
    n, k = (np.isfinite(local).sum(axis=1), (local > 0).sum(axis=1))
    p = (k + prior_mean) / (n + 1.0)
    _, positive = _local_law(x, horizon)
    return hurdle_quantiles(np.repeat(p[:, None], horizon, axis=1), positive)


def _hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _mean(values):
    return math.fsum((float(value) / len(values) for value in values))


def _horizon(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("horizon must be a positive integer")
    return int(value)


def _utc(value):
    if isinstance(value, str):
        stamp = pd.Timestamp(value)
        value = stamp if stamp.nanosecond else stamp.to_pydatetime()
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError("clocks must be aware UTC timestamps")
    return value.astimezone(timezone.utc)


def _probability(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a probability")
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(name + " must be a probability")
    return result


def _ratio(value):
    return [str(value.numerator), str(value.denominator)]


def _fraction(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("exact moment ratio requires numerator and denominator")
    numerator, denominator = (int(part) for part in value)
    if denominator < 1:
        raise ValueError("exact moment denominator must be positive")
    return Fraction(numerator, denominator)


def _counts(history, horizon):
    x = validate_history(history)
    local = x[:, -2 * _horizon(horizon) :]
    return (x, (local > 0).sum(axis=1), np.isfinite(local).sum(axis=1))


def prefix_moments(x, h):
    _, k, n = _counts(x, h)
    size = len(n)
    supported = n >= 2
    rate = _mean(k / n)
    exact_rate, exact_d = (Fraction(0), Fraction(0))
    for observed in np.unique(n):
        count = int(observed)
        successes = k[n == observed]
        exact_rate += Fraction(sum((int(v) for v in successes)), count * size)
        if count >= 2:
            exact_d += Fraction(
                sum((int(v) * (count - int(v)) for v in successes)),
                count * (count - 1) * size,
            )
    exact_c = exact_rate * (1 - exact_rate)
    complete = bool(supported.all())
    result = dict(
        protocol=PROTOCOL,
        rate=rate,
        n_series=size,
        observed_count_min=int(n.min()),
        observed_count_max=int(n.max()),
        observation_count=sum((int(v) for v in n)),
        occurrence_count=sum((int(v) for v in k)),
        pair_supported_series=int(supported.sum()),
        ordered_pair_count=sum((int(v) * (int(v) - 1) for v in n if v >= 2)),
        moment_supported=complete,
        rate_ratio=_ratio(exact_rate),
        c=float(exact_c),
        d=float(exact_d) if complete else None,
        c_ratio=_ratio(exact_c),
        d_ratio=_ratio(exact_d) if complete else None,
        series_mass="full_original_N_equal",
    )
    result["content_sha256"] = _hash(result)
    return result


def _checked_moments(value, rate):
    if not isinstance(value, Mapping):
        raise ValueError("prefix moments must be a JSON mapping")
    body = dict(value)
    expected = body.pop("content_sha256", None)
    if expected != _hash(body) or body.get("protocol") != PROTOCOL:
        raise ValueError("prefix moment binding differs")
    if _probability(body["rate"], "prefix rate") != rate:
        raise ValueError("full-cohort rate differs from its moment receipt")
    size, pairs = (body["n_series"], body["pair_supported_series"])
    if (
        any((isinstance(v, bool) or not isinstance(v, int) for v in (size, pairs)))
        or size < 1
        or (not 0 <= pairs <= size)
    ):
        raise ValueError("invalid original cohort/pair support counts")
    if body["moment_supported"] is not (pairs == size):
        raise ValueError("whole-origin moment support differs")
    exact_rate = _fraction(body["rate_ratio"])
    c = _fraction(body["c_ratio"])
    if not 0 <= exact_rate <= 1 or c != exact_rate * (1 - exact_rate) or body["c"] != float(c):
        raise ValueError("invalid plug-in moment")
    tolerance = 64 * np.finfo(float).eps * max(abs(rate), abs(float(exact_rate)))
    if abs(rate - float(exact_rate)) > tolerance:
        raise ValueError("exact/full-cohort mean differs")
    if pairs != size:
        if body["d"] is not None or body["d_ratio"] is not None:
            raise ValueError("partial cohort may not supply a renormalized pair moment")
        return (body, c, None)
    d = _fraction(body["d_ratio"])
    if not 0 <= d <= Fraction(1, 2) or body["d"] != float(d):
        raise ValueError("invalid within-window pair moment")
    return (body, c, d)


def fit_credibility(records, frequency, decision_at, prior_mean, *, training_end=None):
    if not isinstance(frequency, str) or not frequency.strip():
        raise ValueError("unknown frequency")
    decision = _utc(decision_at)
    end = _utc(training_end) if training_end is not None else None
    if end is not None and decision > end:
        raise ValueError("fitting cannot follow the configured training end")
    if not isinstance(records, Sequence):
        raise TypeError("records must be a sequence")
    seen, origins, selected = (set(), set(), [])
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("records must contain JSON mappings")
        name, own_frequency = (record.get("case_id"), record.get("frequency"))
        if (
            not isinstance(name, str)
            or not name
            or (not isinstance(own_frequency, str) or not own_frequency.strip())
        ):
            raise ValueError("invalid case ID or frequency")
        available = _utc(record["target_available_at"])
        key = (own_frequency, available)
        if name in seen or key in origins:
            raise ValueError("duplicate case or frequency/maturity origin")
        seen.add(name)
        origins.add(key)
        if own_frequency == frequency and available < (
            min(decision, end) if end is not None else decision
        ):
            selected.append((available, name, record))
    selected.sort(key=lambda item: (item[0], item[1]))
    rates = [_probability(record["rate"], "prefix rate") for _, _, record in selected]
    mu = _probability(prior_mean, "prior mean")
    expected_mu = _mean(rates) if rates else 0.5
    if mu != expected_mu:
        raise ValueError("prior mean differs from all strictly matured full-cohort rates")
    moments, cohort_size = ([], None)
    for (_, name, record), rate in zip(selected, rates, strict=True):
        body, c, d = _checked_moments(record["moments"], rate)
        if cohort_size is None:
            cohort_size = body["n_series"]
        elif body["n_series"] != cohort_size:
            raise ValueError("original cohort size changes within a frequency")
        moments.append((name, body, c, d))
    supported = [item for item in moments if item[3] is not None]
    c = sum((item[2] for item in supported), Fraction(0)) / len(supported) if supported else None
    d = sum((item[3] for item in supported), Fraction(0)) / len(supported) if supported else None
    v = c - d if c is not None else None
    mode, concentration, reason = (
        "fixed_mass_one",
        1.0,
        "insufficient_supported_origins",
    )
    local_coefficient, prior_coefficient = (None, None)
    exact_mass_one = True
    if len(supported) >= 2:
        if c == 0:
            reason = "endpoint_or_no_dispersion"
        elif d == 0:
            reason = "boundary_pair_moment"
        elif d >= c:
            reason = "nonpositive_dispersion"
        else:
            try:
                concentration = float(d / v)
            except OverflowError:
                concentration = None
            if concentration is not None and (
                not math.isfinite(concentration) or concentration <= 0
            ):
                concentration = None
            exact_mass_one = d == v
            normalizer = max(v, d)
            local_coefficient = float(v / normalizer)
            prior_coefficient = float(d / normalizer)
            mode, reason = ("estimated", "strict_interior_plugin_credibility")
    state = dict(
        protocol=PROTOCOL,
        frequency=frequency,
        decision_at=decision.isoformat(),
        prior_mean=mu,
        concentration=concentration,
        exact_mass_one=exact_mass_one,
        mode=mode,
        local_coefficient=local_coefficient,
        prior_coefficient=prior_coefficient,
        training_case_ids=[name for _, name, _ in selected],
        receipt=dict(
            reason=reason,
            moment_origin_count=len(supported),
            minimum_supported_origins=2,
            moment_case_ids=[item[0] for item in supported],
            original_cohort_size=cohort_size,
            c_bar=float(c) if c is not None else None,
            d_bar=float(d) if d is not None else None,
            dispersion=float(v) if v is not None else None,
            c_ratio=_ratio(c) if c is not None else None,
            d_ratio=_ratio(d) if d is not None else None,
            dispersion_ratio=_ratio(v) if v is not None else None,
            support_by_origin=[
                dict(
                    case_id=name,
                    n_series=body["n_series"],
                    pair_supported_series=body["pair_supported_series"],
                    ordered_pair_count=body["ordered_pair_count"],
                    moment_supported=body["moment_supported"],
                    moment_sha256=record["moments"]["content_sha256"],
                )
                for (name, body, _, _), (_, _, record) in zip(moments, selected, strict=True)
            ],
            moment_estimator="within_window_pair_corrected_plugin_equal_origin",
            origin_mass="equal_original_origin",
            independent_replication_claim=False,
            calibrated_posterior_claim=False,
            concentration_grid=False,
            concentration_cap=False,
            concentration_reporting="positive_binary64_or_null_exact_ratio_authoritative",
            coefficient_underflow=mode == "estimated"
            and (local_coefficient == 0 or prior_coefficient == 0),
            test_update=False,
        ),
    )
    state["state_sha256"] = _hash(state)
    return state


def credibility_law(x, h, state):
    if not isinstance(state, Mapping):
        raise TypeError("state must be a frozen JSON mapping")
    body = dict(state)
    expected = body.pop("state_sha256", None)
    if expected != _hash(body) or body.get("protocol") != PROTOCOL:
        raise ValueError("frozen credibility state binding differs")
    mu = _probability(body["prior_mean"], "prior mean")
    concentration = body["concentration"]
    if concentration is not None and (
        not math.isfinite(float(concentration)) or concentration <= 0
    ):
        raise ValueError("reported concentration must be positive and finite or null")
    mode = body["mode"]
    exact_mass_one = body["exact_mass_one"]
    if mode not in ("fixed_mass_one", "estimated") or not isinstance(exact_mass_one, bool):
        raise ValueError("unknown credibility mode or exact-mass flag")
    if mode == "fixed_mass_one" and (concentration != 1 or not exact_mass_one):
        raise ValueError("fallback must retain exact mass one")
    if mode == "estimated":
        v = _fraction(body["receipt"]["dispersion_ratio"])
        d = _fraction(body["receipt"]["d_ratio"])
        if v <= 0 or d <= 0 or exact_mass_one != (d == v):
            raise ValueError("estimated state must retain its exact interior ratios")
    history, k, n = _counts(x, h)
    if exact_mass_one:
        probability = (k + mu) / (n + 1.0)
    else:
        local = _probability(body["local_coefficient"], "local coefficient")
        prior = _probability(body["prior_coefficient"], "prior coefficient")
        if not local or not prior:
            exact_mu = Fraction.from_float(mu)
            probability = np.asarray(
                [
                    float((int(a) * v + d * exact_mu) / (int(b) * v + d))
                    for a, b in zip(k, n, strict=True)
                ]
            )
        else:
            probability = (k * local + prior * mu) / (n * local + prior)
    _, positive = _local_law(history, int(h))
    return hurdle_quantiles(np.repeat(probability[:, None], int(h), axis=1), positive)
