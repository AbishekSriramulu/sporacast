from __future__ import annotations

import copy
import time
from dataclasses import dataclass

import numpy as np

from .features import checked, inner_origins
from .hurdle import POS_QS, QS, HurdleForecast, hurdle_quantiles


class _Numerics:
    checked = staticmethod(checked)
    inner_origins = staticmethod(inner_origins)
    POS_QS = POS_QS
    QS = QS
    hurdle_quantiles = staticmethod(hurdle_quantiles)


bank = _Numerics()
MODELS = ("singleton_hurdle_conditional_v1", "singleton_hurdle_intercept_v1")
VERSION = "prestart_singleton_solver_002"


class FitError(RuntimeError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = copy.deepcopy(receipt)


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name + " must be a positive integer")
    return int(value)


def _coordinate(history, horizon):
    recent = history[:, -max(8, 4 * horizon) :]
    rp = (recent > 0).sum(axis=1)
    rs = (recent == 1).sum(axis=1)
    fp = (history > 0).sum(axis=1)
    fs = (history == 1).sum(axis=1)
    z = np.divide(rs, rp, out=np.full(len(history), np.nan), where=rp > 0)
    full = np.divide(fs, fp, out=np.full(len(history), np.nan), where=fp > 0)
    z = np.where(rp > 0, z, full)
    return {
        "z": z,
        "known": fp > 0,
        "recent_observed_count": np.isfinite(recent).sum(axis=1),
        "recent_positive_count": rp,
        "recent_singleton_count": rs,
        "full_positive_count": fp,
        "full_singleton_count": fs,
        "full_prefix_fallback": rp == 0,
    }


def _clock_prefix(period_labels, available_at, decision_at, length, observed):
    provided = [v is not None for v in (period_labels, available_at, decision_at)]
    if not any(provided):
        return None
    if not all(provided):
        raise ValueError("period_labels, available_at and decision_at must be supplied together")
    clocks = []
    for name, value in (
        ("period_labels", period_labels),
        ("available_at", available_at),
    ):
        array = np.asarray(value)
        if array.ndim != 1 or len(array) < length:
            raise ValueError(name + " must cover the supplied prefix")
        array = np.asarray(array[:length], dtype="datetime64[ns]")
        if np.isnat(array).any():
            raise ValueError(name + " contains unknown timestamps")
        clocks.append(array)
    labels, availability = clocks
    decision = np.datetime64(decision_at, "ns")
    if np.isnat(decision) or not (np.diff(labels) > np.timedelta64(0, "ns")).all():
        raise ValueError("finite decision and strictly increasing period labels required")
    if labels[-1] > decision or (availability[observed.any(axis=0)] > decision).any():
        raise ValueError("query feature availability exceeds decision")
    return (labels, availability, decision)


def build_training(
    history,
    horizon,
    *,
    cutoff_index=None,
    period_labels=None,
    available_at=None,
    decision_at=None,
):
    horizon = _positive_integer(horizon, "horizon")
    array = np.asarray(history)
    if array.ndim != 2 or not array.size:
        raise ValueError("nonempty two-dimensional history required")
    cutoff = array.shape[1] - 1 if cutoff_index is None else cutoff_index
    if isinstance(cutoff, (bool, np.bool_)) or not isinstance(cutoff, (int, np.integer)):
        raise ValueError("cutoff_index must be an integer")
    if not 0 <= cutoff < array.shape[1]:
        raise ValueError("cutoff_index outside supplied history")
    history = bank.checked(array[:, : int(cutoff) + 1])
    observed = np.isfinite(history)
    n, length = history.shape
    clock = _clock_prefix(period_labels, available_at, decision_at, length, observed)
    keys = (
        "y",
        "z",
        "weight",
        "row_origin",
        "series_index",
        "lead",
        "target_index",
        "recent_positive_count",
        "recent_singleton_count",
        "full_positive_count",
        "full_singleton_count",
        "recent_observed_count",
        "full_prefix_fallback",
    )
    chunks = {key: [] for key in keys}
    origins, support = ([], [])
    for raw_origin in bank.inner_origins(length, horizon):
        origin = int(raw_origin)
        end = origin + horizon
        if not end < length - 1:
            raise ValueError("full training path must mature strictly before focal index")
        prefix = history[:, : origin + 1]
        truth = history[:, origin + 1 : end + 1]
        eligible = np.isfinite(prefix[:, -1]) & np.isfinite(truth).all(axis=1)
        eligible &= np.isfinite(prefix).sum(axis=1) >= max(8, 2 * horizon)
        if not eligible.any():
            continue
        if clock is not None:
            labels, availability, decision = clock
            if labels[end] >= labels[-1] or (availability[origin + 1 : end + 1] >= decision).any():
                raise ValueError("full training path fails strict physical maturity")
            visible = np.isfinite(prefix[eligible]).any(axis=0)
            if (availability[: origin + 1][visible] > labels[origin]).any():
                raise ValueError("historical feature was unavailable at inner issuance")
        state = _coordinate(prefix[eligible], horizon)
        y = truth[eligible].reshape(-1)
        rows = len(y)
        chunks["y"].append(y)
        chunks["z"].append(np.repeat(state["z"], horizon))
        chunks["weight"].append(np.full(rows, 1.0 / rows))
        chunks["row_origin"].append(np.full(rows, origin, dtype=np.int64))
        chunks["series_index"].append(np.repeat(np.flatnonzero(eligible), horizon))
        lead = np.tile(np.arange(1, horizon + 1), int(eligible.sum()))
        chunks["lead"].append(lead)
        chunks["target_index"].append(origin + lead)
        for key in keys[7:]:
            chunks[key].append(np.repeat(state[key], horizon))
        origins.append(origin)
        support.append(
            {
                "origin": origin,
                "target_end": end,
                "eligible_series": int(eligible.sum()),
                "eligible_rows": rows,
                "positive_rows": int((y > 0).sum()),
            }
        )
    integer_keys = {
        "row_origin",
        "series_index",
        "lead",
        "target_index",
        "recent_positive_count",
        "recent_singleton_count",
        "full_positive_count",
        "full_singleton_count",
        "recent_observed_count",
    }
    data = {
        key: (
            np.concatenate(value)
            if value
            else np.array(
                [],
                dtype=(
                    bool
                    if key == "full_prefix_fallback"
                    else np.int64
                    if key in integer_keys
                    else float
                ),
            )
        )
        for key, value in chunks.items()
    }
    data["mask"] = (data["y"] > 0) & np.isfinite(data["z"])
    data["singleton"] = (data["y"] == 1).astype(float)
    data["origins"] = np.asarray(origins, dtype=np.int64)
    data["query"] = _coordinate(history, horizon)
    noninteger = observed & (history != np.floor(history))
    receipt = {
        "series_count": n,
        "prefix_length": length,
        "focal_index": length - 1,
        "horizon": horizon,
        "eligible_rows": len(data["y"]),
        "origins": origins,
        "origin_support": support,
        "nonintegral_observed_count": int(noninteger.sum()),
        "observed_count": int(observed.sum()),
        "physical_maturity": (
            "not_supplied_index_only" if clock is None else "caller_timestamps_checked"
        ),
        "likelihood_mass": "sum over origins; pre-mask 1/(eligible_series*H); no global rescale",
    }
    if clock is not None:
        receipt["decision_at"] = str(clock[2])
        receipt["period_span"] = [str(clock[0][0]), str(clock[0][-1])]
    data["receipt"] = receipt
    return data


def _support(data, rows):
    selected = rows & data["mask"]
    x = data["z"][selected] - 0.5
    y, weight = (data["singleton"][selected], data["weight"][selected])
    order = np.lexsort((weight, y, x))
    x, y, weight = (x[order], y[order], weight[order])
    matrix = np.column_stack((np.ones(len(x)), x))
    gram = matrix.T @ (weight[:, None] * matrix)
    eigen = np.linalg.eigvalsh(gram)
    rank_ok = bool(eigen[-1] > 0 and eigen[0] > 64 * np.finfo(float).eps * eigen[-1])
    target = data["target_index"][selected]
    return {
        "eligible_rows": int(rows.sum()),
        "positive_known_rows": int(selected.sum()),
        "singleton_rows": int((y == 1).sum()),
        "above_one_rows": int((y == 0).sum()),
        "singleton_weight": float(weight[y == 1].sum()),
        "above_one_weight": float(weight[y == 0].sum()),
        "sum_weight": float(weight.sum()),
        "sum_weight_squared": float(np.square(weight).sum()),
        "class_supported": bool((y == 1).any() and (y == 0).any()),
        "gram_eigenvalues": eigen.tolist(),
        "rank_supported": rank_ok,
        "positive_known_origins": np.unique(data["row_origin"][selected]).tolist(),
        "target_index_span": ([int(target.min()), int(target.max())] if target.size else None),
    }


def _sigmoid(eta):
    eta = np.asarray(eta, dtype=float)
    result = np.empty_like(eta)
    positive = eta >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-eta[positive]))
    exponential = np.exp(eta[~positive])
    result[~positive] = exponential / (1.0 + exponential)
    return result


def loss_gradient_hessian(theta, x, y, weight):
    theta, x, y, weight = (np.asarray(v, dtype=float) for v in (theta, x, y, weight))
    if (
        theta.shape not in ((1,), (2,))
        or x.ndim != 1
        or y.shape != x.shape
        or (weight.shape != x.shape)
    ):
        raise ValueError("coefficient and training dimensions differ")
    if not all((np.isfinite(v).all() for v in (theta, x, y, weight))) or (weight < 0).any():
        raise ValueError("finite values and nonnegative weights required")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("binary singleton labels required")
    matrix = np.ones((len(x), len(theta)))
    if len(theta) == 2:
        matrix[:, 1] = x
    eta = matrix @ theta
    probability = _sigmoid(eta)
    loss = np.sum(weight * (np.logaddexp(0.0, eta) - y * eta)) + theta @ theta / 32
    gradient = matrix.T @ (weight * (probability - y)) + theta / 16
    hessian = matrix.T @ ((weight * probability * (1.0 - probability))[:, None] * matrix)
    hessian += np.eye(len(theta)) / 16
    if not np.isfinite(loss) or not np.isfinite(gradient).all() or (not np.isfinite(hessian).all()):
        raise FloatingPointError("nonfinite logistic objective")
    return (float(loss), gradient, hessian)


def _solve(x, y, weight, conditional):
    theta = np.zeros(2 if conditional else 1)
    for step in range(31):
        loss, gradient, hessian = loss_gradient_hessian(theta, x, y, weight)
        norm = float(np.max(np.abs(gradient)))
        if norm <= 1e-08:
            coefficients = [float(theta[0]), float(theta[1]) if conditional else 0.0]
            return {
                "coefficients": coefficients,
                "steps": step,
                "objective": loss,
                "gradient_max_abs": norm,
                "status": "complete",
            }
        if step == 30:
            raise FloatingPointError("Newton exhausted 30 steps")
        direction = np.linalg.solve(hessian, gradient)
        decrease = float(gradient @ direction)
        if not np.isfinite(direction).all() or not decrease > 0:
            raise FloatingPointError("invalid Newton descent direction")
        for exponent in range(21):
            rate = 2.0 ** (-exponent)
            candidate = theta - rate * direction
            new_loss = loss_gradient_hessian(candidate, x, y, weight)[0]
            if new_loss <= loss - 0.0001 * rate * decrease:
                theta = candidate
                break
        else:
            candidate = theta - direction
            new_loss, candidate_gradient, _ = loss_gradient_hessian(candidate, x, y, weight)
            candidate_norm = float(np.max(np.abs(candidate_gradient)))
            if candidate_norm <= 1e-08:
                return {
                    "coefficients": [
                        float(candidate[0]),
                        float(candidate[1]) if conditional else 0.0,
                    ],
                    "steps": step + 1,
                    "objective": new_loss,
                    "gradient_max_abs": candidate_norm,
                    "status": "complete",
                    "roundoff_termination": {
                        "reason": "failed_armijo_full_step_original_gradient_stop",
                        "original_armijo_trials": 21,
                        "previous_gradient_max_abs": norm,
                        "previous_objective": loss,
                        "rounded_objective_difference": new_loss - loss,
                        "newton_decrement": decrease,
                        "gradient_tolerance": 1e-08,
                    },
                }
            raise FloatingPointError("Armijo line search failed")
    raise AssertionError("unreachable solver state")


def fit_pair(
    history,
    horizon,
    *,
    parent_receipt=None,
    entered=None,
    finished=None,
    cutoff_index=None,
    period_labels=None,
    available_at=None,
    decision_at=None,
):
    data = build_training(
        history,
        horizon,
        cutoff_index=cutoff_index,
        period_labels=period_labels,
        available_at=available_at,
        decision_at=decision_at,
    )
    parent = {} if parent_receipt is None else dict(parent_receipt)
    if "focal_index" in parent and parent["focal_index"] != data["receipt"]["focal_index"]:
        raise ValueError("parent focal index differs")
    if (
        "training_origins" in parent
        and list(parent["training_origins"]) != data["origins"].tolist()
    ):
        raise ValueError("parent training origins differ")
    if (
        "target_end_indices" in parent
        and list(parent["target_end_indices"]) != (data["origins"] + horizon).tolist()
    ):
        raise ValueError("parent training target ends differ")
    origins = data["origins"]
    halves = (origins[: len(origins) // 2], origins[len(origins) // 2 :])
    support = {"all": _support(data, np.ones(len(data["y"]), bool))}
    support.update(
        {
            name: _support(data, np.isin(data["row_origin"], values))
            for name, values in zip(("early", "late"), halves, strict=True)
        }
    )
    receipt = {
        "version": VERSION,
        "status": "prepared",
        "optimizer_calls": 0,
        "backoff_reason": None,
        "training": data["receipt"],
        "support": support,
        "solves": [],
        "parent_fallback": parent.get("fallback"),
        "parent_identity": {
            k: parent[k]
            for k in ("prefix_sha256", "forecast_sha256", "source_sha256")
            if k in parent
        },
        "query": {key: value.tolist() for key, value in data["query"].items() if key != "z"},
        "penalty": "(alpha^2+beta^2)/32; null beta=0; origin mass unscaled",
    }
    reason = None
    if parent.get("fallback") is not None:
        reason = "parent_structural_fallback"
    elif data["receipt"]["nonintegral_observed_count"]:
        reason = "noninteger_domain"
    elif len(origins) < 8:
        reason = "fewer_than_eight_origins"
    else:
        for half in ("early", "late"):
            if not support[half]["class_supported"]:
                reason = half + "_class_support"
                break
            if not support[half]["rank_supported"]:
                reason = half + "_rank_support"
                break
    shape = (data["receipt"]["series_count"], int(horizon))
    result = {
        "conditional": np.full(shape, np.nan),
        "intercept": np.full(shape, np.nan),
        "known_query": np.zeros(shape, bool),
        "receipt": receipt,
    }
    if reason is not None:
        receipt.update(status="parent_identity", backoff_reason=reason)
        return result
    selected = data["mask"]
    x, y, weight = (
        data["z"][selected] - 0.5,
        data["singleton"][selected],
        data["weight"][selected],
    )
    order = np.lexsort((weight, y, x))
    x, y, weight = (x[order], y[order], weight[order])
    query_known = data["query"]["known"]
    for index, (name, key) in enumerate(zip(MODELS, ("conditional", "intercept"), strict=True)):
        event = {
            "model": name,
            "ordinal": index + 1,
            "status": "entered",
            "rows": len(x),
            "sum_weight": float(weight.sum()),
        }
        if entered is not None:
            entered(name, copy.deepcopy(event))
        started = time.monotonic()
        receipt["optimizer_calls"] += 1
        receipt["solves"].append(event)
        try:
            solved = _solve(x, y, weight, conditional=index == 0)
        except Exception as error:
            event.update(
                status="failed",
                elapsed_seconds=time.monotonic() - started,
                error=type(error).__name__ + ": " + str(error),
            )
            receipt["status"] = "failed"
            if finished is not None:
                finished(name, copy.deepcopy(event))
            raise FitError("singleton optimizer failed without retry", receipt) from error
        event.update(solved, elapsed_seconds=time.monotonic() - started)
        if finished is not None:
            finished(name, copy.deepcopy(event))
        alpha, beta = solved["coefficients"]
        a = _sigmoid(alpha + beta * (data["query"]["z"][query_known] - 0.5))
        result[key][query_known, :] = a[:, None]
    result["known_query"][:] = query_known[:, None]
    receipt["status"] = "complete"
    return result


def _positive_parts(positive):
    positive = np.asarray(positive, dtype=float)
    if positive.ndim < 1 or positive.shape[-1] != 7 or (not np.isfinite(positive).all()):
        raise ValueError("seven finite parent positive knots required")
    positive = np.maximum.accumulate(np.maximum(positive, 1.0), axis=-1)
    knots = np.r_[0.0, bank.POS_QS, 1.0]
    values = np.concatenate(
        (np.ones((*positive.shape[:-1], 1)), positive, positive[..., -1:]), axis=-1
    )
    atom = np.max(np.where(values <= 1.0, knots, 0.0), axis=-1)
    return (knots, values, atom)


def _inverse(knots, values, levels):
    upper = np.clip(np.searchsorted(knots, levels, side="right"), 1, len(knots) - 1)
    lower = upper - 1
    lo, hi = (
        np.take_along_axis(values, lower, axis=-1),
        np.take_along_axis(values, upper, axis=-1),
    )
    return lo + (hi - lo) * (levels - knots[lower]) / (knots[upper] - knots[lower])


def transform(p, positive, a, parent_q, known_query):
    parent_q = np.asarray(parent_q, dtype=float)
    known = np.asarray(known_query)
    if parent_q.ndim != 3 or parent_q.shape[-1] != 9 or (not parent_q.size):
        raise ValueError("parent grid must have shape (series,horizon,9)")
    if known.dtype != np.bool_ or known.shape != parent_q.shape[:-1]:
        raise ValueError("known_query must be an explicit matching boolean mask")
    if (
        not np.isfinite(parent_q).all()
        or (parent_q < 0).any()
        or (np.diff(parent_q, axis=-1) < 0).any()
    ):
        raise ValueError("parent quantiles must be finite, nonnegative and monotone")
    q = parent_q.copy()
    if not known.any():
        return q
    p, a = (np.asarray(p, dtype=float), np.asarray(a, dtype=float))
    if p.shape != known.shape or a.shape != known.shape:
        raise ValueError("occurrence and singleton mass dimensions differ")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid parent occurrence probabilities")
    if not np.isfinite(a[known]).all() or ((a[known] < 0) | (a[known] > 1)).any():
        raise ValueError("invalid fitted singleton probabilities")
    knots, values, parent_atom = _positive_parts(positive)
    if parent_atom.shape != known.shape:
        raise ValueError("parent positive-knot dimensions differ")
    if not np.array_equal(bank.hurdle_quantiles(p, positive), parent_q):
        raise ValueError("supplied parent grid does not replay exactly")
    active = known & (p > 0) & (parent_atom < 1) & (a != parent_atom)
    if active.any():
        probability, mass, old_mass = (p[active], a[active], parent_atom[active])
        level = np.divide(bank.QS - (1 - probability[:, None]), probability[:, None])
        level = np.clip(level, 0.0, 1.0)
        relative = np.divide(
            level - mass[:, None],
            1 - mass[:, None],
            out=np.zeros_like(level),
            where=mass[:, None] < 1,
        )
        tail_level = np.clip(old_mass[:, None] + (1 - old_mass[:, None]) * relative, 0.0, 1.0)
        new_q = _inverse(knots, values[active], tail_level)
        singleton_cdf = 1 - probability + probability * mass
        new_q = np.where(singleton_cdf[:, None] >= bank.QS, 1.0, new_q)
        zero_threshold = np.arange(9, 0, -1, dtype=float) / 10
        new_q = np.where(probability[:, None] <= zero_threshold, 0.0, new_q)
        q[active] = new_q
    if not np.isfinite(q).all() or (q < 0).any() or (np.diff(q, axis=-1) < 0).any():
        raise FloatingPointError("invalid transformed law")
    return q


def _check_action(values, shape):
    raw = np.asarray(values)
    if (
        raw.dtype != np.float64
        or raw.shape != shape
        or (not np.isfinite(raw).all())
        or (raw < 0).any()
    ):
        raise ValueError("independent float64 nonnegative point_action required")


@dataclass(frozen=True, slots=True)
class SingletonPair:
    horizon: int
    conditional_coefficients: tuple[float, float] | None
    intercept_coefficients: tuple[float, float] | None
    receipt: dict

    @classmethod
    def fit(
        cls,
        history,
        horizon,
        *,
        parent_receipt=None,
        cutoff_index=None,
        period_labels=None,
        available_at=None,
        decision_at=None,
        entered=None,
        finished=None,
    ):
        fitted = fit_pair(
            history,
            horizon,
            parent_receipt=parent_receipt,
            entered=entered,
            finished=finished,
            cutoff_index=cutoff_index,
            period_labels=period_labels,
            available_at=available_at,
            decision_at=decision_at,
        )
        receipt = copy.deepcopy(fitted["receipt"])
        if receipt["status"] == "parent_identity":
            coefficients = (None, None)
        elif receipt["status"] == "complete":
            if len(receipt["solves"]) != 2:
                raise ValueError("complete pair requires two source solve receipts")
            coefficients = tuple(
                (
                    tuple((float(value) for value in solved["coefficients"]))
                    for solved in receipt["solves"]
                )
            )
        else:
            raise ValueError("only a complete or parent-identity fit can be retained")
        return cls(int(horizon), *coefficients, receipt)

    def predict(self, history, parent: HurdleForecast, *, point_action) -> dict[str, np.ndarray]:
        if not isinstance(parent, HurdleForecast):
            raise TypeError("parent must be an issued HurdleForecast")
        x = checked(history)
        n = len(x)
        if parent.quantiles.shape != (n, self.horizon, 9):
            raise ValueError("parent cohort/horizon differs from fitted pair")
        _check_action(point_action, (n, self.horizon))
        state = _coordinate(x, self.horizon)
        known = np.repeat(state["known"][:, None], self.horizon, axis=1)
        if self.conditional_coefficients is None or parent.probability is None:
            known = np.zeros_like(known)
        output_q = {}
        for name, coefficients in zip(
            MODELS,
            (self.conditional_coefficients, self.intercept_coefficients),
            strict=True,
        ):
            if not known.any():
                q = transform(None, None, None, parent.quantiles, known)
            else:
                if coefficients is None:
                    raise ValueError("both fitted singleton heads must be complete")
                alpha, beta = coefficients
                a = np.full((n, self.horizon), np.nan)
                a[known] = np.repeat(
                    _sigmoid(alpha + beta * (state["z"][state["known"]] - 0.5)),
                    self.horizon,
                )
                q = transform(
                    parent.probability,
                    parent.positive_quantiles,
                    a,
                    parent.quantiles,
                    known,
                )
            q.setflags(write=False)
            output_q[name] = q
        return output_q

    def to_state(self) -> dict:
        return dict(
            version="singleton_pair_1",
            horizon=self.horizon,
            solver_mode="prestart002",
            conditional_coefficients=(
                None
                if self.conditional_coefficients is None
                else list(self.conditional_coefficients)
            ),
            intercept_coefficients=(
                None if self.intercept_coefficients is None else list(self.intercept_coefficients)
            ),
            receipt=copy.deepcopy(self.receipt),
        )
