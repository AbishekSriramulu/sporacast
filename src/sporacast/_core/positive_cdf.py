import hashlib
import math
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import features as parent
from .hurdle import _checked_feature_plan

MODEL_ORDER = ("conditional_positive_cdf", "intercept_positive_cdf")
THRESHOLD_LEVELS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
SOLVER_OPTIONS = dict(maxiter=150, maxfun=250, maxls=25, maxcor=10, ftol=1e-10, gtol=1e-06)
CHUNK_ROWS = 65536


class CDFError(RuntimeError):
    def __init__(self, message, receipt):
        super().__init__(message)
        self.receipt = deepcopy(receipt)


def _before_deadline(deadline):
    if math.isnan(float(deadline)) or time.monotonic() >= deadline:
        raise TimeoutError("positive-CDF deadline reached")


def _array(value, ndim, name):
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError("invalid finite " + name + " array")
    return result


def threshold_spec(target, weights):
    y = _array(target, 1, "positive target")
    b = _array(weights, 1, "positive weights")
    if (
        len(y) == 0
        or y.shape != b.shape
        or (y <= 0).any()
        or (b <= 0).any()
        or (not math.isclose(math.fsum(b), 1.0, rel_tol=0, abs_tol=2e-14))
    ):
        raise ValueError("invalid positive target or normalized weight mass")
    order = np.argsort(y, kind="stable")
    sorted_y, sorted_b = (y[order], b[order])
    starts = np.r_[0, np.flatnonzero(sorted_y[1:] != sorted_y[:-1]) + 1]
    unique = sorted_y[starts]
    masses = np.add.reduceat(sorted_b, starts)
    cumulative = np.cumsum(masses, dtype=np.float64)
    cumulative[-1] = 1.0
    selected = np.unique(np.searchsorted(cumulative, THRESHOLD_LEVELS, side="left"))
    values = unique[selected]
    h = cumulative[selected]
    clipped = np.clip(h, 1e-06, 1 - 1e-06)
    a0 = np.log(clipped) - np.log1p(-clipped)
    tail = (
        float(max(unique[-1], values[-1] + values[-1] - values[-2])) if len(values) >= 2 else None
    )
    tie_table = np.ascontiguousarray(np.column_stack((unique, masses)), dtype="<f8")
    return dict(
        values=values,
        tail=tail,
        a0=a0,
        masses=masses[selected],
        cdf=h,
        unique_count=int(len(unique)),
        table_sha256=hashlib.sha256(tie_table.tobytes()).hexdigest(),
    )


@dataclass(frozen=True)
class PreparedCDF:
    n_series: int
    horizon: int
    period: int
    focal_index: int
    training_origins: tuple
    target_end_indices: tuple
    origin_counts: tuple
    training_rows: int
    positive_rows: int
    positive_origins: int
    structural_reasons: tuple
    current_base: np.ndarray
    current_scale: np.ndarray
    positive_target: np.ndarray
    positive_weights: np.ndarray
    training_features: np.ndarray
    current_features: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    thresholds: np.ndarray
    a0: np.ndarray
    tail: float | None
    receipt: dict
    feature_plan: object | None = None

    @property
    def supported(self):
        return not self.structural_reasons


@dataclass(frozen=True)
class CDFModelState:
    model: str
    horizon: int
    period: int
    supported: bool
    structural_reasons: tuple[str, ...]
    thresholds: tuple[float, ...]
    tail: float | None
    feature_mean: tuple[float, ...]
    feature_std: tuple[float, ...]
    alpha: tuple[float, ...]
    beta: tuple[float, ...]
    feature_plan: object | None = None

    def __post_init__(self):
        object.__setattr__(
            self,
            "feature_plan",
            _checked_feature_plan(self.feature_plan, self.horizon, self.period),
        )
        if self.model not in MODEL_ORDER or self.horizon < 1 or self.period < 1:
            raise ValueError("unknown CDF model or invalid horizon/period")
        if self.supported:
            t = np.asarray(self.thresholds, dtype=np.float64)
            a = np.asarray(self.alpha, dtype=np.float64)
            b = np.asarray(self.beta, dtype=np.float64)
            if (
                self.structural_reasons
                or len(t) < 2
                or a.shape != t.shape
                or (b.shape != (10,))
                or (len(self.feature_mean) != 10)
                or (len(self.feature_std) != 10)
                or (
                    not all(
                        (
                            np.isfinite(v).all()
                            for v in (
                                t,
                                a,
                                b,
                                np.asarray(self.feature_mean),
                                np.asarray(self.feature_std),
                            )
                        )
                    )
                )
                or (t <= 0).any()
                or (np.diff(t) <= 0).any()
                or (np.diff(a) < 0).any()
                or (self.tail is None)
                or (not math.isfinite(self.tail))
                or (self.tail <= t[-1])
            ):
                raise ValueError("invalid fitted positive-CDF state")
            if self.model == MODEL_ORDER[1] and np.any(b != 0):
                raise ValueError("intercept arm cannot retain conditional slopes")
        elif not self.structural_reasons or self.thresholds or self.alpha or self.beta:
            raise ValueError("unsupported CDF state must be an explicit fallback")


def _frozen_state(prepared, model, alpha=(), beta=()):
    if not prepared.supported:
        return CDFModelState(
            model,
            prepared.horizon,
            prepared.period,
            False,
            prepared.structural_reasons,
            (),
            None,
            (),
            (),
            (),
            (),
            feature_plan=prepared.feature_plan,
        )
    return CDFModelState(
        model,
        prepared.horizon,
        prepared.period,
        True,
        (),
        tuple((float(v) for v in prepared.thresholds)),
        prepared.tail,
        tuple((float(v) for v in prepared.feature_mean)),
        tuple((float(v) for v in prepared.feature_std)),
        tuple((float(v) for v in alpha)),
        tuple((float(v) for v in beta)),
        feature_plan=prepared.feature_plan,
    )


def _adaptive_basis(data, rows):
    basis = _array(data["cdf_basis"], 2, "adaptive CDF basis")
    if basis.shape != (rows, 10) or len(data["base_names"]) != data["base"].shape[1]:
        raise ValueError("adaptive CDF basis/schema mismatch")
    return basis


def prepare(history, horizon, period, *, feature_plan=None, _feature_cache=None):
    if (
        isinstance(horizon, bool)
        or isinstance(period, bool)
        or (not isinstance(horizon, (int, np.integer)))
        or (not isinstance(period, (int, np.integer)))
        or (horizon < 1)
        or (period < 1)
    ):
        raise ValueError("positive integer horizon and period required")
    horizon, period = (int(horizon), int(period))
    plan = _checked_feature_plan(feature_plan, horizon, period)
    options = {} if plan is None else {"feature_plan": plan}
    if _feature_cache is not None:
        options["_feature_cache"] = _feature_cache
    x = parent.checked(history)
    data = parent.training_matrix(x, horizon, period, **options)
    current = parent.features(x, horizon, period, **options)
    current_base = current["base"]
    current_scale = _array(current["scale"], 1, "current scale")
    if (
        current_base.ndim != 2
        or current_base.shape[0] != x.shape[0] * horizon
        or (current_scale.shape != (x.shape[0] * horizon,))
        or (current_scale <= 0).any()
    ):
        raise ValueError("current feature/scale shape mismatch")
    current_basis = _adaptive_basis(current, x.shape[0] * horizon)
    origins = tuple((int(u) for u in data["origins"]))
    ends = tuple((int(u) for u in data["target_end_indices"]))
    legal = set((int(u) for u in parent.inner_origins(x.shape[1], horizon)))
    if (
        len(set(origins)) != len(origins)
        or origins != tuple(sorted(origins))
        or (not set(origins).issubset(legal))
        or (len(ends) != len(origins))
    ):
        raise ValueError("admitted origin index/count mismatch")
    raw = _array(data.get("raw_y", np.array([])), 1, "raw targets")
    if (raw < 0).any():
        raise ValueError("negative training count")
    origin_counts = []
    for u, end in zip(origins, ends):
        if end != u + horizon or end >= x.shape[1] - 1:
            raise ValueError("target-end count/timing mismatch")
        prefix = x[:, : u + 1]
        truth = x[:, u + 1 : u + horizon + 1]
        if truth.shape[1] != horizon:
            raise ValueError("incomplete inner target window")
        eligible = np.isfinite(prefix[:, -1]) & np.isfinite(truth).all(axis=1)
        eligible &= np.isfinite(prefix).sum(axis=1) >= max(8, 2 * horizon)
        y = truth[eligible].reshape(-1).astype(np.float32)
        if not eligible.any() or len(y) != horizon * int(eligible.sum()):
            raise ValueError("empty or inconsistent admitted origin count")
        origin_counts.append(
            dict(
                origin=u,
                target_end=end,
                eligible_series=int(eligible.sum()),
                eligible_rows=int(len(y)),
                positive_rows=int(np.count_nonzero(y > 0)),
            )
        )
    active = raw > 0
    positives = int(active.sum())
    if (
        sum((r["eligible_rows"] for r in origin_counts)) != len(raw)
        or sum((r["positive_rows"] for r in origin_counts)) != positives
    ):
        raise ValueError("replayed eligible/positive row count mismatch")
    positive_origins = sum((r["positive_rows"] > 0 for r in origin_counts))
    reasons = []
    if len(origins) < 8:
        reasons.append("fewer than eight strictly matured origins")
    if positives < 512:
        reasons.append("fewer than512 positive rows")
    if positive_origins < 8:
        reasons.append("fewer than eight origins with positive rows")
    positive_target = positive_weights = np.empty(0, dtype=np.float64)
    training_features = np.empty((0, 10), dtype=np.float64)
    current_features = np.zeros_like(current_basis)
    mu = sigma = np.zeros(10, dtype=np.float64)
    thresholds = a0 = np.empty(0, dtype=np.float64)
    tail = None
    spec = None
    weight_mass = 0.0
    if len(raw):
        target = _array(data["normalized_y"], 1, "normalized targets")
        weight = _array(data["origin_weight"], 1, "origin weights")
        base = _array(data["base"], 2, "training base")
        if (
            target.shape != raw.shape
            or weight.shape != raw.shape
            or base.shape != (len(raw), current_base.shape[1])
            or (target < 0).any()
            or (weight <= 0).any()
        ):
            raise ValueError("canonical training array/weight mismatch")
        if plan is not None and tuple(data["base_names"]) != tuple(current["base_names"]):
            raise ValueError("training/current CDF feature names differ")
        if positives:
            positive_target = target[active]
            if (positive_target <= 0).any():
                raise ValueError("positive normalized target underflow")
            weight_mass = math.fsum(weight[active])
            positive_weights = weight[active] / weight_mass
            spec = threshold_spec(positive_target, positive_weights)
            thresholds, a0, tail = (spec["values"], spec["a0"], spec["tail"])
            if len(thresholds) < 2:
                reasons.append("fewer than two distinct selected thresholds")
            basis = _adaptive_basis(data, len(raw))[active]
            mu = np.sum(positive_weights[:, None] * basis, axis=0, dtype=np.float64)
            variance = np.sum(
                positive_weights[:, None] * (basis - mu) ** 2, axis=0, dtype=np.float64
            )
            sigma = np.sqrt(variance)
            valid = sigma > 1e-12
            training_features = np.zeros_like(basis)
            training_features[:, valid] = np.clip(
                (basis[:, valid] - mu[valid]) / sigma[valid], -8, 8
            )
            current_features[:, valid] = np.clip(
                (current_basis[:, valid] - mu[valid]) / sigma[valid], -8, 8
            )
    if not positives:
        reasons.append("fewer than two distinct selected thresholds")
    if not np.isfinite(training_features).all() or not np.isfinite(current_features).all():
        raise ValueError("nonfinite standardized CDF features")
    receipt = dict(
        version="positive_cdf_006",
        n_series=int(x.shape[0]),
        horizon=horizon,
        period=period,
        focal_index=int(x.shape[1] - 1),
        training_origins=list(origins),
        target_end_indices=list(ends),
        origin_counts=origin_counts,
        training_rows=int(len(raw)),
        positive_rows=positives,
        positive_origins=int(positive_origins),
        structural_reasons=list(reasons),
        threshold_levels=THRESHOLD_LEVELS.tolist(),
        thresholds=thresholds.tolist(),
        tail=tail,
        a0=a0.tolist(),
        positive_parent_weight_mass=weight_mass,
        normalized_positive_weight_sum=math.fsum(positive_weights),
        feature_mean=mu.tolist(),
        feature_std=sigma.tolist(),
        constant_feature_columns=np.flatnonzero(sigma <= 1e-12).tolist(),
        feature_count=10,
        point_rule="own unconditional q50",
    )
    if plan is not None:
        receipt.update(feature_plan=plan.to_dict(), base_feature_names=list(current["base_names"]))
    if spec is not None:
        receipt.update(
            threshold_tied_masses=spec["masses"].tolist(),
            threshold_cumulative_masses=spec["cdf"].tolist(),
            distinct_positive_targets=spec["unique_count"],
            complete_tie_table_sha256=spec["table_sha256"],
        )
    return PreparedCDF(
        int(x.shape[0]),
        horizon,
        period,
        int(x.shape[1] - 1),
        origins,
        ends,
        tuple(origin_counts),
        int(len(raw)),
        positives,
        int(positive_origins),
        tuple(reasons),
        current_base,
        current_scale,
        positive_target,
        positive_weights,
        training_features,
        current_features,
        mu,
        sigma,
        thresholds,
        a0,
        tail,
        receipt,
        feature_plan=plan,
    )


class OrderedObjective:
    def __init__(
        self, features, target, weights, thresholds, a0, conditional, *, deadline=math.inf
    ):
        self.features = _array(features, 2, "CDF features")
        self.target = _array(target, 1, "CDF target")
        self.weights = _array(weights, 1, "CDF weights")
        self.thresholds = _array(thresholds, 1, "CDF thresholds")
        self.a0 = _array(a0, 1, "CDF centers")
        self.k = len(self.thresholds)
        self.d = self.features.shape[1]
        self.conditional = bool(conditional)
        self.deadline = float(deadline)
        self.evaluations = 0
        self.last_parameters = self.last_loss = self.last_gradient = None
        if (
            self.k < 1
            or len(self.target) == 0
            or self.target.shape != self.weights.shape
            or (self.features.shape[0] != len(self.target))
            or (self.a0.shape != self.thresholds.shape)
            or (np.diff(self.thresholds) <= 0).any()
            or (self.target <= 0).any()
            or (self.weights <= 0).any()
            or (not math.isclose(math.fsum(self.weights), 1.0, rel_tol=0, abs_tol=2e-14))
        ):
            raise ValueError("invalid ordered objective inputs")

    def value_gradient(self, parameters):
        _before_deadline(self.deadline)
        theta = _array(parameters, 1, "optimizer parameters")
        if len(theta) != self.k + (self.d if self.conditional else 0):
            raise ValueError("optimizer parameter shape mismatch")
        self.evaluations += 1
        if self.evaluations > SOLVER_OPTIONS["maxfun"]:
            raise RuntimeError("fixed250 objective-evaluation limit reached")
        alpha = np.cumsum(theta[: self.k])
        beta = theta[self.k :] if self.conditional else np.zeros(self.d)
        loss = 0.0
        g_alpha = np.zeros(self.k)
        g_beta = np.zeros(self.d)
        for start in range(0, len(self.target), CHUNK_ROWS):
            _before_deadline(self.deadline)
            stop = min(start + CHUNK_ROWS, len(self.target))
            z = self.features[start:stop]
            labels = self.target[start:stop, None] <= self.thresholds[None, :]
            eta = alpha[None, :] - (z @ beta)[:, None]
            term = np.logaddexp(0.0, np.where(labels, -eta, eta))
            residual = np.where(labels, -expit(-eta), expit(eta))
            weighted = self.weights[start:stop, None] * residual
            loss += float(np.sum(self.weights[start:stop, None] * term, dtype=np.float64)) / self.k
            g_alpha += np.sum(weighted, axis=0, dtype=np.float64) / self.k
            if self.conditional:
                g_beta -= z.T @ np.sum(weighted, axis=1, dtype=np.float64) / self.k
        centered = alpha - self.a0
        loss += 0.005 * float(beta @ beta) + 0.0005 / self.k * float(centered @ centered)
        g_alpha += 0.001 / self.k * centered
        g_beta += 0.01 * beta
        g_c = np.cumsum(g_alpha[::-1])[::-1]
        gradient = np.r_[g_c, g_beta] if self.conditional else g_c
        if not math.isfinite(loss) or not np.isfinite(gradient).all():
            raise ValueError("nonfinite CDF objective or gradient")
        _before_deadline(self.deadline)
        self.last_parameters = theta.copy()
        self.last_loss = float(loss)
        self.last_gradient = gradient.copy()
        return (float(loss), gradient)


def projected_gradient_norm(parameters, gradient, cutpoints):
    theta = _array(parameters, 1, "projected parameters")
    g = _array(gradient, 1, "projected gradient").copy()
    if theta.shape != g.shape or not 1 <= cutpoints <= len(theta):
        raise ValueError("projected-gradient shape mismatch")
    active = np.flatnonzero(theta[1:cutpoints] == 0) + 1
    g[active] = np.minimum(g[active], 0.0)
    return float(np.max(np.abs(g)))


def inverse_cdf(probabilities, thresholds, tail, levels):
    c = _array(probabilities, 2, "cutpoint probabilities")
    t = _array(thresholds, 1, "support thresholds")
    u = _array(levels, 2, "conditional levels")
    if (
        c.shape[1] != len(t)
        or len(t) == 0
        or c.shape[0] != u.shape[0]
        or (t <= 0).any()
        or (np.diff(t) <= 0).any()
        or (not math.isfinite(float(tail)))
        or (tail <= t[-1])
        or ((c < 0) | (c > 1)).any()
        or (np.diff(c, axis=1) < 0).any()
        or ((u < 0) | (u > 1)).any()
    ):
        raise ValueError("invalid monotone CDF/support/level contract")
    probabilities_with_ends = np.column_stack((np.zeros(len(c)), c, np.ones(len(c))))
    values = np.r_[0.0, t, float(tail)]
    upper = np.argmax(probabilities_with_ends[:, None, :] >= u[:, :, None], axis=2)
    lower = np.maximum(upper - 1, 0)
    hi = np.take_along_axis(probabilities_with_ends, upper, axis=1)
    lo = np.take_along_axis(probabilities_with_ends, lower, axis=1)
    positive = u > 0
    if ((hi - lo)[positive] <= 0).any():
        raise ValueError("nonpositive generalized-inverse interpolation mass")
    fraction = np.divide(u - lo, hi - lo, out=np.zeros_like(u), where=positive)
    result = values[lower] + fraction * (values[upper] - values[lower])
    result[~positive] = 0.0
    return result


def hurdle_cdf_quantiles(probability, conditional_cdf, thresholds, tail, scale):
    p = np.asarray(probability, dtype=np.float64)
    c = _array(conditional_cdf, 2, "conditional CDF")
    s = _array(scale, 1, "positive-law scale")
    if (
        p.ndim < 1
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or (c.shape[0] != p.size)
        or (s.shape != (p.size,))
        or (s <= 0).any()
    ):
        raise ValueError("invalid occurrence/positive-law shape or support")
    flat_p = p.reshape(-1, 1)
    tau = np.arange(1, 10, dtype=float) / 10
    complement = np.arange(9, 0, -1, dtype=float) / 10
    positive = flat_p > complement[None, :]
    u = np.divide(flat_p - complement, flat_p, out=np.zeros((p.size, 9)), where=positive)
    u = np.where(flat_p == 1.0, tau, u)
    z = inverse_cdf(c, thresholds, tail, u)
    q = np.where(positive, np.maximum(1.0, s[:, None] * z), 0.0)
    if not np.isfinite(q).all() or (q < 0).any() or (np.diff(q, axis=1) < 0).any():
        raise ValueError("invalid composed hurdle CDF quantiles")
    return q.reshape(*p.shape, 9)


def fit_predict_pair(
    prepared,
    occurrence_probability,
    parent_hurdle_quantiles,
    *,
    fit_event: Callable,
    deadline,
    return_states=False,
):
    _before_deadline(deadline)
    if not isinstance(prepared, PreparedCDF) or not callable(fit_event):
        raise ValueError("prepared CDF and durable fit callback required")
    parent_q = _array(parent_hurdle_quantiles, 3, "parent hurdle quantiles")
    shape = (prepared.n_series, prepared.horizon)
    if (
        parent_q.shape != (*shape, 9)
        or (parent_q < 0).any()
        or (np.diff(parent_q, axis=2) < 0).any()
    ):
        raise ValueError("invalid complete parent hurdle forecast")
    receipt = deepcopy(prepared.receipt)
    receipt.update(
        model_order=list(MODEL_ORDER),
        physical_fits=[],
        physical_fit_count=0,
        new_optimizer_count=0,
        fallback=None,
    )
    states = {}
    if not prepared.supported:
        receipt["fallback"] = list(prepared.structural_reasons)
        output = {name: (parent_q[:, :, 4].copy(), parent_q.copy()) for name in MODEL_ORDER}
        states = {name: _frozen_state(prepared, name) for name in MODEL_ORDER}
        return (output, receipt, states) if return_states else (output, receipt)
    p = _array(occurrence_probability, 2, "occurrence probability")
    if p.shape != shape or ((p < 0) | (p > 1)).any():
        raise ValueError("occurrence probability must have exact[N,H] shape")
    output = {}
    for index, name in enumerate(MODEL_ORDER):
        _before_deadline(deadline)
        conditional = index == 0
        k = len(prepared.thresholds)
        initial = np.r_[prepared.a0[0], np.diff(prepared.a0)]
        if conditional:
            initial = np.r_[initial, np.zeros(10)]
        started = time.monotonic()
        optimizer_deadline = min(float(deadline), started + 25.0)
        objective = OrderedObjective(
            prepared.training_features,
            prepared.positive_target,
            prepared.positive_weights,
            prepared.thresholds,
            prepared.a0,
            conditional,
            deadline=optimizer_deadline,
        )
        initial_loss, _ = objective.value_gradient(initial)
        attempt = dict(
            model=name,
            status="started",
            attempt_index=index + 1,
            optimizer="L-BFGS-B",
            settings=dict(SOLVER_OPTIONS),
            start_monotonic=started,
            deadline_monotonic=optimizer_deadline,
            initial_objective=initial_loss,
            conditional_slope=conditional,
            training_rows=prepared.training_rows,
            positive_rows=prepared.positive_rows,
            positive_origins=prepared.positive_origins,
            thresholds=prepared.thresholds.tolist(),
            a0=prepared.a0.tolist(),
            feature_mean=prepared.feature_mean.tolist(),
            feature_std=prepared.feature_std.tolist(),
            normalized_positive_weight_sum=math.fsum(prepared.positive_weights),
            origin_counts=deepcopy(list(prepared.origin_counts)),
        )
        receipt["physical_fits"].append(attempt)
        receipt["physical_fit_count"] += 1
        receipt["new_optimizer_count"] += 1
        try:
            fit_event(deepcopy(attempt) | {"event": "entered"})
            bounds = [(None, None)] + [(0.0, None)] * (k - 1)
            if conditional:
                bounds += [(None, None)] * 10
            result = minimize(
                objective.value_gradient,
                initial,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=dict(SOLVER_OPTIONS),
                callback=lambda unused: _before_deadline(optimizer_deadline),
            )
            _before_deadline(optimizer_deadline)
            theta = _array(result.x, 1, "fitted parameters")
            if not bool(result.success):
                raise RuntimeError("fixed optimizer did not converge: " + str(result.message))
            if theta.shape != initial.shape or (theta[1:k] < 0).any():
                raise ValueError("invalid ordered optimizer parameters")
            if np.array_equal(theta, objective.last_parameters):
                loss, gradient = (objective.last_loss, objective.last_gradient)
            else:
                loss, gradient = objective.value_gradient(theta)
            pg = projected_gradient_norm(theta, gradient, k)
            if loss > initial_loss + 1e-10 or pg > 0.0001:
                raise RuntimeError("fixed objective/projected-gradient acceptance failed")
            alpha = np.cumsum(theta[:k])
            beta = theta[k:] if conditional else np.zeros(10)
            states[name] = _frozen_state(prepared, name, alpha, beta)
            attempt.update(
                status="success",
                objective=float(loss),
                projected_gradient_norm=pg,
                iterations=int(result.nit),
                optimizer_evaluations=int(result.nfev),
                evaluations=int(objective.evaluations),
                message=str(result.message),
                alpha=alpha.tolist(),
                beta=beta.tolist(),
                wall_seconds=time.monotonic() - started,
            )
            fit_event(deepcopy(attempt) | {"event": "completed"})
        except Exception as exc:
            attempt.update(
                status="failed",
                evaluations=int(objective.evaluations),
                wall_seconds=time.monotonic() - started,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            try:
                fit_event(deepcopy(attempt) | {"event": "failed"})
            except Exception as log_error:
                attempt["failure_log_error"] = str(log_error)
            raise CDFError(name + " failed: " + str(exc), receipt) from exc
        try:
            _before_deadline(deadline)
            conditional_cdf = expit(alpha[None, :] - (prepared.current_features @ beta)[:, None])
            quantiles = hurdle_cdf_quantiles(
                p,
                conditional_cdf,
                prepared.thresholds,
                prepared.tail,
                prepared.current_scale,
            )
            output[name] = (quantiles[:, :, 4].copy(), quantiles)
            _before_deadline(deadline)
        except Exception as exc:
            raise CDFError(name + " output failed: " + str(exc), receipt) from exc
    return (output, receipt, states) if return_states else (output, receipt)
