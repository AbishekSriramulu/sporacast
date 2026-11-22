from __future__ import annotations

import hashlib
import math
from copy import deepcopy
from dataclasses import dataclass

import numpy as np

FEATURE_COUNT = 120
HEADS = tuple(range(1, 10))
NONMEDIAN_HEADS = (0, 1, 2, 3, 5, 6, 7, 8)
ROUNDS = 100
PARAMETERS = dict(
    objective="quantile",
    num_leaves=31,
    max_depth=5,
    learning_rate=0.04,
    min_data_in_leaf=256,
    lambda_l2=1.0,
    max_bin=127,
    seed=20260912,
    data_random_seed=20260912,
    feature_fraction=1.0,
    bagging_fraction=1.0,
    bagging_freq=0,
    num_threads=8,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    feature_pre_filter=False,
    device_type="cpu",
)


def numeric_hash(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def exact_masses(weights):
    w = np.asarray(weights)
    if w.ndim != 1 or not len(w) or (not np.isfinite(w).all()) or (w <= 0).any():
        raise ValueError("positive finite original binary64 masses required")
    ratios = [float(v).as_integer_ratio() for v in w]
    exponents = [den.bit_length() - 1 for _, den in ratios]
    exponent = max(exponents)
    masses = [num << exponent - power for (num, _), power in zip(ratios, exponents, strict=True)]
    return (masses, sum(masses))


def weighted_quantile(values, weights, head, *, prepared=None):
    v, w = (np.asarray(values), np.asarray(weights))
    if (
        v.ndim != 1
        or v.shape != w.shape
        or (not np.isfinite(v).all())
        or (not isinstance(head, (int, np.integer)))
        or isinstance(head, bool)
        or (not 1 <= head <= 9)
    ):
        raise ValueError("finite response and fixed integer decile index required")
    masses, total = exact_masses(w) if prepared is None else prepared
    order = np.argsort(v, kind="stable")
    tau = float(head / 10)
    numerator, denominator = tau.as_integer_ratio()
    cumulative, threshold = (0, numerator * total)
    for rank, index in enumerate(order):
        cumulative += masses[int(index)]
        if denominator * cumulative >= threshold:
            lower = float(v[index])
            equality = denominator * cumulative == threshold
            upper = float(v[order[rank + 1]]) if equality else lower
            constant = min(max(0.0, lower), upper)
            below = sum((masses[i] for i in range(len(v)) if v[i] < constant))
            equal = sum((masses[i] for i in range(len(v)) if v[i] == constant))
            return dict(
                constant=constant,
                interval=[lower, upper],
                exact_boundary_equality=equality,
                rank_at_lower=rank,
                head=int(head),
                score_tau_float64=tau,
                exact_tau_numerator=str(numerator),
                exact_tau_denominator=str(denominator),
                exact_total_mass=str(total),
                exact_below_chosen_mass=str(below),
                exact_equal_chosen_mass=str(equal),
            )
    raise ArithmeticError("positive mass quantile search did not terminate")


def native_weights(scales):
    s = np.asarray(scales, dtype=np.float64)
    if s.ndim != 1 or not len(s) or (not np.isfinite(s).all()) or (s <= 0).any():
        raise ValueError("finite positive original scales required")
    scaled = s / np.max(s)
    w = scaled * (len(s) / math.fsum(scaled))
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ArithmeticError("native mean-one mass normalization under/overflow")
    return w


def pooled_native(residuals, scales):
    e, s = (np.asarray(residuals), np.asarray(scales))
    if e.ndim != 2 or e.shape != (len(s), 9) or (not np.isfinite(e).all()):
        raise ValueError("complete nine-head signed residual rows required")
    prepared = exact_masses(s)
    records = [weighted_quantile(e[:, j], s, j + 1, prepared=prepared) for j in range(9)]
    return dict(
        constants=np.array([r["constant"] for r in records]),
        normalized_weights=native_weights(s),
        trace=dict(
            rows=len(s),
            heads=records,
            control_mass="original scales; common a cancels",
            original_scale_sha256=numeric_hash(s),
            residual_float64_sha256=numeric_hash(e),
            exact_mass_comparison="binary64 integer ratios for scales and scorer tau",
            tie_rule="nearest zero within exact empirical minimizer interval",
        ),
    )


def pooled_scaled9(residuals, scales):
    e, s = (np.asarray(residuals), np.asarray(scales))
    if (
        e.dtype != np.float64
        or s.dtype != np.float64
        or e.ndim != 2
        or (s.ndim != 1)
        or (not len(s))
        or (e.shape != (len(s), 9))
        or (not np.isfinite(e).all())
        or (not np.isfinite(s).all())
        or (s < 1).any()
    ):
        raise ValueError("complete float64 residuals and original scales >=1 required")
    weights = np.ones(len(s), dtype=np.float64)
    prepared = ([1] * len(s), len(s))
    records = [weighted_quantile(e[:, j], weights, j + 1, prepared=prepared) for j in range(9)]
    return dict(
        constants=np.array([r["constant"] for r in records]),
        normalized_weights=weights,
        trace=dict(
            rows=len(s),
            heads=records,
            training_objective="scaled_crps9",
            saved_score_key="scaled_wis",
            control_mass="uniform original base row mass; common a cancels",
            fitting_weight_rule="a*t/s with t=s; mean-one weights are exactly one",
            original_scale_sha256=numeric_hash(s),
            residual_float64_sha256=numeric_hash(e),
            requested_weights_sha256=numeric_hash(weights),
            exact_mass_comparison="integer unit masses and exact binary64 scorer tau",
            tie_rule="nearest zero within exact empirical minimizer interval",
        ),
    )


def residual(y, quantiles, scale):
    y, q, s = (np.asarray(y), np.asarray(quantiles), np.asarray(scale))
    if (
        y.ndim != 2
        or q.shape != (*y.shape, 9)
        or s.shape != (len(y),)
        or (not np.isfinite(y).all())
        or (y < 0).any()
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
        or (not np.isfinite(s).all())
        or (s < 1).any()
    ):
        raise ValueError(
            "complete targets, protected ordered quantiles and original scales required"
        )
    e = ((y[..., None] - q) / s[:, None, None]).reshape(-1, 9)
    if not np.isfinite(e).all():
        raise ArithmeticError("nonfinite signed quantile residual")
    return e


def apply(quantiles, scale, correction):
    q, s, f = (np.asarray(quantiles), np.asarray(scale), np.asarray(correction))
    if (
        q.ndim != 3
        or q.shape[-1] != 9
        or s.shape != (len(q),)
        or (f.shape not in (q.shape, (9,)))
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=-1) < 0).any()
        or (not np.isfinite(s).all())
        or (s < 1).any()
        or (not np.isfinite(f).all())
    ):
        raise ValueError("protected quantiles, original scale and nine corrections required")
    raw = q + s[:, None, None] * f
    if not np.isfinite(raw).all():
        raise ArithmeticError("unprojected quantile overflow")
    clipped = np.maximum(0.0, raw)
    ordered = np.sort(clipped, axis=-1)
    return (
        ordered,
        dict(
            negative_raw_heads=int(np.sum(raw < 0)),
            rows_crossed_before_sort=int(np.sum(np.any(np.diff(clipped, axis=-1) < 0, axis=-1))),
            head_values_moved_by_sort=int(np.sum(ordered != clipped)),
            protected_zero_heads_activated=int(np.sum((q == 0) & (ordered > 0))),
            new_zero_heads=int(np.sum((q > 0) & (ordered == 0))),
            zero_heads_after_sort=int(np.sum(ordered == 0)),
        ),
    )


def fit_head(x, residuals, weights, head, initial, *, mode="native"):
    import lightgbm as lgb

    x, e, w = (np.asarray(x), np.asarray(residuals), np.asarray(weights))
    if mode not in ("native", "scaled9"):
        raise ValueError("mode must be native or scaled9")
    if mode == "scaled9" and (
        w.dtype != np.float64 or w.ndim != 1 or (not len(w)) or (not (w == 1).all())
    ):
        raise ValueError("scaled objective requires explicit float64 unit weights")
    if (
        x.shape != (len(e), FEATURE_COUNT)
        or e.ndim != 1
        or w.shape != e.shape
        or (not np.isfinite(x).all())
        or (not np.isfinite(e).all())
        or (not np.isfinite(w).all())
        or (w <= 0).any()
        or (not np.isfinite(initial))
        or (not 1 <= head <= 9)
    ):
        raise ValueError("finite complete fixed-head training arrays required")
    tau = head / 10
    parameters = dict(PARAMETERS, alpha=tau, boost_from_average=False)
    score = np.full(len(e), initial, dtype=np.float64)
    dataset = lgb.Dataset(
        x, label=e, weight=w, init_score=score, free_raw_data=False, params=parameters
    )
    dataset.construct()
    labels, native_w = (dataset.get_label(), dataset.get_weight())
    implicit = native_w is None
    effective_w = np.ones(len(e), dtype=np.float32) if implicit else native_w
    if (
        not np.isfinite(labels).all()
        or not np.isfinite(effective_w).all()
        or (effective_w <= 0).any()
    ):
        raise ArithmeticError("native label/weight overflow or lost positive mass")
    if not np.array_equal(dataset.get_init_score(), score):
        raise ArithmeticError("explicit float64 control initialization changed")
    model = lgb.train(parameters, dataset, num_boost_round=ROUNDS)
    trace = dict(
        head=int(head),
        tau=tau,
        native_alpha_float32=float(np.float32(tau)),
        parameters=parameters,
        initial_constant=float(initial),
        requested_boosting_rounds=ROUNDS,
        actual_boosting_iterations=model.current_iteration(),
        native_label_dtype=str(labels.dtype),
        native_weight_dtype=str(effective_w.dtype),
        native_weight_implicit_ones=implicit,
        native_label_max_abs_rounding=float(np.max(np.abs(labels - e))),
        native_weight_max_abs_rounding=float(np.max(np.abs(effective_w - w))),
        native_label_sha256=numeric_hash(labels),
        native_weight_sha256=numeric_hash(effective_w),
        residual_float64_sha256=numeric_hash(e),
        requested_weights_sha256=numeric_hash(w),
        features_sha256=numeric_hash(x),
        initial_score_sha256=numeric_hash(score),
        requested_weight_sum=math.fsum(w),
        native_weight_sum=math.fsum(effective_w),
        native_leaf_renewal="LightGBM weighted interpolated percentile; no exact penalized quantile claim",
        lightgbm_version=lgb.__version__,
        early_stopping_callback_used=False,
        native_growth_may_stop_without_a_split=True,
    )
    if mode == "scaled9":
        trace.update(
            training_objective="scaled_crps9",
            saved_score_key="scaled_wis",
            fitting_weight_rule="uniform original base mass; mean-one unit weights",
            coordinate_scale_equals_evaluation_scale=True,
        )
    return dict(model_text=model.model_to_string(), trace=trace)


def predict_head(model_text, pooled_residual, x):
    import lightgbm as lgb

    values = np.asarray(x)
    if values.ndim != 2 or values.shape[1] != FEATURE_COUNT or (not np.isfinite(values).all()):
        raise ValueError("finite 120-column issue features required")
    booster = lgb.Booster(model_str=model_text)
    result = booster.predict(values, raw_score=True, num_threads=8) + pooled_residual
    if not np.isfinite(result).all():
        raise ArithmeticError("nonfinite correction")
    return result


@dataclass(frozen=True)
class IssuedQuantileForecast:
    point: np.ndarray
    quantiles: np.ndarray
    receipt: dict

    def __post_init__(self):
        for name in ("point", "quantiles"):
            value = np.array(getattr(self, name), dtype=np.float64, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "receipt", deepcopy(self.receipt))


class IssuedQuantiles:
    state_version = "issued_quantiles_1"

    def __init__(self, *, mode: str):
        if mode not in ("native", "scaled9"):
            raise ValueError("mode must be native or scaled9")
        self.mode = mode
        self.constants_ = None
        self.model_texts_ = None
        self.receipt_ = None

    def fit(self, design, residual_rows, scale_rows):
        x = np.asarray(design)
        e = np.asarray(residual_rows)
        s = np.asarray(scale_rows)
        if (
            x.dtype != np.float64
            or e.dtype != np.float64
            or s.dtype != np.float64
            or (e.ndim != 2)
            or (not len(e))
            or (e.shape[1] != 9)
            or (x.shape != (len(e), FEATURE_COUNT))
            or (s.shape != (len(e),))
            or (not np.isfinite(x).all())
            or (not np.isfinite(e).all())
            or (not np.isfinite(s).all())
            or (s < 1).any()
        ):
            raise ValueError("complete float64 120-column residual fitting rows required")
        pooled = pooled_native(e, s) if self.mode == "native" else pooled_scaled9(e, s)
        constants = pooled["constants"]
        weights = pooled["normalized_weights"]
        def fit_one(head):
            return fit_head(x, e[:, head - 1], weights, head, constants[head - 1], mode=self.mode)

        fitted = [fit_one(head) for head in HEADS]
        self.constants_ = constants.copy()
        self.model_texts_ = tuple((item["model_text"] for item in fitted))
        self.receipt_ = dict(
            mode=self.mode,
            row_count=len(e),
            feature_count=FEATURE_COUNT,
            head_order=list(HEADS),
            constants=constants.tolist(),
            pooled=pooled["trace"],
            fitted_heads=[item["trace"] for item in fitted],
        )
        return self

    def predict(self, design, issued_quantiles, scale, point):
        if self.model_texts_ is None or self.constants_ is None:
            raise RuntimeError("nine quantile heads must be fitted or restored")
        x, q, s, p = map(np.asarray, (design, issued_quantiles, scale, point))
        if (
            x.dtype != np.float64
            or q.dtype != np.float64
            or s.dtype != np.float64
            or (p.dtype != np.float64)
            or (q.ndim != 3)
            or (q.shape[-1] != 9)
            or (not q.size)
            or (p.shape != q.shape[:2])
            or (s.shape != (len(q),))
            or (x.shape != (p.size, FEATURE_COUNT))
            or (not np.isfinite(x).all())
            or (not np.isfinite(q).all())
            or (q < 0).any()
            or (np.diff(q, axis=-1) < 0).any()
            or (not np.isfinite(s).all())
            or (s < 1).any()
            or (not np.isfinite(p).all())
            or (p < 0).any()
            or (not np.array_equal(p, q[..., 4]))
        ):
            raise ValueError("complete issued design and exact own q50 point required")
        normalized_law = (q[..., NONMEDIAN_HEADS] / s[:, None, None]).reshape(-1, 8)
        if (
            not np.array_equal(x[:, 112:], normalized_law)
            or not np.array_equal(x[:, 110], (p / s[:, None]).reshape(-1))
            or (
                not np.array_equal(
                    x[:, 111],
                    np.tile(np.arange(1, p.shape[1] + 1) / p.shape[1], len(p)),
                )
            )
        ):
            raise ValueError("120-column own-issued law/point/lead coordinates disagree")
        correction = np.column_stack(
            [predict_head(self.model_texts_[j], self.constants_[j], x) for j in range(9)]
        ).reshape(q.shape)
        adjusted, projection = apply(q, s, correction)
        return IssuedQuantileForecast(
            point=p,
            quantiles=adjusted,
            receipt=dict(mode=self.mode, head_order=list(HEADS), projection=projection),
        )

    def to_state(self):
        if self.model_texts_ is None or self.constants_ is None:
            raise RuntimeError("nine quantile heads must be fitted or restored")
        return dict(
            state_version=self.state_version,
            mode=self.mode,
            head_order=list(HEADS),
            feature_count=FEATURE_COUNT,
            constants=self.constants_.tolist(),
            model_texts=list(self.model_texts_),
            receipt=deepcopy(self.receipt_),
        )

    @classmethod
    def from_state(cls, state):
        if not isinstance(state, dict):
            raise ValueError("JSON model-text state required")
        if (
            state.get("state_version") != cls.state_version
            or state.get("head_order") != list(HEADS)
            or state.get("feature_count") != FEATURE_COUNT
            or (not isinstance(state.get("model_texts"), list))
            or (len(state["model_texts"]) != 9)
            or any((not isinstance(text, str) or not text for text in state["model_texts"]))
        ):
            raise ValueError("incomplete or incompatible nine-head state")
        constants = np.asarray(state.get("constants"), dtype=np.float64)
        if constants.shape != (9,) or not np.isfinite(constants).all():
            raise ValueError("finite nine-head initializer state required")
        model = cls(mode=state.get("mode"))
        model.constants_ = constants.copy()
        model.model_texts_ = tuple(state["model_texts"])
        model.receipt_ = deepcopy(state.get("receipt", {}))
        return model
