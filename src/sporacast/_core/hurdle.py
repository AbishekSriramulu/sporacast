from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np

from .features import SEED, checked, features, training_matrix

QS = np.arange(1, 10, dtype=np.float64) / 10
POS_QS = np.array([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])


def _checked_feature_plan(value, horizon, period):
    if value is None:
        return None
    from .feature_plan import PanelFeaturePlan

    plan = PanelFeaturePlan.from_dict(
        value.to_dict() if isinstance(value, PanelFeaturePlan) else value
    )
    if plan.horizon != horizon or plan.period != period:
        raise ValueError("feature plan horizon/period differs from producer")
    return plan


def empirical_forecast(history, horizon, window):
    x = checked(history)[:, -window:]
    q = np.nanquantile(x, QS, axis=1, method="inverted_cdf").T
    q = np.repeat(q[:, None, :], horizon, axis=1)
    return (q[:, :, 4].copy(), q)


def hurdle_quantiles(probability, positive_quantiles):
    p = np.asarray(probability, dtype=float)
    positive = np.asarray(positive_quantiles, dtype=float)
    if (
        positive.shape != (*p.shape, len(POS_QS))
        or not np.isfinite(positive).all()
        or (not np.isfinite(p).all())
        or ((p < 0) | (p > 1)).any()
    ):
        raise ValueError("invalid occurrence or conditional positive quantile arrays")
    positive = np.maximum.accumulate(np.maximum(positive, 1.0), axis=-1)
    knots = np.r_[0.0, POS_QS, 1.0]
    values = np.concatenate([np.ones((*p.shape, 1)), positive, positive[..., -1:]], axis=-1)
    level = np.divide(
        QS - (1 - p[..., None]),
        p[..., None],
        out=np.zeros((*p.shape, 9)),
        where=p[..., None] > 0,
    )
    level = np.clip(level, 0, 1)
    upper = np.clip(np.searchsorted(knots, level, side="right"), 1, len(knots) - 1)
    lower = upper - 1
    lo = np.take_along_axis(values, lower, axis=-1)
    hi = np.take_along_axis(values, upper, axis=-1)
    fraction = (level - knots[lower]) / (knots[upper] - knots[lower])
    q = lo + (hi - lo) * fraction
    zero_threshold = np.arange(9, 0, -1, dtype=float) / 10
    q = np.where(p[..., None] <= zero_threshold, 0.0, q)
    return np.maximum.accumulate(q, axis=-1)


def _local_law(x, horizon):
    recent = x[:, -2 * horizon :]
    observed = np.isfinite(recent)
    count = observed.sum(axis=1)
    probability = ((recent > 0).sum(axis=1) + 0.5) / (count + 1.0)
    positive = np.ones((x.shape[0], len(POS_QS)))
    for i, row in enumerate(x[:, -8 * horizon :]):
        vals = row[np.isfinite(row) & (row > 0)]
        if len(vals):
            positive[i] = np.quantile(vals, POS_QS, method="inverted_cdf")
    return (
        np.repeat(probability[:, None], horizon, axis=1),
        np.repeat(positive[:, None, :], horizon, axis=1),
    )


@dataclass(frozen=True)
class HurdleForecast:
    quantiles: np.ndarray
    probability: np.ndarray | None
    positive_quantiles: np.ndarray | None
    receipt: dict

    def __post_init__(self):
        q = np.asarray(self.quantiles, dtype=np.float64)
        if (
            q.ndim != 3
            or q.shape[-1] != 9
            or (not q.size)
            or (not np.isfinite(q).all())
            or (q < 0).any()
            or (np.diff(q, axis=-1) < 0).any()
        ):
            raise ValueError("Ordered finite nonnegative deciles required")
        if (self.probability is None) != (self.positive_quantiles is None):
            raise ValueError("Both occurrence and severity components are required")
        if self.probability is not None:
            p = np.asarray(self.probability, dtype=np.float64)
            positive = np.asarray(self.positive_quantiles, dtype=np.float64)
            if p.shape != q.shape[:-1] or positive.shape != (*p.shape, 7):
                raise ValueError("Component axes do not match issued deciles")
            if not np.array_equal(hurdle_quantiles(p, positive), q):
                raise ValueError("Components do not reconstruct the issued deciles")
            for name, value in (("probability", p), ("positive_quantiles", positive)):
                copied = value.copy()
                copied.setflags(write=False)
                object.__setattr__(self, name, copied)
        elif not self.receipt.get("fallback"):
            raise ValueError("A component-free forecast requires its named fallback")
        copied = q.copy()
        copied.setflags(write=False)
        object.__setattr__(self, "quantiles", copied)
        object.__setattr__(self, "receipt", deepcopy(self.receipt))


class Hurdle:
    def __init__(self, *, horizon: int, period: int, num_threads: int = 8, feature_plan=None):
        for name, value in (
            ("horizon", horizon),
            ("period", period),
            ("num_threads", num_threads),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.horizon, self.period, self.num_threads = (horizon, period, num_threads)
        self.feature_plan = _checked_feature_plan(feature_plan, horizon, period)
        self._history = None
        self._models = {}
        self._occurrence_constant = None
        self.receipt_ = None

    def fit(self, history, *, feature_plan=None, _feature_cache=None):
        x = checked(history).copy()
        plan = (
            self.feature_plan
            if feature_plan is None
            else _checked_feature_plan(feature_plan, self.horizon, self.period)
        )
        options = {} if plan is None else {"feature_plan": plan}
        if _feature_cache is not None:
            options["_feature_cache"] = _feature_cache
        data = training_matrix(x, self.horizon, self.period, **options)
        receipt = dict(
            training_origins=data["origins"],
            target_end_indices=data["target_end_indices"],
            focal_index=x.shape[1] - 1,
            physical_fits=[],
            fallback=None,
            positive_interpolation="piecewise linear inverseCDF, support>=1; zero atom composed analytically",
        )
        if plan is not None:
            names = data.get("base_names")
            if names is None:
                names = features(x, self.horizon, self.period, **options)["base_names"]
            receipt.update(feature_plan=plan.to_dict(), base_feature_names=list(names))
        if any((end >= x.shape[1] - 1 for end in data["target_end_indices"])):
            raise ValueError("A fitting target must precede the current issue")
        models = {}
        occurrence_constant = None
        if len(data["origins"]) < 8:
            receipt.update(
                fallback="fewer than eight strictly matured inner origins",
                physical_fit_count=0,
            )
        else:
            import lightgbm as lgb

            parameters = dict(
                num_leaves=31,
                max_depth=5,
                learning_rate=0.04,
                min_data_in_leaf=256,
                lambda_l2=1.0,
                max_bin=127,
                seed=SEED if plan is None else plan.seed,
                data_random_seed=SEED if plan is None else plan.seed,
                feature_fraction=1.0,
                bagging_fraction=1.0,
                bagging_freq=0,
                num_threads=self.num_threads,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
                feature_pre_filter=False,
            )

            def fit_component(name, labels, objective, rounds, alpha=None, mask=None):
                train = data["base"] if mask is None else data["base"][mask]
                label = labels if mask is None else labels[mask]
                weight = data["origin_weight"] if mask is None else data["origin_weight"][mask]
                config = parameters | {"objective": objective}
                if alpha is not None:
                    config["alpha"] = alpha
                dataset = lgb.Dataset(train, label=label, weight=weight, free_raw_data=True)
                model = lgb.train(config, dataset, num_boost_round=rounds)
                return (
                    name,
                    model.model_to_string(),
                    dict(
                        name=name,
                        objective=objective,
                        alpha=alpha,
                        parameters=config,
                        requested_rounds=rounds,
                        actual_trees=model.num_trees(),
                        rows=len(label),
                        features=train.shape[1],
                        weight_sum=float(np.sum(weight)),
                    ),
                )

            active = data["raw_y"] > 0
            tasks = []
            if active.any() and (not active.all()):
                tasks.append(("occurrence", active.astype(float), "binary", 100))
            else:
                occurrence_constant = float((active.sum() + 0.5) / (len(active) + 1))
                receipt["occurrence_constant"] = "KT constant for one-class training set"
            if active.sum() >= 512:
                for level in POS_QS:
                    tasks.append(
                        (
                            "positive_" + str(int(round(level * 100))),
                            data["normalized_y"],
                            "quantile",
                            120,
                            float(level),
                            active,
                        )
                    )
            else:
                receipt["positive_fallback"] = (
                    "fewer than two min-leaf supports of positive observations"
                )
            for name, text, physical_fit in [fit_component(*task) for task in tasks]:
                models[name] = text
                receipt["physical_fits"].append(physical_fit)
            receipt.update(
                training_rows=len(data["raw_y"]),
                views={key: data[key].shape[1] for key in ("base", "ordered", "order_null")},
                physical_fit_count=len(models),
            )
        x.setflags(write=False)
        self._history, self._models = (x, models)
        self._occurrence_constant, self.receipt_ = (occurrence_constant, receipt)
        self.feature_plan = plan
        return self

    def predict(self, history=None, *, feature_plan=None, _feature_cache=None):
        if self._history is None:
            raise RuntimeError("Fit the hurdle before prediction")
        if feature_plan is not None:
            plan = _checked_feature_plan(feature_plan, self.horizon, self.period)
            if plan != self.feature_plan:
                raise ValueError("prediction feature plan differs from fitted schema")
        x = checked(self._history if history is None else history)
        n, horizon = (len(x), self.horizon)
        receipt = deepcopy(self.receipt_)
        if receipt["fallback"]:
            q = empirical_forecast(x, horizon, 8 * horizon)[1]
            return HurdleForecast(q, None, None, receipt)
        import lightgbm as lgb

        options = {} if self.feature_plan is None else {"feature_plan": self.feature_plan}
        if _feature_cache is not None:
            options["_feature_cache"] = _feature_cache
        current = features(x, horizon, self.period, **options)
        if (
            self.feature_plan is not None
            and list(current["base_names"]) != receipt["base_feature_names"]
        ):
            raise ValueError("prediction feature names differ from fitted schema")

        def predict_component(name):
            model = lgb.Booster(model_str=self._models[name])
            value = model.predict(current["base"], num_threads=self.num_threads)
            if value.shape != (n * horizon,) or not np.isfinite(value).all():
                raise ArithmeticError("Invalid parent-component prediction")
            return value

        if "occurrence" in self._models:
            probability = predict_component("occurrence").reshape(n, horizon)
        else:
            probability = np.full((n, horizon), self._occurrence_constant)
        if "positive_fallback" not in receipt:
            positive = np.stack(
                [
                    predict_component("positive_" + str(int(round(level * 100)))) * current["scale"]
                    for level in POS_QS
                ],
                axis=-1,
            )
            positive = np.sort(np.maximum(positive, 1.0), axis=-1).reshape(n, horizon, 7)
        else:
            _, positive = _local_law(x, horizon)
        q = hurdle_quantiles(probability, positive)
        return HurdleForecast(q, probability, positive, receipt)
