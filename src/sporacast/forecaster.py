"""Public profile, validation, fitting and update workflow."""

from __future__ import annotations

import time
from copy import deepcopy

import numpy as np
import pandas as pd
import polars as pl

from ._direct import DirectTrees, empirical_law
from ._zero_shot import ZeroShotFeatures, normalize_forecasters
from .data import Covariates, Panel, _utc_ticks, as_polars
from .evaluation import Evaluation
from .persistence import read_state, write_state
from .profile import profile
from .selection import choose
from .validation import ValidationPlan


def _clock(value):
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


class Sporacast:
    """Automatic forecasting for a regular panel of nonnegative observations.

    Training profiles admit a small set of forecasting mechanisms. Earlier
    validation origins select the base; later origins evaluate corrections on
    forecasts actually issued from their mature historical prefixes.
    """

    def __init__(
        self,
        *,
        freq,
        horizon,
        metric=None,
        evaluation=None,
        covariates=None,
        lags="auto",
        num_threads=1,
        seed=0,
        residual_backend=None,
        source_timing="timestamp",
        id_col="unique_id",
        time_col="ds",
        target_col="y",
        history_window=None,
        direct_row_budget=None,
        zero_shot_forecasters=None,
    ):
        if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
            raise ValueError("num_threads must be a positive integer")
        if source_timing not in ("timestamp", "period_end"):
            raise ValueError("source_timing must be timestamp or period_end")
        if history_window is not None and (
            isinstance(history_window, bool)
            or not isinstance(history_window, int)
            or history_window < 2
        ):
            raise ValueError("history_window must be None or at least two source periods")
        if direct_row_budget is not None and (
            isinstance(direct_row_budget, bool)
            or not isinstance(direct_row_budget, int)
            or direct_row_budget < horizon
        ):
            raise ValueError("direct_row_budget must be None or at least the forecast horizon")
        if metric is not None and evaluation is not None:
            raise ValueError("choose metric or evaluation, not both")
        if metric is not None:
            if not isinstance(metric, str) or metric not in {
                "rmsse",
                "mase",
                "crps9",
                "scaled_crps9",
            }:
                raise ValueError("metric must be rmsse, mase, crps9 or scaled_crps9")
            evaluation = (
                Evaluation(metric="crps9", scale="activity", floor=1.0)
                if metric == "scaled_crps9"
                else Evaluation(
                    metric=metric, scale="naive" if metric in {"rmsse", "mase"} else "none"
                )
            )
        if evaluation is not None and not isinstance(evaluation, Evaluation):
            raise TypeError("evaluation must be an Evaluation contract")
        self.freq, self.horizon = freq, horizon
        self.evaluation = evaluation or Evaluation(metric="rmsse", scale="naive")
        self.covariates = covariates or Covariates()
        self.lags, self.num_threads, self.seed = lags, num_threads, seed
        self.residual_backend, self.source_timing = residual_backend, source_timing
        self.id_col, self.time_col, self.target_col = id_col, time_col, target_col
        self.history_window = history_window
        self.direct_row_budget = direct_row_budget
        self.zero_shot_forecasters = normalize_forecasters(zero_shot_forecasters)
        self._zero_shot_features = (
            ZeroShotFeatures(self.zero_shot_forecasters, source_timing=source_timing)
            if self.zero_shot_forecasters else None
        )
        self._fitted = False
        self._profile = None
        self._candidates = []
        self._runtime = []
        self._results = {"v1": [], "v2": []}
        self._issued = []

    def _panel(self, data):
        return Panel.from_frame(
            data,
            freq=self.freq,
            id_col=self.id_col,
            time_col=self.time_col,
            target_col=self.target_col,
            covariates=self.covariates,
        )

    def search_space(self, train):
        panel = self._history_panel(self._panel(train))
        measured = profile(panel.history, self.freq, self.horizon, lags=self.lags)
        if not self._fitted:
            self._profile = measured
        counts = np.isfinite(panel.history) & (panel.history == np.floor(panel.history))
        is_count = bool(
            np.all(counts | ~np.isfinite(panel.history))
            and np.all(panel.history[np.isfinite(panel.history)] <= 2**53)
        )
        has_covariates = bool(
            self.covariates.static or self.covariates.historical or self.covariates.future
            or self._zero_shot_features is not None
        )
        support = max([2, *measured.lags])
        direct_ok = panel.history.shape[1] > support
        candidates = [
            dict(
                name="empirical",
                kind="empirical",
                eligible=not has_covariates,
                reason="observed empirical distribution control"
                if not has_covariates
                else "does not consume the declared covariates",
            ),
            dict(
                name="direct",
                kind="direct",
                eligible=direct_ok,
                reason="supported lag and declared-covariate design"
                if direct_ok
                else "insufficient history for the profile lag/window plan",
            ),
        ]
        law_ok = (
            is_count
            and not has_covariates
            and np.all(np.isfinite(panel.history).sum(axis=1) >= 2)
            and not measured.support.get("manual_lags_exceed_patch_capacity", False)
        )
        law_reason = (
            "integer-count history with supported local/pooled states"
            if law_ok
            else "count law requires target-only integer histories with at least two observations per series"
        )
        q1 = measured.support["observed_q1"]
        patch = min(q1, measured.support["patch_capacity"])
        calendar_additions = tuple(
            lag
            for lag in (measured.period, 2 * measured.period)
            if lag not in measured.lags and lag <= patch and q1 >= 2 * lag + 2
        )
        for calendar in (False, True):
            calendar_ok = not calendar or (measured.period > 1 and bool(calendar_additions))
            for variant in ("parent", "native", "bag", "downonly", "floor"):
                runtime_ok = variant == "parent" or self.residual_backend is not None
                for readout in (
                    ("q50", "norm")
                    if self.evaluation.metric == "rmsse" and self.horizon > 1
                    else ("q50",)
                ):
                    name = f"{'calendar_' if calendar else ''}{variant}:{readout}"
                    candidates.append(
                        dict(
                            name=name,
                            kind="law",
                            calendar=calendar,
                            variant=variant,
                            readout=readout,
                            eligible=bool(law_ok and calendar_ok and runtime_ok),
                            reason=(
                                law_reason
                                if law_ok and calendar_ok and runtime_ok
                                else "seasonal coordinates add no supported new lag"
                                if not calendar_ok
                                else "requires an explicitly declared residual-tree fitting runtime"
                                if not runtime_ok
                                else law_reason
                            ),
                        )
                    )
        candidates.append(
            dict(
                name="hurdle:q50",
                kind="law",
                calendar=False,
                variant="hurdle",
                readout="q50",
                requires_v2=True,
                eligible=bool(law_ok and self.evaluation.metric == "crps9"),
                reason="standalone occurrence/positive-size law; needs two-stage probability validation"
                if law_ok and self.evaluation.metric == "crps9"
                else "requires target-only supported counts and a CRPS9-family objective",
            )
        )
        if not self._fitted:
            self._candidates = candidates
        return deepcopy(candidates)

    def _history_panel(self, panel):
        if self.history_window is None or len(panel.ticks) <= self.history_window:
            return panel
        first = panel.ticks[-self.history_window]
        return self._panel(panel.frame.filter(pl.col(self.time_col) >= pl.lit(first)))

    def _readout(self, quantiles, mode=None, calibrator=None):
        if calibrator is not None:
            from ._calibration import auxiliary_quantiles

            law = auxiliary_quantiles(calibrator, quantiles)
        else:
            law = quantiles
        if mode == "norm" or (mode is None and self.evaluation.metric == "rmsse"):
            from ._core.engine import path_norm

            return path_norm(law)
        return law[..., 4].copy()

    def _new_engines(self):
        from ._core.engine import LawEngine

        return {
            calendar: LawEngine(
                self.horizon,
                self._profile.period,
                self._profile.lags,
                self._profile.windows,
                num_threads=self.num_threads,
                seed=self.seed,
                calendar=calendar,
                backend=self.residual_backend,
                freq=self.freq,
            )
            for calendar in sorted(
                {
                    candidate["calendar"]
                    for candidate in self._candidates
                    if candidate["eligible"] and candidate["kind"] == "law"
                }
            )
        }

    def _information_times(self, panel):
        if getattr(self, "_source_times", None) is not None:
            try:
                return np.array(
                    [self._source_times[str(tick)] for tick in panel.ticks], dtype="datetime64[ns]"
                )
            except KeyError as error:
                raise ValueError("every historical timestamp needs an information time") from error
        if self.source_timing == "timestamp":
            return panel.ticks.copy()
        offset = pd.tseries.frequencies.to_offset(self.freq)
        return np.array(
            [pd.Timestamp(tick) + offset for tick in panel.ticks], dtype="datetime64[ns]"
        )

    def _default_issue(self, panel):
        times = self._information_times(panel)
        return _clock(times[-1]) + pd.Timedelta(1, "ns")

    def _validate_prefix(self, prefix, training_end, origin, plan):
        now = _clock(origin.issue_at)
        if _clock(self._information_times(prefix).max()) > now or origin.train_end < _clock(
            training_end
        ):
            raise ValueError("validation issuance precedes its training information")
        receipt = {}
        offset = pd.tseries.frequencies.to_offset(self.freq)
        for earlier in plan.v1 + plan.v2:
            if earlier.issue_at >= now:
                break
            dates = pd.date_range(earlier.train_end + offset, periods=self.horizon, freq=offset)
            known_at = max(earlier.target_available_at, earlier.received_at)
            for date in dates:
                receipt[date] = min(receipt.get(date, known_at), known_at)
        for tick in prefix.ticks:
            date = _clock(tick)
            if date <= _clock(training_end):
                continue
            if date not in receipt or receipt[date] > now:
                raise ValueError(
                    "validation train_end includes observations not received by issue_at; provide a lawful origin/prefix"
                )

    def _forecast_all(
        self, panel, *, origin_id, issue_at, target_available_at, future=None, names=None
    ):
        outputs, law_outputs = {}, {}
        candidates = [
            candidate
            for candidate in self._candidates
            if candidate["eligible"] and (names is None or candidate["name"] in names)
        ]
        calendars = {
            candidate["calendar"] for candidate in candidates if candidate["kind"] == "law"
        }
        for calendar, engine in self._engines.items():
            if calendar not in calendars:
                continue
            law_outputs[calendar] = engine.issue(
                panel.history,
                panel.ticks,
                tuple(map(str, panel.ids)),
                origin_id,
                issue_at,
                target_available_at,
                information_times=self._information_times(panel),
            )
        direct = None
        for candidate in candidates:
            if candidate["kind"] == "empirical":
                quantiles = empirical_law(panel.history, self.horizon)
            elif candidate["kind"] == "direct":
                if direct is None:
                    direct = self._fit_direct(panel)
                extra = (dict(issue_at=issue_at, information_times=self._information_times(panel))
                         if self._zero_shot_features is not None else {})
                quantiles = direct.predict(panel, future=future, **extra)
            else:
                law = law_outputs[candidate["calendar"]]
                quantiles = law["quantiles"][candidate["variant"]]
            outputs[candidate["name"]] = dict(
                quantiles=quantiles, point=self._readout(quantiles, candidate.get("readout"))
            )
        return outputs, direct, law_outputs

    def _fit_direct(self, panel):
        return DirectTrees(
            horizon=self.horizon,
            lags=self._profile.lags,
            windows=self._profile.windows,
            period=self._profile.period,
            num_threads=self.num_threads,
            seed=self.seed,
            row_budget=self.direct_row_budget,
            zero_shot_features=self._zero_shot_features,
        ).fit(panel, self.evaluation, information_times=(
            self._information_times(panel)
            if self._zero_shot_features is not None and getattr(self, "_source_times", None) is not None
            else None
        ))

    def _score_record(self, actual, output, panel):
        prediction = output["quantiles"] if self.evaluation.metric == "crps9" else output["point"]
        return self.evaluation.loss_record(actual, prediction, panel.history)

    def _aggregate(self, records):
        return float(self.evaluation.score_origins(records))

    def _v2_law_variants(self, candidate):
        if candidate["kind"] != "law" or candidate["variant"] == "hurdle":
            return ()
        return tuple(
            item["variant"]
            for item in self._candidates
            if item["eligible"]
            and item["kind"] == "law"
            and item["calendar"] == candidate["calendar"]
            and item["readout"] == candidate["readout"]
            and item["variant"] != candidate["variant"]
            and item["variant"] != "hurdle"
        )

    def _assimilate(self, pending, now):
        for row in pending:
            if row["assimilated"] or not row["origin"].mature_at(now):
                continue
            for key in row["engine_keys"]:
                self._engines[key].observe(
                    row["origin_id"], row["actual"], row["origin"].received_at
                )
            row["assimilated"] = True

    def fit(
        self,
        train,
        *,
        validation=None,
        validation_plan=None,
        issue_at=None,
        information_times=None,
        forecast_observer=None,
    ):
        started = time.perf_counter()
        self._fitted = False
        self.search_space(train)
        training = self._panel(train)
        all_frame = training.frame
        if validation is not None:
            extra = as_polars(validation)
            if extra.schema.get(self.time_col) != all_frame.schema[self.time_col]:
                extra = extra.with_columns(
                    pl.Series(self.time_col, _utc_ticks(extra[self.time_col]))
                )
            all_frame = pl.concat([all_frame, extra], how="vertical_relaxed")
        all_panel = self._panel(all_frame)
        self._source_times = None
        if information_times is not None:
            times = np.asarray(information_times, dtype="datetime64[ns]")
            if (
                times.shape != all_panel.ticks.shape
                or np.isnat(times).any()
                or np.any(times < all_panel.ticks)
            ):
                raise ValueError(
                    "one lawful information time per combined historical timestamp is required"
                )
            self._source_times = dict(zip(map(str, all_panel.ticks), map(str, times), strict=True))
        if validation_plan is None:
            validation_plan = (
                ValidationPlan.from_frame(
                    extra,
                    freq=self.freq,
                    horizon=self.horizon,
                    time_col=self.time_col,
                    source_timing=self.source_timing,
                )
                if validation is not None
                else ValidationPlan()
            )
        if not isinstance(validation_plan, ValidationPlan):
            raise TypeError("validation_plan must be a ValidationPlan")
        final_issue = _clock(issue_at) if issue_at is not None else self._default_issue(all_panel)
        if _clock(self._information_times(all_panel).max()) > final_issue:
            raise ValueError("final issue precedes observed training information")
        if not all(
            origin.mature_at(final_issue) for origin in validation_plan.v1 + validation_plan.v2
        ):
            raise ValueError(
                "delayed validation outcomes require an explicit strictly later final issue_at"
            )
        self._plan = validation_plan
        self._engines = self._new_engines()
        self._results, self._issued = {"v1": [], "v2": []}, []
        pending, v1_records = (
            [],
            {item["name"]: [] for item in self._candidates if item["eligible"]},
        )
        v1_clocks, v2_clocks = [], []
        eligible = [item["name"] for item in self._candidates if item["eligible"]]
        if not eligible:
            raise ValueError("no recipe supports the supplied data and covariate contract")
        base, correction = eligible[0], "identity"
        correction_menu = (
            (
                "identity",
                "distribution",
                "calibrated_distribution",
                "history_calibrated_distribution",
            )
            if self.evaluation.metric == "rmsse" and self._profile.support["count_target"]
            else ("identity",)
        )
        correction_records, correction_scores = [], {key: [] for key in correction_menu}
        v1_calibration = (
            {key: [] for key in eligible}
            if "history_calibrated_distribution" in correction_menu
            else {}
        )
        law_variants = ()
        hurdle_finalist, v1_finalists = None, None
        for stage, origins in (("v1", validation_plan.v1), ("v2", validation_plan.v2)):
            if stage == "v2" and origins and validation_plan.v1:
                boundary = origins[0].issue_at if origins else self._default_issue(all_panel)
                selected_records = {
                    key: [
                        record
                        for clock, record in zip(v1_clocks, records, strict=True)
                        if clock.mature_at(boundary)
                    ]
                    for key, records in v1_records.items()
                }
                if any(selected_records.values()):
                    scores = {
                        key: [self._aggregate(records)] for key, records in selected_records.items()
                    }
                    reference_order = [
                        item["name"]
                        for item in self._candidates
                        if item["eligible"] and not item.get("requires_v2", False)
                    ]
                    base = choose(scores, order=reference_order)
                    primary = choose(scores, order=eligible)
                    if primary != base:
                        hurdle_finalist = primary
                        v1_finalists = [primary, base]
            if stage == "v2" and origins:
                v2_base = next(item for item in self._candidates if item["name"] == base)
                law_variants = self._v2_law_variants(v2_base)
                correction_menu = (*correction_menu, *(f"law:{v}" for v in law_variants))
                correction_scores.update({f"law:{v}": [] for v in law_variants})
                if "history_calibrated_distribution" in correction_scores:
                    # Every existing control precedes the additional policy on a loss tie.
                    key = "history_calibrated_distribution"
                    correction_scores[key] = correction_scores.pop(key)
                if hurdle_finalist is not None:
                    correction_menu = (*correction_menu, "hurdle")
                    correction_scores["hurdle"] = []
                    if v2_base["kind"] != "law" or v2_base["calendar"]:
                        # The noncalendar engine serves only the raw finalist.
                        self._engines[False].backend = None
            for index, origin in enumerate(origins):
                self._assimilate(pending, origin.issue_at)
                prefix = self._history_panel(all_panel.prefix(origin.train_end))
                self._validate_prefix(prefix, training.ticks[-1], origin, validation_plan)
                if prefix.ids != training.ids:
                    raise ValueError("validation changed the fixed series membership")
                dates = prefix.future_dates(self.horizon)
                target_frame = all_panel.frame.filter(
                    pl.col(self.time_col).is_in(pl.Series(dates).implode())
                )
                target_panel = self._panel(target_frame)
                if target_panel.ids != prefix.ids or not np.array_equal(target_panel.ticks, dates):
                    raise ValueError("validation requires every declared series and lead")
                if origin.target_available_at < _clock(self._information_times(target_panel).max()):
                    raise ValueError(
                        "target availability cannot precede its last source information time"
                    )
                origin_id = f"{stage}:{index}"
                outputs, _, emitted_laws = self._forecast_all(
                    prefix,
                    origin_id=origin_id,
                    issue_at=origin.issue_at,
                    target_available_at=origin.target_available_at,
                    future=target_frame.select(self.id_col, self.time_col, *self.covariates.future),
                    names=({base, hurdle_finalist} if hurdle_finalist else {base})
                    if stage == "v2"
                    else None,
                )
                row = dict(
                    origin=origin,
                    origin_id=origin_id,
                    actual=target_panel.history.copy(),
                    assimilated=False,
                    engine_keys=tuple(emitted_laws),
                )
                pending.append(row)
                calibration_row = dict(
                    origin_id=origin_id,
                    issue_at=origin.issue_at.isoformat(),
                    target_available_at=origin.target_available_at.isoformat(),
                    received_at=origin.received_at.isoformat(),
                    actual=row["actual"],
                )
                if stage == "v1":
                    v1_clocks.append(origin)
                    for key, output in outputs.items():
                        if forecast_observer is not None:
                            forecast_observer(
                                stage=stage,
                                recipe=key,
                                correction="identity",
                                origin_id=origin_id,
                                origin=origin.to_dict(),
                                forecast=self._output_frame(
                                    prefix, output["quantiles"], output["point"]
                                ),
                            )
                        record = self._score_record(row["actual"], output, prefix)
                        v1_records[key].append(record)
                        if key in v1_calibration:
                            v1_calibration[key].append(
                                dict(calibration_row, quantiles=output["quantiles"].copy())
                            )
                        self._results[stage].append(
                            dict(
                                origin=origin_id,
                                recipe=key,
                                score=self._aggregate([record]),
                                issue_at=origin.issue_at.isoformat(),
                            )
                        )
                else:
                    v2_clocks.append(origin)
                    output = outputs[base]
                    known = prefix.history[np.isfinite(prefix.history)]
                    count_support = bool(np.all(known == np.floor(known)))
                    policies = {"identity": output}
                    if law_variants:
                        laws = emitted_laws[v2_base["calendar"]]["quantiles"]
                        for variant in law_variants:
                            if variant in laws:
                                quantiles = laws[variant]
                                policies[f"law:{variant}"] = dict(
                                    quantiles=quantiles,
                                    point=self._readout(quantiles, v2_base["readout"]),
                                )
                    if count_support and "distribution" in correction_menu:
                        from ._calibration import fit_count_calibrator

                        calibrator = fit_count_calibrator(correction_records, origin.issue_at)
                        policies["distribution"] = dict(
                            quantiles=output["quantiles"],
                            point=self._readout(output["quantiles"], "norm"),
                        )
                        policies["calibrated_distribution"] = dict(
                            quantiles=output["quantiles"],
                            point=self._readout(output["quantiles"], "norm", calibrator),
                        )
                        history_calibrator = fit_count_calibrator(
                            v1_calibration[base] + correction_records, origin.issue_at
                        )
                        policies["history_calibrated_distribution"] = dict(
                            quantiles=output["quantiles"],
                            point=self._readout(output["quantiles"], "norm", history_calibrator),
                        )
                    if hurdle_finalist is not None:
                        policies["hurdle"] = outputs[hurdle_finalist]
                    for key in correction_menu:
                        if key not in policies:
                            correction_scores[key].append(None)
                            self._results[stage].append(
                                dict(
                                    origin=origin_id,
                                    recipe=base,
                                    correction=key,
                                    score=None,
                                    eligible=False,
                                    reason="count correction requires integer historical support",
                                    issue_at=origin.issue_at.isoformat(),
                                )
                            )
                            continue
                        value = policies[key]
                        policy_recipe = hurdle_finalist if key == "hurdle" else base
                        policy_correction = "identity" if key == "hurdle" else key
                        if forecast_observer is not None:
                            forecast_observer(
                                stage=stage,
                                recipe=policy_recipe,
                                correction=policy_correction,
                                origin_id=origin_id,
                                origin=origin.to_dict(),
                                forecast=self._output_frame(
                                    prefix, value["quantiles"], value["point"]
                                ),
                            )
                        correction_scores.setdefault(key, []).append(
                            self._score_record(row["actual"], value, prefix)
                        )
                        self._results[stage].append(
                            dict(
                                origin=origin_id,
                                recipe=policy_recipe,
                                correction=policy_correction,
                                score=self._aggregate([correction_scores[key][-1]]),
                                issue_at=origin.issue_at.isoformat(),
                            )
                        )
                    correction_records.append(
                        dict(calibration_row, quantiles=output["quantiles"].copy())
                    )
        now = final_issue
        if validation_plan.v1 and not validation_plan.v2:
            selected_records = {
                key: [
                    record
                    for clock, record in zip(v1_clocks, records, strict=True)
                    if clock.mature_at(now)
                ]
                for key, records in v1_records.items()
            }
            if any(selected_records.values()):
                base = choose(
                    {key: [self._aggregate(records)] for key, records in selected_records.items()},
                    order=[
                        item["name"]
                        for item in self._candidates
                        if item["eligible"] and not item.get("requires_v2", False)
                    ],
                )
        correction_exclusions = {}
        if validation_plan.v2:
            final_known = all_panel.history[np.isfinite(all_panel.history)]
            final_count_support = bool(np.all(final_known == np.floor(final_known)))
            for key, records in correction_scores.items():
                if any(record is None for record in records):
                    correction_exclusions[key] = "did not issue every V2 origin"
                elif key != "identity" and not final_count_support:
                    correction_exclusions[key] = "count correction requires integer fitted history"
            selected_records = {
                key: [
                    record
                    for clock, record in zip(v2_clocks, records, strict=True)
                    if clock.mature_at(now)
                ]
                for key, records in correction_scores.items()
                if key not in correction_exclusions
            }
            if any(selected_records.values()):
                correction = choose(
                    {key: [self._aggregate(records)] for key, records in selected_records.items()},
                    order=tuple(correction_scores),
                )
                if correction in ("history_calibrated_distribution", "hurdle"):
                    controls = {
                        key: [self._aggregate(records)]
                        for key, records in selected_records.items()
                        if key != correction
                    }
                    control = choose(controls, order=tuple(controls))
                    blocks = np.array_split(np.arange(len(selected_records[correction])), 3)
                    improvements = sum(
                        self._aggregate([selected_records[correction][i] for i in block])
                        < self._aggregate([selected_records[control][i] for i in block]) - 1e-8
                        for block in blocks
                        if len(block)
                    )
                    if len(selected_records[correction]) < 3 or improvements < 2:
                        correction_exclusions[correction] = (
                            "requires three V2 origins and improvement in two chronological blocks"
                        )
                        correction = control
        if correction == "hurdle":
            base, correction, correction_records = hurdle_finalist, "identity", []
        self._selected = dict(
            recipe=base,
            correction=correction,
            selection="chronological validation"
            if validation_plan.v1
            else "profile-only simplest supported control",
            coefficient_policy="frozen after validation",
            update_policy="append observations; refit parameters; never reselect",
        )
        if v1_finalists is not None:
            self._selected["v1_finalists"] = v1_finalists
        if correction_exclusions:
            self._selected["correction_exclusions"] = correction_exclusions
        self._panel_state = self._history_panel(all_panel)
        self._assimilate(pending, now)
        if correction in ("calibrated_distribution", "history_calibrated_distribution"):
            from ._calibration import fit_count_calibrator

            if correction == "history_calibrated_distribution":
                correction_records = v1_calibration[base] + correction_records
            self._calibrator = fit_count_calibrator(correction_records, now)
        else:
            self._calibrator = None
        self._correction_history = correction_records
        final_candidate = next(item for item in self._candidates if item["name"] == base)
        if final_candidate["kind"] == "law":
            self._selected["v1_law_variant"] = final_candidate["variant"]
            self._selected["law_variant"] = (
                correction.removeprefix("law:")
                if correction.startswith("law:")
                else final_candidate["variant"]
            )
        self._engines = (
            {final_candidate["calendar"]: self._engines[final_candidate["calendar"]]}
            if final_candidate["kind"] == "law"
            else {}
        )
        for engine in self._engines.values():
            engine.freeze()
        self._fitted = True
        self._fit_current(now)
        self._runtime.append(dict(operation="fit", seconds=time.perf_counter() - started))
        return self

    def _fit_current(self, issue_at, future=None):
        candidate = next(
            item for item in self._candidates if item["name"] == self._selected["recipe"]
        )
        panel = self._panel_state
        self._issue_at = issue_at
        self._last_direct = None
        self._needs_future = bool(self.covariates.future)
        if candidate["kind"] == "empirical":
            quantiles = empirical_law(panel.history, self.horizon)
        elif candidate["kind"] == "direct":
            self._last_direct = self._fit_direct(panel)
            if self._needs_future and future is None:
                self._current = None
                return
            extra = (dict(issue_at=issue_at, information_times=self._information_times(panel))
                     if self._zero_shot_features is not None else {})
            quantiles = self._last_direct.predict(panel, future, **extra)
        else:
            future_dates = panel.future_dates(self.horizon)
            available = _clock(future_dates[-1]) + pd.tseries.frequencies.to_offset(self.freq)
            variant = self._selected.get("law_variant", candidate["variant"])
            if variant == "hurdle":
                self._engines[candidate["calendar"]].backend = None
            result = self._engines[candidate["calendar"]].issue(
                panel.history,
                panel.ticks,
                tuple(map(str, panel.ids)),
                f"forecast:{len(self._issued)}",
                issue_at,
                available,
                information_times=self._information_times(panel),
            )
            quantiles = result["quantiles"][variant]
        self._current = self._make_output(quantiles, candidate)
        self._issued.append(
            dict(
                issue_at=issue_at.isoformat(),
                dates=panel.future_dates(self.horizon),
                recipe=self._selected["recipe"],
                correction=self._selected["correction"],
            )
        )

    def _make_output(self, quantiles, candidate):
        calibrated = self._selected["correction"] in (
            "calibrated_distribution",
            "history_calibrated_distribution",
        )
        mode = (
            "norm"
            if calibrated or self._selected["correction"] == "distribution"
            else candidate.get("readout")
        )
        point = self._readout(quantiles, mode, self._calibrator if calibrated else None)
        return self._output_frame(self._panel_state, quantiles, point)

    def _output_frame(self, panel, quantiles, point):
        data = {
            self.id_col: np.repeat(panel.ids, self.horizon),
            self.time_col: np.tile(panel.future_dates(self.horizon), len(panel.ids)),
            "point": point.ravel(),
        }
        data.update(
            {
                f"q{level}": quantiles[..., index].ravel()
                for index, level in enumerate(range(10, 100, 10))
            }
        )
        return pl.DataFrame(data)

    def predict(self, future=None):
        if not self._fitted:
            raise RuntimeError("fit the forecasting model before predict")
        if self._needs_future:
            if future is None:
                raise ValueError("future-known covariates are required for every future row")
            extra = (dict(issue_at=self._issue_at,
                          information_times=self._information_times(self._panel_state))
                     if self._zero_shot_features is not None else {})
            quantiles = self._last_direct.predict(self._panel_state, future, **extra)
            candidate = next(
                item for item in self._candidates if item["name"] == self._selected["recipe"]
            )
            return self._make_output(quantiles, candidate)
        return self._current.clone()

    def update(self, observations, *, issue_at=None, information_times=None):
        if not self._fitted:
            raise RuntimeError("fit the forecasting model before update")
        started = time.perf_counter()
        incoming = self._panel(observations)
        if incoming.ids != self._panel_state.ids:
            raise ValueError("update must preserve the fitted series membership")
        existing = self._panel_state.frame
        keys = [self.id_col, self.time_col]
        overlap = incoming.frame.join(existing, on=keys, how="inner", suffix="__old")
        for column in [
            self.target_col,
            *self.covariates.static,
            *self.covariates.historical,
            *self.covariates.future,
        ]:
            if (
                overlap.height
                and not overlap.select(
                    pl.col(column).eq_missing(pl.col(f"{column}__old")).all()
                ).item()
            ):
                raise ValueError("update cannot revise an already assimilated observation")
        new = incoming.frame.join(existing.select(keys), on=keys, how="anti")
        if not new.height:
            return self
        merged = self._panel(pl.concat([existing, new], how="vertical_relaxed"))
        if (
            merged.ticks[-1] <= self._panel_state.ticks[-1]
            or new[self.time_col].min() <= existing[self.time_col].max()
        ):
            raise ValueError("updates must append complete new timestamps")
        source_times = None if self._source_times is None else dict(self._source_times)
        if source_times is None and information_times is not None:
            source_times = dict(
                zip(
                    map(str, self._panel_state.ticks),
                    map(str, self._information_times(self._panel_state)),
                    strict=True,
                )
            )
        if source_times is not None:
            ticks = np.sort(new[self.time_col].unique().to_numpy().astype("datetime64[ns]"))
            times = (
                np.asarray(information_times, dtype="datetime64[ns]")
                if information_times is not None
                else None
            )
            if (
                times is None
                or times.shape != ticks.shape
                or np.isnat(times).any()
                or np.any(times < ticks)
            ):
                raise ValueError(
                    "explicit source times require information_times for every new timestamp"
                )
            source_times.update(dict(zip(map(str, ticks), map(str, times), strict=True)))
        prior = (
            self._panel_state,
            self._source_times,
            self._current,
            self._last_direct,
            self._issue_at,
            len(self._issued),
        )
        engine_states = {key: engine.state_dict() for key, engine in self._engines.items()}
        provider_events = (len(self._zero_shot_features.events)
                           if self._zero_shot_features is not None else 0)
        try:
            self._panel_state, self._source_times = self._history_panel(merged), source_times
            now = _clock(issue_at) if issue_at is not None else self._default_issue(merged)
            if now <= self._issue_at or _clock(self._information_times(merged).max()) > now:
                raise ValueError(
                    "update issue_at must advance and follow all included observations"
                )
            candidate = next(
                item for item in self._candidates if item["name"] == self._selected["recipe"]
            )
            if (
                candidate["kind"] == "law"
                and self._selected.get("law_variant", candidate["variant"])
                not in ("parent", "hurdle")
                and self.residual_backend is None
            ):
                raise ValueError(
                    "provide the declared residual_backend when loading a residual/bag model for updates"
                )
            self._fit_current(now)
        except Exception:
            from ._core.engine import LawEngine
            if self._zero_shot_features is not None:
                del self._zero_shot_features.events[provider_events:]

            (
                self._panel_state,
                self._source_times,
                self._current,
                self._last_direct,
                self._issue_at,
                issued_count,
            ) = prior
            del self._issued[issued_count:]
            self._engines = {
                key: LawEngine.from_state(state, backend=self.residual_backend)
                for key, state in engine_states.items()
            }
            raise
        self._runtime.append(dict(operation="update", seconds=time.perf_counter() - started))
        return self

    def selected_recipe(self):
        if not self._fitted:
            raise RuntimeError("fit before inspecting the selected recipe")
        return deepcopy(self._selected)

    def profile_report(self):
        return None if self._profile is None else deepcopy(self._profile.to_dict())

    def validation_results(self, stage=None):
        if stage is not None and stage not in self._results:
            raise ValueError("stage must be v1 or v2")
        return deepcopy(self._results if stage is None else self._results[stage])

    def runtime_report(self):
        return deepcopy(self._runtime)

    def _fitted_parameters(self):
        if not self._fitted:
            return None
        candidate = next(
            item for item in self._candidates if item["name"] == self._selected["recipe"]
        )
        details = dict(
            kind=candidate["kind"],
            quantile_levels=[j / 10 for j in range(1, 10)],
            calibration=None if self._calibrator is None else deepcopy(self._calibrator.receipt_),
        )
        if candidate["kind"] == "law":
            result = self._engines[candidate["calendar"]]._last_result
            details.update(
                feature_plan=deepcopy(result["profile"]["feature_plan"]),
                parent_family=result["support"]["parent_family"],
                residual_training_origins=list(result["support"]["mature_origin_ids"]),
                bag=deepcopy(result["support"]["bag"]),
                variant=self._selected.get("law_variant", candidate["variant"]),
                v1_variant=candidate["variant"],
                point_readout=candidate["readout"],
            )
            if details["variant"] == "hurdle":
                details.update(
                    source_family="conditional_hurdle",
                    source_fit=deepcopy(result["support"]["statistical"]["hurdle"]),
                    parent_family=None,
                    residual_training_origins=[],
                    bag=None,
                )
        elif candidate["kind"] == "direct":
            details.update(
                feature_plan=deepcopy(self._last_direct.parameters),
                feature_names=list(self._last_direct.feature_names),
                supervised_rows=self._last_direct.rows,
            )
            if self._last_direct.row_support is not None:
                details["supervised_row_support"] = deepcopy(self._last_direct.row_support)
        else:
            details.update(
                observed_counts=np.isfinite(self._panel_state.history).sum(axis=1).tolist(),
                point_readout="path norm"
                if self.evaluation.metric == "rmsse"
                else "coordinate median",
            )
        return details

    def explain(self):
        report = dict(
            fitted=self._fitted,
            profile=self.profile_report(),
            candidates=deepcopy(self._candidates),
            selected=self.selected_recipe() if self._fitted else None,
            evaluation=self.evaluation.to_dict(),
            validation=self.validation_results(),
            validation_plan=self._plan.to_dict() if self._fitted else None,
            runtime=self.runtime_report(),
            fitted_parameters=self._fitted_parameters(),
            data_policy=dict(
                history_window=self.history_window,
                scope="common observed source prefix for every recipe and training scale",
            ),
        )
        if self.direct_row_budget is not None:
            report["data_policy"]["direct_row_budget"] = self.direct_row_budget
        if self._zero_shot_features is not None:
            report["zero_shot_forecasts"] = self._zero_shot_features.manifest() | dict(
                design_events=deepcopy(self._zero_shot_features.events)
            )
        return report

    explain_router = explain

    def save(self, path):
        if not self._fitted:
            raise RuntimeError("fit before saving the forecasting model")
        constructor = dict(
            freq=self.freq,
            horizon=self.horizon,
            evaluation=self.evaluation.to_dict(),
            covariates=self.covariates.to_dict(),
            lags=self.lags,
            num_threads=self.num_threads,
            seed=self.seed,
            source_timing=self.source_timing,
            history_window=self.history_window,
            id_col=self.id_col,
            time_col=self.time_col,
            target_col=self.target_col,
        )
        if self.direct_row_budget is not None:
            constructor["direct_row_budget"] = self.direct_row_budget
        write_state(
            path,
            dict(
                version=1,
                constructor=constructor,
                zero_shot_forecasts=(None if self._zero_shot_features is None
                                     else self._zero_shot_features.manifest()),
                panel=self._panel_state.to_dict(),
                profile=self._profile.to_dict(),
                candidates=self._candidates,
                selected=self._selected,
                results=self._results,
                runtime=self._runtime,
                plan=self._plan.to_dict(),
                engines={str(key): engine.state_dict() for key, engine in self._engines.items()},
                direct=None if self._last_direct is None else self._last_direct.state_dict(),
                calibrator=None if self._calibrator is None else self._calibrator.to_state(),
                current=None
                if self._current is None
                else self._current.drop(self.time_col).to_dict(as_series=False),
                current_dates=None
                if self._current is None
                else self._current[self.time_col].to_numpy(),
                issued=self._issued,
                issue_at=self._issue_at.isoformat(),
                correction_history=self._correction_history,
                source_times=self._source_times,
            ),
        )

    @classmethod
    def load(cls, path, *, residual_backend=None, zero_shot_forecasters=None):
        from ._core.engine import LawEngine
        from .profile import Profile

        state = read_state(path)
        if state["version"] != 1:
            raise ValueError("unsupported forecasting model state")
        arguments = dict(state["constructor"])
        arguments["evaluation"] = Evaluation.from_dict(arguments["evaluation"])
        arguments["covariates"] = Covariates(**arguments["covariates"])
        arguments["residual_backend"] = residual_backend
        arguments["zero_shot_forecasters"] = zero_shot_forecasters
        result = cls(**arguments)
        saved_providers = state.get("zero_shot_forecasts")
        if saved_providers is not None:
            if result._zero_shot_features is None:
                raise ValueError("saved model requires its named zero-shot providers")
            result._zero_shot_features.verify_manifest(saved_providers)
        elif result._zero_shot_features is not None:
            raise ValueError("saved base model has no zero-shot provider predictors")
        result._panel_state, result._profile = (
            Panel.from_dict(state["panel"]),
            Profile.from_dict(state["profile"]),
        )
        result._candidates, result._selected, result._results, result._runtime = (
            state["candidates"],
            state["selected"],
            state["results"],
            state["runtime"],
        )
        result._plan = ValidationPlan.from_dict(state["plan"])
        result._engines = {
            key == "True": LawEngine.from_state(value, backend=residual_backend)
            for key, value in state["engines"].items()
        }
        result._last_direct = (
            None if state["direct"] is None else DirectTrees.from_state(
                state["direct"], zero_shot_features=result._zero_shot_features
            )
        )
        if state["calibrator"] is not None:
            from ._core.count_calibration import FractionCDF

            result._calibrator = FractionCDF.from_state(state["calibrator"])
        else:
            result._calibrator = None
        result._current = None
        if state["current"] is not None:
            frame = dict(state["current"])
            frame[result.time_col] = state["current_dates"]
            result._current = pl.DataFrame(frame).select(
                result.id_col,
                result.time_col,
                "point",
                *[f"q{level}" for level in range(10, 100, 10)],
            )
        result._issued, result._issue_at = state["issued"], _clock(state["issue_at"])
        result._correction_history = state["correction_history"]
        result._source_times = state["source_times"]
        result._needs_future = bool(result.covariates.future)
        result._fitted = True
        return result
