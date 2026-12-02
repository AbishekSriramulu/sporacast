# API and data contracts

## Data

Use a Polars or Pandas frame with one row per series and timestamp. Defaults are
`unique_id`, `ds`, `y`; constructor arguments can rename all three. Declare every
additional column through `Covariates(static=..., historical=..., future=...)`.
The roles are disjoint. Static values are constant within a series. Historical
covariates are used at their observed past timestamps; future-known covariates
also require values at every forecast timestamp.
Covariate keys and automatically constructed validation plans retain
nanosecond precision in Pandas and Polars inputs. Timezone-aware labels
are interpreted as UTC instants.

The time grid is regular. Duplicates, negative/infinite targets, interior
missing observations and incomplete trailing observations are errors. Leading
unknown observations remain missing. Observed zeros are observations, not
missing-value placeholders. A target-only count law requires integer counts;
nonnegative continuous data use compatible general recipes.

`history_window=None` retains the supplied history. An explicit positive
`history_window` declares a common source-retention limit for every recipe and
its training scale, rather than a model-specific fitting-window override.
Forecast updates verify immutable overlap before rolling that source window.

Names identify schema and axes. Their linguistic meaning does not select a
recipe. Categorical statistics pool lawful past observations and shrink toward
the corresponding past global mean. Unseen categories use that global fallback.

## Direct-tree row budget

The optional constructor argument `direct_row_budget` is part of the normal package. Its default, `None`, uses all available supervised rows. A positive integer at least as large as the horizon sets the maximum per direct fit. When this limit binds, the model samples across forecast leads and the available history. Inspect the counts with `explain()["fitted_parameters"]["supervised_row_support"]`.

## Caller-supplied zero-shot forecasts

`zero_shot_forecasters=None` retains the ordinary path; empty mappings and empty lists/tuples behave the same way. A nonempty named mapping supplies point and labelled-decile predictors at the native historical and current issues. See the [provider contract, availability rules and archive example](zero-shot-forecasters.md). No external forecasting dependencies, model downloads or calls are added to the default path. Reload provider-enabled archives with the same named providers using `Sporacast.load(path, zero_shot_forecasters=providers)`.

## Construction and inspection

```python
from sporacast import Covariates, Evaluation, Sporacast

model = Sporacast(
    freq="D", horizon=7,
    metric="rmsse",
    covariates=Covariates(),
    lags="auto",  # or an explicit tuple of positive observed lags
    num_threads=4, seed=0,
)
space = model.search_space(train)
model.fit(train, validation=validation)
forecast = model.predict()
```

`search_space(train)` reports eligibility and reasons. It does not train models.
Calling it after fitting cannot change the fitted profile or selected policy.
`profile_report()`, `validation_results(stage="v1")`,
`validation_results(stage="v2")`, `selected_recipe()`, `explain()` and
`runtime_report()` return detached descriptions.

For a count-law family, `selected_recipe()` distinguishes the V1 law variant
from the effective variant selected on V2. The family, feature plan and point
readout remain the V1 choices. These are within-family alternatives already
produced from mature issued history, not additional model-family trials.

For supported target-only count panels, CRPS9-family selection can also compare
the standalone `hurdle:q50` producer. Its `requires_v2` flag is visible in the
candidate report. If it wins V1, `selected_recipe()["v1_finalists"]` lists it
first and the best other V1 recipe second. V2 compares the raw identity forecast
with that other recipe's complete existing correction menu, retaining existing
controls on ties. `recipe`, `correction` and `law_variant` identify the actual
final producer. Validation results label raw forecasts with their own recipe
and identity, rather than claiming a parent residual was fitted to them.

The standalone producer cannot be selected without V2, or from fewer than three
mature V2 origins. It must improve in two chronological V2 blocks as well as
aggregate loss. If support or evidence is insufficient, the other finalist's
policy remains. A selected raw producer needs no residual backend for updates.

With no validation the simplest supported control is used. The report states
that selection was profile-only. Validation is required to learn a preference
among the admitted alternatives.

## Evaluation

The simple constructor accepts `metric="mase"`, `"rmsse"`, `"crps9"` or
`"scaled_crps9"`. MASE and RMSSE use their lag-one training-naive scales, with
undefined scales excluded; no arbitrary denominator floor is added. `crps9`
uses target units. `scaled_crps9` divides by the training activity mean with a
one-event floor. The supported objectives are the metric families listed above.

These names define losses, not fixed recipes or a mean/median router. To change
the seasonal lag, floor, scale or reduction, use an explicit contract, for
example `evaluation=Evaluation(metric="mase", seasonal_lag=7, floor=0.01)`.
Supplying both `metric` and `evaluation` is an error. Omitting both keeps the
default RMSSE contract.

`Evaluation` takes `metric`, `scale`, `seasonal_lag`, `floor`, `aggregation` and
`undefined_scale`. Metrics are `rmsse`, `mase`, `crps9`; scales are
`naive`, `activity`, `none`. Scaling is derived from the complete designated
historical prefix for each issue, independently of the fitted recipe.

For RMSSE the square root is taken inside each series-origin case, after its
lead-mean squared error. The case scores are then aggregated. This differs from
taking a final square root after averaging scaled squared errors.

CRPS9 uses correctly oriented pinball loss at deciles 0.1 through 0.9, with the
factor two and lead/quantile averages. It is a finite-grid approximation, not an
identified full-distribution CRPS. Set `scale="activity", floor=1` for a
training-activity normalization with a one-unit floor.

Optional `groups`, `zero_reference`, `reference_quantile` and `reference_floor`
describe a serializable evaluation reducer. They are evaluation metadata, never
features or routing categories. Group medians, Zero normalization and final
medians change the score's incentives; a score using them should not be described
as an additive proper scoring rule. Comparator-dependent average ranks are
external evaluation reports, not a fitting loss.

Undefined scales are excluded by one model-independent rule or rejected when
`undefined_scale="raise"`. A candidate cannot improve its result by omitting
forecasts or choosing different eligibility masks.

## Explicit validation clocks

`ValidationPlan(v1=(...), v2=(...))` contains `ValidationOrigin` records with
`train_end`, `issue_at`, `target_available_at`, and optional `received_at`.
All explicit clocks are timezone-aware. `train_end` is an observation label,
not proof that an outcome was published. The default receipt is the declared
availability time.

The convenience split in `fit(..., validation=...)` uses consecutive horizon
windows and divides them chronologically into V1/V2. `source_timing="timestamp"`
means labels are observation instants. `source_timing="period_end"` means an
observation becomes known at the following grid label. Publication delays need
explicit origins and, when needed, `fit(..., information_times=...)`, a vector
covering every combined training/validation timestamp.

A partial trailing validation window is not scored; its dates appear in
`explain()["validation_plan"]["unscored_dates"]`. Those observations can still
enter final fitting once available. Explicit plans may describe supported
overlapping horizons.

Whole-path losses influence fitting policies only when availability is strictly
earlier than the next issue and the outcome has been received. An explicitly
declared raw observation may be known at issuance itself. Prefix validation
checks both source information clocks and earlier validation receipts. If a
delayed observation creates an unsupported gap, fitting raises instead of
inventing a zero or moving a clock. Final fitting also requires the included
validation outcomes to have matured.

V1 fixes the base or the explicitly reported pair of finalists. V2 evaluates
their permitted complete alternatives/readouts/calibration prequentially,
including warmups. Final coefficients are never replayed backwards over
validation. No test-target argument exists.

`fit(..., forecast_observer=callback)` optionally sends detached validation
forecasts and their issuance metadata to a local observer. No actual target is
included and return values are ignored. Observer errors abort fitting instead
of changing candidate eligibility. This allows an external evaluation script
to save issued forecasts without putting benchmark code or artifact storage
inside the library.

## Updates and persistence

`update(observations, issue_at=...)` appends observations and refits the selected
policy's parameters. It does not choose a new recipe or tune correction
coefficients using deployment outcomes. Repeating identical observations is
idempotent; revisions and incomplete appends are rejected.
If an update first supplies explicit `information_times`, previous observations
retain their original timing convention and every later append must provide its
new source times. New times are never silently ignored.

```python
model.save("/path/outside/the/source/model")
restored = Sporacast.load("/path/outside/the/source/model")
```

States contain explicit JSON, numeric arrays and native tree text, never pickle.
Runtime executables are not embedded. Loading a residual/bag model for further
fitting requires the corresponding declared runtime. The stored current
forecast can be read without refitting.

## Numerical runtime boundary

The statistical/direct fitting runtime uses LightGBM 4.6.0. Residual quantile
and bag fits use an isolated LightGBM 4.7.0 runtime supplied explicitly through
`residual_backend`. Fitting calls never install or download a runtime. The
library excludes unavailable numerical capabilities with an explanation.

For residual/bag recipes, create a second environment with the same pinned
NumPy/Pandas/Polars/SciPy versions as `pyproject.toml`, and LightGBM4.7.0 instead
of4.6.0. The worker receives this installed package's source explicitly; do not
install a conflicting second copy of Sporacast into that runtime.

```python
from sporacast import ResidualBackend

backend = ResidualBackend("/path/to/residual-environment/bin/python")
model = Sporacast(freq="D", horizon=7, residual_backend=backend)
```

Exact model text or floating-point predictions across different dependency
versions, operating systems and hardware are not assumed interchangeable.
