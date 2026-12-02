# Sporacast

Sporacast is a [RabbitHawk](https://rabbithawk.com/) package for forecasting panels of intermittent, nonnegative time series.

Sporacast measures a training panel, admits supported forecasting recipes,
selects a base system on earlier validation origins, and evaluates corrections
on forecasts actually issued at later validation origins. You can inspect the
profile, candidate space, selection evidence and update policy.

## Install

Sporacast supports Python 3.11 and 3.12.

```sh
python -m pip install sporacast
```

There is one Sporacast package. Ordinary inputs and caller-supplied zero-shot forecast inputs are options in the same distribution. Historical [FreshRetailNet-LT results](https://abisheksriramulu.github.io/freshretailnet-intermittent-benchmark/?task=daily-7#leaderboard) retain their evaluated package and input configuration; a new release does not inherit earlier scores.

## Use

```python
from sporacast import Sporacast

# train and validation: Pandas or Polars frames with unique_id, ds and y.
model = Sporacast(
    freq="D",
    horizon=7,
    metric="mase",
)
print(model.search_space(train))
model.fit(train, validation=validation)
forecast = model.predict()
print(model.selected_recipe())
print(model.explain())
```

Choose the metric you want to optimize. Common choices are `mase`, `rmsse` and
`scaled_crps9`; `crps9` is the unscaled quantile score. Recipe selection remains
automatic. For custom scaling, seasonal denominators or aggregation, pass an
`Evaluation` contract instead of `metric`.

`point` is the selected point action. `q10` through `q90` are ordered deciles.
The mean of these nine values is not an identified full-distribution mean.
Without validation, the simplest supported control is used and the report says
that no validation selection took place.

For source publication delays or overlapping origins, provide an explicit
`ValidationPlan`; timestamp labels alone do not prove availability.

Static, historical and future-known covariates are declared using `Covariates`.
Future-known values must be supplied for every requested future row. Categorical
statistics use only the observations available at each training issuance.
The count-distribution recipe is target-only; covariates select a compatible
direct-tree recipe instead of being silently discarded.

Run `python examples/intermittent_panel.py` for the synthetic target-only
example, or add `--covariates` for static categories, a historical numeric
signal and a known-future category in the same example.

The default LightGBM dependency is 4.6.0. The residual/bag recipe additionally
requires an explicitly declared isolated 4.7.0 fitting runtime. It is excluded
with an explanation when that runtime is absent. No runtime is downloaded or
installed by forecasting calls.

## Optional zero-shot forecast inputs

Pass named providers with `zero_shot_forecasters={"external": provider}`. Each
provider implements `forecast(request)` and declares frozen JSON `provenance`.
Sporacast joins its point and nine deciles to the same historical series,
issue and lead before fitting its direct quantile heads. Forecasts are inputs;
observed outcomes remain the training labels.

Omitting the argument, `None`, `{}`, `[]` and `()` use the ordinary workflow.
No external forecasting model is imported, downloaded or called by default.
The caller chooses and prepares providers. CIProto and t0-gamma are one
benchmark configuration, not package dependencies.

Historical training and validation windows also need issue-time forecasts.
Providers receive detached permissible context, or can declare
`requires_context=False` to read an already issued forecast archive. Explicit
`information_times` determine historical release clocks; target outcomes must
still be unavailable when their features were issued. See the
[provider API and archive example](https://github.com/AbishekSriramulu/sporacast/blob/main/docs/zero-shot-forecasters.md).

`direct_row_budget` is an optional general training control. It bounds direct
tree rows while retaining the available source history and stratifying across
forecast leads. Its default is `None`.

## Guides

- [API and data contracts](https://github.com/AbishekSriramulu/sporacast/blob/main/docs/api.md)
- [How Sporacast forecasts](https://github.com/AbishekSriramulu/sporacast/blob/main/docs/methods.md)
- [Target-only and covariate examples](https://github.com/AbishekSriramulu/sporacast/blob/main/examples/intermittent_panel.py)
