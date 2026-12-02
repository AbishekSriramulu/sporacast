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

The [0.2.0.dev0 reference release](https://github.com/AbishekSriramulu/sporacast/releases/tag/freshretailnet-0.2.0.dev0) supplies a separate wheel for applications that use the direct-tree training-row budget. FreshRetailNet-LT uses this build for its base **Sporacast v2** entry.

The [seven-day FreshRetailNet-LT leaderboard](https://abisheksriramulu.github.io/freshretailnet-intermittent-benchmark/?task=daily-7#leaderboard) also shows **Sporacast with zero-shot forecast features**, listed as **Sporacast v2 · CIProto + t0-gamma features**. For each store-product pair and forecast lead, the benchmark supplies a point forecast and nine deciles from each frozen foundation model. Sporacast uses those 20 extra predictors alongside its usual features to learn from recorded sales. During training, each historical forecast uses only information available when that forecast would have been issued.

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

## Guides

- [API and data contracts](https://github.com/AbishekSriramulu/sporacast/blob/main/docs/api.md)
- [How Sporacast forecasts](https://github.com/AbishekSriramulu/sporacast/blob/main/docs/methods.md)
- [Target-only and covariate examples](https://github.com/AbishekSriramulu/sporacast/blob/main/examples/intermittent_panel.py)
