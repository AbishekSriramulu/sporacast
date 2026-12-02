# Optional zero-shot forecasters

The ordinary `Sporacast` constructor accepts `zero_shot_forecasters=None` and
`direct_row_budget=None`. A nonempty mapping supplies named providers. The
same installed package implements both configurations.

```python
from sporacast import Sporacast

model = Sporacast(
    freq="D", horizon=7, metric="crps9",
    direct_row_budget=200_000,
    zero_shot_forecasters={"external": provider},
)
model.fit(train, validation=validation, information_times=release_times)
forecast = model.predict(future=known_future)
```

Omission, `None`, an empty mapping or an empty list/tuple preserves the normal
path. Forecasting does not download or import external models. Providers are
caller-owned; the package does not include model-specific adapters or weights.

## Provider interface

A provider exposes:

- `provenance`: nonempty JSON data identifying its frozen implementation,
  checkpoint, configuration and, when applicable, forecast archive checksum.
  It must remain unchanged during the model's lifetime.
- `requires_context`: optional boolean, default `True`. An archive provider
  can set it to `False` to avoid materializing context.
- `context_length`: optional positive number of source periods retained in
  contextual requests. Omission includes the available native prefix.
- `forecast(request)`: return a Pandas or Polars frame with the exact requested
  keys and `point`, `q10`, `q20`, …, `q90`.

The public `ZeroShotRequest` contains:

| Field | Meaning |
|---|---|
| `issue_at` | Historical or current issuance under the actual source clock |
| `frequency`, `source_timing` | Declared source grid and timing convention |
| `horizon` | Original configured horizon, including partial-maturity cases |
| `series_ids` | Full native cohort, preserving identifier types |
| `keys` | Exactly the native rows requested at this issue |
| `forecast_grid` | Full cohort × horizon keys, without actual target values |
| `history` | Detached source prefix through this issue's last included observation |
| `static` | Static fields available in that prefix |
| `known_future` | Declared future covariates on the full grid, with missing coverage explicit |

Keys are `series_id`, `issue`, `target_start`, `target_end`, `lead`. Lead is
one-based. Source labels use the package's normalized UTC clock without a
workstation timezone conversion. Context frames retain the configured input
column names. Key-only providers receive `None` for `history`, `static` and
`known_future`; their keys, full grid and cohort identity remain available.

Return exactly `request.keys` plus the ten forecast columns. The package joins
by keys, so output order can differ. Missing, extra or duplicate keys,
nonfinite/nonnumeric values, negative forecasts and crossed deciles raise an
error. No silent sorting, clipping, zero-filling or nearest-issue substitution
is applied to provider output. Point interpretation is the provider's declared
choice; nine quantiles are not an identified distributional mean.

## Time and availability

Every native training row requests forecasts from its own historical issue,
not the final fitting date. The direct-row sampler chooses rows before adding
provider values. Each quantile learner still uses its original observed target
and weight. Added predictors participate in the existing numerical row sort.

With explicit `information_times`, historical issuance is the latest release
time in the included prefix. Every requested target's observation must become
available strictly after that issue. The fitting cutoff must also follow all
included source information. For example, monthly period-start labels may be
released at the following month start; the label alone does not make the total
known earlier. Omitted information times retain the declared timestamp or
period-end convention.

A provider forecast can be consumed immediately when issued. It does not wait
for its target to occur. Supervision remains restricted to actual targets that
have matured by fitting. Near a fitting boundary, only some leads may be
supervised; `keys` contains those rows while `horizon` and `forecast_grid` retain
the full requested horizon.

Only declared future columns enter `known_future`. Coverage beyond the stored
prefix may be missing during fitting. A provider needing additional coverage
must supply lawful pinned information or fail explicitly. Do not substitute
realized future weather or reuse an outer-current forecast vintage at an
earlier historical issue. Deterministic calendars and genuinely fixed plans
can be known in advance.

## Reading a frozen forecast archive

The following provider uses a caller-prepared Pandas frame containing all
required historical and prediction issues. It performs no model inference and
requires no optional Arrow dependency. For large archives, implement the same
contract with an issue-partitioned reader.

```python
class IssuedForecasts:
    requires_context = False

    def __init__(self, table, *, archive_sha256, checkpoint_revision):
        self.provenance = {
            "archive_sha256": archive_sha256,
            "checkpoint_revision": checkpoint_revision,
        }
        self.table = table.copy(deep=True)

    def forecast(self, request):
        keys = list(request.keys.columns)
        # Return only requested rows, retaining their point and labelled deciles.
        result = request.keys.merge(self.table, on=keys, how="left", validate="one_to_one")
        return result
```

The caller generates external forecasts using only information available at
each issue. A retrospective forecast built with the final complete target
series is not a lawful historical predictor. The provider owns inference and
caching; cache identity must include the effective context and covariate
vintage, not only an issue date.

## Persistence and updates

```python
model.save("model.zip")
restored = Sporacast.load("model.zip", zero_shot_forecasters={"external": provider})
restored.update(new_observations, issue_at=next_issue, information_times=new_release_times)
forecast = restored.predict(future=next_known_future)
```

Archives store provider names, column schema and provenance, not provider
objects, credentials or model weights. Loading a provider-enabled model requires
the same names and identities and performs no external inference. Historical
base archives still load without providers. A failed update restores the
previous model forecast/state; caller-owned inference/cache side effects remain
the caller's responsibility. `explain()["zero_shot_forecasts"]` reports the
configuration and design-key/value digests.

## Row budgets

`direct_row_budget=None` retains all supported native direct rows. A positive
integer at least as large as the horizon enables the existing lead-stratified
sampler. A binding budget requires numeric covariates and valid positive
per-series training scales. Inspect the fitted row-support report for available
and sampled counts at every lead. This option does not shorten source history
or alter which future information is permitted.
