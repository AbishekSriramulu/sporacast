# Forecasting method

Sporacast separates a distribution, a point action, and the criterion used to
choose them. A median minimizes expected absolute loss, while a path geometric
median minimizes expected Euclidean path distance. Neither is the same as an
expected value. Changing scale or aggregation can change the ranking of
imperfect forecasts even when their ideal forecast action is unchanged.

## Profile and validation

The training profile measures usable history, occurrence, positive-size
dispersion, burst concentration, dependence and simple baseline residuals.
Automatic lags use support-adjusted training autocorrelation. A bounded
multirate window bank combines horizon, supported seasonal scale and long-run
history. Calendar periods are priors for coordinates, not declarations that a
particular architecture wins. Manual lag choices remain explicit.

These measurements admit capabilities, not winners. V1 compares the admitted
complete forecasts using the caller's evaluation contract. V2 evaluates a small
correction menu on forecasts genuinely issued from its earlier mature history.
Identity is always a control. Warmup predictions remain in policy scores, and
numerical ties favor fewer fitted mechanisms.

When V1 selects a count-law family, V2 also compares that same family's existing
parent, residual, bag and support-projected laws. Its feature plan, calendar and
point readout stay fixed. Some residual mechanisms need more mature origins
than early V1 supplies, so their V2 forecasts retain every warmup and fallback.
Identity is the first control. The selected effective law is stored explicitly;
updates and state restoration use it without selecting again.

For supported target-only counts with a CRPS9-family objective, the catalog also
admits the unwrapped global occurrence/positive-size law, `hurdle:q50`. This law
is already fitted inside the structured bank. Its point is its own median; it
does not wait for outer-origin adaptive pooling to acquire enough history.

V1 compares it with the best other admitted recipe on the same strictly mature
origins. If it wins, both become finalists for V2. V2 compares its identity
forecast with the other finalist's unchanged complete correction menu. These
are whole forecast alternatives: a residual trained for the adaptive parent is
never added to the unwrapped law. Existing controls win numerical ties. The raw
law needs at least three mature V2 origins and improvement in two of three
consecutive blocks against the best reference policy before it can replace it.
Without V2, the reference remains selected. This is a validation-support rule,
not a guarantee of future superiority.

The final report names both V1 finalists and the actual V2-selected producer.
Frequency and dataset identity do not determine their selection. Raw-only
contexts do not fit unused residual workers; saving, loading and updating that
producer require only its local statistical runtime.

## Distribution alternatives

The empirical control inverts each observed training distribution. Direct
quantile trees share a causal lag/window/covariate design and fit nine quantile
heads. Their training categorical statistics use one past snapshot per issue,
including when a category is known at a future target timestamp. Future target
values cannot enter that snapshot.

The direct learner counts legal supervised rows from the contiguous
observed suffix of each series, then allocates the design once. Feature
values and row order follow the ordinary chronological training loop.
Covariates use the same per-series grid as the target. Every valid
supervised row contributes to fitting.

For supported target-only count panels, the structured bank separates
occurrence from positive size. A hurdle distribution has

\[
F(y)=1-p+pF_+(y),\qquad y\geq0,
\]

where `p` is positive-occurrence probability and `F_+` is a conditional positive
law. Its lower quantiles can correctly equal zero. The bank keeps empirical
recent/long controls, pooled and local occurrence/size estimates, conditional
CDF and singleton controls, and a supported severity contraction. Local
occurrence includes Beta-Bernoulli/empirical-Bayes shrinkage. These are useful
distinct mechanisms; none is a pretrained model.

Causal parent selection compares donor families and pooled/profile alternatives
using only previously issued mature losses. Lower-tail controls are kept
separate from upper-tail shape. Internal controls with zero recent weight are
still needed to support honest later choices and fallback behavior.

## Own-issued residual learning

For base decile `q`, training scale `s`, and observed count `y`, a residual target
is formed from the normalized discrepancy between the actual and the law that
was issued before observing it. The original law and issue-time profile are
immutable. They are not replaced by a forecast recomputed with hindsight.

Residual quantile trees use the common profile and issued-law coordinates.
Exact weighted-quantile initialization and leaf updates retain the loss's
asymmetry. Corrections are transformed back to target units, projected to
nonnegative support and rearranged into ordered quantiles.

The bag fits eight complementary members from chronological overlap blocks.
Repeated target dates stay in their overlap component; they are not treated as
independent new temporal evidence. Antithetic member weights pair complementary
perturbations. Raw bag, native residual law and supported lower-tail projections
remain matched alternatives. Insufficient mature support falls back visibly.
The member count is an algorithmic variance-control choice, not a learned
dataset fingerprint or a claim of eight independent samples.

## Count calibration and point actions

For a fractional count quantile, the calibration event is `Y <= floor(q)`.
A restricted two-coefficient Bernoulli calibration uses only mature issued
origins, equal total mass per origin, a fixed ridge prior, and an identity
fallback before three supported origins. It is a likelihood calibration, not
a disguised optimization of a scaled pinball score.

For RMSSE point decisions this can modify an auxiliary count law while leaving
the public deciles unchanged. H=1 reads the median. Longer horizons use a
deterministic approximation to a path geometric median: equal-mass nine-atom
marginals, independent leads, 512 Sobol samples and 30 Weiszfeld iterations.
Those assumptions are explicit approximations; they do not reconstruct missing
tails or learn a joint dependence law. Absolute-loss decisions use coordinate
medians. Public probability scores evaluate the submitted deciles directly.

The point-correction menu compares identity, an uncalibrated distribution
readout, calibration using earlier V2 origins, and calibration carrying forward
the V1-selected recipe's genuinely issued V1 laws. Carryover uses the same
calibrator, prior and minimum support; it does not recompute historical
forecasts with the final fitted model. Target availability must precede the
current issue, and the outcome must already have been received.

Carrying history forward is an eligible option for every count panel evaluated
with RMSSE, independent of frequency or dataset identity. It must beat the
simpler controls on complete prequential V2 performance, including warmups,
and improve at least two of three consecutive V2 blocks. Fewer than three V2
origins cannot establish that additional policy. The selected calibration is
fitted from its permitted history, saved with its source-origin keys, and
frozen for subsequent updates. It changes only the point action; the public
probability forecast remains unchanged.

## Mathematical score contracts

For case `i`, horizon `H`, historical lag `m`, and training length `T`,

\[
\mathrm{RMSSE}_i=
\sqrt{\frac{H^{-1}\sum_h(y_{ih}-p_{ih})^2}
{(T-m)^{-1}\sum_{t=m+1}^{T}(y_{it}-y_{i,t-m})^2}}.
\]

Unknown leading pairs are excluded; observed zeros remain. The denominator,
seasonal lag, any declared floor and undefined-scale rule are common to all
models. Mean-case RMSSE averages these roots. Root mean MSSE instead averages
the inner ratios before taking a root and is a different objective.

For deciles `Q={0.1,...,0.9}`,

\[
\mathrm{sCRPS9}_i=\frac{2}{9Hs_i}
\sum_{h,\tau\in Q}\rho_\tau(y_{ih}-q_{ih\tau}),
\quad \rho_\tau(u)=\max(\tau u,(\tau-1)u).
\]

Positive historical scaling and fixed arithmetic weights preserve the
incentives of the submitted quantile scores. Data-dependent future Zero
normalization or median reductions do not inherit that guarantee. The evaluator
keeps those contracts distinguishable rather than attaching one ambiguous
"CRPS" label to them all.

## Feature preparation reuse

Within one statistical-bank fit and issuance, identical histories and frozen
feature plans share their raw feature arrays. Keys include the complete history,
missing-value pattern and plan, including its seed. Each learner still constructs
its own eligible rows, targets, weights and canonical training order. A private
one-GiB least-recently-used bound limits retained arrays; larger blocks are
recomputed. The temporary arrays are cleared after issuance or an error and are
not saved with a fitted model. This changes execution cost, not recipe selection.
