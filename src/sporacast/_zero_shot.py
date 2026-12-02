"""Instance-local, issue-aligned optional predictors supplied by the caller."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
import polars as pl

from .data import _utc_ticks, as_polars

KEYS = ('series_id', 'issue', 'target_start', 'target_end', 'lead')
OUTPUTS = ('point',)+tuple(f'q{q}' for q in range(10, 100, 10))


@dataclass(frozen=True)
class _ForecastGrid:
    series_ids: tuple
    issue: pd.Timestamp
    starts: tuple
    ends: tuple

    def frame(self):
        horizon = len(self.starts)
        return pd.DataFrame(dict(
            series_id=np.repeat(np.asarray(self.series_ids,dtype=object),horizon),
            issue=self.issue, target_start=np.tile(np.asarray(self.starts,dtype='datetime64[ns]'),len(self.series_ids)),
            target_end=np.tile(np.asarray(self.ends,dtype='datetime64[ns]'),len(self.series_ids)),
            lead=np.tile(np.arange(1,horizon+1),len(self.series_ids))))


@dataclass(frozen=True)
class ZeroShotRequest:
    """Detached permitted inputs; keys are the exact native rows requested.

    ``forecast_grid`` always describes the full configured horizon. It contains
    no actual targets. ``known_future`` may have explicit missing coverage near
    a historical training cutoff; providers must not invent future vintages.
    Key-only archive providers set ``requires_context=False`` and receive None
    for the three context frames. The caller owns inference and disk caching.
    """

    issue_at: pd.Timestamp
    frequency: str
    source_timing: str
    horizon: int
    series_ids: tuple
    keys: pd.DataFrame
    _grid: _ForecastGrid
    history: pd.DataFrame | None
    static: pd.DataFrame | None
    known_future: pd.DataFrame | None

    @cached_property
    def forecast_grid(self):
        # Safe lazy metadata contains only identifiers and target timestamps;
        # it never retains a Panel, labels, context callback or backing array.
        return self._grid.frame()


def normalize_forecasters(value):
    if value is None:
        return {}
    if isinstance(value, Mapping):
        providers = dict(value)
    elif isinstance(value, (list, tuple)) and not value:
        return {}
    else:
        raise TypeError('zero_shot_forecasters must be a mapping of names to providers')
    for name, provider in providers.items():
        if not isinstance(name, str) or not name.strip() or ':' in name:
            raise ValueError('provider names must be nonempty strings without a colon')
        if not callable(getattr(provider, 'forecast', None)):
            raise TypeError(f'provider {name!r} must expose forecast(request)')
    return {name: providers[name] for name in sorted(providers)}


def _identity(provider):
    provenance = getattr(provider, 'provenance', None)
    if not isinstance(provenance, Mapping) or not provenance:
        raise ValueError('each provider needs nonempty, serializable frozen provenance')
    try:
        return json.loads(json.dumps(dict(provenance), sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError('provider provenance must be finite JSON data') from error


def _naive_clock(value):
    stamp = pd.Timestamp(value)
    return stamp if stamp.tz is None else stamp.tz_convert('UTC').tz_localize(None)


def _pandas(frame):
    # Polars.to_pandas requires optional pyarrow. NumPy copies retain nanosecond
    # timestamps and detach every column without adding a default dependency.
    return pd.DataFrame({name:frame[name].to_numpy().copy() for name in frame.columns})


class ZeroShotFeatures:
    """No global hooks or model downloads. Providers execute only on requested rows."""

    def __init__(self, providers, *, source_timing):
        self.providers = normalize_forecasters(providers)
        if not self.providers or source_timing not in ('timestamp', 'period_end'):
            raise ValueError('nonempty providers and a valid source timing are required')
        self.source_timing = source_timing
        self.identities = {name: _identity(provider) for name, provider in self.providers.items()}
        self.contextual = {name: getattr(provider, 'requires_context', True)
                           for name, provider in self.providers.items()}
        if any(not isinstance(value, bool) for value in self.contextual.values()):
            raise ValueError('provider requires_context must be boolean')
        self.feature_names = tuple(f'zero_shot:{name}:{column}'
                                   for name in self.providers for column in OUTPUTS)
        self.events = []

    def manifest(self):
        return dict(version=1, source_timing=self.source_timing,
                    providers={name: dict(provenance=deepcopy(self.identities[name]),
                                          requires_context=self.contextual[name]) for name in self.providers},
                    feature_names=list(self.feature_names), outputs=list(OUTPUTS))

    def verify_manifest(self, saved):
        if saved != self.manifest():
            raise ValueError('saved provider configuration differs from supplied providers')

    def _context(self, panel, tick, grid, provider, future):
        selected = panel.frame.filter(pl.col(panel.time_col) <= pl.lit(panel.ticks[tick]))
        length = getattr(provider, 'context_length', None)
        if length is not None:
            if isinstance(length, bool) or not isinstance(length, int) or length < 1:
                raise ValueError('provider context_length must be a positive integer or None')
            start = panel.ticks[max(0, tick-length+1)]
            selected = selected.filter(pl.col(panel.time_col) >= pl.lit(start))
        history = _pandas(selected)
        columns = [panel.id_col, *panel.covariates.static]
        static = history[columns].drop_duplicates(panel.id_col).copy(deep=True)
        known = grid[['series_id','target_start']].rename(columns={
            'series_id':panel.id_col, 'target_start':panel.time_col}).copy(deep=True)
        names = list(panel.covariates.future)
        if names:
            source = _pandas(panel.frame.select(panel.id_col, panel.time_col, *names))
            known = known.merge(source, on=[panel.id_col,panel.time_col], how='left', validate='one_to_one')
            if future is not None:
                additional = as_polars(future).select(panel.id_col, panel.time_col, *names)
                additional = additional.with_columns(pl.Series(panel.time_col, _utc_ticks(additional[panel.time_col])))
                extra = _pandas(additional)
                if extra.duplicated([panel.id_col,panel.time_col]).any():
                    raise ValueError('duplicate provider known-future keys')
                joined = known.merge(extra, on=[panel.id_col,panel.time_col], how='left',
                                     suffixes=('', '__supplied'), validate='one_to_one')
                for name in names:
                    old, new = joined[name], joined[name+'__supplied']
                    conflict = old.notna() & new.notna() & old.ne(new)
                    if conflict.any():
                        raise ValueError('conflicting provider known-future values')
                    known[name] = old.where(old.notna(), new)
        return history, static, known

    @staticmethod
    def _outputs(value, keys):
        result = _pandas(value) if isinstance(value, pl.DataFrame) else value
        if not isinstance(result, pd.DataFrame) or result.columns.duplicated().any():
            raise ValueError('provider must return a uniquely named Pandas or Polars frame')
        if set(result) != set(KEYS+OUTPUTS):
            raise ValueError('provider output must contain exactly the requested keys, point and nine deciles')
        result = result.copy(deep=True)
        for column in ('issue','target_start','target_end'):
            try:
                result[column] = pd.to_datetime(result[column], utc=True).dt.tz_localize(None)
            except (TypeError, ValueError) as error:
                raise ValueError('invalid provider key timestamp') from error
        if (not pd.api.types.is_integer_dtype(result.lead) or result[list(KEYS)].isna().any().any()
                or result.duplicated(list(KEYS)).any()):
            raise ValueError('invalid or duplicate provider forecast keys')
        expected = pd.MultiIndex.from_frame(keys[list(KEYS)])
        actual = pd.MultiIndex.from_frame(result[list(KEYS)])
        positions = actual.get_indexer(expected)
        if len(actual) != len(expected) or (positions < 0).any():
            raise ValueError('provider output does not match the exact requested issue/series/lead keys')
        if any(not pd.api.types.is_numeric_dtype(result[c]) or pd.api.types.is_bool_dtype(result[c]) for c in OUTPUTS):
            raise ValueError('provider forecasts must be numeric')
        values = result[list(OUTPUTS)].to_numpy(dtype=np.float64)[positions]
        if not np.isfinite(values).all() or (values < 0).any() or (np.diff(values[:,1:], axis=1) < 0).any():
            raise ValueError('provider forecasts must be finite, nonnegative and ordered by decile')
        return values

    def augment(self, panel, coordinates, *, horizon, training, future=None,
                information_times=None, issue_at=None):
        coordinates = np.asarray(coordinates, dtype=np.int64).reshape(-1,3)
        output = np.empty((len(coordinates), len(self.feature_names)), dtype=np.float64)
        offset = pd.tseries.frequencies.to_offset(panel.freq)
        clock = (panel.ticks if self.source_timing == 'timestamp' else
                 np.array([pd.Timestamp(t)+offset for t in panel.ticks], dtype='datetime64[ns]'))
        if information_times is not None:
            clock = np.asarray(information_times, dtype='datetime64[ns]')
        if clock.shape != panel.ticks.shape or np.isnat(clock).any():
            raise ValueError('provider information times differ from the source grid')
        order = np.argsort(coordinates[:,0], kind='stable')
        boundaries = np.r_[0, np.flatnonzero(np.diff(coordinates[order,0]))+1, len(order)]
        key_hash, feature_hash = hashlib.sha256(), hashlib.sha256()
        issued = 0
        for left,right in zip(boundaries[:-1], boundaries[1:], strict=True):
            if left == right:
                continue
            positions = order[left:right]
            ticks, parents, leads = coordinates[positions].T
            tick = int(ticks[0])
            if tick < 0 or tick >= len(panel.ticks) or (parents < 0).any() or (parents >= len(panel.ids)).any():
                raise ValueError('provider coordinates differ from the native source panel')
            if (leads < 1).any() or (leads > horizon).any():
                raise ValueError('provider lead differs from the configured horizon')
            now = (pd.Timestamp(panel.ticks[tick])+offset if self.source_timing == 'period_end'
                   else pd.Timestamp(panel.ticks[tick])+pd.Timedelta(1,'ns'))
            if information_times is not None:
                # Native rows include this entire source prefix. Its actual
                # release clock, rather than its timestamp label, defines the
                # earliest lawful historical issuance.
                now = pd.Timestamp(clock[:tick+1].max())
            if not training and issue_at is not None:
                now = _naive_clock(issue_at)
            if (clock[:tick+1] > now.to_datetime64()).any():
                raise ValueError('native historical information was unavailable at provider issue')
            starts = pd.date_range(pd.Timestamp(panel.ticks[tick])+offset, periods=horizon, freq=offset)
            if training:
                targets = tick+leads
                if ((targets >= len(panel.ticks)).any()
                        or not np.isfinite(panel.history[parents,targets]).all()):
                    raise ValueError('native supervised provider targets are not mature')
                if (clock[targets] <= now.to_datetime64()).any():
                    raise ValueError('native target outcome was already available at historical provider issue')
                if not np.array_equal(starts.to_numpy()[leads-1], panel.ticks[targets]):
                    raise ValueError('native provider targets disagree with the source grid')
            elif tick != len(panel.ticks)-1:
                raise ValueError('prediction provider issue must use the native ending prefix')
            ends = starts+offset
            keys = pd.DataFrame(dict(series_id=np.asarray(panel.ids,dtype=object)[parents], issue=now,
                target_start=starts.to_numpy()[leads-1], target_end=ends.to_numpy()[leads-1], lead=leads))
            grid = _ForecastGrid(tuple(panel.ids),now,tuple(starts),tuple(ends))
            parts = []
            for name,provider in self.providers.items():
                if _identity(provider) != self.identities[name]:
                    raise ValueError('provider provenance changed after construction')
                history, static, known = (self._context(panel,tick,grid.frame(),provider,future)
                                           if self.contextual[name] else (None,None,None))
                request = ZeroShotRequest(now, panel.freq, self.source_timing, horizon, tuple(panel.ids),
                    keys.copy(deep=True), grid, history, static, known)
                returned = provider.forecast(request)
                if _identity(provider) != self.identities[name]:
                    raise ValueError('provider provenance changed during inference')
                parts.append(self._outputs(returned,keys))
            values = np.column_stack(parts)
            output[positions] = values
            key_hash.update(pd.util.hash_pandas_object(keys,index=False).to_numpy().tobytes())
            feature_hash.update(values.tobytes())
            issued += 1
        self.events.append(dict(training=training, rows=len(coordinates), issuances=issued,
                                keys_sha256=key_hash.hexdigest(), features_sha256=feature_hash.hexdigest()))
        return output
