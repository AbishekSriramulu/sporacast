import numpy as np
import pandas as pd
import pytest

from sporacast import Covariates, Sporacast
from sporacast._zero_shot import ZeroShotFeatures
from sporacast.data import Panel

OUTPUTS = ['point']+[f'q{q}' for q in range(10, 100, 10)]


def pandas_result(value):
    return pd.DataFrame(value.to_dict(as_series=False))


def frame(length=24, covariates=False):
    result = pd.DataFrame({'unique_id': np.repeat(['001', '002'], length),
        'ds': np.tile(pd.date_range('2024-01-01', periods=length), 2),
        'y': np.r_[np.arange(length) % 5+.1, np.arange(length) % 4+.2]})
    if covariates:
        result['weather'] = np.arange(len(result), dtype=float)
        result['price'] = 2.
        result['category'] = np.repeat(['a', 'b'], length)
    return result


class Provider:
    provenance = {'implementation': 'test-provider', 'revision': 'frozen-1'}

    def __init__(self, *, requires_context=True, transform=None):
        self.requires_context = requires_context
        self.transform = transform
        self.requests = []

    def forecast(self, request):
        self.requests.append(request)
        result = request.keys.copy(deep=True)
        result['point'] = 2.+result.lead
        for q in range(10, 100, 10):
            result[f'q{q}'] = result.point+(q/100-.5)
        return result if self.transform is None else self.transform(result)


def setup(*, contextual=True, transform=None):
    provider = Provider(requires_context=contextual, transform=transform)
    service = ZeroShotFeatures({'source': provider}, source_timing='period_end')
    roles = Covariates(static=('category',), historical=('weather',), future=('price',))
    panel = Panel.from_frame(frame(12, covariates=True), 'D', covariates=roles)
    return provider, service, panel


def test_exact_rows_are_key_joined_after_a_provider_reorders_output():
    provider, service, panel = setup(transform=lambda result: result.iloc[::-1])
    coordinates = np.array([[5, 1, 2], [5, 0, 1], [10, 0, 1]])
    values = service.augment(panel, coordinates, horizon=3, training=True)
    np.testing.assert_equal(values[:, 0], [4, 3, 3])
    assert values.shape == (3, 10)
    assert len(provider.requests) == 2
    assert provider.requests[0].keys.series_id.tolist() == ['002', '001']
    assert provider.requests[0].keys.issue.eq(pd.Timestamp('2024-01-07')).all()
    assert service.feature_names == tuple('zero_shot:source:'+name for name in OUTPUTS)


def test_context_is_detached_and_contains_only_the_native_issue_prefix():
    provider, service, panel = setup()
    before = panel.history.copy()
    service.augment(panel, np.array([[5, 0, 1]]), horizon=3, training=True)
    request = provider.requests[0]
    assert request.history.ds.max() == pd.Timestamp('2024-01-06')
    assert set(request.known_future) == {'unique_id', 'ds', 'price'}
    assert not {'y', 'weather'} & set(request.known_future)
    assert request.series_ids == ('001', '002')
    request.history.loc[:, 'y'] = 100000
    np.testing.assert_array_equal(panel.history, before)


def test_key_only_banks_need_no_materialized_history_or_covariates():
    provider, service, panel = setup(contextual=False)
    service.augment(panel, np.array([[5, 0, 1]]), horizon=3, training=True)
    request = provider.requests[0]
    assert request.history is request.known_future is request.static is None
    assert len(request.keys) == 1
    assert len(request.forecast_grid) == 2*3
    assert request.horizon == 3


def test_key_only_lookup_does_not_allocate_full_cohort_by_horizon_metadata(monkeypatch):
    from sporacast._zero_shot import _ForecastGrid

    def forbidden(*args, **kwargs):
        raise AssertionError('a sparse key-only lookup does not need a full grid allocation')
    monkeypatch.setattr(_ForecastGrid, 'frame', forbidden)
    provider, service, panel = setup(contextual=False)
    values = service.augment(panel,np.array([[5,0,1]]),horizon=3,training=True)
    assert values.shape == (1,10) and len(provider.requests[0].keys) == 1


def test_partial_maturity_keeps_full_horizon_without_exposing_future_labels():
    provider, service, panel = setup()
    service.augment(panel, np.array([[10, 0, 1]]), horizon=3, training=True)
    request = provider.requests[0]
    assert request.horizon == 3 and request.keys.lead.tolist() == [1]
    assert request.forecast_grid.lead.max() == 3
    assert request.known_future.price.isna().sum() == 4
    assert 'y' not in request.forecast_grid
    with pytest.raises(ValueError, match='mature'):
        service.augment(panel, np.array([[10, 0, 2]]), horizon=3, training=True)


@pytest.mark.parametrize('change', [
    lambda data: data.iloc[:-1],
    lambda data: pd.concat([data, data.iloc[:1]]),
    lambda data: data.assign(issue=data.issue+pd.Timedelta(days=1)),
    lambda data: data.assign(lead=99),
    lambda data: data.assign(point=np.nan),
    lambda data: data.assign(point=-1.),
    lambda data: data.assign(q10=100.),
])
def test_invalid_provider_outputs_are_rejected_without_repair(change):
    _, service, panel = setup(transform=change)
    with pytest.raises(ValueError):
        service.augment(panel, np.array([[5, 0, 1], [5, 1, 2]]), horizon=3, training=True)


def test_historical_request_uses_the_supplied_observation_release_clock():
    provider, service, panel = setup()
    delayed = panel.ticks+np.timedelta64(2, 'D')
    service.augment(panel, np.array([[5, 0, 1]]), horizon=3, training=True, information_times=delayed)
    assert provider.requests[0].issue_at == pd.Timestamp('2024-01-08')


def test_targets_already_available_at_historical_issue_are_rejected():
    provider, service, panel = setup()
    times = panel.ticks+np.timedelta64(2,'D')
    times[6] = times[5]
    with pytest.raises(ValueError, match='outcome.*available'):
        service.augment(panel, np.array([[5,0,1]]), horizon=3, training=True, information_times=times)
    assert provider.requests == []


def test_later_actuals_cannot_change_features_at_fixed_native_keys():
    _, service, panel = setup()
    keys = np.array([[5, 0, 1], [5, 1, 2]])
    before = service.augment(panel, keys, horizon=3, training=True)
    source = frame(12, covariates=True)
    source.loc[source.ds > pd.Timestamp('2024-01-06'), 'y'] = 10000
    changed = Panel.from_frame(source, 'D', covariates=panel.covariates)
    after = service.augment(changed, keys, horizon=3, training=True)
    np.testing.assert_array_equal(before, after)


def test_omitted_none_and_empty_forecasters_preserve_default_behavior():
    source = frame()
    options = dict(freq='D', horizon=2, metric='crps9', lags=(1, 2), source_timing='period_end')
    baseline = Sporacast(**options).fit(source)
    expected = pandas_result(baseline.predict())
    for empty in (None, {}, [], ()):
        model = Sporacast(**options, zero_shot_forecasters=empty).fit(source)
        pd.testing.assert_frame_equal(pandas_result(model.predict()), expected)
        assert model.selected_recipe() == baseline.selected_recipe()


def test_public_fit_predict_and_reload_use_the_same_provider_configuration(tmp_path):
    provider = Provider(requires_context=False)
    options = dict(freq='D', horizon=2, metric='crps9', lags=(1, 2), source_timing='period_end', direct_row_budget=48)
    model = Sporacast(**options, zero_shot_forecasters={'source': provider}).fit(frame())
    assert model.selected_recipe()['recipe'] == 'direct'
    expected = pandas_result(model.predict())
    assert provider.requests
    assert all(request.history is None for request in provider.requests)
    destination = tmp_path/'forecast.zip'
    model.save(destination)
    with pytest.raises(ValueError, match='provider'):
        Sporacast.load(destination)
    calls = len(provider.requests)
    loaded = Sporacast.load(destination, zero_shot_forecasters={'source': provider})
    assert len(provider.requests) == calls  # Reload never performs external inference.
    pd.testing.assert_frame_equal(pandas_result(loaded.predict()), expected)
    loaded.update(frame(25).groupby('unique_id', sort=False).tail(1))
    assert loaded.predict().height == 4


def test_two_sources_append_exactly_twenty_values_without_changing_native_rows():
    from sporacast._direct import _design

    first = Provider(requires_context=False)
    second = Provider(requires_context=False,
        transform=lambda result: result.assign(**{name: result[name]+10 for name in OUTPUTS}))
    second.provenance = {'implementation': 'second', 'revision': 'frozen-2'}
    service = ZeroShotFeatures({'t0-gamma': second, 'ciproto': first}, source_timing='period_end')
    panel = Panel.from_frame(frame(12), 'D')
    options = dict(horizon=3, lags=(1,2), windows=(3,), selected={5:[(0,1),(1,2)],10:[(1,1)]}, row_count=3)
    original, y, parents, names = _design(panel, **options)
    augmented, other_y, other_parents, augmented_names = _design(panel, **options, zero_shot_features=service)
    np.testing.assert_array_equal(augmented[:,:len(names)], original)
    np.testing.assert_array_equal(other_y, y)
    np.testing.assert_array_equal(other_parents, parents)
    assert augmented_names == names+service.feature_names
    assert augmented.shape[1] == original.shape[1]+20
    assert augmented.dtype == np.float64
    expected = np.column_stack(([3.,4.,3.], *[[3.,4.,3.]+np.array(q/100-.5) for q in range(10,100,10)]))
    np.testing.assert_array_equal(augmented[:,-20:-10], expected)
    np.testing.assert_array_equal(augmented[:,-10:], expected+10)


def test_providers_do_not_replace_process_global_design_or_share_instances():
    from sporacast import _direct

    original = _direct._design
    a, b = Provider(requires_context=False), Provider(requires_context=False)
    options = dict(freq='D', horizon=2, metric='crps9', lags=(1,2), source_timing='period_end')
    one = Sporacast(**options, zero_shot_forecasters={'one': a}).fit(frame())
    count = len(a.requests)
    Sporacast(**options, zero_shot_forecasters={'two': b}).fit(frame())
    assert _direct._design is original
    assert len(a.requests) == count and b.requests
    assert one.explain()['zero_shot_forecasts']['providers'].keys() == {'one'}


def test_failed_provider_update_restores_previous_forecast_and_diagnostics():
    provider = Provider(requires_context=False)
    model = Sporacast(freq='D', horizon=2, metric='crps9', lags=(1,2), source_timing='period_end',
                      zero_shot_forecasters={'source': provider}).fit(frame())
    expected = pandas_result(model.predict())
    diagnostics = model.explain()['zero_shot_forecasts']
    provider.transform = lambda result: result.assign(point=np.nan)
    with pytest.raises(ValueError, match='finite'):
        model.update(frame(25).groupby('unique_id', sort=False).tail(1))
    provider.transform = None
    pd.testing.assert_frame_equal(pandas_result(model.predict()), expected)
    assert model.explain()['zero_shot_forecasts'] == diagnostics


def test_reload_rejects_changed_provider_identity_before_inference(tmp_path):
    provider = Provider(requires_context=False)
    model = Sporacast(freq='D', horizon=2, metric='crps9', lags=(1,2), source_timing='period_end',
                      zero_shot_forecasters={'source': provider}).fit(frame())
    archive = tmp_path/'provider.zip'
    model.save(archive)
    changed = Provider(requires_context=False)
    changed.provenance = {'implementation': 'test-provider', 'revision': 'another-revision'}
    with pytest.raises(ValueError, match='provider configuration'):
        Sporacast.load(archive, zero_shot_forecasters={'source': changed})
    assert changed.requests == []


def test_changed_known_future_values_are_not_hidden_by_an_issue_only_cache():
    class PriceProvider(Provider):
        def forecast(self, request):
            self.requests.append(request)
            result = request.keys.merge(request.known_future.rename(columns={
                'unique_id':'series_id', 'ds':'target_start'}), on=['series_id','target_start'],
                validate='one_to_one').drop(columns='price')
            result['point'] = request.known_future.price.to_numpy()
            for q in range(10,100,10):
                result[f'q{q}'] = result.point
            return result

    panel = Panel.from_frame(frame(12,covariates=True), 'D', covariates=Covariates(
        static=('category',), historical=('weather',), future=('price',)))
    provider = PriceProvider()
    service = ZeroShotFeatures({'price-source': provider}, source_timing='period_end')
    coordinates = np.array([[11,0,1],[11,0,2],[11,1,1],[11,1,2]])
    future = pd.DataFrame({'unique_id':np.repeat(panel.ids,2),
                           'ds':np.tile(panel.future_dates(2),2), 'price':10.})
    first = service.augment(panel, coordinates, horizon=2, training=False, future=future)
    second = service.augment(panel, coordinates, horizon=2, training=False, future=future.assign(price=20.))
    np.testing.assert_array_equal(first, np.full((4,10),10.))
    np.testing.assert_array_equal(second, np.full((4,10),20.))


def test_validation_features_and_v1_selection_ignore_later_v2_outcomes():
    import json

    from sporacast import ValidationOrigin, ValidationPlan

    def origin(day):
        issue = pd.Timestamp(f'2024-01-{day:02}', tz='UTC')
        return ValidationOrigin(issue-pd.Timedelta(days=1), issue, issue+pd.Timedelta(days=2))
    plan = ValidationPlan(v1=(origin(21),origin(23)),v2=(origin(25),origin(27)),source_timing='period_end')
    source = frame(30)
    outcomes = source.copy(deep=True)
    outcomes.loc[outcomes.ds >= pd.Timestamp('2024-01-25'),'y'] = 10000.
    results = []
    early_requests = []
    for data in (source,outcomes):
        provider = Provider()
        model = Sporacast(freq='D',horizon=2,metric='crps9',lags=(1,2),source_timing='period_end',
            direct_row_budget=48,zero_shot_forecasters={'source':provider})
        model.fit(data.loc[data.ds < '2024-01-21'],validation=data.loc[data.ds >= '2024-01-21'],
                  validation_plan=plan,issue_at=pd.Timestamp('2024-01-31',tz='UTC'))
        results.append(json.dumps(model.validation_results('v1'),sort_keys=True,default=str))
        early_requests.append([(r.issue_at,r.keys.to_json(date_format='iso'),r.history.to_json(date_format='iso'))
            for r in provider.requests if r.issue_at <= pd.Timestamp('2024-01-23')])
    assert results[0] == results[1]
    assert early_requests[0] == early_requests[1]


@pytest.mark.parametrize('frequency,horizon', [('D',7),('W-SUN',1),('MS',1)])
def test_public_provider_path_supports_real_release_clocks_across_frequencies(frequency,horizon):
    ticks = pd.date_range('2020-01-01',periods=38,freq=frequency)
    times = ticks+(pd.offsets.MonthBegin() if frequency == 'MS' else pd.Timedelta(days=1))
    source = pd.DataFrame({'unique_id':np.repeat(['a','b','c'],38), 'ds':np.tile(ticks,3),
                           'y':np.arange(114) % 5})
    class ReleasedProvider(Provider):
        def forecast(self, request):
            cutoff = request.history.ds.max()
            available = cutoff+(pd.offsets.MonthBegin() if frequency == 'MS' else pd.Timedelta(days=1))
            assert available <= request.issue_at
            assert request.forecast_grid.target_start.min() == cutoff+pd.tseries.frequencies.to_offset(frequency)
            return super().forecast(request)
    provider = ReleasedProvider()
    model = Sporacast(freq=frequency,horizon=horizon,metric='scaled_crps9',
                      zero_shot_forecasters={'source':provider})
    model.fit(source,issue_at=times[-1]+pd.Timedelta(1,'ns'),information_times=times)
    assert model.predict().height == 3*horizon
    assert provider.requests


def test_contextual_and_polars_provider_paths_do_not_require_pyarrow(monkeypatch):
    import polars as pl

    from sporacast.data import as_polars

    def forbidden(*args, **kwargs):
        raise ModuleNotFoundError('pyarrow is not a declared package dependency')
    monkeypatch.setattr(pl.DataFrame, 'to_pandas', forbidden)
    class PolarsProvider(Provider):
        def forecast(self, request):
            return as_polars(super().forecast(request))
    provider = PolarsProvider()
    model = Sporacast(freq='D',horizon=2,metric='crps9',lags=(1,2),
        covariates=Covariates(static=('category',),historical=('weather',),future=('price',)),
        source_timing='period_end',zero_shot_forecasters={'source':provider})
    model.fit(frame(covariates=True))
    future = pd.DataFrame({'unique_id':np.repeat(['001','002'],2),
        'ds':np.tile(pd.date_range('2024-01-25',periods=2),2),'price':2.})
    assert model.predict(future=future).height == 4


@pytest.mark.parametrize('frequency,horizon',[('D',7),('W-SUN',1),('MS',1)])
@pytest.mark.parametrize('reload_model',[False,True])
def test_future_covariate_prediction_keeps_actual_clock_after_fit_reload_and_update(
    frequency,horizon,reload_model,tmp_path
):
    ticks = pd.date_range('2020-01-01',periods=18,freq=frequency)
    release = pd.offsets.MonthBegin() if frequency == 'MS' else pd.Timedelta(days=1)
    times = ticks+release
    source = pd.DataFrame({'unique_id':np.repeat(['001','002'],18),'ds':np.tile(ticks,2),
        'y':np.arange(36)%5+.1,'price':2.})
    provider = Provider()
    issue = times[-1].tz_localize('UTC')+pd.Timedelta(hours=6)
    model = Sporacast(freq=frequency,horizon=horizon,metric='crps9',lags=(1,2),
        covariates=Covariates(future=('price',)),zero_shot_forecasters={'source':provider})
    model.fit(source,information_times=times,issue_at=issue)
    if reload_model:
        path = tmp_path/'clock.zip'
        model.save(path)
        model = Sporacast.load(path,zero_shot_forecasters={'source':provider})
    offset = pd.tseries.frequencies.to_offset(frequency)
    def future(last):
        return pd.DataFrame({'unique_id':np.repeat(['001','002'],horizon),
            'ds':np.tile(pd.date_range(last+offset,periods=horizon,freq=frequency),2),'price':2.})
    model.predict(future=future(ticks[-1]))
    assert provider.requests[-1].issue_at == issue.tz_localize(None)
    next_tick = ticks[-1]+offset
    next_release = next_tick+release
    model.update(pd.DataFrame({'unique_id':['001','002'],'ds':[next_tick,next_tick],'y':[1.1,2.1],'price':2.}),
        information_times=[next_release],issue_at=next_release.tz_localize('UTC')+pd.Timedelta(hours=6))
    model.predict(future=future(next_tick))
    assert provider.requests[-1].issue_at == next_release+pd.Timedelta(hours=6)
