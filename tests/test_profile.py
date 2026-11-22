"""History support and feature proposals do not inspect identities or targets ahead."""

import importlib.util
import json

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec("sporacast.profile") is not None, "Profile primitive is absent"
    from sporacast.profile import Profile, profile

    return Profile, profile


def test_manual_lags_preserve_order_and_repetition_and_roundtrip():
    Profile, profile = api()
    p = profile(np.array([[0.0, 1.0, 0.0, 2.0] * 8]), "D", 2, lags=(3, 1, 3))
    assert p.lags == (3, 1, 3)
    assert Profile.from_dict(json.loads(json.dumps(p.to_dict()))).to_dict() == p.to_dict()
    with pytest.raises(ValueError):
        profile([[1.0, 2.0, 3.0]], "D", 1, lags=(0,))


def test_observed_support_not_unknown_padding_drives_windows():
    _, profile = api()
    x = np.array(
        [
            [np.nan] * 20 + [0.0, 1.0, 0.0, 0.0, 2.0, 0.0],
            [np.nan] * 20 + [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        ]
    )
    p = profile(x, "D", 1)
    assert p.support["observed_min"] == 6 and max(p.windows) <= 6
    assert p.support["positive_events"] == 3
    assert p.lags[0] == 1


def test_constant_and_fractional_histories_have_honest_support_reasons():
    _, profile = api()
    constant = profile(np.zeros((2, 40)), "D", 3)
    assert constant.lags == (1,) and constant.reasons
    fractional = profile([[0.2, 0.0, 0.4, 0.0, 0.1, 0.0]], "2D", 1)
    assert fractional.support["count_target"] is False
    assert fractional.to_dict() == profile([[0.2, 0.0, 0.4, 0.0, 0.1, 0.0]], "2D", 1).to_dict()


def test_long_history_windows_are_bounded_and_keep_horizon_period_and_endpoint():
    _, profile = api()
    for freq, length, nominal in (("W", 1000, 52), ("D", 6000, 7)):
        p = profile(np.zeros((2, length)), freq, 1)
        assert len(p.windows) <= 8
        assert max(p.windows) == min(length, 4096)
        assert 1 in p.windows and nominal in p.windows
        assert p.support["patch_capacity"] == 4096


@pytest.mark.parametrize(
    "history", [np.arange(128, dtype=float), 10.0 + 10.0 * 0.97 ** np.arange(128)]
)
def test_persistent_dependence_is_not_invented_as_a_seasonal_period(history):
    _, profile = api()
    p = profile(history[None, :], "2D", 1)
    assert 2 in p.lags  # A useful dependence lag is separate from a seasonal cycle.
    assert p.period == 1
    assert p.support["period_source"] == "nonseasonal_fallback"


@pytest.mark.parametrize("freq, nominal", [("MS", 12), ("W", 52), ("h", 24)])
def test_calendar_prior_uses_representative_observed_cycles_not_padded_grid(freq, nominal):
    _, profile = api()
    lengths = (nominal // 2, nominal, 3 * nominal, 4 * nominal)
    history = np.full((len(lengths), max(lengths)), np.nan)
    for row, length in zip(history, lengths, strict=True):
        row[-length:] = 1.0
    p = profile(history, freq, 1)
    assert p.support["observed_q1"] < 2 * nominal
    assert p.period == nominal
    assert p.support["period_source"] == "calendar_prior"
    assert p.support["calendar_min_cycles"] == 2
    assert p.support["calendar_cycles_median"] >= 2
    assert p.support["period_is_accuracy_claim"] is False


def test_insufficient_calendar_cycles_do_not_fall_back_to_a_decaying_acf_lag():
    _, profile = api()
    p = profile(np.arange(20, dtype=float)[None, :], "MS", 1)
    assert 2 in p.lags
    assert p.period == 1
    assert p.support["period_source"] == "nonseasonal_fallback"
    assert "representative" in " ".join(p.reasons)
