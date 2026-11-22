"""Public workflow contracts, independent of any named benchmark."""

import numpy as np
import polars as pl
import pytest


def panel(length=42):
    from datetime import date, timedelta

    return pl.DataFrame(
        {
            "unique_id": [item for item in ("alpha", "beta") for _ in range(length)],
            "ds": [date(2023, 1, 1) + timedelta(days=t) for _ in range(2) for t in range(length)],
            "y": [float(t % 3 == 0) for t in range(length)]
            + [float(2 * (t % 4 == 0)) for t in range(length)],
        }
    )


def test_unfitted_model_explains_candidate_rules_but_cannot_predict():
    from sporacast import Evaluation, Sporacast

    model = Sporacast(freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"))
    space = model.search_space(panel())
    assert space and all("reason" in item for item in space)
    assert model.explain()["fitted"] is False
    with pytest.raises(RuntimeError, match="fit"):
        model.predict()


def test_fit_predict_roundtrip_is_standalone_and_ordered(tmp_path):
    from sporacast import Evaluation, Sporacast

    model = Sporacast(
        freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"), num_threads=1
    )
    model.fit(panel())
    output = model.predict()
    assert output.height == 6
    assert output.select("unique_id", "ds").is_duplicated().sum() == 0
    quantiles = output.select([f"q{j}" for j in range(10, 100, 10)]).to_numpy()
    assert np.all(np.isfinite(quantiles))
    assert np.all(quantiles >= 0)
    assert np.all(np.diff(quantiles, axis=1) >= 0)
    model.save(tmp_path / "model")
    restored = Sporacast.load(tmp_path / "model")
    assert output.equals(restored.predict())
    assert restored.selected_recipe() == model.selected_recipe()


def test_repeat_update_cannot_assimilate_twice():
    from sporacast import Evaluation, Sporacast

    data = panel()
    train, update = (
        data.filter(pl.col("ds") < pl.date(2023, 2, 9)),
        data.filter(pl.col("ds") >= pl.date(2023, 2, 9)),
    )
    model = Sporacast(
        freq="D", horizon=3, evaluation=Evaluation(metric="mase", scale="none"), num_threads=1
    ).fit(train)
    model.update(update)
    output = model.predict()
    model.update(update)
    assert output.equals(model.predict())


def test_calendar_alternative_requires_a_distinct_supported_plan():
    from sporacast import Evaluation, Sporacast

    model = Sporacast(
        freq="D", horizon=3, lags=(1, 7, 14), evaluation=Evaluation(metric="mase", scale="none")
    )
    space = model.search_space(panel(60))
    assert any(item["eligible"] for item in space if item["name"] == "parent:q50")
    assert not any(item["eligible"] for item in space if item["name"].startswith("calendar_"))


@pytest.mark.parametrize(
    ("metric", "contract"),
    [
        ("rmsse", {"metric": "rmsse", "scale": "naive"}),
        ("mase", {"metric": "mase", "scale": "naive"}),
        ("crps9", {"metric": "crps9", "scale": "none"}),
        ("scaled_crps9", {"metric": "crps9", "scale": "activity", "floor": 1.0}),
    ],
)
def test_metric_name_matches_explicit_evaluation_and_roundtrips(metric, contract, tmp_path):
    from sporacast import Evaluation, Sporacast

    simple = Sporacast(freq="D", horizon=2, metric=metric).fit(panel(14))
    explicit = Sporacast(freq="D", horizon=2, evaluation=Evaluation(**contract)).fit(panel(14))
    assert simple.evaluation == explicit.evaluation
    assert simple.predict().equals(explicit.predict())
    simple.save(tmp_path / "model")
    restored = Sporacast.load(tmp_path / "model")
    assert restored.evaluation == explicit.evaluation
    assert restored.predict().equals(explicit.predict())


@pytest.mark.parametrize("metric", ["mean", "median", "mae", "mse", "wape", "custom"])
def test_metric_name_requires_an_actual_loss(metric):
    from sporacast import Sporacast

    with pytest.raises(ValueError, match="metric"):
        Sporacast(freq="D", horizon=2, metric=metric)


def test_metric_name_cannot_silently_override_an_explicit_contract():
    from sporacast import Evaluation, Sporacast

    with pytest.raises(ValueError, match="metric.*evaluation"):
        Sporacast(freq="D", horizon=2, metric="mase", evaluation=Evaluation())
