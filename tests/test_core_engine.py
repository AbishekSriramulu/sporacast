"""Small characterization of the causal law core; no panel replay or neural fit."""

import unittest
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

try:
    from sporacast._core.engine import LawEngine, path_norm, q50
except ImportError:
    LawEngine = q50 = path_norm = None

UTC = timezone.utc


class IdentityLearner:
    def predict(self, design, quantiles, scale, point):
        return type("Prediction", (), {"quantiles": quantiles.copy()})()


class WarmupBag:
    active_ = False
    receipt_ = {"active": False, "training_origins": 1, "member_fits": 0}

    def raw_quantiles(self, design, quantiles, scale, native):
        return native.copy()


class IdentityBackend:
    lightgbm_version = "4.7.0"

    def fit_issued_quantiles(self, design, residual_rows, scale_rows, *, mode):
        self.rows = len(design)
        return IdentityLearner()

    def fit_bagged_quantiles(self, origins, *, issue_at, seed, horizon):
        return WarmupBag()


class CoreEngineTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(LawEngine, "the standalone law core must be implemented")
        self.history = np.array(
            [[0, 1, 0, 2, 0, 1], [np.nan, np.nan, 1, 0, 2, 0]], dtype=np.float64
        )
        self.ticks = np.arange("2020-01-01", "2020-01-07", dtype="datetime64[D]").astype(
            "datetime64[ns]"
        )
        self.issue = datetime(2020, 1, 6, 0, 0, 1, tzinfo=UTC)
        self.available = datetime(2020, 1, 9, tzinfo=UTC)

    def engine(self, backend=None):
        return LawEngine(2, 3, (1, 2), (2, 4), num_threads=1, backend=backend)

    def issue_one(self, engine, key="one", history=None, ticks=None, issue=None, available=None):
        return engine.issue(
            self.history if history is None else history,
            self.ticks if ticks is None else ticks,
            ("a", "b"),
            key,
            self.issue if issue is None else issue,
            self.available if available is None else available,
        )

    def later(self, days):
        history = np.column_stack([self.history, np.zeros((2, days))]).astype(np.float64)
        ticks = np.arange(
            "2020-01-01",
            np.datetime64("2020-01-07") + np.timedelta64(days, "D"),
            dtype="datetime64[D]",
        ).astype("datetime64[ns]")
        return history, ticks

    def test_one_lead_median_and_point_actions_preserve_probability(self):
        q = np.arange(18, dtype=float).reshape(2, 1, 9)
        original = q.copy()
        np.testing.assert_array_equal(q50(q), q[:, :, 4])
        np.testing.assert_array_equal(path_norm(q), q[:, :, 4])
        np.testing.assert_array_equal(q, original)

    def test_constant_paths_have_exact_norm_action(self):
        q = np.repeat(np.array([[[2.0], [5.0]], [[0.0], [1.0]]]), 9, axis=2)
        np.testing.assert_array_equal(path_norm(q), np.array([[2.0, 5.0], [0.0, 1.0]]))

    def test_generic_grid_and_parent_only_capability(self):
        engine = self.engine()
        result = self.issue_one(engine)
        self.assertEqual(set(result["quantiles"]), {"parent", "hurdle"})
        np.testing.assert_array_equal(
            result["quantiles"]["hurdle"],
            engine._records[-1]["external_laws"]["conditional_hurdle"],
        )
        self.assertEqual(result["quantiles"]["parent"].shape, (2, 2, 9))
        self.assertEqual(result["support"]["mature_origin_ids"], [])
        self.assertIn("native", result["support"]["unavailable"])
        self.assertEqual(result["profile"]["feature_plan"]["period"], 3)
        self.assertFalse(result["profile"]["known"][1].all())

    def test_declared_monthly_calendar_with_two_observations(self):
        engine = LawEngine(1, 1, (1,), (1, 2), freq="MS")
        ticks = pd.date_range("2020-01-01", periods=2, freq="MS").values
        result = engine.issue(
            np.array([[0.0, 1.0]]),
            ticks,
            ("a",),
            "monthly",
            datetime(2020, 2, 1, 0, 0, 1, tzinfo=UTC),
            datetime(2020, 3, 2, tzinfo=UTC),
        )
        np.testing.assert_array_equal(
            result["target_dates"], pd.DatetimeIndex(["2020-03-01"]).values
        )
        self.assertEqual(engine.state_dict()["constructor"]["freq"], "MS")

    def test_declared_business_calendar_does_not_infer_daily(self):
        engine = LawEngine(3, 1, (1,), (1, 2), freq="B")
        ticks = pd.date_range("2020-01-01", periods=3, freq="B").values
        result = engine.issue(
            np.array([[0.0, 1.0, 0.0]]),
            ticks,
            ("a",),
            "business",
            datetime(2020, 1, 3, 0, 0, 1, tzinfo=UTC),
            datetime(2020, 1, 9, tzinfo=UTC),
        )
        np.testing.assert_array_equal(
            result["target_dates"], pd.date_range("2020-01-06", periods=3, freq="B").values
        )

    def test_declared_grid_must_match_observed_timestamps(self):
        engine = LawEngine(1, 1, (1,), (1, 2), freq="MS")
        with self.assertRaisesRegex(ValueError, "declared.*calendar"):
            engine.issue(
                np.array([[0.0, 1.0]]),
                pd.DatetimeIndex(["2020-01-01", "2020-01-02"]).values,
                ("a",),
                "invalid",
                datetime(2020, 1, 2, 0, 0, 1, tzinfo=UTC),
                datetime(2020, 2, 2, tzinfo=UTC),
            )

    def test_feedback_is_own_once_and_not_usable_at_equal_availability(self):
        backend = IdentityBackend()
        engine = self.engine(backend)
        self.issue_one(engine)
        y = np.array([[0.0, 1.0], [2.0, 0.0]])
        with self.assertRaises(ValueError):
            engine.observe("absent", y, self.available)
        with self.assertRaises(ValueError):
            engine.observe("one", y, self.available - timedelta(seconds=1))
        engine.observe("one", y, self.available)
        with self.assertRaises(ValueError):
            engine.observe("one", y, self.available)
        h, t = self.later(2)
        equal = self.issue_one(
            engine, "equal", h, t, self.available, self.available + timedelta(days=3)
        )
        self.assertEqual(equal["support"]["mature_origin_ids"], [])
        h, t = self.later(3)
        later = self.issue_one(
            engine,
            "later",
            h,
            t,
            self.available + timedelta(days=1),
            self.available + timedelta(days=4),
        )
        self.assertEqual(later["support"]["mature_origin_ids"], ["one"])
        self.assertEqual(
            set(later["quantiles"]), {"parent", "hurdle", "native", "bag", "downonly", "floor"}
        )

    def test_freeze_allows_raw_refit_and_excludes_new_feedback(self):
        engine = self.engine()
        self.issue_one(engine)
        engine.freeze()
        h, t = self.later(2)
        self.issue_one(engine, "future", h, t, self.available, self.available + timedelta(days=3))
        with self.assertRaises(ValueError):
            engine.observe("future", np.zeros((2, 2)), self.available + timedelta(days=3))
        engine.observe("one", np.zeros((2, 2)), self.available)
        self.assertTrue(engine.state_dict()["frozen"])

    def test_roundtrip_pending_and_observed_issues_without_fit(self):
        engine = self.engine(IdentityBackend())
        self.issue_one(engine)
        engine.observe("one", np.zeros((2, 2)), self.available)
        restored = LawEngine.from_state(engine.state_dict(), backend=IdentityBackend())
        h, t = self.later(3)
        args = (
            "next",
            h,
            t,
            self.available + timedelta(days=1),
            self.available + timedelta(days=4),
        )
        a = self.issue_one(engine, *args)
        b = self.issue_one(restored, *args)
        for key in a["quantiles"]:
            np.testing.assert_array_equal(a["quantiles"][key], b["quantiles"][key])
        self.assertEqual(a["support"]["mature_origin_ids"], b["support"]["mature_origin_ids"])

    def test_invalid_counts_grid_and_clock_do_not_commit(self):
        for mutate in [
            lambda x: x.__setitem__((0, 2), np.nan),
            lambda x: x.__setitem__((0, 2), 0.5),
            lambda x: x.__setitem__((0, 2), -1),
            lambda x: x.__setitem__((0, 2), 2**54),
        ]:
            engine = self.engine()
            bad = self.history.copy()
            mutate(bad)
            with self.assertRaises(ValueError):
                self.issue_one(engine, history=bad)
            self.assertEqual(engine.state_dict()["records"], [])
        with self.assertRaises(ValueError):
            self.issue_one(self.engine(), issue=self.issue.replace(tzinfo=None))
        badticks = self.ticks.copy()
        badticks[2] += np.timedelta64(1, "h")
        with self.assertRaises(ValueError):
            self.issue_one(self.engine(), ticks=badticks)

    def test_detached_returns_and_no_manufactured_seeds(self):
        engine = self.engine()
        result = self.issue_one(engine)
        result["quantiles"]["parent"][:] = 99
        state = engine.state_dict()
        self.assertEqual(len(state["records"]), 1)
        self.assertNotIn("seed", state["records"][0])
        self.assertFalse(np.all(state["last_result"]["quantiles"]["parent"] == 99))

    def test_nanosecond_strict_maturity_survives_state(self):
        import pandas as pd

        engine = self.engine(IdentityBackend())
        self.issue_one(engine)
        engine.observe("one", np.zeros((2, 2)), self.available)
        h, t = self.later(3)
        issue = pd.Timestamp(self.available) + pd.Timedelta(1, "ns")
        result = self.issue_one(
            engine, "nanosecond", h, t, issue, self.available + timedelta(days=4)
        )
        self.assertEqual(result["support"]["mature_origin_ids"], ["one"])
        restored = LawEngine.from_state(engine.state_dict(), backend=IdentityBackend())
        self.assertEqual(restored.state_dict()["records"][-1]["issue_at"], issue.isoformat())

    def test_failed_backend_does_not_register_an_unissued_forecast(self):
        class FailingBackend(IdentityBackend):
            def fit_bagged_quantiles(self, *args, **kwargs):
                raise RuntimeError("synthetic backend failure")

        engine = self.engine(FailingBackend())
        with self.assertRaises(RuntimeError):
            self.issue_one(engine)
        self.assertEqual(engine.state_dict()["records"], [])
        self.assertEqual(engine._parent._issues, {})

    def test_rolling_retention_preserves_immutable_overlap(self):
        engine = self.engine()
        self.issue_one(engine)
        history = np.column_stack([self.history[:, 2:], np.zeros((2, 2))])
        ticks = np.arange("2020-01-03", "2020-01-09", dtype="datetime64[D]").astype(
            "datetime64[ns]"
        )
        result = self.issue_one(
            engine,
            "rolled",
            history,
            ticks,
            self.available,
            self.available + timedelta(days=3),
        )
        self.assertEqual(result["quantiles"]["parent"].shape, (2, 2, 9))
        self.assertEqual(engine.state_dict()["records"][-1]["ticks"][0], ticks[0])

    def test_rolling_retention_rejects_revisions_and_disjoint_history(self):
        engine = self.engine()
        self.issue_one(engine)
        history = np.column_stack([self.history[:, 2:], np.zeros((2, 2))])
        ticks = np.arange("2020-01-03", "2020-01-09", dtype="datetime64[D]").astype(
            "datetime64[ns]"
        )
        revised = history.copy()
        revised[0, 0] = 99
        with self.assertRaises(ValueError):
            self.issue_one(
                engine,
                "revised",
                revised,
                ticks,
                self.available,
                self.available + timedelta(days=3),
            )
        with self.assertRaises(ValueError):
            self.issue_one(
                engine,
                "disjoint",
                history,
                ticks + np.timedelta64(20, "D"),
                self.available + timedelta(days=25),
                self.available + timedelta(days=28),
            )


if __name__ == "__main__":
    unittest.main()
