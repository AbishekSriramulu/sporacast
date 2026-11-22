"""Mathematical and chronology characterization for extracted pure controls."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from sporacast._core.count_calibration import FractionCDF, count_projections
from sporacast._core.feature_plan import PanelFeaturePlan
from sporacast._core.features import training_matrix
from sporacast._core.issued_quantiles import apply
from sporacast._core.upper_calibration import UpperCalibrationOrigin


class CoreMathTests(unittest.TestCase):
    def test_prepared_features_preserve_history_mask_and_plan_identity(self):
        from sporacast._core.features import _FeatureCache, features

        x = np.tile(np.arange(32, dtype=np.float64) % 5, (4, 1))
        x[1, :3] = np.nan
        plan = PanelFeaturePlan(2, 3, (1, 2), (2, 4), 16, 4)
        cache = _FeatureCache()
        first = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
        repeated = features(x.copy(), 2, 3, feature_plan=plan.to_dict(), _feature_cache=cache)
        self.assertIs(first["base"], repeated["base"])
        changed = x.copy()
        changed[0, 1] += 7
        missing = x.copy()
        missing[1, 3] = np.nan
        for history, specification in (
            (changed, plan),
            (missing, plan),
            (x, replace(plan, lags=(1, 3))),
            (x, replace(plan, seed=9)),
        ):
            cached = features(history, 2, 3, feature_plan=specification, _feature_cache=cache)
            fresh = features(history, 2, 3, feature_plan=specification)
            self.assertIsNot(cached["base"], first["base"])
            for key, value in fresh.items():
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(cached[key], value)
                else:
                    self.assertEqual(cached[key], value)
        changed[0, 1] = -1
        with self.assertRaises(ValueError):
            features(changed, 2, 3, feature_plan=plan, _feature_cache=cache)

    def test_prepared_features_protect_arrays_copy_metadata_and_release(self):
        from sporacast._core.features import _FeatureCache, features

        x = np.tile(np.arange(32, dtype=np.float64) % 5, (4, 1))
        plan = PanelFeaturePlan(2, 3, (1, 2), (2, 4), 16, 4)
        cache = _FeatureCache()
        first = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
        with self.assertRaises(ValueError):
            first["base"][0, 0] = 999
        first["cdf_basis_info"]["caller_mutation"] = True
        second = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
        self.assertNotIn("caller_mutation", second["cdf_basis_info"])
        self.assertTrue(features(x, 2, 3, feature_plan=plan)["base"].flags.writeable)
        cache.clear()
        third = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
        self.assertIsNot(first["base"], third["base"])
        np.testing.assert_array_equal(first["base"], third["base"])

    def test_prepared_matrix_preserves_subset_weights_and_canonical_rows(self):
        from sporacast._core.features import _FeatureCache

        x = np.tile(np.arange(48, dtype=np.float64) % 5, (4, 1))
        x[1, :3] = np.nan
        plan = PanelFeaturePlan(2, 3, (1, 2, 3), (2, 4), 24, 4)
        cache = _FeatureCache()
        for history in (x, x[:, :-2], x[:, :-4], x):
            fresh = training_matrix(history, 2, 3, feature_plan=plan)
            reused = training_matrix(history, 2, 3, feature_plan=plan, _feature_cache=cache)
            for key, value in fresh.items():
                if isinstance(value, np.ndarray):
                    self.assertEqual(reused[key].dtype, value.dtype)
                    np.testing.assert_array_equal(reused[key], value)
                else:
                    self.assertEqual(reused[key], value)

    def test_prepared_features_bound_retained_arrays_without_changing_values(self):
        from sporacast._core.features import _FeatureCache, features

        x = np.tile(np.arange(32, dtype=np.float64) % 5, (4, 1))
        plan = PanelFeaturePlan(2, 3, (1, 2), (2, 4), 16, 4)
        fresh = features(x, 2, 3, feature_plan=plan)
        size = sum(value.nbytes for value in fresh.values() if isinstance(value, np.ndarray))
        with patch.object(_FeatureCache, "_LIMIT_BYTES", size):
            cache = _FeatureCache()
            first = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
            other = x.copy()
            other[0, 0] += 1
            features(other, 2, 3, feature_plan=plan, _feature_cache=cache)
            repeated = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
            self.assertIsNot(first["base"], repeated["base"])
            np.testing.assert_array_equal(repeated["base"], fresh["base"])
        with patch.object(_FeatureCache, "_LIMIT_BYTES", size - 1):
            cache = _FeatureCache()
            first = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
            second = features(x, 2, 3, feature_plan=plan, _feature_cache=cache)
            self.assertIsNot(first["base"], second["base"])
            np.testing.assert_array_equal(second["base"], fresh["base"])

    def test_preparation_is_released_after_issuance_and_error(self):
        from sporacast._core import statistical_bank
        from sporacast._core.features import _FeatureCache

        class TrackedCache(_FeatureCache):
            cleared = False
            instances = []

            def __init__(self):
                super().__init__()
                self.instances.append(self)

            def clear(self):
                super().clear()
                self.cleared = True

        x = np.zeros((16, 24), dtype=np.float64)
        ticks = np.datetime64("2020-01-01", "ns") + np.arange(24) * np.timedelta64(1, "D")
        plan = PanelFeaturePlan(7, 1, (1,), (7, 14), 24, 2)
        with patch.object(statistical_bank, "_FeatureCache", TrackedCache):
            for fail in (False, True):
                bank = statistical_bank.StatisticalBank(
                    "generic", 7, 1, feature_plan=plan
                ).fit(x, ticks=ticks)
                cache = bank._fitted["feature_cache"]
                self.assertFalse(cache.cleared)
                if fail:
                    with patch.object(
                        statistical_bank, "issue_severity", side_effect=RuntimeError("test failure")
                    ):
                        with self.assertRaisesRegex(RuntimeError, "test failure"):
                            bank.predict(np.zeros((16, 7), dtype=np.float64))
                else:
                    bank.predict(np.zeros((16, 7), dtype=np.float64))
                self.assertTrue(cache.cleared)
                self.assertNotIn("feature_cache", bank._fitted)
            with patch.object(statistical_bank, "prepare", side_effect=RuntimeError("fit failure")):
                bank = statistical_bank.StatisticalBank("generic", 7, 1, feature_plan=plan)
                with self.assertRaisesRegex(RuntimeError, "fit failure"):
                    bank.fit(x, ticks=ticks)
                self.assertTrue(TrackedCache.instances[-1].cleared)
                self.assertIsNone(bank._fitted)

    def test_fraction_calibrator_warmup_and_state_preserve_point(self):
        q = np.broadcast_to(np.arange(1, 10, dtype=np.float64) / 3, (2, 2, 9)).copy()
        origin = UpperCalibrationOrigin(
            "one",
            "2020-01-01T00:00:00+00:00",
            "2020-01-03T00:00:00+00:00",
            "2020-01-03T00:00:00+00:00",
            q,
            np.ones(2),
            np.ones((2, 2)),
        )
        with self.assertRaises(ValueError):
            FractionCDF().fit((origin,), issue_at=origin.target_available_at)
        fitted = FractionCDF().fit((origin,), issue_at="2020-01-04T00:00:00+00:00")
        restored = FractionCDF.from_state(fitted.to_state())
        point = np.full((2, 2), 7.0, dtype=np.float64)
        a = fitted.predict(q, point_action=point)
        b = restored.predict(q, point_action=point)
        np.testing.assert_array_equal(a.point, point)
        self.assertIsNotNone(fitted.receipt_["fallback"])
        np.testing.assert_array_equal(b.quantiles, a.quantiles)

    def test_count_projection_order_and_no_mutation(self):
        q = np.broadcast_to(np.arange(9, dtype=np.float64) / 3, (1, 2, 9)).copy()
        original = q.copy()
        result = count_projections(q)
        np.testing.assert_array_equal(result["Floor"], np.floor(q))
        np.testing.assert_array_equal(result["DownOnly"], np.minimum(q, np.floor(q + 0.5)))
        for value in result.values():
            self.assertTrue((np.diff(value, axis=-1) >= 0).all())
        np.testing.assert_array_equal(q, original)

    def test_scaled_residual_applies_once_before_order_projection(self):
        q = np.broadcast_to(np.arange(9, dtype=np.float64), (2, 1, 9)).copy()
        scale = np.array([1.0, 2.0])
        residuals = np.full(q.shape, 0.25)
        result, _ = apply(q, scale, residuals)
        np.testing.assert_array_equal(result, q + 0.25 * scale[:, None, None])

    def test_canonical_training_layout_is_deterministic_missing_aware(self):
        x = np.array(
            [
                [
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                ],
                [
                    np.nan,
                    np.nan,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                    0,
                    2,
                    0,
                    1,
                ],
            ],
            dtype=np.float64,
        )
        plan = PanelFeaturePlan(2, 3, (1, 2, 3), (2, 4), 22, 7, history_support=(22, 22, 24))
        a = training_matrix(x, 2, 3, feature_plan=plan)
        b = training_matrix(x.copy(), 2, 3, feature_plan=plan.to_dict())
        for key in a:
            if isinstance(a[key], np.ndarray):
                self.assertEqual(a[key].dtype, b[key].dtype)
            np.testing.assert_array_equal(a[key], b[key])
        self.assertIn("ordered", a)
        self.assertIn("order_null", a)
        self.assertTrue((a["raw_y"] == 0).any())


if __name__ == "__main__":
    unittest.main()
