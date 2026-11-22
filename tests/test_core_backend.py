"""Explicit CPU backend contracts; only small synthetic head arrays."""

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

try:
    from sporacast._core.backend import ResidualBackend
except ImportError:
    ResidualBackend = None


class ResidualBackendTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(ResidualBackend, "explicit 4.7 backend must exist")

    def test_backend_rejects_implicit_or_missing_interpreter(self):
        with self.assertRaises(ValueError):
            ResidualBackend("")
        with self.assertRaises(ValueError):
            ResidualBackend("/definitely/missing/python")

    def test_empty_bag_is_a_no_fit_native_warmup(self):
        backend = ResidualBackend(sys.executable)
        bag = backend.fit_bagged_quantiles(
            (), issue_at="2020-01-01T00:00:00+00:00", seed=0, horizon=2
        )
        q = np.ones((2, 2, 9), dtype=np.float64)
        np.testing.assert_array_equal(bag.raw_quantiles(np.zeros((4, 120)), q, np.ones(2), q), q)
        self.assertFalse(bag.active_)
        self.assertEqual(bag.receipt_["member_fits"], 0)

    @unittest.skipUnless(
        os.environ.get("SPORACAST_CORE_BACKEND_SMOKE") == "1",
        "explicit isolated 4.7 smoke opt-in",
    )
    def test_isolated_synthetic_nine_head_fit_predict_and_state(self):
        import sporacast._core.backend as backend_module
        from sporacast._core.issued_features import features120

        root = os.environ["SPORACAST_CORE_47_ROOT"]
        backend = ResidualBackend(os.environ["SPORACAST_CORE_47_PYTHON"], dependency_roots=(root,))
        q = np.broadcast_to(np.arange(9, dtype=np.float64), (2, 2, 9)).copy()
        scale = np.ones(2, dtype=np.float64)
        values = np.zeros((2, 55), dtype=np.float64)
        known = np.ones(values.shape, dtype=bool)
        design = features120(values, known, q[..., 4], scale, q)
        errors = np.zeros((4, 9), dtype=np.float64)
        with tempfile.TemporaryDirectory() as directory:
            # An installed package shares its parent with main-runtime dependencies.
            # Those must never shadow the explicitly separate worker environment.
            main_site = Path(directory)
            owned = main_site / "sporacast"
            shutil.copytree(Path(backend_module.__file__).resolve().parents[1], owned)
            (main_site / "lightgbm.py").write_text(
                "raise RuntimeError('main fitting runtime leaked into residual worker')\n"
            )
            with patch.object(backend_module, "__file__", str(owned / "_core/backend.py")):
                model = backend.fit_issued_quantiles(design, errors, np.ones(4), mode="scaled9")
                result = model.predict(design, q, scale, q[..., 4])
                np.testing.assert_array_equal(result.quantiles, q)
                self.assertEqual(model.receipt_["fitting_backend"]["lightgbm_version"], "4.7.0")
                self.assertEqual(
                    model.receipt_["fitting_backend"]["core_file"], str(owned / "_core/worker.py")
                )
                self.assertEqual(len(model.receipt_["fitted_heads"]), 9)


if __name__ == "__main__":
    unittest.main()
