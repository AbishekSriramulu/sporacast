"""Explicit subprocess boundary for the residual LightGBM 4.7.0 runtime.

Main-process statistical producers require LightGBM 4.6.0. The caller supplies
an interpreter and optional import roots containing 4.7.0; no private runtime
or archive path is inferred. Workers need this package, NumPy, SciPy and the
public package dependencies in addition to LightGBM 4.7.0.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path

import numpy as np

from .bagged_quantiles import BaggedQuantiles, chronological_blocks
from .issued_history import _utc


class _IssuedModel:
    def __init__(self, backend, state):
        self.backend, self.state = backend, deepcopy(state)
        self.receipt_ = deepcopy(state["receipt"])

    def to_state(self):
        state = deepcopy(self.state)
        state["receipt"] = deepcopy(self.receipt_)
        return state

    def predict(self, design, quantiles, scale, point):
        result, arrays = self.backend._call(
            "predict_native",
            dict(design=design, quantiles=quantiles, scale=scale, point=point),
            state=self.to_state(),
        )
        return type(
            "IssuedPrediction",
            (),
            dict(
                quantiles=arrays["quantiles"],
                point=np.array(point, copy=True),
                receipt=result["receipt"],
            ),
        )()


class _BagModel:
    def __init__(self, backend, state):
        self.backend, self.state = backend, deepcopy(state)
        self.active_ = bool(state["active"])
        self.receipt_ = deepcopy(state["receipt"])

    def to_state(self):
        state = deepcopy(self.state)
        state["receipt"] = deepcopy(self.receipt_)
        return state

    def raw_quantiles(self, design, quantiles, scale, native):
        if not self.active_:
            return np.array(native, dtype=np.float64, copy=True)
        _, arrays = self.backend._call(
            "predict_bag",
            dict(design=design, quantiles=quantiles, scale=scale, native=native),
            state=self.to_state(),
        )
        return arrays["quantiles"]


class ResidualBackend:
    """CPU 4.7 backend; residual heads retain their original eight-thread setting.

    One head is fitted at a time, bounding worker concurrency at eight threads.
    No environment, cache or source installation is performed by this object.
    """

    lightgbm_version = "4.7.0"

    def __init__(self, python, *, dependency_roots=()):
        if not isinstance(python, (str, Path)) or not str(python) or not Path(python).is_file():
            raise ValueError("explicit existing worker interpreter required")
        self.python = str(Path(python).absolute())
        self.dependency_roots = tuple(str(Path(p).resolve()) for p in dependency_roots)
        if any(not Path(p).is_dir() for p in self.dependency_roots):
            raise ValueError("worker dependency roots must be existing directories")

    def _call(self, operation, arrays, **metadata):
        with tempfile.TemporaryDirectory(prefix="sporacast-residual-") as directory:
            root = Path(directory)
            np.savez(root / "input.npz", **arrays)
            request = dict(operation=operation, **metadata)
            (root / "request.json").write_text(json.dumps(request, allow_nan=False))
            package = Path(__file__).resolve().parents[1]
            bootstrap = (
                "import importlib.util,sys,runpy;sys.path[:0]="
                + repr(list(self.dependency_roots))
                + ";spec=importlib.util.spec_from_file_location('sporacast',"
                + repr(str(package / "__init__.py"))
                + ",submodule_search_locations="
                + repr([str(package)])
                + ");"
                + "owned=importlib.util.module_from_spec(spec);sys.modules['sporacast']=owned;"
                + "spec.loader.exec_module(owned);sys.argv=['sporacast._core.worker',"
                + repr(str(root))
                + "];runpy.run_module('sporacast._core.worker',run_name='__main__')"
            )
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONNOUSERSITE="1")
            completed = subprocess.run(
                [self.python, "-I", "-B", "-c", bootstrap],
                env=environment,
                text=True,
                capture_output=True,
            )
            if completed.returncode:
                raise RuntimeError(
                    "explicit 4.7 residual worker failed:\n"
                    + completed.stderr[-12000:]
                    + completed.stdout[-2000:]
                )
            result = json.loads((root / "result.json").read_text())
            if result["runtime"]["lightgbm_version"] != self.lightgbm_version:
                raise RuntimeError("worker native runtime differs")
            output = {}
            if (root / "output.npz").exists():
                with np.load(root / "output.npz", allow_pickle=False) as saved:
                    output = {key: saved[key].copy() for key in saved.files}
            return result, output

    def fit_issued_quantiles(self, design, residual_rows, scale_rows, *, mode):
        result, _ = self._call(
            "fit_native",
            dict(design=design, residuals=residual_rows, scales=scale_rows),
            mode=mode,
        )
        state = result["state"]
        state["receipt"]["fitting_backend"] = result["runtime"]
        return _IssuedModel(self, state)

    def fit_bagged_quantiles(self, origins, *, issue_at, seed, horizon):
        origins = tuple(origins)
        # The original inactive fit is pure metadata and performs no native call.
        if len(origins) < 8 or len(set(chronological_blocks(origins))) < 4:
            return BaggedQuantiles(
                frequency="panel",
                case_id="issued",
                seed=seed,
                seed_context="horizon=" + str(horizon),
            ).fit(origins, current_issue_at=issue_at)
        arrays = {}
        descriptors = []
        for index, row in enumerate(origins):
            if _utc(row.target_available_at) >= _utc(issue_at):
                raise ValueError("strictly mature own-issued origins required")
            for key in ("target_dates", "design", "residual_rows"):
                arrays[f"{index}_{key}"] = getattr(row, key)
            descriptors.append(
                dict(
                    case_id=row.case_id,
                    issue_at=row.issue_at,
                    target_available_at=row.target_available_at,
                )
            )
        result, _ = self._call(
            "fit_bag",
            arrays,
            origins=descriptors,
            issue_at=issue_at,
            seed=seed,
            horizon=horizon,
        )
        state = result["state"]
        state["receipt"]["fitting_backend"] = result["runtime"]
        return _BagModel(self, state)
