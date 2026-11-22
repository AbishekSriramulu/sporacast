"""Package-owned explicit 4.7 CPU worker. Inputs are current arrays/native state."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main():
    import lightgbm as lgb
    import scipy

    if lgb.__version__ != "4.7.0":
        raise RuntimeError("residual operations require LightGBM 4.7.0, found " + lgb.__version__)
    from .bagged_quantiles import BaggedQuantiles, BagOrigin
    from .issued_quantiles import IssuedQuantiles

    root = Path(sys.argv[1])
    request = json.loads((root / "request.json").read_text())
    with np.load(root / "input.npz", allow_pickle=False) as source:
        arrays = {key: source[key] for key in source.files}
    op = request["operation"]
    result = {}
    output = {}
    if op == "fit_native":
        fitted = IssuedQuantiles(mode=request["mode"]).fit(
            arrays["design"], arrays["residuals"], arrays["scales"]
        )
        result["state"] = fitted.to_state()
    elif op == "predict_native":
        fitted = IssuedQuantiles.from_state(request["state"])
        prediction = fitted.predict(
            arrays["design"], arrays["quantiles"], arrays["scale"], arrays["point"]
        )
        output["quantiles"] = prediction.quantiles
        result["receipt"] = prediction.receipt
    elif op == "fit_bag":
        origins = tuple(
            BagOrigin(
                **record,
                target_dates=arrays[f"{i}_target_dates"],
                design=arrays[f"{i}_design"],
                residual_rows=arrays[f"{i}_residual_rows"],
            )
            for i, record in enumerate(request["origins"])
        )
        fitted = BaggedQuantiles(
            frequency="panel",
            case_id="issued",
            seed=request["seed"],
            seed_context="horizon=" + str(request["horizon"]),
        ).fit(origins, current_issue_at=request["issue_at"])
        result["state"] = fitted.to_state()
    elif op == "predict_bag":
        fitted = BaggedQuantiles.from_state(request["state"])
        output["quantiles"] = fitted.raw_quantiles(
            arrays["design"], arrays["quantiles"], arrays["scale"], arrays["native"]
        )
    else:
        raise ValueError("unknown residual operation")
    result["runtime"] = dict(
        lightgbm_version=lgb.__version__,
        lightgbm_file=lgb.__file__,
        numpy_version=np.__version__,
        scipy_version=scipy.__version__,
        python=sys.executable,
        core_file=__file__,
        num_threads=8,
        head_workers=1,
    )
    (root / "result.json").write_text(json.dumps(result, allow_nan=False))
    if output:
        np.savez(root / "output.npz", **output)


if __name__ == "__main__":
    main()
