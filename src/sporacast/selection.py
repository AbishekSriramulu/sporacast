"""Select complete issued policies with deterministic simplicity ties."""

from __future__ import annotations

import numpy as np


def choose(scores, *, order, tolerance=1e-8):
    """Choose an aggregate score, or equally weighted origin scores.

    Missing forecasts invalidate a policy. Undefined metric cases must already
    have been removed through the evaluator's common eligibility rule.
    """
    winner, best = None, np.inf
    size = None
    for name in order:
        values = np.atleast_1d(np.asarray(scores.get(name, []), dtype=float))
        if size is None and len(values):
            size = len(values)
        if not len(values) or len(values) != size or not np.isfinite(values).all():
            continue
        score = float(values.mean())
        threshold = tolerance * max(1.0, abs(best)) if np.isfinite(best) else 0.0
        if winner is None or score < best - threshold:
            winner, best = name, score
    if winner is None:
        raise ValueError("no complete eligible candidate score is available")
    return winner
