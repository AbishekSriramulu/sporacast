from __future__ import annotations

import numpy as np
from scipy.stats import qmc


def spatial_action(quantiles, *, samples=512, steps=30):
    q = np.asarray(quantiles, dtype=np.float64)
    if (
        q.ndim != 3
        or q.shape[-1] != 9
        or (not q.size)
        or (not np.isfinite(q).all())
        or (q < 0).any()
        or (np.diff(q, axis=2) < 0).any()
    ):
        raise ValueError("complete ordered nonnegative nine-decile paths required")
    if (
        isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples < 1
        or samples & samples - 1
        or isinstance(steps, bool)
        or (not isinstance(steps, int))
        or (steps < 1)
    ):
        raise ValueError("power-of-two quadrature and positive update count required")
    n, horizon, _ = q.shape
    u = qmc.Sobol(d=horizon, scramble=False).random_base2(int(np.log2(samples)))
    ix = np.minimum((u * 9).astype(int), 8)
    atoms = q[np.arange(n)[:, None, None], np.arange(horizon)[None, None, :], ix[None, :, :]]
    action = q.mean(axis=2).copy()
    for _ in range(steps):
        distances = np.linalg.norm(atoms - action[:, None, :], axis=2)
        weights = 1 / np.maximum(distances, 1e-09)
        updated = np.einsum("nsh,ns->nh", atoms, weights, optimize=True)
        updated /= weights.sum(axis=1)[:, None]
        if np.max(np.abs(updated - action) / (1 + np.abs(action))) < 1e-07:
            action = updated
            break
        action = updated
    return action
