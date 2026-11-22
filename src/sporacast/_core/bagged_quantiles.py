from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .issued_history import _utc
from .issued_quantiles import (
    FEATURE_COUNT,
    HEADS,
    apply,
    exact_masses,
    fit_head,
    numeric_hash,
    predict_head,
    weighted_quantile,
)

MEMBERS = 8


@dataclass(frozen=True)
class BagOrigin:
    case_id: str
    issue_at: str
    target_available_at: str
    target_dates: np.ndarray
    design: np.ndarray
    residual_rows: np.ndarray

    def __post_init__(self) -> None:
        dates = np.asarray(self.target_dates)
        x = np.asarray(self.design)
        e = np.asarray(self.residual_rows)
        if (
            not self.case_id
            or dates.ndim != 1
            or (not len(dates))
            or (x.dtype != np.float64)
            or (e.dtype != np.float64)
            or (e.ndim != 2)
            or (not len(e))
            or (e.shape[1] != 9)
            or (x.shape != (len(e), FEATURE_COUNT))
            or (not np.isfinite(x).all())
            or (not np.isfinite(e).all())
        ):
            raise ValueError("complete float64 issued-law origin rows required")
        if _utc(self.target_available_at) <= _utc(self.issue_at):
            raise ValueError("origin target must mature after its own issue")


def chronological_blocks(origins: tuple[BagOrigin, ...]) -> np.ndarray:
    if not origins:
        return np.array([], dtype=np.int64)
    if len({r.case_id for r in origins}) != len(origins):
        raise ValueError("duplicate origin")
    order = sorted(range(len(origins)), key=lambda i: (origins[i].issue_at, origins[i].case_id))
    parent = list(range(len(origins)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[str, int] = {}
    for i in order:
        for date in origins[i].target_dates.astype(str):
            if date in seen:
                parent[root(i)] = root(seen[date])
            seen[date] = i
    groups: dict[int, list[int]] = {}
    for i in order:
        groups.setdefault(root(i), []).append(i)
    units = list(groups.values())
    result = np.empty(len(origins), dtype=np.int64)
    if len(units) == 1:
        return np.zeros(len(origins), dtype=np.int64)
    for index, unit in enumerate(units):
        result[unit] = min(index // 2, len(units) // 2 - 1)
    return result


def paired_origin_multipliers(
    origin_mass: np.ndarray,
    block_id: np.ndarray,
    frequency: str,
    case_id: str,
    *,
    seed=None,
    seed_context=None,
) -> np.ndarray:
    mass = np.asarray(origin_mass, dtype=np.float64)
    block = np.asarray(block_id, dtype=np.int64)
    if mass.ndim != 1 or block.shape != mass.shape or (not len(mass)):
        raise ValueError("aligned origins required")
    if not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("positive origin mass required")
    k = int(block.max()) + 1
    if len(mass) < 8 or k < 4 or set(block) != set(range(k)):
        raise ValueError("insufficient block support")
    if seed is None:
        token = f"origin-bag-v1|{frequency}|{case_id}".encode()
    else:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("nonnegative explicit bag seed required")
        if not isinstance(seed_context, str) or not seed_context:
            raise ValueError("explicit structural bag seed context required")
        token = f"origin-bag-v2|{seed}|{seed_context}|{numeric_hash(mass)}|{numeric_hash(block)}".encode()
    rng = np.random.Generator(
        np.random.PCG64(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))
    )
    seen: set[tuple[float, ...]] = set()
    result: list[np.ndarray] = []
    for _ in range(1000):
        signs = rng.choice(np.array([-1.0, 1.0]), size=k)
        signs *= signs[0]
        signature = tuple(signs)
        if signature in seen or np.all(signs == signs[0]):
            continue
        seen.add(signature)
        z = signs[block]
        centered = z - np.dot(mass, z) / mass.sum()
        d = centered / np.max(np.abs(centered))
        result.extend([1.0 + 0.5 * d, 1.0 - 0.5 * d])
        if len(result) == MEMBERS:
            out = np.asarray(result)
            np.testing.assert_allclose(out.mean(axis=0), 1.0, atol=1e-12, rtol=0)
            np.testing.assert_allclose(out @ mass, mass.sum(), atol=1e-10, rtol=1e-12)
            return out
    raise ArithmeticError("four unique sign pairs could not be built")


def make_member_weights(
    base: np.ndarray,
    row_origin: np.ndarray,
    block_of_origin: np.ndarray,
    frequency: str,
    case_id: str,
    *,
    seed=None,
    seed_context=None,
) -> np.ndarray:
    base = np.asarray(base, dtype=np.float64)
    index = np.asarray(row_origin, dtype=np.int64)
    if (
        base.shape != index.shape
        or not len(base)
        or (not np.isfinite(base).all())
        or (base <= 0).any()
    ):
        raise ValueError("positive aligned base masses required")
    n = len(block_of_origin)
    if set(index) != set(range(n)):
        raise ValueError("missing or extra origin")
    mass = np.bincount(index, weights=base, minlength=n)
    mult = paired_origin_multipliers(
        mass, block_of_origin, frequency, case_id, seed=seed, seed_context=seed_context
    )
    return base[None, :] * mult[:, index]


class BaggedQuantiles:
    state_version = "bagged_quantiles_1"

    def __init__(
        self,
        *,
        frequency: str,
        case_id: str,
        seed=None,
        seed_context=None,
    ):
        if not frequency or not case_id:
            raise ValueError("source frequency and issue case id required")
        self.frequency = frequency
        self.case_id = case_id
        if seed is not None and (
            isinstance(seed, bool)
            or not isinstance(seed, Integral)
            or seed < 0
            or (not isinstance(seed_context, str))
            or (not seed_context)
        ):
            raise ValueError("nonnegative seed and explicit structural seed context required")
        if seed is None and seed_context is not None:
            raise ValueError("seed context requires an explicit seed")
        self.seed, self.seed_context = (seed, seed_context)
        self.active_ = None
        self.constants_ = None
        self.model_texts_ = None
        self.receipt_ = None

    def fit(self, origins: tuple[BagOrigin, ...], *, current_issue_at: str):
        origins = tuple(origins)
        current_clock = _utc(current_issue_at)
        if any((_utc(origin.target_available_at) >= current_clock for origin in origins)):
            raise ValueError("all training targets must be strictly mature at issue")
        blocks = chronological_blocks(origins)
        active = len(origins) >= 8 and len(set(blocks)) >= 4
        self.active_ = active
        self.receipt_ = dict(
            frequency=self.frequency,
            case_id=self.case_id,
            current_issue_at=current_issue_at,
            training_origin_ids=[r.case_id for r in origins],
            training_origins=len(origins),
            chronological_blocks=blocks.tolist(),
            active=active,
            member_fits=0,
            **(
                {
                    "seed": self.seed,
                    "seed_context": self.seed_context,
                    "seed_policy": "explicit_seed_and_structure",
                }
                if self.seed is not None
                else {}
            ),
        )
        if not active:
            self.constants_ = None
            self.model_texts_ = None
            return self
        x = np.concatenate([r.design for r in origins])
        e = np.concatenate([r.residual_rows for r in origins])
        base = np.ones(len(e), dtype=np.float64)
        index = np.concatenate(
            [np.full(len(r.design), i, dtype=np.int64) for i, r in enumerate(origins)]
        )
        weights = make_member_weights(
            base,
            index,
            blocks,
            self.frequency,
            self.case_id,
            seed=self.seed,
            seed_context=self.seed_context,
        )
        constants = np.empty((MEMBERS, len(HEADS)), dtype=np.float64)
        jobs = []
        for b, w in enumerate(weights):
            prepared = exact_masses(w)
            for j in range(len(HEADS)):
                c = weighted_quantile(e[:, j], w, j + 1, prepared=prepared)["constant"]
                constants[b, j] = c
                jobs.append((b, j))
        def fit_one(job):
            b, j = job
            return fit_head(x, e[:, j], weights[b], j + 1, float(constants[b, j]), mode="native")

        fitted = [fit_one(job) for job in jobs]
        model_texts = [
            tuple((fitted[b * len(HEADS) + j]["model_text"] for j in range(len(HEADS))))
            for b in range(MEMBERS)
        ]
        member_traces = [
            [fitted[b * len(HEADS) + j]["trace"] for j in range(len(HEADS))] for b in range(MEMBERS)
        ]
        self.constants_ = constants
        self.model_texts_ = tuple(model_texts)
        self.receipt_.update(
            member_fits=MEMBERS * len(HEADS),
            row_count=len(e),
            unit_base_mass=True,
            row_origin_sha256=numeric_hash(index),
            member_weights_sha256=numeric_hash(weights),
            weight_total_max_abs=float(np.max(np.abs(weights.sum(axis=1) - base.sum()))),
            origin_multipliers=weights[
                :, np.cumsum([0] + [len(r.design) for r in origins[:-1]])
            ].tolist(),
            constants=constants.tolist(),
            fitted_heads=member_traces,
        )
        return self

    def to_state(self) -> dict:
        if self.active_ is None:
            raise RuntimeError("bag must be fitted before serialization")
        return dict(
            state_version=self.state_version,
            frequency=self.frequency,
            case_id=self.case_id,
            **(
                {"seed": self.seed, "seed_context": self.seed_context}
                if self.seed is not None
                else {}
            ),
            active=self.active_,
            constants=None if self.constants_ is None else self.constants_.tolist(),
            model_texts=(
                None if self.model_texts_ is None else [list(row) for row in self.model_texts_]
            ),
            receipt=deepcopy(self.receipt_),
        )

    @classmethod
    def from_state(cls, state: dict) -> BaggedQuantiles:
        if (
            not isinstance(state, dict)
            or state.get("state_version") != cls.state_version
            or (not isinstance(state.get("active"), bool))
        ):
            raise ValueError("incompatible bag state")
        model = cls(
            frequency=state.get("frequency"),
            case_id=state.get("case_id"),
            seed=state.get("seed"),
            seed_context=state.get("seed_context"),
        )
        model.active_ = state["active"]
        if model.active_:
            constants = np.asarray(state.get("constants"), dtype=np.float64)
            texts = state.get("model_texts")
            if (
                constants.shape != (MEMBERS, len(HEADS))
                or not np.isfinite(constants).all()
                or (not isinstance(texts, list))
                or (len(texts) != MEMBERS)
                or any(
                    (
                        not isinstance(row, list)
                        or len(row) != len(HEADS)
                        or any((not isinstance(text, str) or not text for text in row))
                        for row in texts
                    )
                )
            ):
                raise ValueError("incomplete 72-head bag state")
            model.constants_ = constants
            model.model_texts_ = tuple((tuple(row) for row in texts))
        elif state.get("constants") is not None or state.get("model_texts") is not None:
            raise ValueError("inactive bag state must contain no fitted heads")
        model.receipt_ = deepcopy(state.get("receipt", {}))
        return model

    def raw_quantiles(self, design, quantiles, scale, native):
        if self.active_ is None:
            raise RuntimeError("fit the bag before prediction")
        q = np.asarray(quantiles)
        if not self.active_:
            return np.array(native, dtype=np.float64, copy=True)
        members = []
        for b in range(MEMBERS):
            correction = np.column_stack(
                [
                    predict_head(self.model_texts_[b][j], self.constants_[b, j], design)
                    for j in range(9)
                ]
            ).reshape(q.shape)
            members.append(apply(q, scale, correction)[0])
        return np.mean(np.stack(members), axis=0)
