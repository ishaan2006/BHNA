"""Amendment A1 chain evaluator: chained atomic comparators on held-out chains.

Evaluation-only utilities. Chain sets are generated deterministically per seed
(see ``generator_spec``), step functions apply one atomic transform at a time
with no teacher forcing, and results are scored as log10 FVU = log10(1 - R^2)
with the FVU floored at 1e-12.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from bhna.data import (
    NONE_OP,
    NUM_ACTIVE_OPS,
    _sample_params,
    _validate_seed,
    apply_op,
    compute_r2,
    encode_sample,
    get_cyclic_splits,
)

DEPTHS: tuple[int, ...] = (2, 3, 4, 6, 8)
FVU_FLOOR: float = 1e-12
PARAM_MIN_NORM: float = 0.25
DEPTH2_ROWS_PER_PAIR: int = 250
CHAINS_PER_DEPTH: int = 2000
DEPTH2_GEN_OFFSET: int = 90_100
CHAIN_GEN_OFFSET: int = 90_000

StepFn = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass
class ChainSet:
    """Evaluation chains of a single depth.

    x: [n, 4] starting points; ops: LongTensor [n, depth]; params: [n, depth, 4];
    y: [n, 4] ground-truth endpoint obtained by applying the ops in sequence.
    """

    depth: int
    x: Tensor
    ops: Tensor
    params: Tensor
    y: Tensor

    @property
    def n(self) -> int:
        return int(self.x.shape[0])


def generator_spec() -> dict[str, Any]:
    """Machine-readable description of how evaluation sets and metrics are produced."""
    return {
        "amendment": "A1",
        "depths": list(DEPTHS),
        "depth2": {
            "pairs": "get_cyclic_splits((1,))[1] (24 held-out ordered pairs, pair-major)",
            "rows_per_pair": DEPTH2_ROWS_PER_PAIR,
            "generator_seed": "seed*1_000_003+90_100",
        },
        "depth_gt2": {
            "chains_per_depth": CHAINS_PER_DEPTH,
            "generator_seed": "seed*1_000_003+90_000+d",
            "ops": "uniform over 0..5, no two consecutive equal; first op uniform, "
                   "then op_k = (op_{k-1} + u_k) mod 6 with u_k uniform on 1..5",
            "draw_order": ["ops", "x", "params_per_step_in_step_order"],
        },
        "x": "randn(n, 4) ~ N(0, I_4)",
        "params": f"_sample_params(n, 4, {PARAM_MIN_NORM}, g) per step, in step order",
        "teacher_forcing": False,
        "metric": "log10 FVU, FVU = max(1 - compute_r2(y, pred), 1e-12)",
        "slope": "OLS slope of log10 FVU on depth over DEPTHS",
    }


def _depth2_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(_validate_seed(seed) * 1_000_003 + DEPTH2_GEN_OFFSET)


def _chain_generator(seed: int, depth: int) -> torch.Generator:
    return torch.Generator().manual_seed(_validate_seed(seed) * 1_000_003 + CHAIN_GEN_OFFSET + int(depth))


def _apply_rows(prev: Tensor, op: Tensor, p: Tensor) -> Tensor:
    """Apply per-row op ids (0..5) with the scalar ``apply_op`` grouped by op."""
    out = torch.empty_like(prev)
    covered = torch.zeros(op.shape[0], dtype=torch.bool)
    for value in range(NUM_ACTIVE_OPS):
        mask = op == value
        if bool(mask.any()):
            out[mask] = apply_op(value, prev[mask], p[mask])
            covered |= mask
    if not bool(covered.all()):
        raise ValueError("every row must carry an atomic op id in 0..5")
    return out


def _apply_chain(x: Tensor, ops: Tensor, params: Tensor) -> Tensor:
    y = x.clone()
    for k in range(ops.shape[1]):
        y = _apply_rows(y, ops[:, k], params[:, k])
    return y


def _sample_chain_ops(n: int, depth: int, gen: torch.Generator) -> Tensor:
    """Uniform op sequences over 0..5 with no two consecutive equal ops."""
    first = torch.randint(0, NUM_ACTIVE_OPS, (n,), generator=gen, dtype=torch.long)
    offsets = torch.randint(1, NUM_ACTIVE_OPS, (n, depth - 1), generator=gen, dtype=torch.long)
    ops = torch.empty((n, depth), dtype=torch.long)
    ops[:, 0] = first
    for k in range(1, depth):
        ops[:, k] = (ops[:, k - 1] + offsets[:, k - 1]) % NUM_ACTIVE_OPS
    return ops


def _draw_params(n: int, depth: int, gen: torch.Generator) -> Tensor:
    params = torch.empty((n, depth, 4), dtype=torch.float32)
    for k in range(depth):
        params[:, k] = _sample_params(n, 4, PARAM_MIN_NORM, gen)
    return params


def _make_depth2(seed: int) -> ChainSet:
    _, heldout = get_cyclic_splits((1,))
    pairs = torch.tensor(heldout, dtype=torch.long)
    ops = pairs.repeat_interleave(DEPTH2_ROWS_PER_PAIR, dim=0)
    n = int(ops.shape[0])
    gen = _depth2_generator(seed)
    x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    params = _draw_params(n, 2, gen)
    y = _apply_chain(x, ops, params)
    return ChainSet(depth=2, x=x, ops=ops, params=params, y=y)


def _make_chains(seed: int, depth: int) -> ChainSet:
    n = CHAINS_PER_DEPTH
    gen = _chain_generator(seed, depth)
    ops = _sample_chain_ops(n, depth, gen)
    x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    params = _draw_params(n, depth, gen)
    y = _apply_chain(x, ops, params)
    return ChainSet(depth=depth, x=x, ops=ops, params=params, y=y)


def make_chain_sets(seed: int) -> dict[int, ChainSet]:
    """Build the per-seed evaluation chain sets for every depth in ``DEPTHS``."""
    _validate_seed(seed)
    out: dict[int, ChainSet] = {2: _make_depth2(seed)}
    for depth in DEPTHS[1:]:
        out[depth] = _make_chains(seed, depth)
    return out


@torch.no_grad()
def chain_predict(step_fn: StepFn, cs: ChainSet) -> Tensor:
    """Apply ``step_fn`` to each step of the chain, feeding predictions forward."""
    prev = cs.x
    for k in range(cs.depth):
        prev = step_fn(prev, cs.ops[:, k], cs.params[:, k])
    return prev


def phase1_step(model: nn.Module) -> StepFn:
    """One atomic step through the Phase 1 parent: encode(prev, op, p, NONE, 0)."""

    def step(prev: Tensor, op: Tensor, p: Tensor) -> Tensor:
        enc = encode_sample(prev, op, p, NONE_OP, torch.zeros_like(p))
        return model(enc)

    return step


@torch.no_grad()
def phase1_direct_predict(model: nn.Module, cs: ChainSet) -> Tensor:
    """Joint first pair in one encoding, then remaining steps as chained atomic steps."""
    x_mid = model(encode_sample(cs.x, cs.ops[:, 0], cs.params[:, 0], cs.ops[:, 1], cs.params[:, 1]))
    if cs.depth == 2:
        return x_mid
    step = phase1_step(model)
    prev = x_mid
    for k in range(2, cs.depth):
        prev = step(prev, cs.ops[:, k], cs.params[:, k])
    return prev


def specialist_step(specialists: Mapping[int, nn.Module]) -> StepFn:
    """Atomic step routing each row to the E2 specialist for its op."""
    if set(specialists.keys()) != set(range(NUM_ACTIVE_OPS)):
        raise ValueError(f"specialists must cover exactly ops 0..{NUM_ACTIVE_OPS - 1}")
    modules = dict(specialists)

    def step(prev: Tensor, op: Tensor, p: Tensor) -> Tensor:
        out = torch.empty_like(prev)
        for value in range(NUM_ACTIVE_OPS):
            mask = op == value
            if bool(mask.any()):
                enc = encode_sample(prev[mask], op[mask], p[mask], NONE_OP, torch.zeros_like(p[mask]))
                out[mask] = modules[value](enc)
        return out

    return step


def score(y: Tensor, pred: Tensor) -> dict[str, float]:
    """Return R^2, FVU = 1 - R^2 floored at 1e-12, and log10 FVU (truth first)."""
    r2 = compute_r2(y, pred)
    if not math.isfinite(r2):
        raise ValueError("non-finite R^2; predictions must be finite")
    fvu = max(1.0 - r2, FVU_FLOOR)
    return {"r2": float(r2), "fvu": float(fvu), "log10_fvu": float(math.log10(fvu))}


def slope(log10_fvu_by_depth: Mapping[int, float]) -> float:
    """OLS slope of log10 FVU on depth."""
    if len(log10_fvu_by_depth) < 2:
        raise ValueError("slope requires at least two depths")
    xs = [float(d) for d in log10_fvu_by_depth]
    ys = [float(v) for v in log10_fvu_by_depth.values()]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return float(sxy / sxx)
