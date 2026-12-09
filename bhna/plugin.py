"""Amendment A10: plug a genuinely new operation (L2-normalize, op id 7) into the parent substrate.

Ops 0-5 keep their encoding (``encode_sample(x, op, p, NONE, 0)``) and their trained parameters.
Op 7 is encoded with an all-zero op1 one-hot, the same p slot, an op2 = NONE one-hot, and a binary
flag ``f = 1`` that only new op-7 parameters can read (ops 0-5 carry ``f = 0``).

Models take raw ``(x, op_row, p)`` for a mixed batch and return the predicted endpoint. Every model
exposes ``trainable_masks()`` keyed by its own ``named_parameters()`` names; all other coordinates
are frozen and audited bitwise by ``train_plug``.

This module does not modify ``bhna.data``; op 7 is handled here only.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bhna.chain_eval import DEPTHS, ChainSet, chain_predict, make_chain_sets, score, slope
from bhna.data import NONE_OP, NUM_ACTIVE_OPS, _sample_params, apply_op_batch, encode_sample
from bhna.dense_control import DenseControl, a2_verdict
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialist_training import make_atomic_stream
from bhna.specialists import D_MODEL, D_SUBSTRATE, GENERAL_END
from bhna.substrate import BHNASubstrate

L2N_OP: int = 7
OLD_OPS: tuple[int, ...] = tuple(range(NUM_ACTIVE_OPS))  # 0..5
NEW_START: int = 400
NEW_END: int = 440
OLD_ACTIVE_END: int = 400  # units 0:400 are the old active set (general + six specialist/dense slices)
MIXED_OPS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, L2N_OP)
MIN_PARAM_NORM: float = 0.25
MAX_DEPTH_CHAINS: int = 2000
MIXED_GEN_OFFSET: int = 300_000
NEW_INIT_OFFSET: int = 97 * L2N_OP + 13

_SEED_MULT = 1_000_003
_SPLIT_OFFSETS: dict[str, int] = {"train": 96_000, "val": 97_000, "eval": 98_000}
_SHUFFLE_OFFSET = 99_000
_BATCH_SIZE = 256
_LR = 0.003
_WEIGHT_DECAY = 0.0
DEFAULT_EPOCHS: int = 40
N_NEW_TRAIN: int = 60_000
N_NEW_EVAL: int = 4_000
N_ATOMIC_TRAIN: int = 60_000
N_ATOMIC_EVAL: int = 4_000
N_REPLAY_PER_OP: int = 3_000
_TRAIN_TEST_KEYS = frozenset({"n_train", "n_replay", "n_atomic_train"})

_VERDICT_RELABEL: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Comparator better",
    "Inconclusive": "Inconclusive",
}


@dataclass(frozen=True)
class ArmSpec:
    """Arm definition: arm_index seeds the shuffle; family names the start model it is compared with."""

    index: int
    family: str  # "spec" or "dense"
    mode: str | None  # DensePlug mode, None for the specialist arm
    replay: bool


ARM_SPECS: dict[str, ArmSpec] = {
    "spec_plug": ArmSpec(index=0, family="spec", mode=None, replay=False),
    "dense_naive": ArmSpec(index=1, family="dense", mode="naive", replay=False),
    "dense_replay5": ArmSpec(index=2, family="dense", mode="naive", replay=True),
    "dense_gated": ArmSpec(index=3, family="dense", mode="gated", replay=False),
}


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return seed


def _as_op_row(op_row: Any, batch: int, device: torch.device) -> Tensor:
    """Return a LongTensor [batch] with values in {0..5, 7}."""
    if isinstance(op_row, Tensor):
        if op_row.dtype == torch.bool or op_row.is_floating_point():
            raise ValueError(f"op_row must be an integer tensor, got {op_row.dtype}")
    ops = torch.as_tensor(op_row, dtype=torch.long, device=device)
    if ops.ndim != 1 or int(ops.shape[0]) != batch:
        raise ValueError(f"op_row must have shape ({batch},), got {tuple(ops.shape)}")
    valid = (ops == L2N_OP) | ((ops >= 0) & (ops < NUM_ACTIVE_OPS))
    if not bool(valid.all()):
        raise ValueError(f"op_row values must be in 0..{NUM_ACTIVE_OPS - 1} or {L2N_OP}")
    return ops


def _check_substrate(substrate: Any) -> BHNASubstrate:
    if not isinstance(substrate, BHNASubstrate):
        raise ValueError(f"substrate must be a BHNASubstrate, got {type(substrate).__name__}")
    if substrate.d_substrate != D_SUBSTRATE or substrate.d_model != D_MODEL:
        raise ValueError("substrate must be the 512 x 64 parent substrate")
    if substrate.general_end != GENERAL_END:
        raise ValueError(f"substrate.general_end must be {GENERAL_END}, got {substrate.general_end}")
    if float(substrate.alpha_V.item()) != 0.0 or float(substrate.alpha_H.item()) != 0.0:
        raise ValueError("A10 plug-ins require alpha_V == alpha_H == 0 in the parent substrate")
    return substrate


# ---------------------------------------------------------------------------
# Op 7 semantics and encoding
# ---------------------------------------------------------------------------

def apply_l2n(x: Tensor) -> Tensor:
    """L2 normalization ``x / max(||x||_2, 1e-6)`` over the last dimension."""
    return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def apply_any(op_row: Any, x: Tensor, p: Tensor) -> Tensor:
    """Apply per-row ops in {0..5, 7}: ops 0-5 via ``apply_op_batch``, op 7 via ``apply_l2n``."""
    ops = _as_op_row(op_row, x.shape[0], x.device)
    is_new = ops == L2N_OP
    safe = torch.where(is_new, torch.full_like(ops, NONE_OP), ops)
    out = apply_op_batch(safe, x, p)
    if bool(is_new.any()):
        out[is_new] = apply_l2n(x[is_new])
    return out


def encode_any(x: Tensor, op_row: Any, p: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(enc[B, 26], flag[B, 1])``.

    Ops 0-5: ``encode_sample(x, op, p, NONE, 0)`` with flag 0. Op 7: the same layout with the op1
    one-hot (columns 4:11) all zero, the op2 one-hot = NONE, and flag 1.
    """
    ops = _as_op_row(op_row, x.shape[0], x.device)
    is_new = ops == L2N_OP
    safe = torch.where(is_new, torch.full_like(ops, NONE_OP), ops)
    enc = encode_sample(x, safe, p, NONE_OP, torch.zeros_like(p))
    if bool(is_new.any()):
        enc = enc.clone()
        enc[is_new, 4:11] = 0.0
    flag = is_new.to(dtype=enc.dtype).unsqueeze(1)
    return enc, flag


def l2n_stream(seed: int, split: str, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """CPU ``(x[n, 4], p[n, 4], y[n, 4])`` for op 7; x drawn first, then p (generator seed*1_000_003 + offset)."""
    _check_seed(seed)
    if split not in _SPLIT_OFFSETS:
        raise ValueError(f"split must be one of {sorted(_SPLIT_OFFSETS)}, got {split!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    gen = torch.Generator(device="cpu").manual_seed(seed * _SEED_MULT + _SPLIT_OFFSETS[split])
    x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    p = _sample_params(n, 4, MIN_PARAM_NORM, gen)
    y = apply_l2n(x)
    return x, p, y


# ---------------------------------------------------------------------------
# Mixed evaluation chains
# ---------------------------------------------------------------------------

def _sample_mixed_ops(n: int, depth: int, gen: torch.Generator) -> Tensor:
    """First op uniform over MIXED_OPS; each next op uniform over the six others."""
    k = len(MIXED_OPS)
    idx = torch.empty((n, depth), dtype=torch.long)
    idx[:, 0] = torch.randint(0, k, (n,), generator=gen, dtype=torch.long)
    for step in range(1, depth):
        offset = torch.randint(1, k, (n,), generator=gen, dtype=torch.long)
        idx[:, step] = (idx[:, step - 1] + offset) % k
    return torch.tensor(MIXED_OPS, dtype=torch.long)[idx]


def make_mixed_chain_sets(seed: int) -> dict[int, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Per depth d in DEPTHS: ``(x[n, 4], ops[n, d], params[n, d, 4], y[n, 4])`` with op 7 in every row.

    Generator seed*1_000_003 + 300_000 + d. Op sequences are rejection-sampled: any sequence without
    op 7 is redrawn. Then x, then per-step params in step order; y applies the ops step by step.
    """
    _check_seed(seed)
    out: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    for depth in DEPTHS:
        n = MAX_DEPTH_CHAINS
        gen = torch.Generator(device="cpu").manual_seed(seed * _SEED_MULT + MIXED_GEN_OFFSET + int(depth))
        ops = _sample_mixed_ops(n, depth, gen)
        while True:
            bad = ~(ops == L2N_OP).any(dim=1)
            n_bad = int(bad.sum().item())
            if n_bad == 0:
                break
            ops[bad] = _sample_mixed_ops(n_bad, depth, gen)
        x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
        params = torch.empty((n, depth, 4), dtype=torch.float32)
        for k in range(depth):
            params[:, k] = _sample_params(n, 4, MIN_PARAM_NORM, gen)
        y = x.clone()
        for k in range(depth):
            y = apply_any(ops[:, k], y, params[:, k])
        out[depth] = (x, ops, params, y)
    return out


# ---------------------------------------------------------------------------
# New-unit initialization and freezing
# ---------------------------------------------------------------------------

def _init_new_units(substrate: BHNASubstrate, seed: int) -> None:
    """E2-style init of units 400:440: 20 copies of sampled general units 0:160 (0.1x outgoing), 20 fresh.

    Generator seed*1_000_003 + 97*7 + 13, the Specialist recipe with op 7 and sources 0:160.
    """
    width = NEW_END - NEW_START
    n_copy = int(round(0.5 * width))
    n_fresh = width - n_copy
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * _SEED_MULT + NEW_INIT_OFFSET)
    src = torch.randperm(GENERAL_END, generator=gen)[:n_copy]
    bound_w1 = 1.0 / math.sqrt(substrate.d_model)
    bound_w2 = 1.0 / math.sqrt(substrate.d_substrate)
    ps, pe = NEW_START, NEW_END
    with torch.no_grad():
        for layer in substrate.layers:
            layer.W1[ps : ps + n_copy] = layer.W1[src].clone()
            layer.b1[ps : ps + n_copy] = layer.b1[src].clone()
            layer.W2[:, ps : ps + n_copy] = 0.1 * layer.W2[:, src].clone()
            w1_new = torch.empty(n_fresh, substrate.d_model).uniform_(-bound_w1, bound_w1, generator=gen)
            w2_new = torch.empty(substrate.d_model, n_fresh).uniform_(-bound_w2, bound_w2, generator=gen)
            layer.W1[ps + n_copy : pe] = w1_new.to(layer.W1.device, layer.W1.dtype)
            layer.b1[ps + n_copy : pe] = 0.0
            layer.W2[:, ps + n_copy : pe] = (0.1 * w2_new).to(layer.W2.device, layer.W2.dtype)


def _freeze_except_units(substrate: BHNASubstrate, lo: int, hi: int) -> None:
    """Freeze stem, norms, readout, reserves and alphas; leave W1/b1/W2 trainable with mask rows lo:hi."""
    substrate.input_stem.requires_grad_(False)
    substrate.readout.requires_grad_(False)
    substrate.V_FFN.requires_grad_(False)
    substrate.H_FFN.requires_grad_(False)
    substrate.alpha_V.requires_grad_(False)
    substrate.alpha_H.requires_grad_(False)
    for layer in substrate.layers:
        layer.norm.requires_grad_(False)
        layer.W1.requires_grad_(True)
        layer.b1.requires_grad_(True)
        layer.W2.requires_grad_(True)
    trainable = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
    trainable[lo:hi] = 1.0
    substrate.set_trainable_mask(trainable)


def _unit_param_masks(prefix: str, n_layers: int, lo: int, hi: int) -> dict[str, Tensor]:
    """Boolean masks over ``{prefix}.layers.i.{W1,b1,W2}`` selecting substrate rows/columns lo:hi."""
    rows = torch.zeros(D_SUBSTRATE, dtype=torch.bool)
    rows[lo:hi] = True
    out: dict[str, Tensor] = {}
    for idx in range(n_layers):
        base = f"{prefix}.layers.{idx}"
        out[f"{base}.W1"] = rows[:, None].expand(D_SUBSTRATE, D_MODEL).clone()
        out[f"{base}.b1"] = rows.clone()
        out[f"{base}.W2"] = rows[None, :].expand(D_MODEL, D_SUBSTRATE).clone()
    return out


def _route_old(modules: Sequence[nn.Module], enc: Tensor, ops: Tensor) -> Tensor:
    """Route rows with op in 0..5 to ``modules[op]``; rows with other ops stay zero."""
    out = torch.zeros((enc.shape[0], 4), dtype=enc.dtype, device=enc.device)
    for k in range(NUM_ACTIVE_OPS):
        mask = ops == k
        if bool(mask.any()):
            out[mask] = modules[k](enc[mask])
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class NewOpSpecialist(nn.Module):
    """Op-7 readout over the parent stem and layers with active set 0:160 + 400:440."""

    def __init__(self, substrate: BHNASubstrate, seed: int) -> None:
        super().__init__()
        self.substrate = _check_substrate(substrate)
        _check_seed(seed)
        active = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        active[:GENERAL_END] = 1.0
        active[NEW_START:NEW_END] = 1.0
        self.register_buffer("active_mask", active)
        _init_new_units(self.substrate, seed)
        _freeze_except_units(self.substrate, NEW_START, NEW_END)

    def allowed_masks(self) -> dict[str, Tensor]:
        return _unit_param_masks("substrate", len(self.substrate.layers), NEW_START, NEW_END)

    def forward(self, enc: Tensor) -> Tensor:
        z = self.substrate.input_stem(enc)
        for layer in self.substrate.layers:
            z = layer(z, self.active_mask)
        return self.substrate.readout(z)


class SpecPlug(nn.Module):
    """Old specialists for ops 0-5 (frozen, bitwise) plus a new specialist for op 7."""

    def __init__(self, old_specialists: Mapping[int, nn.Module], new_spec: NewOpSpecialist) -> None:
        super().__init__()
        if set(old_specialists) != set(range(NUM_ACTIVE_OPS)):
            raise ValueError(f"old_specialists must cover exactly ops 0..{NUM_ACTIVE_OPS - 1}")
        if not isinstance(new_spec, NewOpSpecialist):
            raise ValueError("new_spec must be a NewOpSpecialist")
        self.old_specialists = nn.ModuleDict({str(k): old_specialists[k] for k in range(NUM_ACTIVE_OPS)})
        self.new_spec = new_spec
        self.old_specialists.requires_grad_(False)

    def _old_list(self) -> list[nn.Module]:
        return [self.old_specialists[str(k)] for k in range(NUM_ACTIVE_OPS)]

    def trainable_masks(self) -> dict[str, Tensor]:
        return {f"new_spec.{name}": mask for name, mask in self.new_spec.allowed_masks().items()}

    def forward(self, x: Tensor, op_row: Any, p: Tensor) -> Tensor:
        ops = _as_op_row(op_row, x.shape[0], x.device)
        enc, _ = encode_any(x, ops, p)
        out = _route_old(self._old_list(), enc, ops)
        is_new = ops == L2N_OP
        if bool(is_new.any()):
            out[is_new] = self.new_spec(enc[is_new])
        return out


class OldOpRouter(nn.Module):
    """Untouched specialist model for ops 0-5 only (the start model for the spec family)."""

    def __init__(self, old_specialists: Mapping[int, nn.Module]) -> None:
        super().__init__()
        if set(old_specialists) != set(range(NUM_ACTIVE_OPS)):
            raise ValueError(f"old_specialists must cover exactly ops 0..{NUM_ACTIVE_OPS - 1}")
        self.old_specialists = nn.ModuleDict({str(k): old_specialists[k] for k in range(NUM_ACTIVE_OPS)})
        self.old_specialists.requires_grad_(False)

    def forward(self, x: Tensor, op_row: Any, p: Tensor) -> Tensor:
        ops = _as_op_row(op_row, x.shape[0], x.device)
        if bool((ops == L2N_OP).any()):
            raise ValueError("the untouched start model has no op 7")
        enc, _ = encode_any(x, ops, p)
        return _route_old([self.old_specialists[str(k)] for k in range(NUM_ACTIVE_OPS)], enc, ops)


class DensePlug(nn.Module):
    """Dense control with new units 400:440 and a flag column; ``naive`` or ``gated`` routing."""

    def __init__(self, dense: DenseControl, mode: str, seed: int) -> None:
        super().__init__()
        if not isinstance(dense, DenseControl):
            raise ValueError(f"dense must be a DenseControl, got {type(dense).__name__}")
        if mode not in ("naive", "gated"):
            raise ValueError(f"mode must be 'naive' or 'gated', got {mode!r}")
        _check_seed(seed)
        _check_substrate(dense.substrate)
        self.dense = dense
        self.mode = mode
        self.flag_col = nn.Linear(1, D_MODEL, bias=False)
        nn.init.zeros_(self.flag_col.weight)
        _init_new_units(dense.substrate, seed)
        self.train_lo = GENERAL_END if mode == "naive" else NEW_START
        self.train_hi = NEW_END
        _freeze_except_units(dense.substrate, self.train_lo, self.train_hi)

    def row_mask(self, ops: Tensor) -> Tensor:
        """Per-row active mask [B, 512]: naive 0:440 for all rows; gated 0:400 plus 400:440 for op-7 rows."""
        m = torch.zeros((ops.shape[0], D_SUBSTRATE), dtype=torch.float32, device=ops.device)
        if self.mode == "naive":
            m[:, :NEW_END] = 1.0
        else:
            m[:, :OLD_ACTIVE_END] = 1.0
            m[ops == L2N_OP, NEW_START:NEW_END] = 1.0
        return m

    def trainable_masks(self) -> dict[str, Tensor]:
        out = {
            f"dense.{name}": mask
            for name, mask in _unit_param_masks("substrate", len(self.dense.substrate.layers),
                                                self.train_lo, self.train_hi).items()
        }
        out["flag_col.weight"] = torch.ones((D_MODEL, 1), dtype=torch.bool)
        return out

    def forward(self, x: Tensor, op_row: Any, p: Tensor) -> Tensor:
        ops = _as_op_row(op_row, x.shape[0], x.device)
        enc, flag = encode_any(x, ops, p)
        sub = self.dense.substrate
        z = sub.input_stem(enc) + self.flag_col(flag)
        mask = self.row_mask(ops)
        for layer in sub.layers:
            z = layer(z, mask)
        return sub.readout(z)


class DenseStart(nn.Module):
    """Untouched dense control (active 0:400, no flag column) for ops 0-5 (the start model for the dense family)."""

    def __init__(self, dense: DenseControl) -> None:
        super().__init__()
        if not isinstance(dense, DenseControl):
            raise ValueError(f"dense must be a DenseControl, got {type(dense).__name__}")
        self.dense = dense
        self.dense.requires_grad_(False)

    def forward(self, x: Tensor, op_row: Any, p: Tensor) -> Tensor:
        ops = _as_op_row(op_row, x.shape[0], x.device)
        if bool((ops == L2N_OP).any()):
            raise ValueError("the untouched start model has no op 7")
        enc, _ = encode_any(x, ops, p)
        return self.dense(enc)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _resolve_train_config(overrides: Mapping[str, Any] | None) -> dict[str, int]:
    cfg: dict[str, int] = {
        "n_train": N_NEW_TRAIN,
        "n_replay": N_REPLAY_PER_OP,
        "n_atomic_train": N_ATOMIC_TRAIN,
    }
    if overrides:
        unknown = set(overrides) - _TRAIN_TEST_KEYS
        if unknown:
            raise ValueError(f"unknown _test_config keys: {sorted(unknown)}")
        cfg.update({k: int(v) for k, v in overrides.items()})
    for key, value in cfg.items():
        if value < 1:
            raise ValueError(f"{key} must be >= 1, got {value}")
    return cfg


def _replay_rows(seed: int, n_atomic: int, n_replay: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """First ``n_replay`` rows of each old op's ``make_atomic_stream(op, seed, "train", n_atomic)``.

    Returns ``(x, p, ops, y)`` decoded from the encoding (x = enc[:, :4], p = enc[:, 11:15]).
    """
    xs, ps, ops_list, ys = [], [], [], []
    for op in OLD_OPS:
        enc, target = make_atomic_stream(op, seed, "train", n_atomic)
        enc = enc[:n_replay]
        xs.append(enc[:, :4].clone())
        ps.append(enc[:, 11:15].clone())
        ops_list.append(torch.full((enc.shape[0],), op, dtype=torch.long))
        ys.append(target[:n_replay].clone())
    return torch.cat(xs), torch.cat(ps), torch.cat(ops_list), torch.cat(ys)


def _training_rows(seed: int, *, replay: bool, cfg: Mapping[str, int]):
    x_new, p_new, y_new = l2n_stream(seed, "train", cfg["n_train"])
    ops_new = torch.full((cfg["n_train"],), L2N_OP, dtype=torch.long)
    if not replay:
        return x_new, p_new, ops_new, y_new
    xr, pr, opr, yr = _replay_rows(seed, cfg["n_atomic_train"], cfg["n_replay"])
    return torch.cat([x_new, xr]), torch.cat([p_new, pr]), torch.cat([ops_new, opr]), torch.cat([y_new, yr])


def train_plug(
    model: nn.Module,
    seed: int,
    device: str | torch.device,
    *,
    arm_index: int,
    replay: bool = False,
    epochs: int = DEFAULT_EPOCHS,
    log: Callable[[str], Any] = print,
    _test_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train the allowed coordinates of ``model`` on op-7 data (plus a fixed old-op buffer if ``replay``).

    AdamW lr 0.003 wd 0, cosine to 0 over ``epochs``, batch 256, MSE. Shuffle generator
    seed*1_000_003 + 99_000 + 100*arm_index + epoch. Gradient hooks from ``trainable_masks()`` are removed
    in ``finally``. The bitwise freeze audit runs after the first update and at the end.
    Returns ``{"updates", "final_train_loss"}``.
    """
    _check_seed(seed)
    if isinstance(arm_index, bool) or not isinstance(arm_index, int) or arm_index < 0:
        raise ValueError(f"arm_index must be a non-negative int, got {arm_index!r}")
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive int, got {epochs!r}")
    cfg = _resolve_train_config(_test_config)
    dev = torch.device(device)
    model.to(dev)

    x_cpu, p_cpu, ops_cpu, y_cpu = _training_rows(seed, replay=replay, cfg=cfg)
    x, p, ops, y = x_cpu.to(dev), p_cpu.to(dev), ops_cpu.to(dev), y_cpu.to(dev)
    n = int(x.shape[0])

    masks = dict(model.trainable_masks())
    param_names = {name for name, _ in model.named_parameters()}
    unknown = sorted(set(masks) - param_names)
    if unknown:
        raise ValueError(f"trainable_masks has keys that are not parameters: {unknown}")

    handles: list[Any] = []
    try:
        for name, param in model.named_parameters():
            if name in masks and param.requires_grad:
                mask = masks[name].to(device=param.device, dtype=param.dtype)
                handles.append(param.register_hook(lambda grad, m=mask: grad * m))

        parent = capture_parent_state(model)
        optimizer = torch.optim.AdamW(
            [q for q in model.parameters() if q.requires_grad], lr=_LR, weight_decay=_WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)

        updates = 0
        first_update_pending = True
        final_loss = float("nan")
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            order = torch.randperm(
                n,
                generator=torch.Generator().manual_seed(
                    seed * _SEED_MULT + _SHUFFLE_OFFSET + 100 * int(arm_index) + epoch
                ),
            )
            model.train()
            lr = float(optimizer.param_groups[0]["lr"])
            batch_losses: list[float] = []
            for ids in order.split(_BATCH_SIZE):
                ids = ids.to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(x[ids], ops[ids], p[ids])
                loss = F.mse_loss(pred, y[ids])
                loss.backward()
                optimizer.step()
                updates += 1
                if first_update_pending:
                    assert_parent_state(model, parent, masks=masks, stage="first update")
                    first_update_pending = False
                batch_losses.append(float(loss.detach().item()))
            scheduler.step()
            final_loss = sum(batch_losses) / len(batch_losses)
            log(
                f"epoch={epoch} updates={updates} train_loss={final_loss:.6f} lr={lr:.6g} "
                f"elapsed={time.perf_counter() - t0:.2f}s"
            )
        assert_parent_state(model, parent, masks=masks, stage="end of training")
        return {"updates": int(updates), "final_train_loss": float(final_loss)}
    finally:
        for handle in handles:
            handle.remove()


# ---------------------------------------------------------------------------
# Evaluation (run on CPU; metrics use float64 inside compute_r2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_old_ops(
    model: nn.Module,
    seed: int,
    *,
    n_atomic_eval: int = N_ATOMIC_EVAL,
    chain_sets: Mapping[int, ChainSet] | None = None,
) -> dict[str, Any]:
    """Old-op retention: atomic R²/log10 FVU per op 0-5 and old-only chains per depth."""
    model.eval()
    per_op: dict[str, dict[str, float]] = {}
    for op in OLD_OPS:
        enc, y = make_atomic_stream(op, seed, "eval", n_atomic_eval)
        pred = model(enc[:, :4], torch.full((enc.shape[0],), op, dtype=torch.long), enc[:, 11:15])
        per_op[str(op)] = score(y, pred)
    mean_log10 = sum(per_op[str(op)]["log10_fvu"] for op in OLD_OPS) / len(OLD_OPS)

    chains = chain_sets if chain_sets is not None else make_chain_sets(seed)
    step = lambda prev, op, p: model(prev, op, p)  # noqa: E731
    depths: dict[str, dict[str, float]] = {}
    by_depth: dict[int, float] = {}
    for depth in DEPTHS:
        cs = chains[depth]
        result = score(cs.y, chain_predict(step, cs))
        depths[str(depth)] = result
        by_depth[depth] = result["log10_fvu"]
    return {
        "atomic": per_op,
        "atomic_mean_log10_fvu": float(mean_log10),
        "chains": {"depths": depths, "slope": slope(by_depth)},
    }


@torch.no_grad()
def eval_plug(
    model: nn.Module,
    seed: int,
    *,
    n_new_eval: int = N_NEW_EVAL,
    n_atomic_eval: int = N_ATOMIC_EVAL,
    chain_sets: Mapping[int, ChainSet] | None = None,
    mixed_sets: Mapping[int, tuple[Tensor, Tensor, Tensor, Tensor]] | None = None,
) -> dict[str, Any]:
    """Op-7 atomic R², old-op retention, old-only chains and mixed chains (no teacher forcing)."""
    model.eval()
    x7, p7, y7 = l2n_stream(seed, "eval", n_new_eval)
    pred7 = model(x7, torch.full((n_new_eval,), L2N_OP, dtype=torch.long), p7)
    op7 = score(y7, pred7)

    old = eval_old_ops(model, seed, n_atomic_eval=n_atomic_eval, chain_sets=chain_sets)

    mixed = mixed_sets if mixed_sets is not None else make_mixed_chain_sets(seed)
    step = lambda prev, op, p: model(prev, op, p)  # noqa: E731
    depths: dict[str, dict[str, float]] = {}
    by_depth: dict[int, float] = {}
    for depth in DEPTHS:
        x, ops, params, y = mixed[depth]
        cs = ChainSet(depth=depth, x=x, ops=ops, params=params, y=y)
        result = score(cs.y, chain_predict(step, cs))
        depths[str(depth)] = result
        by_depth[depth] = result["log10_fvu"]
    return {
        "op7": op7,
        "old": old,
        "mixed_chains": {"depths": depths, "slope": slope(by_depth)},
    }


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

def relabel_verdict(raw_verdict: str) -> str:
    """Map ``a2_verdict`` labels to the A10 labels (thresholds and rules are unchanged)."""
    if raw_verdict not in _VERDICT_RELABEL:
        raise ValueError(f"unexpected a2_verdict label {raw_verdict!r}")
    return _VERDICT_RELABEL[raw_verdict]


def a10_verdict(stats: Mapping[str, Any]) -> str:
    """A10 label for a ``paired_stats`` mapping of a contrast ``lhs - rhs`` on mixed-chain log10 FVU."""
    return relabel_verdict(a2_verdict(stats))
