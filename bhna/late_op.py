"""Amendment A3 late-op addition: dense model with per-row routing, staged training, evaluation.

``LateOpDense`` wraps a Phase 1 parent substrate. Units 160:400 are initialized exactly as the
six E2 specialists initialize their private slices (each specialist edits only its own 40-unit
slice and reads only parent rows 0:160, so building all six on one substrate is order-free).
Units 0:160, the input stem, the layer norms, the readout and the reserves are frozen bitwise.

Routing: with ``gated=False`` every row uses the active set ``0:active_end``. With ``gated=True``
rows whose op-1 one-hot is op 5 use ``0:400`` and every other row uses ``0:360``, so units
360:400 cannot influence ops 0-4 inputs.

Training (``train_stage``) mirrors ``bhna.dense_control.train_dense`` (gradient hooks from
``allowed_masks``, parent-state audit after the first update and at the end of the stage) and
optionally adds an EWC penalty. Evaluation is atomic R^2 on the E2 eval streams plus A1 chain
scores with ``bhna.chain_eval``.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bhna.chain_eval import (
    DEPTHS,
    FVU_FLOOR,
    ChainSet,
    chain_predict,
    make_chain_sets,
    score,
    specialist_step,
)
from bhna.data import NONE_OP, NUM_ACTIVE_OPS, compute_r2, encode_sample
from bhna.dense_control import a2_verdict
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialist_training import make_atomic_stream
from bhna.specialists import D_MODEL, D_SUBSTRATE, GENERAL_END, PRIVATE_WIDTH, Specialist
from bhna.substrate import BHNASubstrate

NUM_OLD_OPS: int = 5  # ops 0-4 are learned first
LATE_OP: int = 5
OLD_START: int = GENERAL_END  # 160
OLD_END: int = GENERAL_END + NUM_OLD_OPS * PRIVATE_WIDTH  # 360
NEW_END: int = OLD_END + PRIVATE_WIDTH  # 400
LATE_ONE_HOT_INDEX: int = 4 + LATE_OP  # op-1 one-hot occupies encoding dims 4:11

N_TRAIN_PER_OP: int = 60_000
N_EVAL: int = 4_000
FISHER_ROWS_PER_OP: int = 2_000
EPOCHS: int = 40
BATCH_SIZE: int = 256
LR: float = 0.003
WEIGHT_DECAY: float = 0.0
SEED_MULT: int = 1_000_003
STAGE1_SHUFFLE_OFFSET: int = 86_000
STAGE2_SHUFFLE_BASE: int = 87_000
EWC_LAMBDAS: tuple[float, ...] = (10.0, 100.0, 1000.0, 10000.0)

ARM_ORDER: tuple[str, ...] = ("naive_all", "naive_new", "replay1", "replay5", "ewc", "gated")
REPLAY_ROWS_PER_OP: dict[str, int] = {"replay1": 600, "replay5": 3000}
# arm -> (trainable half-open range, gated)
ARM_TRAINABLE: dict[str, tuple[int, int]] = {
    "naive_all": (OLD_START, NEW_END),
    "naive_new": (OLD_END, NEW_END),
    "replay1": (OLD_START, NEW_END),
    "replay5": (OLD_START, NEW_END),
    "ewc": (OLD_START, NEW_END),
    "gated": (OLD_END, NEW_END),
}
ARM_GATED: dict[str, bool] = {arm: arm == "gated" for arm in ARM_ORDER}

VERDICT_DEPTHS: tuple[int, ...] = (2, 8)
A3_LABELS: dict[str, str] = {
    "Specialization beyond capacity": "Specialists better",
    "Capacity explains the A1 gain": "Equivalent",
    "Dense better": "Replay better",
    "Inconclusive": "Inconclusive",
}
A3_VERDICT_LABELS: tuple[str, ...] = tuple(A3_LABELS.values())


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return seed


def arm_shuffle_offset(arm: str) -> int:
    """Stage 2 shuffle offset 87_000 + 100 * arm_index (PREREG A3)."""
    if arm not in ARM_ORDER:
        raise ValueError(f"unknown stage 2 arm {arm!r}")
    return STAGE2_SHUFFLE_BASE + 100 * ARM_ORDER.index(arm)


def _unit_mask(end: int, like: Tensor) -> Tensor:
    mask = torch.zeros(D_SUBSTRATE, dtype=like.dtype, device=like.device)
    mask[:end] = 1.0
    return mask


class LateOpDense(nn.Module):
    """Dense model over units 160:400 of a frozen Phase 1 parent with per-row routing."""

    def __init__(self, substrate: BHNASubstrate, masks: Mapping[str, Tensor], seed: int) -> None:
        super().__init__()
        if not isinstance(substrate, BHNASubstrate):
            raise ValueError(f"substrate must be a BHNASubstrate, got {type(substrate).__name__}")
        _check_seed(seed)
        for op in range(NUM_ACTIVE_OPS):
            Specialist(substrate, masks, op, seed)  # E2-identical init; wrappers discarded
        self.substrate = substrate
        self.seed = int(seed)
        self._trainable: tuple[int, int] = (OLD_START, NEW_END)
        self._active_end: int = NEW_END
        self._gated: bool = False
        self._freeze_fixed()
        self.configure(trainable=(OLD_START, NEW_END), active_end=NEW_END, gated=False)

    def _freeze_fixed(self) -> None:
        sub = self.substrate
        sub.input_stem.requires_grad_(False)
        sub.readout.requires_grad_(False)
        sub.V_FFN.requires_grad_(False)
        sub.H_FFN.requires_grad_(False)
        sub.alpha_V.requires_grad_(False)
        sub.alpha_H.requires_grad_(False)
        for layer in sub.layers:
            layer.norm.requires_grad_(False)

    def configure(self, *, trainable: tuple[int, int], active_end: int, gated: bool = False) -> None:
        """Set the trainable unit range, the active set for ungated routing, and gated routing.

        ``trainable`` must lie inside 160:400 so units 0:160 stay frozen. ``active_end`` is
        used when ``gated`` is False; gated routing uses 0:360 and 0:400 by op.
        """
        lo, hi = (int(trainable[0]), int(trainable[1]))
        if not (OLD_START <= lo < hi <= NEW_END):
            raise ValueError(f"trainable range must satisfy {OLD_START} <= lo < hi <= {NEW_END}, got {(lo, hi)}")
        if not (0 < int(active_end) <= NEW_END):
            raise ValueError(f"active_end must be in 1..{NEW_END}, got {active_end}")
        mask = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        mask[lo:hi] = 1.0
        self.substrate.set_trainable_mask(mask)
        for layer in self.substrate.layers:
            layer.W1.requires_grad_(True)
            layer.b1.requires_grad_(True)
            layer.W2.requires_grad_(True)
        self._trainable = (lo, hi)
        self._active_end = int(active_end)
        self._gated = bool(gated)

    @property
    def trainable(self) -> tuple[int, int]:
        return self._trainable

    @property
    def gated(self) -> bool:
        return self._gated

    def allowed_masks(self) -> dict[str, Tensor]:
        """Boolean masks over each layer parameter marking the trainable units [lo, hi)."""
        lo, hi = self._trainable
        row_sel = torch.zeros(D_SUBSTRATE, dtype=torch.bool)
        row_sel[lo:hi] = True
        out: dict[str, Tensor] = {}
        for idx in range(len(self.substrate.layers)):
            prefix = f"substrate.layers.{idx}"
            out[f"{prefix}.W1"] = row_sel[:, None].expand(D_SUBSTRATE, D_MODEL).clone()
            out[f"{prefix}.b1"] = row_sel.clone()
            out[f"{prefix}.W2"] = row_sel[None, :].expand(D_MODEL, D_SUBSTRATE).clone()
        return out

    def _check_no_reserves(self) -> None:
        if float(self.substrate.alpha_V.item()) != 0.0 or float(self.substrate.alpha_H.item()) != 0.0:
            raise ValueError("LateOpDense requires alpha_V == alpha_H == 0")

    def routing_mask(self, encoded: Tensor) -> Tensor:
        """Active mask for each row: [512] when ungated, [..., 512] per row when gated."""
        if not self._gated:
            return _unit_mask(self._active_end, like=encoded)
        m_old = _unit_mask(OLD_END, like=encoded)
        m_new = _unit_mask(NEW_END, like=encoded)
        is_late = encoded[..., LATE_ONE_HOT_INDEX] > 0.5
        return torch.where(is_late.unsqueeze(-1), m_new, m_old)

    def latent(self, encoded: Tensor) -> Tensor:
        self._check_no_reserves()
        mask = self.routing_mask(encoded)
        z = self.substrate.input_stem(encoded)
        for layer in self.substrate.layers:
            z = layer(z, mask)
        return z

    def forward(self, encoded: Tensor) -> Tensor:
        return self.substrate.readout(self.latent(encoded))


def _module_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def ewc_penalty(model: nn.Module, lam: float, fisher: Mapping[str, Tensor],
                anchor: Mapping[str, Tensor]) -> Tensor:
    """(lam/2) * sum F_i (theta_i - theta_A,i)^2 over the model's allowed coordinates."""
    params = dict(model.named_parameters())
    masks = model.allowed_masks()
    total: Tensor | None = None
    for name, f in fisher.items():
        p = params[name]
        weight = f.to(device=p.device, dtype=p.dtype) * masks[name].to(device=p.device, dtype=p.dtype)
        diff = p - anchor[name].to(device=p.device, dtype=p.dtype)
        term = (weight * diff * diff).sum()
        total = term if total is None else total + term
    if total is None:
        raise ValueError("ewc penalty requires a non-empty fisher dict")
    return (float(lam) / 2.0) * total


def _check_ewc(model: nn.Module, ewc: Any) -> tuple[float, dict[str, Tensor], dict[str, Tensor]]:
    if not isinstance(ewc, tuple) or len(ewc) != 3:
        raise ValueError("ewc must be a tuple (lam, fisher, anchor)")
    lam, fisher, anchor = ewc
    lam = float(lam)
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError(f"ewc lambda must be finite and >= 0, got {lam}")
    allowed = set(model.allowed_masks())
    params = dict(model.named_parameters())
    for label, table in (("fisher", fisher), ("anchor", anchor)):
        if not isinstance(table, Mapping):
            raise ValueError(f"ewc {label} must be a mapping of name -> tensor")
    if set(fisher) - allowed:
        raise ValueError(f"ewc fisher has names outside the allowed masks: {sorted(set(fisher) - allowed)}")
    if not set(fisher) <= set(anchor):
        raise ValueError(f"ewc anchor must contain every fisher name; missing {sorted(set(fisher) - set(anchor))}")
    for name in fisher:
        if tuple(fisher[name].shape) != tuple(params[name].shape) or tuple(anchor[name].shape) != tuple(params[name].shape):
            raise ValueError(f"ewc tensors for {name} must match the parameter shape")
    return lam, dict(fisher), {name: anchor[name] for name in fisher}


def train_stage(
    model: LateOpDense,
    X: Tensor,
    Y: Tensor,
    seed: int,
    shuffle_offset: int,
    device: str | torch.device,
    *,
    epochs: int = EPOCHS,
    ewc: tuple[float, Mapping[str, Tensor], Mapping[str, Tensor]] | None = None,
    log: Callable[[str], Any] = print,
    val: tuple[Tensor, Tensor] | None = None,
) -> dict[str, Any]:
    """Train the trainable range of ``model`` on (X, Y) for ``epochs`` epochs.

    AdamW (lr 0.003, wd 0) with cosine decay to 0 over the stage; batch 256; MSE. The optional
    ``ewc=(lam, fisher, anchor)`` adds (lam/2) sum F (theta - theta_A)^2. Shuffle per epoch uses
    ``torch.Generator().manual_seed(seed * 1_000_003 + shuffle_offset + epoch)`` with epoch
    1-based. Parameters outside ``model.allowed_masks()`` are audited bitwise after the first
    update and at the end. ``val``, if given, is only logged (no selection). Returns
    ``{"updates", "final_train_loss"}``; the loss is the data MSE averaged over the final epoch.
    """
    _check_seed(seed)
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive int, got {epochs!r}")
    if X.shape[0] != Y.shape[0] or X.shape[0] < 1:
        raise ValueError("X and Y must have the same positive number of rows")
    dev = torch.device(device)
    model.to(dev)
    X = X.to(dev)
    Y = Y.to(dev)
    n = int(X.shape[0])

    masks = dict(model.allowed_masks())
    param_names = {name for name, _ in model.named_parameters()}
    unknown = sorted(set(masks) - param_names)
    if unknown:
        raise ValueError(f"allowed_masks has keys that are not parameters: {unknown}")
    penalty = _check_ewc(model, ewc) if ewc is not None else None

    handles: list[Any] = []
    try:
        for name, param in model.named_parameters():
            if name in masks and param.requires_grad:
                mask = masks[name].to(device=param.device, dtype=param.dtype)
                handles.append(param.register_hook(lambda grad, m=mask: grad * m))

        parent = capture_parent_state(model)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)

        updates = 0
        first_update_pending = True
        final_loss = float("nan")
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            order = torch.randperm(
                n,
                generator=torch.Generator().manual_seed(seed * SEED_MULT + int(shuffle_offset) + epoch),
            )
            model.train()
            lr = float(optimizer.param_groups[0]["lr"])
            batch_losses: list[float] = []
            for ids in order.split(BATCH_SIZE):
                ids = ids.to(dev)
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(X[ids]), Y[ids])
                total = loss if penalty is None else loss + ewc_penalty(model, penalty[0], penalty[1], penalty[2])
                total.backward()
                optimizer.step()
                updates += 1
                if first_update_pending:
                    assert_parent_state(model, parent, masks=masks, stage="first update")
                    first_update_pending = False
                batch_losses.append(float(loss.detach().item()))
            scheduler.step()
            final_loss = sum(batch_losses) / len(batch_losses)
            log(f"epoch={epoch} updates={updates} train_loss={final_loss:.6f} lr={lr:.6g} "
                f"elapsed={time.perf_counter() - t0:.2f}s")

        assert_parent_state(model, parent, masks=masks, stage="end of stage")
        if val is not None:
            with torch.no_grad():
                model.eval()
                vx, vy = val[0].to(dev), val[1].to(dev)
                log(f"val_mse={float(F.mse_loss(model(vx), vy).item()):.6f}")
        return {"updates": int(updates), "final_train_loss": float(final_loss)}
    finally:
        for handle in handles:
            handle.remove()


def fisher_diag(model: nn.Module, X: Tensor, Y: Tensor, batch: int = 1) -> dict[str, Tensor]:
    """Diagonal empirical Fisher: mean over rows of squared per-example MSE gradients.

    Restricted to ``model.allowed_masks()``; zero elsewhere. Per-example gradients require one
    example per backward pass, so ``batch`` must be 1.
    """
    if batch != 1:
        raise ValueError("fisher_diag computes per-example gradients; batch must be 1")
    if X.shape[0] != Y.shape[0] or X.shape[0] < 1:
        raise ValueError("X and Y must have the same positive number of rows")
    masks = model.allowed_masks()
    params = dict(model.named_parameters())
    names = [name for name in masks if name in params and params[name].requires_grad]
    if not names:
        raise ValueError("fisher_diag needs at least one trainable parameter in allowed_masks")
    dev = _module_device(model)
    X = X.to(dev)
    Y = Y.to(dev)
    acc = {name: torch.zeros_like(params[name], dtype=torch.float32) for name in names}
    model.eval()
    n = int(X.shape[0])
    for i in range(n):
        loss = F.mse_loss(model(X[i : i + 1]), Y[i : i + 1])
        grads = torch.autograd.grad(loss, [params[name] for name in names], allow_unused=True)
        for name, g in zip(names, grads):
            if g is not None:
                acc[name] += (g.detach().to(torch.float32) ** 2)
    out: dict[str, Tensor] = {}
    for name in names:
        mask = masks[name].to(device=dev, dtype=torch.float32)
        out[name] = ((acc[name] / n) * mask).detach().cpu()
    return out


def op_train_stream(op: int, seed: int, rows: int = N_TRAIN_PER_OP) -> tuple[Tensor, Tensor]:
    """First ``rows`` rows of the 60k atomic training stream for ``op``."""
    x, y = make_atomic_stream(op, seed, "train", N_TRAIN_PER_OP)
    if not 0 < rows <= N_TRAIN_PER_OP:
        raise ValueError(f"rows must be in 1..{N_TRAIN_PER_OP}, got {rows}")
    return x[:rows], y[:rows]


def stage1_training_data(seed: int) -> tuple[Tensor, Tensor]:
    """Ops 0-4 full training streams, concatenated in op order (300,000 rows)."""
    parts = [op_train_stream(op, seed) for op in range(NUM_OLD_OPS)]
    return torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def fisher_rows(seed: int) -> tuple[Tensor, Tensor]:
    """First 2,000 rows of each ops 0-4 training stream (10,000 rows)."""
    parts = [op_train_stream(op, seed, FISHER_ROWS_PER_OP) for op in range(NUM_OLD_OPS)]
    return torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def replay_buffer(seed: int, rows_per_op: int) -> tuple[Tensor, Tensor]:
    """First ``rows_per_op`` rows of each ops 0-4 training stream, in op order."""
    parts = [op_train_stream(op, seed, rows_per_op) for op in range(NUM_OLD_OPS)]
    return torch.cat([x for x, _ in parts]), torch.cat([y for _, y in parts])


def stage2_training_data(arm: str, seed: int) -> tuple[Tensor, Tensor, dict[str, int]]:
    """Op 5 training stream (60k rows) plus the arm's fixed replay buffer, if any.

    Replay rows are appended after the op 5 rows; the per-epoch shuffle mixes them.
    """
    if arm not in ARM_ORDER:
        raise ValueError(f"unknown stage 2 arm {arm!r}")
    x5, y5 = op_train_stream(LATE_OP, seed)
    rows = REPLAY_ROWS_PER_OP.get(arm, 0)
    if rows == 0:
        return x5, y5, {"op5_rows": int(x5.shape[0]), "replay_rows": 0}
    bx, by = replay_buffer(seed, rows)
    X = torch.cat([x5, bx])
    Y = torch.cat([y5, by])
    return X, Y, {"op5_rows": int(x5.shape[0]), "replay_rows": int(bx.shape[0])}


@torch.no_grad()
def val_mean_r2(model: nn.Module, seed: int) -> float:
    """Mean atomic validation R^2 over the six ops (val split, N_EVAL rows each)."""
    model.eval()
    dev = _module_device(model)
    vals = []
    for op in range(NUM_ACTIVE_OPS):
        x, y = make_atomic_stream(op, seed, "val", N_EVAL)
        vals.append(compute_r2(y, model(x.to(dev)).cpu()))
    return float(sum(vals) / len(vals))


def _log10_fvu(r2: float) -> float:
    return math.log10(max(1.0 - float(r2), FVU_FLOOR))


def old_mean_log10_fvu(atomic: Mapping[Any, float]) -> float:
    """Mean over ops 0-4 of log10 FVU for the atomic R^2 values."""
    return float(sum(_log10_fvu(atomic[op]) for op in range(NUM_OLD_OPS)) / NUM_OLD_OPS)


@torch.no_grad()
def evaluate_with(predict_op: Callable[[int, Tensor], Tensor], step: Callable[[Tensor, Tensor, Tensor], Tensor],
                  seed: int, ops: Sequence[int] = tuple(range(NUM_ACTIVE_OPS)),
                  chain_sets: Mapping[int, ChainSet] | None = None) -> dict[str, Any]:
    """Atomic R^2 per op (E2 eval streams) and chain scores (A1 sets) for any predictor.

    ``predict_op(op, enc)`` returns CPU predictions for one atomic eval stream. ``step(prev, op,
    p)`` is one chain step with no teacher forcing. Chains are skipped when ``step`` is None.
    """
    atomic: dict[int, float] = {}
    for op in ops:
        enc, y = make_atomic_stream(op, seed, "eval", N_EVAL)
        atomic[int(op)] = float(compute_r2(y, predict_op(int(op), enc).detach().cpu()))
    out: dict[str, Any] = {"atomic": atomic}
    has_old = all(op in atomic for op in range(NUM_OLD_OPS))
    out["old_mean_log10_fvu"] = old_mean_log10_fvu(atomic) if has_old else None
    if step is not None:
        sets = make_chain_sets(seed) if chain_sets is None else chain_sets
        out["chains"] = {int(d): score(sets[d].y, chain_predict(step, sets[d])) for d in DEPTHS}
    return out


def _model_predictors(model: nn.Module) -> tuple[Callable[[int, Tensor], Tensor], Callable[..., Tensor]]:
    dev = _module_device(model)
    model.eval()

    def predict_op(op: int, enc: Tensor) -> Tensor:
        return model(enc.to(dev)).cpu()

    def step(prev: Tensor, op: Tensor, p: Tensor) -> Tensor:
        enc = encode_sample(prev, op, p, NONE_OP, torch.zeros_like(p))
        return model(enc.to(dev)).cpu()

    return predict_op, step


def evaluate(model: nn.Module, seed: int) -> dict[str, Any]:
    """Full A3 evaluation for a model that predicts all six ops (LateOpDense or DenseControl).

    Returns ``{"atomic": {op: r2}, "old_mean_log10_fvu": float, "chains": {depth: score}}``.
    """
    predict_op, step = _model_predictors(model)
    return evaluate_with(predict_op, step, seed)


def evaluate_atomic(model: nn.Module, seed: int, ops: Sequence[int]) -> dict[str, Any]:
    """Atomic-only evaluation for stage 1 (dense_A cannot predict op 5)."""
    predict_op, _ = _model_predictors(model)
    return evaluate_with(predict_op, None, seed, ops=ops)


def evaluate_specialists(specialists: Mapping[int, nn.Module], seed: int) -> dict[str, Any]:
    """Full A3 evaluation of the six E2 specialists (routing each op to its own specialist)."""
    if set(specialists) != set(range(NUM_ACTIVE_OPS)):
        raise ValueError(f"specialists must cover exactly ops 0..{NUM_ACTIVE_OPS - 1}")
    for sp in specialists.values():
        sp.eval()

    def predict_op(op: int, enc: Tensor) -> Tensor:
        return specialists[op](enc)

    return evaluate_with(predict_op, specialist_step(specialists), seed)


def select_ewc_lambda(val_by_lambda: Mapping[float, float]) -> float:
    """Best mean validation R^2; ties go to the smaller lambda."""
    if not val_by_lambda:
        raise ValueError("select_ewc_lambda needs at least one lambda")
    return float(min(val_by_lambda, key=lambda lam: (-float(val_by_lambda[lam]), float(lam))))


def a3_verdict(paired: Mapping[str, Any]) -> str:
    """A2 verdict rules applied to ``spec - replay5`` with the A3 labels."""
    return A3_LABELS[a2_verdict(paired)]
