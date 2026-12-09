"""Amendment A2 dense fine-tune control.

``DenseControl`` takes the pinned Phase 1 parent and trains all 240 private
units 160:400 jointly, which are exactly the units the six E2 specialists own
between them. Units 160:400 are initialized as the six specialists were (each
specialist's own initialization, applied to its own disjoint slice). Every
other coordinate is frozen bitwise, and every input is routed through the
full active set 0:400 with no op-specific routing.

The training loop mirrors ``bhna.specialist_training.train_one`` (gradient
hooks from ``allowed_masks``, frozen-state checks after the first update and at
each checkpoint, deep-copied checkpoint state) but trains on the union of the
six E2 atomic training streams and reports per-op validation and evaluation
R^2. Selection and the A2 verdict use validation data only.
"""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bhna.data import NUM_ACTIVE_OPS, compute_r2
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialist_training import _resolve_config, make_atomic_stream
from bhna.specialists import D_MODEL, D_SUBSTRATE, GENERAL_END, PRIVATE_WIDTH, Specialist
from bhna.substrate import BHNASubstrate

DENSE_START: int = GENERAL_END
DENSE_END: int = GENERAL_END + NUM_ACTIVE_OPS * PRIVATE_WIDTH  # 400
ACTIVE_END: int = DENSE_END  # active set for every input is 0:400
E2_SELECTION_THRESHOLD: float = 0.98
A5_OP_WEIGHTS: tuple[float, ...] = (0.5, 0.5, 0.5, 0.5, 2.0, 2.0)

_SEED_MULT = 1_000_003
_SHUFFLE_OFFSET = 84_000
_BATCH_SIZE = 256
_LR = 0.003
_WEIGHT_DECAY = 0.0
_REQUIRED_METRIC_KEYS = frozenset(
    {
        "val_atomic_r2",
        "eval_atomic_r2",
        "mean_val_atomic_r2",
        "train_loss",
        "lr",
        "updates",
        "freeze_check",
    }
)

NO_ELIGIBLE_FLAG = "no_epoch_all_six_ge_0.98"
VERDICT_THRESHOLD: float = 0.1
VERDICT_ALPHA: float = 0.05
VERDICT_LABELS: tuple[str, ...] = (
    "Specialization beyond capacity",
    "Capacity explains the A1 gain",
    "Dense better",
    "Inconclusive",
)


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return seed


def steps_per_epoch(n_examples: int) -> int:
    """Optimizer steps in one epoch over ``n_examples`` rows at batch size 256."""
    return math.ceil(int(n_examples) / _BATCH_SIZE)


class DenseControl(nn.Module):
    """Dense fine-tune control over units 160:400 of a frozen Phase 1 parent."""

    def __init__(self, substrate: BHNASubstrate, masks: Mapping[str, Tensor], seed: int) -> None:
        super().__init__()
        if not isinstance(substrate, BHNASubstrate):
            raise ValueError(f"substrate must be a BHNASubstrate, got {type(substrate).__name__}")
        _check_seed(seed)
        # Each Specialist edits only its own private slice and reads only parent
        # rows 0:160, so building the six on one substrate in op order yields the
        # same 160:400 values as six independent substrates. The wrappers are
        # discarded; only the substrate is kept.
        for op in range(NUM_ACTIVE_OPS):
            Specialist(substrate, masks, op, seed)
        self.substrate = substrate
        self.seed = int(seed)
        active = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        active[:ACTIVE_END] = 1.0
        self.register_buffer("active_mask", active)
        self._freeze()

    def _freeze(self) -> None:
        sub = self.substrate
        sub.input_stem.requires_grad_(False)
        sub.readout.requires_grad_(False)
        sub.V_FFN.requires_grad_(False)
        sub.H_FFN.requires_grad_(False)
        sub.alpha_V.requires_grad_(False)
        sub.alpha_H.requires_grad_(False)
        for layer in sub.layers:
            layer.norm.requires_grad_(False)
            layer.W1.requires_grad_(True)
            layer.b1.requires_grad_(True)
            layer.W2.requires_grad_(True)
        trainable = torch.zeros(D_SUBSTRATE, dtype=torch.float32)
        trainable[DENSE_START:DENSE_END] = 1.0
        sub.set_trainable_mask(trainable)

    def allowed_masks(self) -> dict[str, Tensor]:
        """Boolean masks over each trainable layer parameter marking units 160:400."""
        row_sel = torch.zeros(D_SUBSTRATE, dtype=torch.bool)
        row_sel[DENSE_START:DENSE_END] = True
        out: dict[str, Tensor] = {}
        for idx in range(len(self.substrate.layers)):
            prefix = f"substrate.layers.{idx}"
            out[f"{prefix}.W1"] = row_sel[:, None].expand(D_SUBSTRATE, D_MODEL).clone()
            out[f"{prefix}.b1"] = row_sel.clone()
            out[f"{prefix}.W2"] = row_sel[None, :].expand(D_MODEL, D_SUBSTRATE).clone()
        return out

    def _check_no_reserves(self) -> None:
        if float(self.substrate.alpha_V.item()) != 0.0 or float(self.substrate.alpha_H.item()) != 0.0:
            raise ValueError("DenseControl requires alpha_V == alpha_H == 0")

    def latent(self, encoded: Tensor) -> Tensor:
        """Input stem, then each layer under ``active_mask`` (units 0:400), no reserves."""
        self._check_no_reserves()
        z = self.substrate.input_stem(encoded)
        for layer in self.substrate.layers:
            z = layer(z, self.active_mask)
        return z

    def forward(self, encoded: Tensor) -> Tensor:
        return self.substrate.readout(self.latent(encoded))

    def active_counts(self) -> tuple[int, int, int]:
        """Return (active_params, total_params, active_flops) for the current ``active_mask``."""
        active_params, total_params = self.substrate.count_params(self.active_mask)
        active_flops = self.substrate.count_active_flops(self.active_mask)
        return int(active_params), int(total_params), int(active_flops)


def train_dense(
    model: nn.Module,
    seed: int,
    device: str | torch.device,
    on_checkpoint: Callable[[int, dict[str, Any], dict[str, Any]], None],
    resume: Mapping[str, Any] | None = None,
    *,
    op_weights: Sequence[float] | None = None,
    log: Callable[[str], Any] = print,
    _test_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Train the dense control on the union of the six E2 atomic training streams.

    ``on_checkpoint(epoch, metrics, state)`` runs at each checkpoint epoch; ``state``
    holds deep copies. ``resume`` is a state dict from an earlier call (its epoch is
    the last completed epoch). Returns one dict per checkpoint (metrics plus epoch).
    """
    _check_seed(seed)
    cfg = _resolve_config(_test_config)
    epochs: int = cfg["epochs"]
    checkpoint_set: frozenset[int] = cfg["checkpoints"]
    dev = torch.device(device)
    model.to(dev)

    op_weights_list: list[float] | None = None
    op_weights_tensor: Tensor | None = None
    n_train: int = cfg["n_train"]
    if op_weights is not None:
        op_weights_list = [float(w) for w in op_weights]
        if len(op_weights_list) != NUM_ACTIVE_OPS:
            raise ValueError(f"op_weights must have length {NUM_ACTIVE_OPS}, got {len(op_weights_list)}")

    train_parts = [make_atomic_stream(op, seed, "train", n_train) for op in range(NUM_ACTIVE_OPS)]
    train_x = torch.cat([x for x, _ in train_parts]).to(dev)
    train_y = torch.cat([y for _, y in train_parts]).to(dev)
    if op_weights_list is not None:
        op_weights_tensor = torch.tensor(op_weights_list, device=dev, dtype=train_y.dtype)
    n_total = int(train_x.shape[0])
    per_epoch_steps = steps_per_epoch(n_total)

    val_parts = [make_atomic_stream(op, seed, "val", cfg["n_eval"]) for op in range(NUM_ACTIVE_OPS)]
    eval_parts = [make_atomic_stream(op, seed, "eval", cfg["n_eval"]) for op in range(NUM_ACTIVE_OPS)]
    val_x = [x.to(dev) for x, _ in val_parts]
    eval_x = [x.to(dev) for x, _ in eval_parts]

    masks = dict(model.allowed_masks())
    param_names = {name for name, _ in model.named_parameters()}
    unknown_masks = sorted(set(masks) - param_names)
    if unknown_masks:
        raise ValueError(f"allowed_masks has keys that are not parameters: {unknown_masks}")

    handles: list[Any] = []
    try:
        for name, param in model.named_parameters():
            if name in masks and param.requires_grad:
                mask = masks[name].to(device=param.device, dtype=param.dtype)
                handles.append(param.register_hook(lambda grad, m=mask: grad * m))

        # Snapshot precedes loading `resume`, as in train_one.
        parent = capture_parent_state(model)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=_LR,
            weight_decay=_WEIGHT_DECAY,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)

        start = 0
        if resume is not None:
            model.load_state_dict(resume["model_state_dict"])
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            scheduler.load_state_dict(resume["scheduler_state_dict"])
            start = int(resume["epoch"])
        if not 0 <= start <= epochs:
            raise ValueError(f"resume epoch {start} outside 0..{epochs}")

        results: list[dict[str, Any]] = []
        first_update_pending = True
        for epoch in range(start + 1, epochs + 1):
            t0 = time.perf_counter()
            order = torch.randperm(
                n_total,
                generator=torch.Generator().manual_seed(seed * _SEED_MULT + _SHUFFLE_OFFSET + epoch),
            )
            model.train()
            lr = float(optimizer.param_groups[0]["lr"])
            batch_losses: list[float] = []
            for ids in order.split(_BATCH_SIZE):
                ids = ids.to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(train_x[ids])
                if op_weights_tensor is None:
                    loss = F.mse_loss(pred, train_y[ids])
                else:
                    weights = op_weights_tensor[ids // n_train]
                    loss = ((pred - train_y[ids]).pow(2).mean(dim=-1) * weights).mean()
                loss.backward()
                optimizer.step()
                if first_update_pending:
                    assert_parent_state(model, parent, masks=masks, stage="first update")
                    first_update_pending = False
                batch_losses.append(float(loss.detach().item()))
            scheduler.step()
            train_loss = sum(batch_losses) / len(batch_losses)
            updates = epoch * per_epoch_steps
            log(
                f"epoch={epoch} updates={updates} train_loss={train_loss:.6f} lr={lr:.6g} "
                f"elapsed={time.perf_counter() - t0:.2f}s"
            )

            if epoch in checkpoint_set:
                model.eval()
                with torch.no_grad():
                    val_pred = [model(x).detach().cpu() for x in val_x]
                    eval_pred = [model(x).detach().cpu() for x in eval_x]
                assert_parent_state(model, parent, masks=masks, stage=f"checkpoint epoch {epoch}")
                # Metrics run on CPU: compute_r2 uses float64, which MPS lacks.
                val_r2 = [compute_r2(val_parts[op][1], val_pred[op]) for op in range(NUM_ACTIVE_OPS)]
                eval_r2 = [compute_r2(eval_parts[op][1], eval_pred[op]) for op in range(NUM_ACTIVE_OPS)]
                metrics: dict[str, Any] = {
                    "val_atomic_r2": [float(v) for v in val_r2],
                    "eval_atomic_r2": [float(v) for v in eval_r2],
                    "mean_val_atomic_r2": float(sum(val_r2) / NUM_ACTIVE_OPS),
                    "train_loss": train_loss,
                    "lr": lr,
                    "updates": int(updates),
                    "freeze_check": {"first_update": True, "checkpoint": True},
                }
                if op_weights_list is not None:
                    metrics["op_weights"] = list(op_weights_list)
                assert _REQUIRED_METRIC_KEYS.issubset(metrics)
                state = copy.deepcopy(
                    {
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "epoch": epoch,
                    }
                )
                on_checkpoint(epoch, copy.deepcopy(metrics), state)
                results.append({**copy.deepcopy(metrics), "epoch": epoch})
        return results
    finally:
        for handle in handles:
            handle.remove()


def mean_val_fvu(record: Mapping[str, Any]) -> float:
    """Return the arithmetic mean of validation FVU (1 - R^2) across the six active ops."""
    vals = [float(v) for v in record["val_atomic_r2"]]
    if len(vals) != NUM_ACTIVE_OPS:
        raise ValueError(f"val_atomic_r2 must have {NUM_ACTIVE_OPS} entries, got {len(vals)}")
    return sum(1.0 - v for v in vals) / NUM_ACTIVE_OPS


def select_epoch(records: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply the E2 selection rule to validation metrics only.

    Among epochs where all six validation R^2 values are >= 0.98, pick the largest
    mean validation R^2; ties go to the earlier epoch. If no epoch qualifies, pick the
    largest mean validation R^2 (ties earlier) and set ``flag``.
    """
    if not records:
        raise ValueError("select_epoch requires at least one record")
    rows: list[tuple[int, float, bool]] = []
    for rec in records:
        vals = [float(v) for v in rec["val_atomic_r2"]]
        if len(vals) != NUM_ACTIVE_OPS:
            raise ValueError(f"val_atomic_r2 must have {NUM_ACTIVE_OPS} entries, got {len(vals)}")
        rows.append((int(rec["epoch"]), sum(vals) / NUM_ACTIVE_OPS, all(v >= E2_SELECTION_THRESHOLD for v in vals)))
    eligible = [r for r in rows if r[2]]
    pool = eligible if eligible else rows
    epoch, mean, ok = min(pool, key=lambda r: (-r[1], r[0]))
    return {
        "epoch": epoch,
        "mean_val_atomic_r2": mean,
        "all_six_val_ge_0.98": ok,
        "flag": None if eligible else NO_ELIGIBLE_FLAG,
        "eligible_epochs": sorted(r[0] for r in eligible),
    }


def a2_verdict(stats: Mapping[str, Any]) -> str:
    """Classify the A2 contrast ``specialist_chain - dense_chain`` (log10 FVU, paired across seeds).

    ``stats`` is a ``paired_stats`` mapping with ``mean``, ``ci90`` (90% two-sided
    paired t interval) and ``p_one_sided`` (alternative: mean < 0). Rules, checked in
    this order (they are mutually exclusive for valid inputs):

    * "Specialization beyond capacity": mean <= -0.1 and p(mean < 0) < 0.05.
    * "Capacity explains the A1 gain": ci90 lies within [-0.1, +0.1].
    * "Dense better": mean >= +0.1 and p(mean > 0) < 0.05.
    * otherwise "Inconclusive".
    """
    mean = stats.get("mean")
    ci = stats.get("ci90")
    p_lower = stats.get("p_one_sided")
    if mean is None or ci is None or p_lower is None:
        raise ValueError("a2_verdict needs mean, ci90 and p_one_sided (n >= 2, scipy available)")
    p_upper = 1.0 - float(p_lower)
    if mean <= -VERDICT_THRESHOLD and float(p_lower) < VERDICT_ALPHA:
        return VERDICT_LABELS[0]
    if ci[0] >= -VERDICT_THRESHOLD and ci[1] <= VERDICT_THRESHOLD:
        return VERDICT_LABELS[1]
    if mean >= VERDICT_THRESHOLD and p_upper < VERDICT_ALPHA:
        return VERDICT_LABELS[2]
    return VERDICT_LABELS[3]
