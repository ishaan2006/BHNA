"""Amendment A6 learned-routing baselines in the BHNA substrate.

Implements:
- ``SubstrateMoE``: Switch-style top-1 / top-2 Mixture-of-Experts over the six
  40-unit private slices (160:400) of a frozen Phase 1 parent substrate.
- ``FusionE2``: AdapterFusion-style learned softmax weighting over the six
  frozen E2-selected specialists.
- ``train_routed``: Shared training loop mirroring ``bhna.dense_control.train_dense``
  with per-arm shuffle seed, optional load-balancing auxiliary loss, and
  routing-purity logging.
"""
from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bhna.data import NUM_ACTIVE_OPS, compute_r2
from bhna.dense_control import (
    DENSE_END,
    DENSE_START,
    _BATCH_SIZE,
    _LR,
    _REQUIRED_METRIC_KEYS,
    _SEED_MULT,
    _WEIGHT_DECAY,
    _check_seed,
    steps_per_epoch,
)
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialist_training import _resolve_config, make_atomic_stream
from bhna.specialists import D_MODEL, D_SUBSTRATE, GENERAL_END, PRIVATE_WIDTH, Specialist
from bhna.substrate import BHNASubstrate

_ENCODED_DIM = 26
_ROUTER_SEED_OFFSET = 89_000
_SHUFFLE_OFFSET = 88_000
_SHUFFLE_ARM_STRIDE = 100
_ROUTER_INIT_STD = 0.02


class SubstrateMoE(nn.Module):
    """Top-k Mixture-of-Experts over units 160:400 of a frozen Phase 1 parent."""

    def __init__(
        self,
        substrate: BHNASubstrate,
        masks: Mapping[str, Tensor],
        seed: int,
        top_k: int,
    ) -> None:
        super().__init__()
        if not isinstance(substrate, BHNASubstrate):
            raise ValueError(f"substrate must be a BHNASubstrate, got {type(substrate).__name__}")
        _check_seed(seed)
        if isinstance(top_k, bool) or top_k not in (1, 2):
            raise ValueError(f"top_k must be 1 or 2, got {top_k!r}")

        for op in range(NUM_ACTIVE_OPS):
            Specialist(substrate, masks, op, seed)
        self.substrate = substrate
        self.seed = int(seed)
        self.top_k = int(top_k)

        self.router = nn.Linear(_ENCODED_DIM, NUM_ACTIVE_OPS)
        gen = torch.Generator().manual_seed(self.seed * _SEED_MULT + _ROUTER_SEED_OFFSET)
        with torch.no_grad():
            self.router.weight.normal_(mean=0.0, std=_ROUTER_INIT_STD, generator=gen)
            self.router.bias.zero_()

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
        self.router.requires_grad_(True)

    def allowed_masks(self) -> dict[str, Tensor]:
        """Boolean masks over trainable substrate layer params (160:400) and router."""
        row_sel = torch.zeros(D_SUBSTRATE, dtype=torch.bool)
        row_sel[DENSE_START:DENSE_END] = True
        out: dict[str, Tensor] = {}
        for idx in range(len(self.substrate.layers)):
            prefix = f"substrate.layers.{idx}"
            out[f"{prefix}.W1"] = row_sel[:, None].expand(D_SUBSTRATE, D_MODEL).clone()
            out[f"{prefix}.b1"] = row_sel.clone()
            out[f"{prefix}.W2"] = row_sel[None, :].expand(D_MODEL, D_SUBSTRATE).clone()
        out["router.weight"] = torch.ones_like(self.router.weight, dtype=torch.bool)
        out["router.bias"] = torch.ones_like(self.router.bias, dtype=torch.bool)
        return out

    def _check_no_reserves(self) -> None:
        if float(self.substrate.alpha_V.item()) != 0.0 or float(self.substrate.alpha_H.item()) != 0.0:
            raise ValueError("SubstrateMoE requires alpha_V == alpha_H == 0")

    def route(self, enc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(probs [B, 6], idx [B, k], gates [B, k])``."""
        probs = F.softmax(self.router(enc), dim=-1)
        topk_probs, idx = torch.topk(probs, self.top_k, dim=-1)
        if self.top_k == 1:
            gates = topk_probs
        else:
            gates = topk_probs / topk_probs.sum(dim=-1, keepdim=True)
        return probs, idx, gates

    def row_mask(self, enc: Tensor) -> Tensor:
        """Per-row float mask ``[B, 512]``: 1 on 0:160, gate on chosen slices, 0 elsewhere."""
        _, idx, gates = self.route(enc)
        batch_size = enc.shape[0]
        expert_gates = torch.zeros(batch_size, NUM_ACTIVE_OPS, device=enc.device, dtype=gates.dtype)
        expert_gates.scatter_(1, idx, gates)
        private_mask = expert_gates.repeat_interleave(PRIVATE_WIDTH, dim=1)
        general_mask = torch.ones(batch_size, GENERAL_END, device=enc.device, dtype=gates.dtype)
        reserve_mask = torch.zeros(batch_size, D_SUBSTRATE - DENSE_END, device=enc.device, dtype=gates.dtype)
        return torch.cat([general_mask, private_mask, reserve_mask], dim=1)

    def forward(self, enc: Tensor) -> Tensor:
        self._check_no_reserves()
        mask = self.row_mask(enc)
        z = self.substrate.input_stem(enc)
        for layer in self.substrate.layers:
            z = layer(z, mask)
        return self.substrate.readout(z)

    def aux_loss(self, enc: Tensor) -> Tensor:
        """Switch-style load-balancing loss ``6 * sum_i f_i * P_i``."""
        probs = F.softmax(self.router(enc), dim=-1)
        with torch.no_grad():
            top1 = probs.argmax(dim=-1)
            f_i = torch.bincount(top1, minlength=NUM_ACTIVE_OPS).to(dtype=probs.dtype) / float(enc.shape[0])
        p_i = probs.mean(dim=0)
        return float(NUM_ACTIVE_OPS) * (f_i * p_i).sum()

    @torch.no_grad()
    def routing_purity(self, enc_by_op: Mapping[int, Tensor]) -> float:
        """Mean across ops of the fraction of eval inputs sent (top-1) to that op's majority expert."""
        purities: list[float] = []
        for op in range(NUM_ACTIVE_OPS):
            enc = enc_by_op[op]
            top1 = self.router(enc).argmax(dim=-1)
            counts = torch.bincount(top1, minlength=NUM_ACTIVE_OPS)
            purities.append(float(counts.max().item()) / float(enc.shape[0]))
        return float(sum(purities) / len(purities))

    def active_units(self) -> int:
        """Active units per input: 160 general + 40 * top_k."""
        return GENERAL_END + PRIVATE_WIDTH * self.top_k


class FusionE2(nn.Module):
    """AdapterFusion-style learned softmax weighting over six frozen E2 specialists."""

    def __init__(self, specialists: Mapping[int, nn.Module]) -> None:
        super().__init__()
        if set(specialists.keys()) != set(range(NUM_ACTIVE_OPS)):
            raise ValueError(f"specialists must have keys 0..{NUM_ACTIVE_OPS - 1}, got {sorted(specialists.keys())}")
        self.specialists = nn.ModuleDict({str(k): specialists[k] for k in range(NUM_ACTIVE_OPS)})
        for spec in self.specialists.values():
            spec.requires_grad_(False)
        self.fusion = nn.Linear(_ENCODED_DIM, NUM_ACTIVE_OPS)
        with torch.no_grad():
            self.fusion.weight.zero_()
            self.fusion.bias.zero_()

    def allowed_masks(self) -> dict[str, Tensor]:
        """Boolean masks over the trainable fusion layer only."""
        return {
            "fusion.weight": torch.ones_like(self.fusion.weight, dtype=torch.bool),
            "fusion.bias": torch.ones_like(self.fusion.bias, dtype=torch.bool),
        }

    def forward(self, enc: Tensor) -> Tensor:
        weights = F.softmax(self.fusion(enc), dim=-1)
        outputs = torch.stack([self.specialists[str(k)](enc) for k in range(NUM_ACTIVE_OPS)], dim=1)
        return (weights.unsqueeze(-1) * outputs).sum(dim=1)


def train_routed(
    model: nn.Module,
    seed: int,
    device: str | torch.device,
    on_checkpoint: Callable[[int, dict[str, Any], dict[str, Any]], None],
    resume: Mapping[str, Any] | None = None,
    *,
    arm_index: int,
    aux_coef: float = 0.0,
    log: Callable[[str], Any] = print,
    _test_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Train a learned-routing baseline on the union of the six E2 atomic training streams."""
    _check_seed(seed)
    cfg = _resolve_config(_test_config)
    epochs: int = cfg["epochs"]
    checkpoint_set: frozenset[int] = cfg["checkpoints"]
    dev = torch.device(device)
    model.to(dev)

    n_train: int = cfg["n_train"]
    train_parts = [make_atomic_stream(op, seed, "train", n_train) for op in range(NUM_ACTIVE_OPS)]
    train_x = torch.cat([x for x, _ in train_parts]).to(dev)
    train_y = torch.cat([y for _, y in train_parts]).to(dev)
    n_total = int(train_x.shape[0])
    per_epoch_steps = steps_per_epoch(n_total)

    val_parts = [make_atomic_stream(op, seed, "val", cfg["n_eval"]) for op in range(NUM_ACTIVE_OPS)]
    eval_parts = [make_atomic_stream(op, seed, "eval", cfg["n_eval"]) for op in range(NUM_ACTIVE_OPS)]
    val_x = [x.to(dev) for x, _ in val_parts]
    eval_x = [x.to(dev) for x, _ in eval_parts]
    val_x_by_op = {op: val_x[op] for op in range(NUM_ACTIVE_OPS)}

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
        use_aux = float(aux_coef) > 0.0 and hasattr(model, "aux_loss")
        for epoch in range(start + 1, epochs + 1):
            t0 = time.perf_counter()
            order = torch.randperm(
                n_total,
                generator=torch.Generator().manual_seed(
                    seed * _SEED_MULT + _SHUFFLE_OFFSET + _SHUFFLE_ARM_STRIDE * int(arm_index) + epoch
                ),
            )
            model.train()
            lr = float(optimizer.param_groups[0]["lr"])
            batch_losses: list[float] = []
            for ids in order.split(_BATCH_SIZE):
                ids = ids.to(dev)
                batch_x = train_x[ids]
                optimizer.zero_grad(set_to_none=True)
                pred = model(batch_x)
                loss = F.mse_loss(pred, train_y[ids])
                if use_aux:
                    loss = loss + float(aux_coef) * model.aux_loss(batch_x)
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
                if hasattr(model, "routing_purity"):
                    metrics["routing_purity"] = float(model.routing_purity(val_x_by_op))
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
