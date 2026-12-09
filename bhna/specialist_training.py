"""Deterministic atomic training loop for E2 specialists.

Implements the ``bhna/specialist_training.py`` section of
``campaign/specs/E2-CONTRACT.md``. The model is any module satisfying the
specialist interface (named parameters, ``allowed_masks()``, ``forward(enc)``
and ``forward_with_anchor(enc)``); this module does not import ``specialists``.
"""
from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from .data import _sample_params, apply_op, compute_r2, encode_sample
from .freeze import assert_parent_state, capture_parent_state

CHECKPOINT_EPOCHS: tuple[int, ...] = (5, 10, 15, 25, 40)

NONE_OP = 6
_MIN_PARAM_NORM = 0.25
_SEED_MULT = 1_000_003
_OP_MULT = 101
_SPLIT_OFFSETS: dict[str, int] = {"train": 80_000, "val": 81_000, "eval": 82_000}
_SHUFFLE_OFFSET = 83_000
_BATCH_SIZE = 256
_LR = 0.003
_WEIGHT_DECAY = 0.0

_DEFAULT_EPOCHS = 40
_DEFAULT_N_TRAIN = 60_000
_DEFAULT_N_EVAL = 4_000
_TEST_CONFIG_KEYS = frozenset({"epochs", "n_train", "n_eval", "checkpoints"})

_REQUIRED_METRIC_KEYS = frozenset(
    {
        "val_atomic_r2",
        "eval_atomic_r2",
        "val_atomic_mse",
        "anchored_norm",
        "train_loss",
        "lr",
        "freeze_check",
    }
)


def _check_op(op: int) -> int:
    if isinstance(op, bool) or not isinstance(op, int) or not 0 <= op <= 5:
        raise ValueError(f"op must be an int in 0..5, got {op!r}")
    return op


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return seed


def make_atomic_stream(op: int, seed: int, split: str, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CPU ``(encoded[n, 26], target[n, 4])`` for one op, seed and split.

    ``x`` is drawn first, then the parameters, from one CPU generator seeded by
    ``seed * 1_000_003 + {train,val,eval offset} + 101 * op``.
    """
    _check_op(op)
    _check_seed(seed)
    if split not in _SPLIT_OFFSETS:
        raise ValueError(f"split must be one of {sorted(_SPLIT_OFFSETS)}, got {split!r}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")

    gen = torch.Generator(device="cpu").manual_seed(
        seed * _SEED_MULT + _SPLIT_OFFSETS[split] + _OP_MULT * op
    )
    x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    p = _sample_params(n, 4, _MIN_PARAM_NORM, gen)
    zeros = torch.zeros((n, 4), dtype=torch.float32)
    encoded = encode_sample(x, op, p, NONE_OP, zeros)
    target = apply_op(op, x, p)
    return encoded, target


def _resolve_config(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "epochs": _DEFAULT_EPOCHS,
        "n_train": _DEFAULT_N_TRAIN,
        "n_eval": _DEFAULT_N_EVAL,
        "checkpoints": CHECKPOINT_EPOCHS,
    }
    if overrides:
        unknown = set(overrides) - _TEST_CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown _test_config keys: {sorted(unknown)}")
        cfg.update(overrides)
    epochs = int(cfg["epochs"])
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    for key in ("n_train", "n_eval"):
        if int(cfg[key]) < 1:
            raise ValueError(f"{key} must be >= 1, got {cfg[key]}")
    checkpoints = frozenset(int(c) for c in cfg["checkpoints"])
    if any(not 1 <= c <= epochs for c in checkpoints):
        raise ValueError(f"checkpoints must lie in 1..{epochs}, got {sorted(checkpoints)}")
    cfg["epochs"] = epochs
    cfg["n_train"] = int(cfg["n_train"])
    cfg["n_eval"] = int(cfg["n_eval"])
    cfg["checkpoints"] = checkpoints
    return cfg


def train_one(
    model: torch.nn.Module,
    op: int,
    seed: int,
    device: str | torch.device,
    on_checkpoint: Callable[[int, dict[str, Any], dict[str, Any]], None],
    resume: Mapping[str, Any] | None = None,
    *,
    log: Callable[[str], Any] = print,
    _test_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Train one specialist on the atomic stream and return per-checkpoint metrics.

    ``on_checkpoint(epoch, metrics, state)`` is called at each checkpoint epoch.
    ``state`` holds deep copies, so later training does not mutate it. Returns
    one dict per checkpoint (metrics plus ``"epoch"``). ``resume`` is a state
    dict from an earlier call; training continues at ``resume["epoch"] + 1``.
    """
    _check_op(op)
    _check_seed(seed)
    cfg = _resolve_config(_test_config)
    epochs: int = cfg["epochs"]
    checkpoint_set: frozenset[int] = cfg["checkpoints"]
    dev = torch.device(device)
    model.to(dev)

    train_x_cpu, train_y_cpu = make_atomic_stream(op, seed, "train", cfg["n_train"])
    val_x_cpu, val_y = make_atomic_stream(op, seed, "val", cfg["n_eval"])
    eval_x_cpu, eval_y = make_atomic_stream(op, seed, "eval", cfg["n_eval"])
    train_x, train_y = train_x_cpu.to(dev), train_y_cpu.to(dev)
    val_x, eval_x = val_x_cpu.to(dev), eval_x_cpu.to(dev)
    n_train = train_x.shape[0]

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

        # Parent snapshot must precede loading `resume`: a fresh model's frozen
        # coordinates are the parent values, and the resumed state must match them.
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
                n_train,
                generator=torch.Generator().manual_seed(
                    seed * _SEED_MULT + _SHUFFLE_OFFSET + _OP_MULT * op + epoch
                ),
            )
            model.train()
            lr = float(optimizer.param_groups[0]["lr"])
            batch_losses: list[float] = []
            for ids in order.split(_BATCH_SIZE):
                ids = ids.to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(train_x[ids])
                loss = F.mse_loss(pred, train_y[ids])
                loss.backward()
                optimizer.step()
                if first_update_pending:
                    assert_parent_state(model, parent, masks=masks, stage="first update")
                    first_update_pending = False
                batch_losses.append(float(loss.detach().item()))
            scheduler.step()
            train_loss = sum(batch_losses) / len(batch_losses)
            log(
                f"epoch={epoch} train_loss={train_loss:.6f} lr={lr:.6g} "
                f"elapsed={time.perf_counter() - t0:.2f}s"
            )

            if epoch in checkpoint_set:
                model.eval()
                with torch.no_grad():
                    val_pred, val_anchor = model.forward_with_anchor(val_x)
                    eval_pred, _ = model.forward_with_anchor(eval_x)
                # Metrics run on CPU: compute_r2 uses float64, which MPS lacks.
                val_pred = val_pred.detach().cpu()
                val_anchor = val_anchor.detach().cpu()
                eval_pred = eval_pred.detach().cpu()
                assert_parent_state(model, parent, masks=masks, stage=f"checkpoint epoch {epoch}")
                metrics: dict[str, Any] = {
                    "val_atomic_r2": compute_r2(val_y, val_pred),
                    "eval_atomic_r2": compute_r2(eval_y, eval_pred),
                    "val_atomic_mse": float(F.mse_loss(val_pred, val_y).item()),
                    "anchored_norm": float(val_anchor.norm(dim=-1).mean().item()),
                    "train_loss": train_loss,
                    "lr": lr,
                    "freeze_check": {"first_update": True, "checkpoint": True},
                }
                assert set(metrics) == _REQUIRED_METRIC_KEYS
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
