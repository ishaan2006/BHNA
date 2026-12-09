"""Amendment A8 in-context operation inference.

The op label is removed. A DeepSets inferrer reads k demonstrations
``(x_i, p_i, y_i)`` of the same (unknown) op and emits a soft op code
``q`` (softmax over the six atomic ops). A frozen back end then consumes
``(x, p, q)``:

* ``SpecIC``: sum_k q_k * specialist_k(encode_sample(x, k, p, NONE, 0)).
* ``InputIC``: model(encode_soft(x, q, p)) for dense and MoE parents.

Only the inferrer is trained, from the task loss alone. Every seed offset
follows Amendment A8 in ``campaign/PREREG.md``.

Amendment A9 (``finetune=True``) additionally unfreezes the back end's allowed
coordinates (``backend.allowed_masks()``: a specialist's private slice, units
160:400 for dense and MoE, plus the router for MoE) and trains them jointly with
the inferrer under two AdamW parameter groups. Every other back-end coordinate
stays bitwise frozen, audited after the first update and at the end of training.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from bhna.chain_eval import DEPTHS, make_chain_sets, score, slope
from bhna.data import (
    NONE_OP,
    NUM_ACTIVE_OPS,
    _sample_params,
    apply_op_batch,
    compute_r2,
    encode_sample,
)
from bhna.dense_control import steps_per_epoch
from bhna.freeze import assert_parent_state, capture_parent_state
from bhna.specialist_training import make_atomic_stream

_SEED_MULT = 1_000_003
_OP_MULT = 101
DEMO_TRAIN_OFFSET = 91_000  # + 101 * op
DEMO_CHAIN_OFFSET = 200_000  # + 1000 * depth + step (A8 clarification: avoids collisions)
DEMO_INIT_OFFSET = 93_000
SHUFFLE_OFFSET = 94_000  # + epoch
DEMO_EVAL_OFFSET = 95_000  # + 101 * op

PARAM_MIN_NORM = 0.25
DEMO_DIM = 12  # x(4) + p(4) + y(4)
ENC_DIM = 26
K_DEFAULT = 4
N_EVAL_DEFAULT = 4000
EPOCHS_DEFAULT = 10
N_TRAIN_DEFAULT = 60_000
BATCH_SIZE = 256
LR = 0.003
BACKEND_LR = 0.001  # A9 back-end parameter group only
WEIGHT_DECAY = 0.0
_TRAIN_CONFIG_KEYS = frozenset({"epochs", "n_train", "k"})


def _check_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    return seed


def _check_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    return k


def _check_ops(op_per_row: Tensor) -> Tensor:
    if not isinstance(op_per_row, Tensor):
        raise ValueError(f"op_per_row must be a tensor, got {type(op_per_row).__name__}")
    if op_per_row.ndim != 1:
        raise ValueError(f"op_per_row must be 1-D, got shape {tuple(op_per_row.shape)}")
    if op_per_row.dtype == torch.bool or op_per_row.is_floating_point():
        raise ValueError(f"op_per_row must be integer, got {op_per_row.dtype}")
    if op_per_row.numel() and bool(((op_per_row < 0) | (op_per_row > NONE_OP)).any()):
        raise ValueError(f"op_per_row values must lie in 0..{NONE_OP}")
    return op_per_row.to(dtype=torch.long)


# ---------------------------------------------------------------------------
# Demonstrations and encodings
# ---------------------------------------------------------------------------

def make_demos(op_per_row: Tensor, k: int, gen: torch.Generator) -> Tensor:
    """Return demonstrations ``[B, k, 12]`` laid out as ``[x_i, p_i, y_i]``.

    Row ``b`` receives ``k`` demonstrations of op ``op_per_row[b]``. All ``x``
    draws (``randn(4)``) come first for the whole ``B * k`` block, then all ``p``
    draws, both in row-major (row, demo) order from ``gen``. The targets are
    ``y = apply_op(op, x, p)``, computed per op group.
    """
    ops = _check_ops(op_per_row)
    k = _check_k(k)
    batch = int(ops.shape[0])
    n = batch * k
    x = torch.randn((n, 4), generator=gen, dtype=torch.float32)
    p = _sample_params(n, 4, PARAM_MIN_NORM, gen)
    ops_flat = ops.repeat_interleave(k)
    y = apply_op_batch(ops_flat, x, p)
    return torch.cat([x, p, y], dim=-1).reshape(batch, k, DEMO_DIM)


def encode_soft(x: Tensor, q: Tensor, p: Tensor) -> Tensor:
    """Return the 26-dim encoding with the op1 block replaced by soft code ``q``.

    Layout: x(4) | [q(6), 0](7) | p(4) | onehot(NONE)(7) | 0(4). With one-hot
    ``q`` this equals ``encode_sample(x, op, p, NONE_OP, zeros)``.
    """
    if x.ndim != 2 or x.shape[-1] != 4:
        raise ValueError(f"x must have shape (B, 4), got {tuple(x.shape)}")
    batch = x.shape[0]
    if q.shape != (batch, NUM_ACTIVE_OPS):
        raise ValueError(f"q must have shape ({batch}, {NUM_ACTIVE_OPS}), got {tuple(q.shape)}")
    if p.shape != (batch, 4):
        raise ValueError(f"p must have shape ({batch}, 4), got {tuple(p.shape)}")
    dtype, device = x.dtype, x.device
    op1_pad = torch.zeros((batch, 1), dtype=dtype, device=device)
    op2 = torch.zeros((batch, NONE_OP + 1), dtype=dtype, device=device)
    op2[:, NONE_OP] = 1.0
    tail = torch.zeros((batch, 4), dtype=dtype, device=device)
    return torch.cat([x, q.to(dtype=dtype), op1_pad, p.to(dtype=dtype), op2, tail], dim=-1)


# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------

class DemoInferrer(nn.Module):
    """DeepSets op inferrer: per-demo phi, mean pool, rho, softmax over 6 ops."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        _check_seed(seed)
        self.seed = int(seed)
        # Deterministic initialization from a dedicated seed; the global RNG is
        # restored afterwards.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed * _SEED_MULT + DEMO_INIT_OFFSET)
            self.phi = nn.Sequential(
                nn.Linear(DEMO_DIM, 64),
                nn.GELU(),
                nn.Linear(64, 64),
                nn.GELU(),
            )
            self.rho = nn.Sequential(
                nn.Linear(64, 64),
                nn.GELU(),
                nn.Linear(64, NUM_ACTIVE_OPS),
            )

    def logits(self, demos: Tensor) -> Tensor:
        if demos.ndim != 3 or demos.shape[-1] != DEMO_DIM:
            raise ValueError(f"demos must have shape (B, k, {DEMO_DIM}), got {tuple(demos.shape)}")
        pooled = self.phi(demos).mean(dim=1)
        return self.rho(pooled)

    def forward(self, demos: Tensor) -> Tensor:
        return F.softmax(self.logits(demos), dim=-1)


# ---------------------------------------------------------------------------
# Back ends (all frozen once wrapped by ICModel)
# ---------------------------------------------------------------------------

class SpecIC(nn.Module):
    """Soft mixture of the six E2/A4 specialists: sum_k q_k * spec_k(enc_k)."""

    def __init__(self, specialists: Mapping[int, nn.Module]) -> None:
        super().__init__()
        if set(specialists.keys()) != set(range(NUM_ACTIVE_OPS)):
            raise ValueError(f"specialists must cover exactly ops 0..{NUM_ACTIVE_OPS - 1}")
        self.specialists = nn.ModuleDict({str(k): specialists[k] for k in range(NUM_ACTIVE_OPS)})

    def allowed_masks(self) -> dict[str, Tensor]:
        """Each specialist's private-slice masks, keyed relative to this module as ``specialists.<k>.<name>``."""
        out: dict[str, Tensor] = {}
        for k in range(NUM_ACTIVE_OPS):
            for name, mask in self.specialists[str(k)].allowed_masks().items():
                out[f"specialists.{k}.{name}"] = mask
        return out

    def forward(self, x: Tensor, p: Tensor, q: Tensor) -> Tensor:
        out = torch.zeros((x.shape[0], 4), dtype=x.dtype, device=x.device)
        for k in range(NUM_ACTIVE_OPS):
            enc = encode_sample(x, k, p, NONE_OP, torch.zeros_like(p))
            out = out + q[:, k : k + 1] * self.specialists[str(k)](enc)
        return out


class InputIC(nn.Module):
    """Single parent (dense or MoE) fed the soft op code through the op1 block."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def allowed_masks(self) -> dict[str, Tensor]:
        """The wrapped parent's allowed masks, keyed relative to this module as ``model.<name>``."""
        inner = getattr(self.model, "allowed_masks", None)
        if inner is None:
            raise ValueError(f"{type(self.model).__name__} exposes no allowed_masks()")
        return {f"model.{name}": mask for name, mask in inner().items()}

    def forward(self, x: Tensor, p: Tensor, q: Tensor) -> Tensor:
        return self.model(encode_soft(x, q, p))


class ICModel(nn.Module):
    """Inferrer (trainable) composed with a back end: backend(x, p, inferrer(demos)).

    With ``finetune=False`` (A8) the whole back end is frozen. With ``finetune=True``
    (A9) the back end's allowed coordinates (its ``allowed_masks()``) are unfrozen;
    gradient masking is applied by ``train_ic``.
    """

    def __init__(self, inferrer: DemoInferrer, backend: nn.Module, *, finetune: bool = False) -> None:
        super().__init__()
        self.inferrer = inferrer
        self.backend = backend
        self.finetune = bool(finetune)
        for param in self.backend.parameters():
            param.requires_grad_(False)
        if self.finetune:
            params = dict(self.backend.named_parameters())
            for name in self._backend_masks_relative():
                params[name].requires_grad_(True)
        self.backend.eval()

    def _backend_masks_relative(self) -> dict[str, Tensor]:
        """Allowed-coordinate masks keyed by the backend's own parameter names (validated)."""
        allowed = getattr(self.backend, "allowed_masks", None)
        if allowed is None:
            raise ValueError(f"backend {type(self.backend).__name__} exposes no allowed_masks()")
        params = dict(self.backend.named_parameters())
        masks = allowed()
        for name, mask in masks.items():
            if name not in params:
                raise ValueError(f"allowed mask {name!r} is not a backend parameter")
            if mask.dtype != torch.bool:
                raise ValueError(f"allowed mask {name!r} must be bool, got {mask.dtype}")
            if tuple(mask.shape) != tuple(params[name].shape):
                raise ValueError(
                    f"allowed mask {name!r} has shape {tuple(mask.shape)}, parameter is {tuple(params[name].shape)}"
                )
        return {name: mask.detach() for name, mask in masks.items()}

    def backend_allowed_masks(self) -> dict[str, Tensor]:
        """Allowed-coordinate masks keyed by ``ICModel.named_parameters()`` names (``backend.<name>``)."""
        return {f"backend.{name}": mask for name, mask in self._backend_masks_relative().items()}

    def train(self, mode: bool = True) -> "ICModel":
        super().train(mode)
        self.backend.eval()
        return self

    def forward(self, x: Tensor, p: Tensor, demos: Tensor) -> Tensor:
        q = self.inferrer(demos)
        return self.backend(x, p, q)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _resolve_train_config(
    epochs: int, n_train: int, k: int, overrides: Mapping[str, Any] | None
) -> dict[str, int]:
    cfg = {"epochs": int(epochs), "n_train": int(n_train), "k": int(k)}
    if overrides:
        unknown = set(overrides) - _TRAIN_CONFIG_KEYS
        if unknown:
            raise ValueError(f"unknown _test_config keys: {sorted(unknown)}")
        cfg.update({key: int(val) for key, val in overrides.items()})
    if cfg["epochs"] < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg['epochs']}")
    if cfg["n_train"] < 1:
        raise ValueError(f"n_train must be >= 1, got {cfg['n_train']}")
    _check_k(cfg["k"])
    return cfg


def _training_tables(seed: int, n_train: int, k: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return CPU ``(x [N,4], p [N,4], y [N,4], demos [N,k,12])`` over the six train streams."""
    xs: list[Tensor] = []
    ps: list[Tensor] = []
    ys: list[Tensor] = []
    demos: list[Tensor] = []
    for op in range(NUM_ACTIVE_OPS):
        enc, target = make_atomic_stream(op, seed, "train", n_train)
        xs.append(enc[:, :4])
        ps.append(enc[:, 11:15])
        ys.append(target)
        gen = torch.Generator(device="cpu").manual_seed(
            seed * _SEED_MULT + DEMO_TRAIN_OFFSET + _OP_MULT * op
        )
        op_rows = torch.full((n_train,), op, dtype=torch.long)
        demos.append(make_demos(op_rows, k, gen))
    return torch.cat(xs), torch.cat(ps), torch.cat(ys), torch.cat(demos)


def _build_optimizer_and_scheduler(
    model: ICModel,
    *,
    finetune: bool,
    backend_lr: float,
    epochs: int,
    backend_masks: Mapping[str, Tensor] | None = None,
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.CosineAnnealingLR]:
    """AdamW plus cosine-to-zero schedule.

    A8 (``finetune=False``): one group, the inferrer at ``LR``. A9 (``finetune=True``):
    group 0 is the inferrer at ``LR``; group 1 is the back-end allowed parameters at
    ``backend_lr``. Weight decay is ``WEIGHT_DECAY`` in both.
    """
    inferrer_params = [prm for prm in model.inferrer.parameters() if prm.requires_grad]
    if finetune:
        if backend_masks is None:
            raise ValueError("finetune requires backend_masks")
        params_by_name = dict(model.backend.named_parameters())
        backend_params = [params_by_name[name] for name in backend_masks]
        if not all(prm.requires_grad for prm in backend_params):
            raise ValueError("finetune: every allowed back-end parameter must require grad")
        groups = [
            {"params": inferrer_params, "lr": LR},
            {"params": backend_params, "lr": float(backend_lr)},
        ]
        optimizer = torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(inferrer_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0)
    return optimizer, scheduler


def train_ic(
    model: ICModel,
    seed: int,
    device: str | torch.device,
    *,
    epochs: int = EPOCHS_DEFAULT,
    n_train: int = N_TRAIN_DEFAULT,
    k: int = K_DEFAULT,
    log: Callable[[str], Any] = print,
    finetune: bool = False,
    backend_lr: float = BACKEND_LR,
    _test_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Train ``model.inferrer`` on the task loss.

    ``finetune=False`` (A8): only the inferrer trains and the back end stays bitwise frozen.
    ``finetune=True`` (A9): the back end's allowed coordinates train jointly with the inferrer
    (gradient hooks multiply by the allowed masks); the back end is audited against the
    capture after the first update and at the end, with the allowed masks as the only
    permitted changes. ``model`` must have been built with the same ``finetune`` value.

    Queries are the union of the six E2 training streams. Op labels are not used.
    Returns ``{"updates", "final_train_loss"}`` for the last epoch.
    """
    _check_seed(seed)
    if bool(finetune) != model.finetune:
        raise ValueError(f"train_ic(finetune={bool(finetune)}) but ICModel was built with finetune={model.finetune}")
    if finetune and not float(backend_lr) > 0.0:
        raise ValueError(f"backend_lr must be positive, got {backend_lr!r}")
    cfg = _resolve_train_config(epochs, n_train, k, _test_config)
    epochs, n_train, k = cfg["epochs"], cfg["n_train"], cfg["k"]
    dev = torch.device(device)

    x_cpu, p_cpu, y_cpu, demos_cpu = _training_tables(seed, n_train, k)
    x, p, y, demos = x_cpu.to(dev), p_cpu.to(dev), y_cpu.to(dev), demos_cpu.to(dev)
    n_total = int(x.shape[0])
    per_epoch_steps = steps_per_epoch(n_total)

    model.to(dev)
    model.train()
    parent = capture_parent_state(model.backend)
    backend_masks = model._backend_masks_relative() if finetune else None

    optimizer, scheduler = _build_optimizer_and_scheduler(
        model, finetune=bool(finetune), backend_lr=backend_lr, epochs=epochs, backend_masks=backend_masks
    )

    handles: list[Any] = []
    try:
        if backend_masks is not None:
            params_by_name = dict(model.backend.named_parameters())
            for name, mask in backend_masks.items():
                param = params_by_name[name]
                mask_dev = mask.to(device=param.device, dtype=param.dtype)
                handles.append(param.register_hook(lambda grad, m=mask_dev: grad * m))

        updates = 0
        first_update_pending = True
        final_train_loss = float("nan")
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            order = torch.randperm(
                n_total,
                generator=torch.Generator(device="cpu").manual_seed(seed * _SEED_MULT + SHUFFLE_OFFSET + epoch),
            )
            lr = float(optimizer.param_groups[0]["lr"])
            lr_text = f"lr={lr:.6g}"
            if backend_masks is not None:
                lr_text += f" backend_lr={float(optimizer.param_groups[1]['lr']):.6g}"
            batch_losses: list[float] = []
            for ids in order.split(BATCH_SIZE):
                ids = ids.to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(x[ids], p[ids], demos[ids])
                loss = F.mse_loss(pred, y[ids])
                loss.backward()
                optimizer.step()
                updates += 1
                if first_update_pending:
                    assert_parent_state(
                        model.backend, parent, masks=backend_masks, stage="in-context first update"
                    )
                    first_update_pending = False
                batch_losses.append(float(loss.detach().item()))
            scheduler.step()
            final_train_loss = sum(batch_losses) / len(batch_losses)
            log(
                f"epoch={epoch} updates={updates} train_loss={final_train_loss:.6f} {lr_text} "
                f"elapsed={time.perf_counter() - t0:.2f}s"
            )

        assert_parent_state(model.backend, parent, masks=backend_masks, stage="in-context end of training")
        assert updates == epochs * per_epoch_steps
        return {"updates": int(updates), "final_train_loss": float(final_train_loss)}
    finally:
        for handle in handles:
            handle.remove()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_ic(model: ICModel, seed: int, k: int = K_DEFAULT, *, n_eval: int = N_EVAL_DEFAULT) -> dict[str, Any]:
    """Op-inference accuracy, per-op R^2 on E2 eval streams, and A1 chain scores with soft q.

    Each chain step gets fresh demonstrations of that step's op, seeded per
    (depth, step). No teacher forcing. Metrics are computed on CPU.
    """
    _check_seed(seed)
    _check_k(k)
    dev = next(model.inferrer.parameters()).device
    model.eval()

    op_accuracy: dict[str, float] = {}
    per_op_r2: dict[str, float] = {}
    for op in range(NUM_ACTIVE_OPS):
        enc, target = make_atomic_stream(op, seed, "eval", n_eval)
        x, p = enc[:, :4].to(dev), enc[:, 11:15].to(dev)
        gen = torch.Generator(device="cpu").manual_seed(seed * _SEED_MULT + DEMO_EVAL_OFFSET + _OP_MULT * op)
        demos = make_demos(torch.full((n_eval,), op, dtype=torch.long), k, gen).to(dev)
        q = model.inferrer(demos)
        op_accuracy[str(op)] = float((q.argmax(dim=-1).cpu() == op).float().mean().item())
        pred = model(x, p, demos).cpu()
        per_op_r2[str(op)] = float(compute_r2(target, pred))

    chain_sets = make_chain_sets(seed)
    depths_out: dict[str, dict[str, float]] = {}
    for depth in DEPTHS:
        cs = chain_sets[depth]
        prev = cs.x.to(dev)
        for step in range(cs.depth):
            gen = torch.Generator(device="cpu").manual_seed(
                seed * _SEED_MULT + DEMO_CHAIN_OFFSET + 1000 * depth + step
            )
            demos = make_demos(cs.ops[:, step], k, gen).to(dev)
            prev = model(prev, cs.params[:, step].to(dev), demos)
        depths_out[str(depth)] = score(cs.y, prev.cpu())

    chain_slope = slope({int(d): v["log10_fvu"] for d, v in depths_out.items()})
    return {
        "k": int(k),
        "n_eval": int(n_eval),
        "op_accuracy": op_accuracy,
        "op_accuracy_mean": float(sum(op_accuracy.values()) / len(op_accuracy)),
        "per_op_r2": per_op_r2,
        "depths": depths_out,
        "slope": float(chain_slope),
    }
